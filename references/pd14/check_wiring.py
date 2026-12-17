"""Compare the synaptic inputs that Neurovisnn draws with those of the wiring of the simulation.

Consumes: ``thalamic_scale<scale>_seed<seed>.npz``, written by ``simulate.py``.
Produces: ``results/wiring_seed<seed>.json``.

The drawn input gives every neuron of a population the same output and every synapse the
mean delay. Here each synapse counts with its own weight and delay, so that a tie between
the rate of a neuron and the number of its synapses would show.

Working hypothesis: the same seed, threads and version of NEST build the same network. It is
checked by ``--check-spikes``: the network is run for the first pulse, and its spikes must be
those of the file. It is a run apart, because simulating takes 2 GB more than reading.

Needs NEST and the memory of ``simulate.py``, 10.5 GB at full scale, for more than an hour:

    python references/pd14/check_wiring.py THALAMIC.npz --check-spikes
    python references/pd14/check_wiring.py THALAMIC.npz

The result is written after each source population. Run again after an interruption, the
second command goes on with the populations that are missing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import simulate as sim

HERE = Path(__file__).resolve().parent
BEFORE_MS, AFTER_MS, BIN_MS = 20.0, 60.0, 2.0  # the window and the bins of draw_activity.py
SKIPPED_BINS = 2  # the spikes before the window are unknown: the input starts from zero
MAX_DELAY_STEPS = 128
SYNAPSES_AT_ONCE = 45_000  # NEST takes about 2 kB for each while it gives them back


def binned(arriving: np.ndarray, dt_ms: float, tau_ms: float) -> np.ndarray:
    """Mean input in each bin, from the weight that arrives at the start of each step."""
    keep = np.exp(-dt_ms / tau_ms)
    state, charge = 0.0, np.empty(len(arriving))
    for n, new in enumerate(arriving):
        state += new
        charge[n] = state * tau_ms * (1.0 - keep)
        state *= keep
    return charge.reshape(-1, round(BIN_MS / dt_ms)).sum(axis=1) / BIN_MS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("thalamic", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-spikes", action="store_true", help="run the first pulse only")
    args = parser.parse_args()
    with np.load(args.thalamic) as stored:
        data = dict(stored)
    info = json.loads(str(data["info"]))
    config = json.loads(json.dumps(info["parameters"]))
    config["thalamic"]["n_pulses"] = 1
    path = args.output or HERE / "results" / f"wiring_seed{info['seed']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "file": args.thalamic.name,
        "scale": info["scale"],
        "nest": info["versions"]["nest"],
        "bin_ms": BIN_MS,
        "synapses_read": 0,
        "projections": {},
    }
    if path.is_file():
        earlier = json.loads(path.read_text(encoding="utf-8"))
        if any(earlier[key] != report[key] for key in ("file", "scale", "nest", "bin_ms")):
            raise SystemExit(f"{path} is about another run: give another --output")
        report = earlier
    results = report["projections"]
    table = sim.tomllib.loads((HERE / "connectivity.toml").read_text(encoding="utf-8"))
    import nest

    again, _ = sim.simulate(
        "thalamic", info["scale"], info["seed"], table, config, build_only=not args.check_spikes
    )
    h = info["resolution_ms"]
    if args.check_spikes:
        last = round(config["thalamic"]["interval_ms"] / h)
        compared = 0
        for name in info["sizes"]:
            first = data[f"step:{name}"] < last
            compared += int(first.sum())
            for what in ("step", "unit"):
                if not np.array_equal(data[f"{what}:{name}"][first], again[f"{what}:{name}"]):
                    print(f"{name}: not the spikes of the file, so not its wiring")
                    return 1
        print(f"same {compared} spikes as the file until the second pulse")
        return 0

    names = list(info["sizes"])
    cells = nest.GetNodes({"model": "iaf_psc_exp"}) + nest.GetNodes({"model": "parrot_neuron"})
    ids = np.array(cells.tolist())
    bounds = np.cumsum([0, *info["sizes"].values()])
    assert len(ids) == bounds[-1]
    position = np.full(ids.max() + 1, -1)
    position[ids] = np.arange(len(ids))
    population = np.repeat(np.arange(len(names)), list(info["sizes"].values()))

    n_steps = round((BEFORE_MS + AFTER_MS) / h)
    start = time.perf_counter()
    for s, source in enumerate(names):
        size = info["sizes"][source]
        out = {t: k for t in names if (k := info["n_synapses"].get(f"{source}>{t}"))}
        if all(f"{source}>{t}" in results for t in out):
            print(f"{source}: already read", flush=True)
            continue
        # Spikes of each neuron on the clock of the pulse, mean over the pulses.
        counts = np.zeros((size, n_steps))
        for onset in info["onsets_ms"]:
            step = data[f"step:{source}"] - round((onset - BEFORE_MS) / h)
            inside = (step >= 0) & (step < n_steps)
            np.add.at(counts, (data[f"unit:{source}"][inside], step[inside]), 1.0)
        counts /= len(info["onsets_ms"])

        arriving = np.zeros((len(names), n_steps + MAX_DELAY_STEPS + 1))
        strength = np.zeros((len(names), size))
        delay_sum = np.zeros(len(names))
        n_found = np.zeros(len(names), dtype=np.int64)
        chunk = max(1, int(SYNAPSES_AT_ONCE * size / sum(out.values())))
        for a in range(0, size, chunk):
            b = min(a + chunk, size)
            # A SynapseCollection, then plain arrays; the recorders are no targets here.
            found = nest.GetConnections(
                source=cells[int(bounds[s] + a) : int(bounds[s] + b)], synapse_model=sim.SYNAPSE
            ).get(["source", "target", "weight", "delay"])
            unit = position[np.asarray(found["source"])] - bounds[s] - a
            target = population[position[np.asarray(found["target"])]]
            weight = np.abs(np.asarray(found["weight"]))
            delay = np.rint(np.asarray(found["delay"]) / h).astype(np.int64)
            assert delay.min() >= 1 and delay.max() < MAX_DELAY_STEPS
            shape = (b - a, len(names), MAX_DELAY_STEPS)
            flat = np.ravel_multi_index((unit, target, delay), shape)
            by_unit = np.bincount(flat, weight, int(np.prod(shape))).reshape(shape)
            strength[:, a:b] += by_unit.sum(axis=2).T
            delay_sum += np.bincount(target, delay * h, len(names))
            n_found += np.bincount(target, minlength=len(names))
            # Weight by step of the spike, target and delay.
            by_step = np.tensordot(counts[a:b], by_unit, axes=(0, 0))
            for d in range(1, MAX_DELAY_STEPS):
                # A spike of step n is emitted at the end of the step.
                arriving[:, d + 1 : d + 1 + n_steps] += by_step[:, :, d].T
        report["synapses_read"] += int(n_found.sum())

        tau, syn = config["neuron"]["tau_syn_ms"], config["synapse"]
        inhibitory = source.endswith("i")
        mean_delay = syn["delay_i_ms" if inhibitory else "delay_e_ms"]
        total = counts.sum(axis=0)
        rate = counts.sum(axis=1)
        wait = round(mean_delay / h)
        for t, target in enumerate(names):
            if target not in out:
                continue
            assert n_found[t] == out[target], (source, target, n_found[t], out[target])
            n_target = info["sizes"][target]
            exact = binned(arriving[t, :n_steps] / n_target, h, tau)
            uniform = np.zeros(n_steps)
            uniform[wait + 1 :] = total[: n_steps - wait - 1] * strength[t].mean() / n_target
            drawn = binned(uniform, h, tau)
            # The delays apart: what each neuron sends, all synapses with the mean delay.
            own = np.zeros(n_steps)
            own[wait + 1 :] = (strength[t] @ counts)[: n_steps - wait - 1] / n_target
            wired = binned(own, h, tau)
            kept = slice(SKIPPED_BINS, None)
            top = exact.max()
            varies = rate.std() > 0 and strength[t].std() > 0
            results[f"{source}>{target}"] = {
                "peak_pa": float(top),
                "mean_delay_ms": float(delay_sum[t] / n_found[t]),
                "largest_gap_over_peak": float(np.abs(drawn - exact)[kept].max() / top),
                "largest_gap_from_outputs_alone": float(
                    np.abs(drawn - wired)[kept].max() / wired.max()
                ),
                "mean_difference": float(drawn[kept].mean() / exact[kept].mean() - 1.0),
                "correlation_of_rate_and_output": float(np.corrcoef(rate, strength[t])[0, 1])
                if varies
                else None,
            }
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        spent = time.perf_counter() - start
        print(f"{source}: read, {report['synapses_read']} synapses, {spent:.0f} s", flush=True)

    for measure in ("largest_gap_over_peak", "largest_gap_from_outputs_alone", "mean_difference"):
        values = np.abs([r[measure] for r in results.values()])
        print(f"{measure}: median {np.median(values):.4f}, worst {values.max():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
