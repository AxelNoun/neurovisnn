"""Simulate the cortical microcircuit of Potjans and Diesmann (2014) with NEST.

Consumes: ``connectivity.toml`` (Table 5 of the article) and ``simulation.toml``
(the other parameters, each with its source).
Produces: ``data/<condition>_scale<scale>_seed<seed>.npz`` (not committed): for
each population the step and the neuron of every spike, and a JSON text with
the parameters, the versions and the sizes.
Working hypothesis: the model is the one the text of the article describes.
This script was written from the article, not from the published simulation code.

Needs NEST, which does not run on Windows itself: use Linux or WSL2, with the
packages of ``requirements-nest.txt``. From the root of the repository:

    python references/pd14/simulate.py spontaneous --scale 0.1
    python references/pd14/simulate.py thalamic

Nothing here is imported by the ``neurovisnn`` package.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
THALAMUS = "Th"
#: Compact synapse of NEST: same dynamics as static_synapse, half the size.
SYNAPSE = "static_synapse_hpc"
#: Peak measured with NEST 3.10.0 on 20 million synapses was 28.3 bytes each.
BYTES_PER_SYNAPSE = 30
#: Neurons, spikes and buffers, and what is left to the other programs.
MARGIN_BYTES = 1.5e9


def synapse_count(probability: float, n_pre: int, n_post: int) -> int:
    """Number of synapses of a projection: equation (1) of the article, solved for K."""
    if probability == 0.0:
        return 0
    return round(math.log1p(-probability) / math.log1p(-1.0 / (n_pre * n_post)))


def scaled_network(table: dict, scale: float) -> tuple[dict[str, int], dict[tuple[str, str], int]]:
    """Population sizes and synapses per (source, target), both reduced by ``scale``."""
    names = table["populations"]
    full = dict(zip(names, table["sizes"], strict=True))
    sizes = {name: round(size * scale) for name, size in full.items()}
    synapses = {
        (source, target): round(synapse_count(p, full[source], full[target]) * scale**2)
        for target, row in table["probability"].items()
        for source, p in zip(names, row, strict=True)
    }
    return sizes, {pair: k for pair, k in synapses.items() if k > 0}


def available_bytes() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("/proc/meminfo has no MemAvailable")


def synapse_spec(nest, syn: dict, source: str, target: str, scale: float) -> dict:
    """Weights and delays of one projection, drawn from normal distributions."""
    inhibitory = source.endswith("i")
    mean, sd = syn["weight_pa"], syn["weight_sd_pa"]
    if inhibitory:
        mean, sd = syn["g"] * mean, syn["inhibitory_weight_sd_pa"]
    elif (source, target) == ("L4e", "L2/3e"):
        mean, sd = syn["l4e_to_l23e_factor"] * mean, syn["l4e_to_l23e_weight_sd_pa"]
    mean, sd = mean / math.sqrt(scale), sd / math.sqrt(scale)
    # Drawn again when the sign would change (article, "Network Simulations").
    limits = {"max": 0.0} if inhibitory else {"min": 0.0}
    kind = "i" if inhibitory else "e"
    return {
        "synapse_model": SYNAPSE,
        "weight": nest.math.redraw(
            nest.random.normal(mean, sd), **{"min": -math.inf, "max": math.inf, **limits}
        ),
        "delay": nest.math.redraw(
            nest.random.normal(syn[f"delay_{kind}_ms"], syn[f"delay_{kind}_sd_ms"]),
            min=syn["delay_min_ms"],
            max=math.inf,
        ),
    }


def initial_potential(nest, cell: dict):
    if "v_init_normal_mv" in cell:
        return nest.random.normal(*cell["v_init_normal_mv"])
    return nest.random.uniform(*cell["v_init_mv"])


def with_changes(config: dict, changes: dict) -> dict:
    """``config`` with some values replaced, section by section."""
    unknown = set(changes) - set(config)
    if unknown:
        raise ValueError(f"sections that simulation.toml does not have: {sorted(unknown)}")
    return {name: {**section, **changes.get(name, {})} for name, section in config.items()}


def simulate(
    condition: str, scale: float, seed: int, table: dict, config: dict, build_only: bool = False
) -> tuple:
    # Read by OpenMP when NEST loads: threads that wait give their core back. Without it the
    # run is several times slower as soon as other programs use the processor.
    os.environ.setdefault("OMP_WAIT_POLICY", "passive")
    import nest

    run, cell, syn = config["run"], config["neuron"], config["synapse"]
    h = run["resolution_ms"]
    nest.ResetKernel()
    nest.verbosity = nest.VerbosityLevel.ERROR
    nest.resolution = h
    nest.local_num_threads = run["threads"]
    nest.rng_seed = seed

    sizes, synapses = scaled_network(table, scale)
    cortex = [name for name in sizes if name != THALAMUS]
    start = time.perf_counter()
    populations = {}
    for name, k_ext in zip(cortex, config["background"]["k_ext"], strict=True):
        populations[name] = nest.Create(
            "iaf_psc_exp",
            sizes[name],
            {
                "tau_m": cell["tau_m_ms"],
                "t_ref": cell["tau_ref_ms"],
                "tau_syn_ex": cell["tau_syn_ms"],
                "tau_syn_in": cell["tau_syn_ms"],
                "C_m": cell["c_m_pf"],
                "E_L": cell["e_l_mv"],
                "V_reset": cell["v_reset_mv"],
                "V_th": cell["v_threshold_mv"],
                "V_m": initial_potential(nest, cell),
            },
        )
        # One generator sends a different train to each of its targets.
        background = nest.Create(
            "poisson_generator", params={"rate": k_ext * config["background"]["rate_hz"]}
        )
        nest.Connect(background, populations[name], syn_spec={"weight": syn["weight_pa"]})

    def connect(source: str, target: str) -> None:
        nest.Connect(
            populations[source],
            populations[target],
            {"rule": "fixed_total_number", "N": synapses[source, target]},
            synapse_spec(nest, syn, source, target, scale),
        )

    # Cortex first: the wiring of the cortex is then the same in both conditions.
    for source, target in synapses:
        if source != THALAMUS:
            connect(source, target)

    onsets: list[float] = []
    if condition == "thalamic":
        pulse = config["thalamic"]
        duration = pulse["n_pulses"] * pulse["interval_ms"]
        # Parrot neurons repeat what they receive: all targets of a thalamic cell see one train.
        populations[THALAMUS] = nest.Create("parrot_neuron", sizes[THALAMUS])
        onsets = [pulse["onset_ms"] + i * pulse["interval_ms"] for i in range(pulse["n_pulses"])]
        for onset in onsets:
            # One step early: it takes one step to go from the generator to the parrot.
            begin = run["warmup_ms"] + onset - h
            generator = nest.Create(
                "poisson_generator",
                params={
                    "rate": pulse["rate_hz"],
                    "start": begin,
                    "stop": begin + pulse["duration_ms"],
                },
            )
            nest.Connect(generator, populations[THALAMUS], syn_spec={"delay": h})
        for source, target in synapses:
            if source == THALAMUS:
                connect(source, target)
    else:
        duration = config["spontaneous"]["duration_ms"]

    recorders = {}
    for name, nodes in populations.items():
        recorders[name] = nest.Create(
            "spike_recorder", params={"start": run["warmup_ms"], "time_in_steps": True}
        )
        nest.Connect(nodes, recorders[name])
    built = time.perf_counter()
    print(f"built: {nest.num_connections} connections in {built - start:.0f} s", flush=True)
    if build_only:  # check_wiring.py reads the connections, which do not depend on the run
        return {}, {}

    nest.Simulate(run["warmup_ms"])
    print(f"warm-up done at {time.perf_counter() - start:.0f} s", flush=True)
    nest.Simulate(duration)
    done = time.perf_counter()
    print(f"simulated {duration:g} ms, {done - built:.0f} s after the build", flush=True)

    first_step = round(run["warmup_ms"] / h)
    arrays = {}
    for name, recorder in recorders.items():
        events = recorder.get("events")
        # NEST stamps a spike with the end of its step; here a step is named by its start,
        # so that the run covers the steps 0 to duration / h - 1.
        step = np.asarray(events["times"], dtype=np.int64) - first_step - 1
        unit = np.asarray(events["senders"], dtype=np.int64) - populations[name][0].global_id
        order = np.lexsort((step, unit))
        arrays[f"step:{name}"] = step[order].astype(np.int32)
        arrays[f"unit:{name}"] = unit[order].astype(np.int32)
    info = {
        "condition": condition,
        "scale": scale,
        "seed": seed,
        "resolution_ms": h,
        "duration_ms": duration,
        "onsets_ms": onsets,
        "sizes": {name: sizes[name] for name in populations},
        "n_synapses": {f"{s}>{t}": k for (s, t), k in synapses.items() if s in populations},
        "build_s": round(built - start, 1),
        "simulate_s": round(done - built, 1),
        "versions": {
            "nest": nest.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "parameters": config,
    }
    return arrays, info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("condition", choices=["spontaneous", "thalamic"])
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--seed", type=int, help="default: the seed of simulation.toml")
    parser.add_argument(
        "--duration-ms", type=float, help="shorter spontaneous run, for a trial of the scripts"
    )
    parser.add_argument("--threads", type=int, help="default: the number in simulation.toml")
    parser.add_argument(
        "--connectivity",
        type=Path,
        default=HERE / "connectivity.toml",
        help="another table of probabilities; its name is added to the one of the output",
    )
    parser.add_argument(
        "--changes",
        type=Path,
        help="TOML file of values that replace those of simulation.toml; its name is added to "
        "the one of the output",
    )
    parser.add_argument(
        "--inhibitory-delay-ms",
        type=float,
        nargs=2,
        metavar=("MEAN", "SD"),
        help="instead of the values of simulation.toml; the mean is added to the output name",
    )
    parser.add_argument("--output", type=Path, default=HERE / "data")
    args = parser.parse_args()
    if not 0.0 < args.scale <= 1.0:
        parser.error("--scale must be above 0 and at most 1")
    table = tomllib.loads(args.connectivity.read_text(encoding="utf-8"))
    config = tomllib.loads((HERE / "simulation.toml").read_text(encoding="utf-8"))
    if args.changes is not None:
        changes = tomllib.loads(args.changes.read_text(encoding="utf-8"))
        config = with_changes(config, changes)
    seed = config["run"]["seed"] if args.seed is None else args.seed
    if args.duration_ms is not None:
        if args.condition != "spontaneous":
            parser.error("--duration-ms applies to the spontaneous condition only")
        config["spontaneous"]["duration_ms"] = args.duration_ms
    if args.threads is not None:
        config["run"]["threads"] = args.threads
    if args.inhibitory_delay_ms is not None:
        config["synapse"]["delay_i_ms"], config["synapse"]["delay_i_sd_ms"] = (
            args.inhibitory_delay_ms
        )

    total = sum(scaled_network(table, args.scale)[1].values())
    needed, available = total * BYTES_PER_SYNAPSE + MARGIN_BYTES, available_bytes()
    print(f"{total} synapses: needs {needed / 1e9:.1f} GB, {available / 1e9:.1f} GB available")
    if needed > available:
        print("not enough free memory: stop other programs or lower --scale", file=sys.stderr)
        return 1
    if args.scale != 1.0:
        print("REDUCED SCALE: the rates are not comparable with the article")

    arrays, info = simulate(args.condition, args.scale, seed, table, config)
    info["connectivity"] = args.connectivity.name
    info["changes"] = args.changes.name if args.changes is not None else None
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.connectivity.stem
    variant = "" if stem == "connectivity" else f"_{stem}"
    if args.changes is not None:
        variant += f"_{args.changes.stem}"
    if args.inhibitory_delay_ms is not None:
        variant += f"_delay{args.inhibitory_delay_ms[0]:g}"
    path = args.output / f"{args.condition}_scale{args.scale:g}_seed{seed}{variant}.npz"
    np.savez_compressed(path, info=np.array(json.dumps(info)), **arrays)
    print(f"{path.name}: {sum(v.size for k, v in arrays.items() if k[0] == 's')} spikes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
