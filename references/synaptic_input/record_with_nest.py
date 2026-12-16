"""Record synaptic currents with NEST, to check the ones Neurovisnn recomputes from spikes.

Consumes: nothing but the parameters below.
Produces: ``nest_currents.npz`` (committed, read by ``tests/test_synaptic_input.py``): for two
small networks, the step and the neuron of every spike, and the synaptic current of each
projection, averaged over the target neurons at every step of the simulation.
Working hypothesis: ``iaf_psc_exp`` is the reference. It integrates exponential synaptic
currents exactly on the grid of the simulation and lets them be recorded.

40 excitatory and 10 inhibitory neurons, made to fire by a constant current and a noise
current. Neither passes through a synapse, so the excitatory synaptic current of a neuron
comes from the excitatory population only, and the inhibitory one from the inhibitory.

* ``exact``: every neuron has the same number of outgoing synapses per projection, one weight
  and one delay. The recomputed input should then be the recorded one.
* ``random``: connections, weights and delays drawn at random, as in the cortical
  microcircuit. The recomputed input uses the mean weight and the mean delay only.

Criterion, written on 16 December 2026 before the first run. ``exact``: largest difference
below 1e-9 of the largest input. ``random``, in bins of 5 ms: root mean square difference
below 10 % of the mean input, for each projection.

``--times N`` was added after ``random`` missed its criterion, to find out why: N times more
neurons, weights divided by N, the same probabilities. These runs explain the result and do
not replace it. They are not committed; ``compare.py`` reads them.

Needs NEST (Linux or WSL2, see ``references/pd14/README.md``):

    python references/synaptic_input/record_with_nest.py
    python references/synaptic_input/record_with_nest.py --times 10 --output times_10.npz
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import nest
import numpy as np

SIZES = {"E": 40, "I": 10}
DT_MS = 0.1
DURATION_MS = 200.0
TAU_MS = {"E": 0.5, "I": 2.0}
DELAY_MS = {"E": 1.5, "I": 0.8}
DELAY_SD_MS = {"E": 0.75, "I": 0.4}
WEIGHT_PA = {"E": 80.0, "I": -200.0}
WEIGHT_SD_PA = {"E": 8.0, "I": 20.0}
OUTGOING = {"E": 10, "I": 4}  # synapses of one neuron per projection, case "exact"
PROBABILITY = {"E": 0.2, "I": 0.3}  # case "random"
CONSTANT_PA, NOISE_PA = 400.0, 400.0
SEED = 1


def run(case: str, times: int) -> dict[str, np.ndarray]:
    nest.ResetKernel()
    nest.verbosity = nest.VerbosityLevel.ERROR
    nest.resolution = DT_MS
    nest.rng_seed = SEED
    sizes = {name: size * times for name, size in SIZES.items()}
    cells = {
        name: nest.Create(
            "iaf_psc_exp",
            size,
            {
                "tau_syn_ex": TAU_MS["E"],
                "tau_syn_in": TAU_MS["I"],
                "I_e": CONSTANT_PA,
                "V_m": nest.random.uniform(-70.0, -55.0),
            },
        )
        for name, size in sizes.items()
    }
    noise = nest.Create("noise_generator", params={"mean": 0.0, "std": NOISE_PA})
    out: dict[str, np.ndarray] = {}
    for source, pre in cells.items():
        nest.Connect(noise, pre)
        for target, post in cells.items():
            if case == "exact":
                rule = {"rule": "fixed_outdegree", "outdegree": OUTGOING[source] * times}
                synapse = {"weight": WEIGHT_PA[source] / times, "delay": DELAY_MS[source]}
            else:
                rule = {"rule": "pairwise_bernoulli", "p": PROBABILITY[source]}
                synapse = {
                    "weight": nest.random.normal(
                        WEIGHT_PA[source] / times, WEIGHT_SD_PA[source] / times
                    ),
                    "delay": nest.math.redraw(
                        nest.random.normal(DELAY_MS[source], DELAY_SD_MS[source]),
                        min=DT_MS,
                        max=math.inf,
                    ),
                }
            nest.Connect(pre, post, rule, synapse)
            made = nest.GetConnections(pre, post)
            pairs = sizes[source] * sizes[target]
            out[f"weight:{source}>{target}"] = np.abs(made.get("weight")).sum() / pairs
            out[f"delay:{source}>{target}"] = np.mean(made.get("delay"))
    recorders, meters = {}, {}
    for name, nodes in cells.items():
        recorders[name] = nest.Create("spike_recorder", params={"time_in_steps": True})
        nest.Connect(nodes, recorders[name])
        meters[name] = nest.Create(
            "multimeter", params={"record_from": ["I_syn_ex", "I_syn_in"], "interval": DT_MS}
        )
        nest.Connect(meters[name], nodes)
    nest.Simulate(DURATION_MS + DT_MS)  # a multimeter does not give the last step

    n_steps = round(DURATION_MS / DT_MS)
    for name in cells:
        events = recorders[name].get("events")
        # NEST stamps a spike with the end of its step; a step is named here by its start.
        step = np.asarray(events["times"], dtype=np.int64) - 1
        unit = np.asarray(events["senders"], dtype=np.int64) - cells[name][0].global_id
        order = np.lexsort((unit, step))
        order = order[step[order] < n_steps]
        out[f"step:{name}"] = step[order].astype(np.int16)
        out[f"unit:{name}"] = unit[order].astype(np.int16)
        data = meters[name].get("events")
        # Value k is the current at time k * DT_MS, after the spikes that arrive at that time.
        at = np.rint(np.asarray(data["times"]) / DT_MS).astype(int)
        for source, field in (("E", "I_syn_ex"), ("I", "I_syn_in")):
            total = np.bincount(at, weights=data[field], minlength=n_steps)[:n_steps]
            out[f"current:{source}>{name}"] = total / sizes[name]
    return {f"{case}/{key}": value for key, value in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--times", type=int, default=1, help="multiplies the number of neurons")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parent / "nest_currents.npz"
    )
    args = parser.parse_args()
    info = {
        "nest": nest.__version__,
        "sizes": {name: size * args.times for name, size in SIZES.items()},
        "dt_ms": DT_MS,
        "duration_ms": DURATION_MS,
        "tau_ms": TAU_MS,
        "seed": SEED,
    }
    arrays = {**run("exact", args.times), **run("random", args.times)}
    np.savez_compressed(args.output, info=np.array(json.dumps(info)), **arrays)
    for key, value in arrays.items():
        if "/step:" in key:
            print(key, len(value), "spikes")
    print(args.output.name, args.output.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
