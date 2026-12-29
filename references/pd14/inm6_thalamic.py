"""Give the thalamic pulses of ``simulate.py`` to the authors' own implementation.

Consumes: ``inm6/thalamic_120_hz.yaml`` and the times of the pulses in ``simulation.toml``.
Produces: ``data/inm6_thalamic_120_hz_seed<seed>.npz`` (not committed), in the format of
``simulate.py``, so that ``compare_figure_10.py`` reads both in the same way.
Working hypothesis: network, input and wiring are those of the class ``Model`` of the authors.
Two things are added, and neither changes the wiring: the pulses after the first one, since
their implementation gives a single pulse, and spike recorders kept in memory.

Their Poisson generator reaches the thalamic neurons through a connection with the default
delay of NEST, 1 ms. It is started 1 ms early here, so that the thalamic spikes begin at the
onset, as in ``simulate.py``.

Needs the environment of the authors' implementation (github.com/INM-6/microcircuit-PD14-model,
GPL-2.0-or-later; nothing of it is copied here), on Linux or WSL2:

    python references/pd14/inm6_thalamic.py --seed 2
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SETTINGS = HERE / "inm6" / "thalamic_120_hz.yaml"
GENERATOR_DELAY_MS = 1.0
NAMES = ("L2/3e", "L2/3i", "L4e", "L4i", "L5e", "L5i", "L6e", "L6i")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--scale", type=float, default=1.0, help="below 1: trial of the script")
    parser.add_argument("--output", type=Path, default=HERE / "data")
    args = parser.parse_args()

    os.environ.setdefault("OMP_WAIT_POLICY", "passive")
    import nest
    from microcircuit.model import Model
    from microcircuit.parameter_definitions import Parameters

    ours = tomllib.loads((HERE / "simulation.toml").read_text(encoding="utf-8"))["thalamic"]
    onsets = [ours["onset_ms"] + i * ours["interval_ms"] for i in range(ours["n_pulses"])]
    duration = ours["n_pulses"] * ours["interval_ms"]
    stem = f"inm6_thalamic_120_hz_seed{args.seed}"
    read = Parameters.from_yaml(SETTINGS)
    settings = {name: getattr(read, name) for name in read.model_fields_set}
    warmup = settings["t_presim"]
    starts = [warmup + onset - GENERATOR_DELAY_MS for onset in onsets]
    settings |= {
        "N_scaling": args.scale,
        "K_scaling": args.scale,
        "t_sim": duration,
        "th_start": starts[0],
        "rng_seed": args.seed,
        "data_path": str(args.output / "inm6_runs" / stem),
    }
    params = Parameters(**settings)
    if params.th_duration != ours["duration_ms"]:
        raise SystemExit("the pulses of the two implementations do not have the same length")

    begin = time.perf_counter()
    model = Model(params)
    model.create_nodes()
    for start in starts[1:]:
        generator = nest.Create(
            "poisson_generator",
            params={"rate": params.th_rate, "start": start, "stop": start + params.th_duration},
        )
        nest.Connect(generator, model.thalamic_population)
    populations = dict(zip((*NAMES, "Th"), (*model.pops, model.thalamic_population), strict=True))
    recorders = {}
    for name, nodes in populations.items():
        recorders[name] = nest.Create(
            "spike_recorder", params={"start": warmup, "time_in_steps": True}
        )
        nest.Connect(nodes, recorders[name])
    model.connect()
    built = time.perf_counter()
    delays = set(nest.GetConnections(source=model.poisson_th).get("delay"))
    if delays != {GENERATOR_DELAY_MS}:
        raise SystemExit(f"delays from the generator to the thalamus: {delays}")
    print(f"built: {nest.num_connections} connections in {built - begin:.0f} s", flush=True)
    model.simulate(warmup)
    model.simulate(duration)
    done = time.perf_counter()
    print(f"simulated {duration:g} ms, {done - built:.0f} s after the build", flush=True)

    h = params.sim_resolution
    arrays = {}
    for name, recorder in recorders.items():
        events = recorder.get("events")
        # As in simulate.py: a step is named by its start.
        step = np.asarray(events["times"], dtype=np.int64) - round(warmup / h) - 1
        unit = np.asarray(events["senders"], dtype=np.int64) - populations[name][0].global_id
        order = np.lexsort((step, unit))
        arrays[f"step:{name}"] = step[order].astype(np.int32)
        arrays[f"unit:{name}"] = unit[order].astype(np.int32)
    info = {
        "condition": "thalamic",
        "implementation": "INM-6 microcircuit-PD14-model b0e24c99",
        "scale": args.scale,
        "seed": args.seed,
        "resolution_ms": h,
        "duration_ms": duration,
        "onsets_ms": onsets,
        "sizes": {name: len(nodes) for name, nodes in populations.items()},
        "build_s": round(built - begin, 1),
        "simulate_s": round(done - built, 1),
        "versions": {
            "nest": nest.__version__,
            "numpy": np.__version__,
            "python": platform.python_version(),
        },
        "parameters": {
            "thalamic": {**ours, "rate_hz": params.th_rate},
            "inm6": json.loads(params.model_dump_json()),
        },
    }
    del info["parameters"]["inm6"]["data_path"]  # a path of this machine
    path = args.output / f"{stem}{'' if args.scale == 1 else f'_scale{args.scale:g}'}.npz"
    np.savez_compressed(path, info=np.array(json.dumps(info)), **arrays)
    print(f"{path.name}: {sum(v.size for k, v in arrays.items() if k[0] == 's')} spikes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
