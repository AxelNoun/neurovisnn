"""Render the set of pictures that must be the same on every system.

Consumes: the synthetic demo of the package; for the narrative R5, the training
log and the exported network of seed 8 of the first reference network
(``references/shd/results/seed_8_probes.json`` and its probes,
``references/shd/data/srnn_seed_8.nir``, all committed).
Produces, in the folder given: one output folder per rendering, each with its
video, stills, diagram and ``numbers.json`` and its page:

    r1, r2, r3, r4   the synthetic demo under each narrative, layout ``flow``
    motif            the synthetic demo, narrative R1, layout ``motif``
    anatomy          a made-up network of two layers, narrative R1, layout ``anatomy``
    r5               the training run of seed 8, with the panels of its probes

Working hypothesis: one rendering per narrative and per layout is enough to tell
whether a system draws as the others do; the set does not try every combination.
The network of ``anatomy`` and its spikes are made up here, with a fixed seed, and
stand for no experiment.

Run from the root of the repository, then compare with the folder of another machine:

    python scripts/render_check_set.py out/check
    python scripts/compare_renders.py out/check/r1 other/check/r1

Needs ``pip install -e ".[video,nir]"``. ``--only`` renders some of the set.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from neurovisnn import demo
from neurovisnn.core.model import Design, Epoch, Network, Population, Projection, Recording
from neurovisnn.core.pipeline import render_all
from neurovisnn.core.scene import Scene

ROOT = Path(__file__).resolve().parent.parent
SEED = 0
TRAINING_SEED, TRAINING_TAG = 8, "_probes"
#: Rates of the made-up layered network, in Hz, before and during its stimulus.
LAYERED_RATES_HZ = {
    "in": (5.0, 40.0),
    "L1e": (4.0, 22.0),
    "L1i": (8.0, 30.0),
    "L2e": (2.0, 9.0),
    "L2i": (6.0, 14.0),
}
LAYERED_SIZE, LAYERED_TRIALS, LAYERED_STEPS = 30, 10, 300
STIMULUS_MS = (100.0, 200.0)
FOOTER = "Made-up network and spikes (seeded). Not a published network."


def layered_network() -> Network:
    populations = [Population("in", LAYERED_SIZE, "stimulator", label="Input")]
    for layer in ("L1", "L2"):
        populations += [
            Population(f"{layer}e", LAYERED_SIZE, "excitatory", region=layer),
            Population(f"{layer}i", LAYERED_SIZE, "inhibitory", region=layer),
        ]
    random = {"rule": "probabilistic"}
    projections = [
        Projection("in", "L1e", sign="excitatory", weight=0.5),
        Projection("L1e", "L1e", sign="excitatory", weight=0.1, **random),
        Projection("L1e", "L1i", sign="excitatory", weight=0.4, **random),
        Projection("L1i", "L1e", sign="inhibitory", weight=0.8, **random),
        Projection("L1e", "L2e", sign="excitatory", weight=0.3, **random),
        Projection("L2e", "L2i", sign="excitatory", weight=0.4, **random),
        Projection("L2i", "L2e", sign="inhibitory", weight=0.8, **random),
        Projection("L2e", "L1i", sign="excitatory", weight=0.2, **random),
    ]
    return Network.build(populations, projections, name="made-up-layers")


def layered_recording() -> Recording:
    """Independent spikes at a rate that steps up during the stimulus, 1 ms steps."""
    rng = np.random.default_rng(SEED)
    t = np.arange(LAYERED_STEPS, dtype=float)
    during = (t >= STIMULUS_MS[0]) & (t < STIMULUS_MS[1])
    spikes = {}
    for pid, (rest, driven) in LAYERED_RATES_HZ.items():
        p = (np.where(during, driven, rest) / 1000.0)[None, :, None]
        shape = (LAYERED_TRIALS, LAYERED_STEPS, LAYERED_SIZE)
        spikes[pid] = (rng.random(shape) < p).astype(np.uint8)
    return Recording(dt_ms=1.0, spikes=spikes)


def _demo(narrative: str, layout: str, out: Path) -> list[str]:
    scene = replace(demo.demo_scene(), narrative=narrative, layout=layout)
    if narrative in ("R2", "R3"):
        recording, design = demo.demo_conditions(narrative)
        scene.conditions = list(dict.fromkeys(design.conditions))
    else:
        recording, design = demo.demo_recording(), demo.demo_design()
        if narrative == "R4":
            scene.routes = [list(route) for route in demo.ROUTES]
    result = render_all(
        demo.demo_network(),
        recording,
        design,
        scene,
        out,
        footer=demo.FOOTER,
        still_at_ms=300.0,
        page=True,
    )
    return result.audit_problems


def _anatomy(out: Path) -> list[str]:
    scene = Scene(title="Two made-up layers", layout="anatomy", bin_ms=10.0, slowdown=10.0)
    design = Design(epochs=[Epoch("stimulus", *STIMULUS_MS)])
    result = render_all(
        layered_network(),
        layered_recording(),
        design,
        scene,
        out,
        footer=FOOTER,
        still_at_ms=150.0,
        page=True,
    )
    return result.audit_problems


def _training(out: Path) -> list[str]:
    # The script of the reference network, as its README runs it, with another output folder:
    # it would otherwise write over the committed numbers.json of this run.
    command = [
        sys.executable,
        str(ROOT / "references" / "shd" / "make_training_video.py"),
        "--seed",
        str(TRAINING_SEED),
        "--tag",
        TRAINING_TAG,
        "--output",
        str(out),
        "--page",
    ]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        return [f"make_training_video.py stopped: {(done.stdout + done.stderr).strip()}"]
    return []


#: What each rendering of the set tries: a narrative and a layout.
COVERS = {
    "r1": ("R1", "flow"),
    "r2": ("R2", "flow"),
    "r3": ("R3", "flow"),
    "r4": ("R4", "flow"),
    "motif": ("R1", "motif"),
    "anatomy": ("R1", "anatomy"),
    "r5": ("R5", "flow"),
}


def render(name: str, out: Path) -> list[str]:
    """Render one member of the set; the problems that stopped it, if any."""
    narrative, layout = COVERS[name]
    if narrative == "R5":
        return _training(out)
    if layout == "anatomy":
        return _anatomy(out)
    return _demo(narrative, layout, out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("--only", nargs="+", choices=sorted(COVERS), help="default: all")
    args = parser.parse_args()
    failed = False
    for name in args.only or COVERS:
        problems = render(name, args.output / name)
        if problems:
            failed = True
            print(f"{name}: NOT RENDERED", flush=True)
            print("\n".join(f"  - {problem}" for problem in problems), flush=True)
        else:
            print(f"{name}: rendered in {args.output / name}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
