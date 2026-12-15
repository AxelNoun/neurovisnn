"""Draw the structure of the cortical microcircuit with the ``motif`` layout.

Consumes: ``references/pd14/connectivity.toml`` (Table 5 of Potjans and
Diesmann 2014: population sizes and connection probabilities).
Produces, in ``references/pd14/figures/`` (not committed): ``all.svg`` and
``within_loops.svg``, with their PNG.
Working hypothesis: a projection exists when its probability in the table is
not zero, whatever its value; nothing is thresholded. The region of a
population is its layer, which is what pairs E and I.

Structure only: no simulation, no activity, so every edge has the same width.

Not part of the installed package. Needs ``pip install -e ".[video]"``. Run
from the root of the repository:

    python references/pd14/draw_structure.py
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

from neurovisnn.core import render
from neurovisnn.core.draw import diagram_svg
from neurovisnn.core.layout import LAYOUTS
from neurovisnn.core.model import Network, Population, Projection
from neurovisnn.core.pipeline import SIZE, drawn_network, left_out_note
from neurovisnn.core.scene import PROJECTIONS_DRAWN, Scene

HERE = Path(__file__).resolve().parent
THALAMUS = "Th"
KINDS = {"e": "excitatory", "i": "inhibitory"}


def microcircuit(path: Path) -> Network:
    """Nine populations and one projection per non-zero probability of the table."""
    table = tomllib.loads(path.read_text(encoding="utf-8"))
    names, sizes = table["populations"], table["sizes"]
    populations = [
        Population(name, size, "stimulator")
        if name == THALAMUS
        else Population(name, size, KINDS[name[-1]], region=name[:-1])
        for name, size in zip(names, sizes, strict=True)
    ]
    projections = [
        Projection(
            source,
            target,
            # The thalamic input is excitatory in the model.
            sign="inhibitory" if source.endswith("i") else "excitatory",
            rule="probabilistic",
        )
        for target, row in table["probability"].items()
        for source, probability in zip(names, row, strict=True)
        if probability > 0
    ]
    return Network.build(populations, projections, name="Potjans-Diesmann 2014")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    network = microcircuit(HERE / "connectivity.toml")
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"{len(network.populations)} populations, {len(network.projections)} projections")
    for choice in PROJECTIONS_DRAWN:
        scene = Scene(layout="motif", projections_drawn=choice).validate()
        drawn, left_out = drawn_network(network, scene)
        note = left_out_note(network, left_out)
        source = "Structure from Table 5 of Potjans and Diesmann (2014). No activity is shown."
        svg = diagram_svg(
            drawn,
            LAYOUTS[scene.layout](network, *SIZE),
            title="Cortical microcircuit: one column per local loop",
            footer=" - ".join(part for part in ("ILLUSTRATION", note, source) if part),
            size=SIZE,
        )
        (args.output / f"{choice}.svg").write_text(svg, encoding="utf-8", newline="\n")
        (args.output / f"{choice}.png").write_bytes(render.rasterize(svg))
        print(f"{choice}: {len(drawn.projections)} drawn, {len(left_out)} left out")
    return 0


if __name__ == "__main__":
    sys.exit(main())
