"""Describe a network in Python and draw it with the standard notation.

Run:  python examples/01_build_a_network.py
Needs only the core install (numpy). Writes out/examples/ei_network.svg.

The network is the classic textbook picture: an excitatory and an inhibitory
population, randomly connected, driven by an external input. In many papers it
is drawn as two boxes and four arrows; here the shapes, frames, lines and tips
carry the same information in a standard way, and the connection rule is
written along each edge.
"""

from pathlib import Path

from neurovisnn.core.draw import diagram_svg
from neurovisnn.core.layout import flow_layout
from neurovisnn.core.model import Network, Population, Projection

# Pairwise Bernoulli with probability 0.1: a value chosen for the picture.
P = "p = 0.1"

network = Network.build(
    populations=[
        Population("ext", 1, "stimulator", label="External input"),
        Population("E", 8000, "excitatory", label="E"),
        Population("I", 2000, "inhibitory", label="I"),
    ],
    projections=[
        Projection("ext", "E", sign="excitatory"),
        Projection("ext", "I", sign="excitatory"),
        Projection("E", "E", sign="excitatory", rule="probabilistic", concept=P),
        Projection("E", "I", sign="excitatory", rule="probabilistic", concept=P),
        Projection("I", "E", sign="inhibitory", rule="probabilistic", concept=P),
        Projection("I", "I", sign="inhibitory", rule="probabilistic", concept=P),
    ],
    name="ei-network",
)

out = Path("out/examples")
out.mkdir(parents=True, exist_ok=True)
svg = diagram_svg(
    network,
    flow_layout(network, 1920, 1080),
    title="An excitatory-inhibitory network",
    footer="Example drawn with neurovisnn. Notation after Senk et al. (2022).",
)
(out / "ei_network.svg").write_text(svg, encoding="utf-8")
print(f"wrote {out / 'ei_network.svg'}")
