"""Write a small NIR graph, read it back and draw it.

Run:  python examples/02_from_nir.py
Needs: pip install "neurovisnn[nir]"
Writes out/examples/feedforward.nir and out/examples/feedforward.svg.

The graph is the usual "Input - Linear - LIF - Linear - LIF - Output" stack of a
feed-forward spiking network. NIR nodes that hold neurons become populations;
weight nodes become projections. NIR does not say which populations are
excitatory or inhibitory, so they are drawn as generic squares unless all their
outgoing weights share a sign.

Then try:  neurovisnn inspect out/examples/feedforward.nir
"""

from pathlib import Path

import nir
import numpy as np

from neurovisnn.core.draw import diagram_svg
from neurovisnn.core.layout import flow_layout
from neurovisnn.io import nir_adapter

rng = np.random.default_rng(0)
n_in, n_hidden, n_out = 700, 128, 20


def lif(n: int) -> nir.LIF:
    ones = np.ones(n)
    return nir.LIF(tau=0.02 * ones, r=ones, v_leak=0.0 * ones, v_threshold=ones)


graph = nir.NIRGraph(
    nodes={
        "input": nir.Input(input_type={"input": np.array([n_in])}),
        "fc1": nir.Linear(weight=rng.normal(0.0, 0.1, (n_hidden, n_in))),
        "hidden": lif(n_hidden),
        "recurrent": nir.Linear(weight=rng.normal(0.0, 0.1, (n_hidden, n_hidden))),
        "fc2": nir.Linear(weight=rng.normal(0.0, 0.1, (n_out, n_hidden))),
        "readout": lif(n_out),
        "output": nir.Output(output_type={"output": np.array([n_out])}),
    },
    edges=[
        ("input", "fc1"),
        ("fc1", "hidden"),
        ("hidden", "recurrent"),
        ("recurrent", "hidden"),
        ("hidden", "fc2"),
        ("fc2", "readout"),
        ("readout", "output"),
    ],
)

out = Path("out/examples")
out.mkdir(parents=True, exist_ok=True)
nir.write(str(out / "feedforward.nir"), graph)

network = nir_adapter.load(out / "feedforward.nir")
svg = diagram_svg(
    network,
    flow_layout(network, 1920, 1080),
    title="A recurrent spiking network read from a NIR file",
    footer="Random weights, for illustration only. Notation after Senk et al. (2022).",
)
(out / "feedforward.svg").write_text(svg, encoding="utf-8")
print(f"wrote {out / 'feedforward.nir'} and {out / 'feedforward.svg'}")
