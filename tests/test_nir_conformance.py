"""Conformance of the NIR adapter on the graphs of the NIR article.

Pedersen et al. (2024), Nat Commun 15, 8122, doi:10.1038/s41467-024-52259-9,
evaluate three networks: a single LIF neuron, a spiking convolutional network
and a spiking recurrent network (two trained variants). The files are in
``tests/fixtures/nir_paper`` (see the README there for their origin).

The expected values below come from the article and from the README files next
to the graphs in the NIR repository, not from what the adapter returns:

* LIF: one neuron between an input and an output.
* SCNN (section "Spiking convolutional neural network"): Conv 16 channels 5x5
  stride 2, Conv 16 channels 3x3, sum pooling 2x2, Conv 8 channels 3x3, sum
  pooling 2x2, flatten, 256 hidden units, 10 output neurons; padding 1 on every
  convolution. The input is 2 x 34 x 34 (N-MNIST), so the five layers of
  neurons hold 16*16*16, 16*16*16, 8*8*8, 256 and 10 units.
* SRNN (section "Spiking recurrent neural network"): 12 inputs, one recurrent
  hidden layer of 38 (reset to zero, with bias) or 40 (reset by subtraction,
  without bias) neurons, 7 output neurons.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

nir = pytest.importorskip("nir")

from neurovisnn.core.draw import diagram_svg  # noqa: E402
from neurovisnn.core.layout import flow_layers, flow_layout  # noqa: E402
from neurovisnn.io import nir_adapter  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "nir_paper"

# Size of a convolution output along one axis: (n + 2 * padding - kernel) // stride + 1.
CONV1 = (34 + 2 * 1 - 5) // 2 + 1  # 16
POOL1 = CONV1 // 2  # 8
POOL2 = POOL1 // 2  # 4

SHA256 = {
    "lif_norse.nir": "0dd9143ef624892d4a6461f474d93653a337b3490a62e23ec9ec5d18fde9b7b6",
    "cnn_sinabs.nir": "e2fa55bda7aab5a772485e1b690358bcb825b303eca7dc426e3973937fcb5bcb",
    "braille_noDelay_bias_zero.nir": (
        "f1aab3ce74024e7feac508a03b04c58d483ee3a01e293dba4b53d0b519b8650e"
    ),
    "braille_noDelay_noBias_subtract.nir": (
        "14f59e0903d76437be3cb23d7e4be6b4e08ea476e482f7478dbb4592b29377d3"
    ),
}

# file -> (populations: id -> (size, kind), projections: (source, target) -> transforms crossed)
EXPECTED = {
    "lif_norse.nir": (
        {"input": (1, "stimulator"), "1": (1, "generic"), "output": (1, "recorder")},
        {("input", "1"): "0:Affine", ("1", "output"): None},
    ),
    "cnn_sinabs.nir": (
        {
            "input": (2 * 34 * 34, "stimulator"),
            "1": (16 * CONV1 * CONV1, "generic"),
            "3": (16 * CONV1 * CONV1, "generic"),
            "6": (8 * POOL1 * POOL1, "generic"),
            "10": (256, "generic"),
            "12": (10, "generic"),
            "output": (10, "recorder"),
        },
        {
            ("input", "1"): "0:Conv2d",
            ("1", "3"): "2:Conv2d",
            ("3", "6"): "4:SumPool2d, 5:Conv2d",
            ("6", "10"): "7:SumPool2d, 8:Flatten, 9:Affine",
            ("10", "12"): "11:Affine",
            ("12", "output"): None,
        },
    ),
    "braille_noDelay_bias_zero.nir": (
        {
            "input": (12, "stimulator"),
            "lif1.lif": (38, "generic"),
            "lif2": (7, "generic"),
            "output": (7, "recorder"),
        },
        {
            ("input", "lif1.lif"): "fc1:Affine",
            ("lif1.lif", "lif1.lif"): "lif1.w_rec:Affine",
            ("lif1.lif", "lif2"): "fc2:Affine",
            ("lif2", "output"): None,
        },
    ),
    "braille_noDelay_noBias_subtract.nir": (
        {
            "input": (12, "stimulator"),
            "lif1.lif": (40, "generic"),
            "lif2": (7, "generic"),
            "output": (7, "recorder"),
        },
        {
            ("input", "lif1.lif"): "fc1:Linear",
            ("lif1.lif", "lif1.lif"): "lif1.w_rec:Linear",
            ("lif1.lif", "lif2"): "fc2:Linear",
            ("lif2", "output"): None,
        },
    ),
}

# Order of the populations along the flow, from the article's Fig. 3.
EXPECTED_LAYERS = {
    "lif_norse.nir": [["input"], ["1"], ["output"]],
    "cnn_sinabs.nir": [["input"], ["1"], ["3"], ["6"], ["10"], ["12"], ["output"]],
    "braille_noDelay_bias_zero.nir": [["input"], ["lif1.lif"], ["lif2"], ["output"]],
    "braille_noDelay_noBias_subtract.nir": [["input"], ["lif1.lif"], ["lif2"], ["output"]],
}


@pytest.mark.parametrize("filename", sorted(SHA256))
def test_fixture_is_the_published_file(filename: str) -> None:
    digest = hashlib.sha256((FIXTURES / filename).read_bytes()).hexdigest()
    assert digest == SHA256[filename]


@pytest.mark.parametrize("filename", sorted(EXPECTED))
def test_populations_sizes_and_projections(filename: str) -> None:
    populations, projections = EXPECTED[filename]
    net = nir_adapter.load(FIXTURES / filename)
    assert {pid: (p.size, p.kind) for pid, p in net.populations.items()} == populations
    assert {p.key: p.annotation for p in net.projections} == projections
    # NIR has neither modulated nor probabilistic connections.
    assert {(p.nature, p.rule) for p in net.projections} == {("additive", "deterministic")}


@pytest.mark.parametrize("filename", sorted(EXPECTED_LAYERS))
def test_the_diagram_follows_the_flow_without_tuning(filename: str) -> None:
    net = nir_adapter.load(FIXTURES / filename)
    assert flow_layers(net) == EXPECTED_LAYERS[filename]
    positions = flow_layout(net, 1920, 1080)
    xs = [positions[layer[0]][0] for layer in EXPECTED_LAYERS[filename]]
    assert xs == sorted(xs) and len(set(xs)) == len(xs)
    svg = diagram_svg(net, positions, title=net.name)
    for pid in net.populations:
        assert f">{pid}<" in svg


def test_weights_of_the_single_neuron_graph() -> None:
    net = nir_adapter.load(FIXTURES / "lif_norse.nir")
    drive = next(p for p in net.projections if p.key == ("input", "1"))
    # The file holds one weight, equal to 1: a single positive connection.
    assert drive.sign == "excitatory" and drive.weight == pytest.approx(1.0)
    assert not net.populations["1"].is_population


def test_recurrent_weights_match_the_file() -> None:
    graph = nir.read(str(FIXTURES / "braille_noDelay_bias_zero.nir"))
    net = nir_adapter.from_nir(graph)
    loop = next(p for p in net.projections if p.key == ("lif1.lif", "lif1.lif"))
    w_rec = np.asarray(graph.nodes["lif1.w_rec"].weight, dtype=float)
    assert w_rec.shape == (38, 38)
    assert loop.weight == pytest.approx(np.abs(w_rec).mean())
    # Trained weights have both signs: the projection and the population stay generic.
    assert (w_rec > 0).any() and (w_rec < 0).any()
    assert loop.sign == "generic" and net.populations["lif1.lif"].kind == "generic"


@pytest.mark.parametrize(
    "filename", ["braille_noDelay_bias_zero.nir", "braille_noDelay_noBias_subtract.nir"]
)
def test_nested_version_of_the_recurrent_graph_gives_the_same_network(filename: str) -> None:
    """The recurrent layer as a subgraph, the way the NIR repository nests it."""
    flat = nir.read(str(FIXTURES / filename))
    hidden = int(np.prod(flat.nodes["lif1.lif"].output_type["output"]))
    block = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([hidden])}),
            "lif": flat.nodes["lif1.lif"],
            "w_rec": flat.nodes["lif1.w_rec"],
            "output": nir.Output(output_type={"output": np.array([hidden])}),
        },
        edges=[("input", "lif"), ("lif", "w_rec"), ("w_rec", "lif"), ("lif", "output")],
    )
    nested = nir.NIRGraph(
        nodes={
            "input": flat.nodes["input"],
            "fc1": flat.nodes["fc1"],
            "lif1": block,
            "fc2": flat.nodes["fc2"],
            "lif2": flat.nodes["lif2"],
            "output": flat.nodes["output"],
        },
        edges=[
            ("input", "fc1"),
            ("fc1", "lif1"),
            ("lif1", "fc2"),
            ("fc2", "lif2"),
            ("lif2", "output"),
        ],
    )
    expected = nir_adapter.from_nir(flat)
    got = nir_adapter.from_nir(nested)
    assert {pid: (p.size, p.kind) for pid, p in got.populations.items()} == {
        pid: (p.size, p.kind) for pid, p in expected.populations.items()
    }
    assert {p.key: (p.sign, p.weight, p.annotation) for p in got.projections} == {
        p.key: (p.sign, p.weight, p.annotation) for p in expected.projections
    }
