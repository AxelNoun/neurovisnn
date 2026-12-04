"""The NIR adapter. Skipped when the 'nir' extra is not installed."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

nir = pytest.importorskip("nir")

from neurovisnn.io import nir_adapter  # noqa: E402


def _lif(n: int):
    ones = np.ones(n)
    return nir.LIF(tau=ones * 0.01, r=ones, v_leak=ones * 0.0, v_threshold=ones)


def _feedforward(w1: np.ndarray, w2: np.ndarray):
    n_in, n_hid, n_out = w1.shape[1], w1.shape[0], w2.shape[0]
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n_in])}),
            "fc1": nir.Affine(weight=w1, bias=np.zeros(n_hid)),
            "hidden": _lif(n_hid),
            "fc2": nir.Linear(weight=w2),
            "readout": _lif(n_out),
            "output": nir.Output(output_type={"output": np.array([n_out])}),
        },
        edges=[
            ("input", "fc1"),
            ("fc1", "hidden"),
            ("hidden", "fc2"),
            ("fc2", "readout"),
            ("readout", "output"),
        ],
    )


def test_neurons_become_populations_and_transforms_become_projections() -> None:
    rng = np.random.default_rng(0)
    graph = _feedforward(rng.normal(size=(5, 3)), rng.normal(size=(2, 5)))
    net = nir_adapter.from_nir(graph)
    assert {pid: (p.size, p.kind) for pid, p in net.populations.items()} == {
        "input": (3, "stimulator"),
        "hidden": (5, "generic"),
        "readout": (2, "generic"),
        "output": (2, "recorder"),
    }
    assert [p.key for p in net.projections] == [
        ("input", "hidden"),
        ("hidden", "readout"),
        ("readout", "output"),
    ]
    first = net.projections[0]
    assert first.sign == "generic" and first.nature == "additive" and first.rule == "deterministic"
    assert first.weight == pytest.approx(np.abs(graph.nodes["fc1"].weight).mean())
    assert first.annotation == "fc1:Affine"
    assert net.projections[2].weight is None and net.projections[2].annotation is None


def test_sign_comes_from_the_weights_and_can_set_the_kind() -> None:
    graph = _feedforward(np.full((5, 3), 0.2), -np.full((2, 5), 0.3))
    net = nir_adapter.from_nir(graph)
    assert [p.sign for p in net.projections] == ["excitatory", "inhibitory", "generic"]
    assert net.populations["hidden"].kind == "inhibitory"
    raw = nir_adapter.from_nir(graph, refine_kinds=False)
    assert raw.populations["hidden"].kind == "generic"


def test_recurrent_connections_are_kept() -> None:
    graph = _feedforward(np.ones((4, 3)), np.ones((2, 4)))
    graph.nodes["rec"] = nir.Linear(weight=-np.ones((4, 4)))
    graph.edges += [("hidden", "rec"), ("rec", "hidden")]
    net = nir_adapter.from_nir(nir.NIRGraph(nodes=graph.nodes, edges=graph.edges))
    loop = next(p for p in net.projections if p.key == ("hidden", "hidden"))
    assert loop.sign == "inhibitory" and loop.weight == pytest.approx(1.0)
    # Mixed outgoing signs: the population stays generic.
    assert net.populations["hidden"].kind == "generic"


def _wrap(inner, n: int):
    """A graph that holds ``inner`` as its only block."""
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([n])}),
            "block": inner,
            "output": nir.Output(output_type={"output": np.array([n])}),
        },
        edges=[("input", "block"), ("block", "output")],
    )


def test_nested_graphs_are_inlined() -> None:
    w1, w2 = np.full((2, 2), 0.5), -np.ones((2, 2))
    net = nir_adapter.from_nir(_wrap(_feedforward(w1, w2), 2))
    # The Input and Output nodes of the block are wires, not devices.
    assert {pid: (p.size, p.kind) for pid, p in net.populations.items()} == {
        "input": (2, "stimulator"),
        "block.hidden": (2, "inhibitory"),
        "block.readout": (2, "generic"),
        "output": (2, "recorder"),
    }
    assert {p.key: (p.sign, p.weight, p.annotation) for p in net.projections} == {
        ("input", "block.hidden"): ("excitatory", pytest.approx(0.5), "block.fc1:Affine"),
        ("block.hidden", "block.readout"): ("inhibitory", pytest.approx(1.0), "block.fc2:Linear"),
        ("block.readout", "output"): ("generic", None, None),
    }


def test_graphs_nested_twice_are_inlined() -> None:
    inner = _feedforward(np.ones((2, 2)), np.ones((2, 2)))
    net = nir_adapter.from_nir(_wrap(_wrap(inner, 2), 2))
    assert [p.key for p in net.projections] == [
        ("input", "block.block.hidden"),
        ("block.block.hidden", "block.block.readout"),
        ("block.block.readout", "output"),
    ]


def test_a_name_used_twice_after_inlining_is_reported() -> None:
    outer = _wrap(_feedforward(np.ones((2, 2)), np.ones((2, 2))), 2)
    nodes = dict(outer.nodes)
    nodes["block.hidden"] = _lif(2)
    clash = nir.NIRGraph(nodes=nodes, edges=outer.edges, type_check=False)
    with pytest.raises(ValueError, match=r"'block.hidden' is used twice"):
        nir_adapter.from_nir(clash)


def test_a_nested_graph_without_ports_is_reported() -> None:
    inner = nir.NIRGraph(nodes={"lif": _lif(2)}, edges=[], type_check=False)
    outer = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([2])}),
            "block": inner,
            "output": nir.Output(output_type={"output": np.array([2])}),
        },
        edges=[("input", "block"), ("block", "output")],
        type_check=False,
    )
    with pytest.raises(ValueError, match="nested graph 'block' needs an Input and an Output"):
        nir_adapter.from_nir(outer)


def test_round_trip_through_a_file(tmp_path: Path) -> None:
    graph = _feedforward(np.full((5, 3), 0.2), np.full((2, 5), 0.3))
    path = tmp_path / "net.nir"
    nir.write(str(path), graph)
    net = nir_adapter.load(path)
    assert net.name == "net"
    assert net.populations["hidden"].size == 5 and net.populations["hidden"].kind == "excitatory"


def test_time_gridded_spikes_become_a_recording() -> None:
    graph = _feedforward(np.ones((5, 3)), np.ones((2, 5)))
    net = nir_adapter.from_nir(graph)
    spikes = (np.random.default_rng(1).random((4, 50, 5)) < 0.1).astype(float)
    data = nir.NIRGraphData(
        nodes={
            "hidden": nir.NIRNodeData(observables={"spikes": nir.TimeGriddedData(spikes, dt=1e-3)})
        }
    )
    recording = nir_adapter.recording_from_nir_data(data, net, dt_ms=1.0)
    assert recording.n_trials == 4 and recording.n_steps == 50
    assert recording.spikes["hidden"].sum() == spikes.sum()
