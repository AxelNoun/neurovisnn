"""The NIR adapter. Skipped when the 'nir' extra is not installed."""

from __future__ import annotations

import warnings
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


# Event data


def _hidden_net(n: int = 3):
    return nir_adapter.from_nir(_feedforward(np.ones((n, 2)), np.ones((2, n))))


def _events_by_hand():
    """Two samples, three units, 5 ms at 1 ms, times in seconds.

    Sample 0 holds six events: three that each fill a cell, one that falls in
    a cell already filled, one at t_max and one before 0. Sample 1 is padding.
    """
    idx = np.full((2, 8), -1)
    time = np.full((2, 8), np.inf)
    events = [
        (0, 0.0),  # step 0
        (1, 0.0012),  # step 1
        (1, 0.0018),  # step 1 again: merged
        (2, 0.0049),  # step 4, the last one
        (2, 0.005),  # at t_max: outside
        (0, -0.001),  # before 0: outside
    ]
    for k, (unit, t) in enumerate(events):
        idx[0, k], time[0, k] = unit, t
    return nir.EventData(idx=idx, time=time, n_neurons=3, t_max=0.005)


def test_events_go_to_their_time_step_and_losses_are_counted() -> None:
    grid, count = nir_adapter.events_to_grid(_events_by_hand(), dt_ms=1.0, time_unit_ms=1000.0)
    expected = np.zeros((2, 5, 3), dtype=np.uint8)
    expected[0, 0, 0] = expected[0, 1, 1] = expected[0, 4, 2] = 1
    assert grid.dtype == np.uint8 and np.array_equal(grid, expected)
    assert count == nir_adapter.EventCount(n_events=6, n_outside_window=2, n_merged=1)
    assert count.n_spikes == 3


def test_event_spikes_become_a_recording_and_a_warning_gives_the_counts() -> None:
    data = nir.NIRGraphData(
        nodes={"hidden": nir.NIRNodeData(observables={"spikes": _events_by_hand()})}
    )
    counts: dict = {}
    with pytest.warns(nir_adapter.EventsNotOnGrid, match=r"of 6 events, 2 are outside .* 1 share"):
        recording = nir_adapter.recording_from_nir_data(
            data, _hidden_net(), dt_ms=1.0, time_unit_ms=1000.0, event_counts=counts
        )
    assert recording.n_trials == 2 and recording.n_steps == 5
    assert recording.spikes["hidden"].sum() == 3
    assert recording.spike_phase == 0.5  # times rounded down to the grid
    assert counts == {"hidden": nir_adapter.EventCount(6, 2, 1)}


@pytest.mark.parametrize(("dt", "n_steps"), [(0.1, 1000), (1e-3, 1000), (5e-4, 2000), (0.3, 500)])
def test_events_written_by_nir_from_a_grid_give_the_grid_back(dt: float, n_steps: int) -> None:
    # nir writes the time of a gridded spike as k * dt, which is not always
    # exactly on the boundary: every step must come back, for awkward dt too.
    spikes = np.random.default_rng(3).random((2, n_steps, 3)) < 0.05
    spikes[0, :, 0] = True  # one unit that fires at every step
    for shift in (0.0, dt / 2):
        events = nir.TimeGriddedData(spikes, dt=dt).to_event(n_events=4000, time_shift=shift)
        data = nir.NIRGraphData(nodes={"hidden": nir.NIRNodeData(observables={"spikes": events})})
        counts: dict = {}
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # nothing lost: no warning
            recording = nir_adapter.recording_from_nir_data(
                data, _hidden_net(), dt_ms=dt * 1000, time_unit_ms=1000.0, event_counts=counts
            )
        assert np.array_equal(recording.spikes["hidden"], spikes.astype(np.uint8))
        assert counts["hidden"] == nir_adapter.EventCount(int(spikes.sum()), 0, 0)


def test_an_incomplete_last_step_is_outside_the_window() -> None:
    events = nir.EventData(
        idx=np.array([[0, 1]]), time=np.array([[0.0039, 0.0042]]), n_neurons=3, t_max=0.0045
    )
    grid, count = nir_adapter.events_to_grid(events, dt_ms=1.0, time_unit_ms=1000.0)
    assert grid.shape == (1, 4, 3) and grid[0, 3, 0] == 1 and grid.sum() == 1
    assert count == nir_adapter.EventCount(n_events=2, n_outside_window=1, n_merged=0)


def test_an_event_with_an_infinite_time_is_counted_outside() -> None:
    events = nir.EventData(
        idx=np.array([[0, 1]]), time=np.array([[0.001, np.inf]]), n_neurons=3, t_max=0.005
    )
    _, count = nir_adapter.events_to_grid(events, dt_ms=1.0, time_unit_ms=1000.0)
    assert count == nir_adapter.EventCount(n_events=2, n_outside_window=1, n_merged=0)


def test_event_data_round_trip_through_a_file(tmp_path: Path) -> None:
    data = nir.NIRGraphData(
        nodes={"hidden": nir.NIRNodeData(observables={"spikes": _events_by_hand()})}
    )
    path = tmp_path / "data.nir"
    nir.write_data(str(path), data)
    with pytest.warns(nir_adapter.EventsNotOnGrid):
        recording = nir_adapter.recording_from_nir_data(
            nir.read_data(str(path)), _hidden_net(), dt_ms=1.0, time_unit_ms=1000.0
        )
    assert recording.spikes["hidden"].shape == (2, 5, 3) and recording.spikes["hidden"].sum() == 3


def test_gridded_and_event_populations_share_one_recording() -> None:
    net = _hidden_net()
    gridded = np.zeros((2, 5, 2), dtype=bool)
    gridded[1, 2, 0] = True
    events = nir.EventData(
        idx=np.array([[1], [-1]]), time=np.array([[2.5], [np.inf]]), n_neurons=3, t_max=5.0
    )
    data = nir.NIRGraphData(
        nodes={
            "input": nir.NIRNodeData(observables={"spikes": nir.TimeGriddedData(gridded, dt=1.0)}),
            "hidden": nir.NIRNodeData(observables={"spikes": events}),
        }
    )
    recording = nir_adapter.recording_from_nir_data(data, net, dt_ms=1.0, time_unit_ms=1.0)
    assert recording.spikes["input"][1, 2, 0] == 1 and recording.spikes["hidden"][0, 2, 1] == 1
    assert recording.spikes["input"].sum() == recording.spikes["hidden"].sum() == 1
    assert recording.spike_phase == 1.0  # the convention of the grid


def test_event_data_need_the_unit_of_their_times() -> None:
    data = nir.NIRGraphData(
        nodes={"hidden": nir.NIRNodeData(observables={"spikes": _events_by_hand()})}
    )
    with pytest.raises(ValueError, match="pass time_unit_ms"):
        nir_adapter.recording_from_nir_data(data, _hidden_net(), dt_ms=1.0)


def test_what_cannot_be_an_event_is_refused() -> None:
    def events(idx: list, time: list, t_max: float = 0.005):
        return nir.EventData(idx=np.array([idx]), time=np.array([time]), n_neurons=3, t_max=t_max)

    with pytest.raises(ValueError, match=r"1 event\(s\) name a unit outside 0..2 \(first: 3\)"):
        nir_adapter.events_to_grid(events([0, 3], [0.0, 0.001]), dt_ms=1.0, time_unit_ms=1000.0)
    with pytest.raises(ValueError, match="name a unit outside"):
        nir_adapter.events_to_grid(events([-2], [0.0]), dt_ms=1.0, time_unit_ms=1000.0)
    with pytest.raises(ValueError, match="name a unit outside"):
        nir_adapter.events_to_grid(events([0.5], [0.0]), dt_ms=1.0, time_unit_ms=1000.0)
    with pytest.raises(ValueError, match="not a number"):
        nir_adapter.events_to_grid(events([0], [np.nan]), dt_ms=1.0, time_unit_ms=1000.0)
    with pytest.raises(ValueError, match="holds no time step"):
        nir_adapter.events_to_grid(events([0], [0.0]), dt_ms=1.0, time_unit_ms=1.0)
    with pytest.raises(ValueError, match="must be > 0"):
        nir_adapter.events_to_grid(events([0], [0.0]), dt_ms=0.0, time_unit_ms=1000.0)


def test_valued_events_are_not_read_as_spikes() -> None:
    valued = nir.ValuedEventData(
        idx=np.array([[0]]),
        time=np.array([[0.001]]),
        n_neurons=3,
        t_max=0.005,
        value=np.array([[0.7]]),
    )
    data = nir.NIRGraphData(nodes={"hidden": nir.NIRNodeData(observables={"spikes": valued})})
    with pytest.raises(NotImplementedError, match="ValuedEventData is not supported"):
        nir_adapter.recording_from_nir_data(data, _hidden_net(), dt_ms=1.0, time_unit_ms=1000.0)


def test_data_of_a_nested_graph_are_read_under_the_inlined_names() -> None:
    net = nir_adapter.from_nir(_wrap(_feedforward(np.ones((3, 2)), np.ones((2, 3))), 2))
    spikes = np.zeros((1, 4, 3), dtype=bool)
    spikes[0, 1, 2] = True
    inner = nir.NIRGraphData(
        nodes={
            "hidden": nir.NIRNodeData(observables={"spikes": nir.TimeGriddedData(spikes, dt=1.0)}),
            # A weight node is not a population: its data are not spikes of the model.
            "fc1": nir.NIRNodeData(observables={"spikes": nir.TimeGriddedData(spikes, dt=1.0)}),
        }
    )
    recording = nir_adapter.recording_from_nir_data(
        nir.NIRGraphData(nodes={"block": inner}), net, dt_ms=1.0
    )
    assert list(recording.spikes) == ["block.hidden"]
    assert recording.spikes["block.hidden"][0, 1, 2] == 1


@pytest.mark.parametrize("t_max", [float("inf"), float("nan")])
def test_events_without_a_finite_t_max_are_refused_with_what_to_do(t_max: float) -> None:
    events = nir.EventData(idx=np.array([[0]]), time=np.array([[0.0]]), n_neurons=1, t_max=t_max)
    with pytest.raises(ValueError, match="not a finite number"):
        nir_adapter.events_to_grid(events, dt_ms=1.0, time_unit_ms=1000.0)
