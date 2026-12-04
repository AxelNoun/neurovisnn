"""The flow layout: columns from input to output, loops inside a column."""

from __future__ import annotations

from neurovisnn.core.layout import flow_layers, flow_layout
from neurovisnn.core.model import Network, Population, Projection


def test_feedforward_chain_gets_one_column_per_population() -> None:
    net = Network.build(
        [Population(n, 2) for n in "abcd"],
        [Projection("a", "b"), Projection("b", "c"), Projection("c", "d")],
    )
    assert flow_layers(net) == [["a"], ["b"], ["c"], ["d"]]


def test_longest_path_decides_the_column() -> None:
    net = Network.build(
        [Population(n, 2) for n in "abc"],
        [Projection("a", "b"), Projection("b", "c"), Projection("a", "c")],
    )
    assert flow_layers(net) == [["a"], ["b"], ["c"]]


def test_populations_in_a_loop_share_a_column(small_network: Network) -> None:
    assert flow_layers(small_network) == [["in"], ["e", "i"], ["out"]]


def test_recorders_go_last_even_without_input() -> None:
    net = Network.build(
        [Population("rec", 1, "recorder"), Population("a", 2), Population("b", 2)],
        [Projection("a", "b"), Projection("a", "rec")],
    )
    assert flow_layers(net) == [["a"], ["b"], ["rec"]]


def test_self_loops_and_modulatory_projections_do_not_move_columns() -> None:
    net = Network.build(
        [Population("a", 2), Population("b", 2), Population("m", 2)],
        [
            Projection("a", "b"),
            Projection("a", "a"),
            Projection("m", "b", nature="modulatory", modulates=("a", "b")),
        ],
    )
    assert flow_layers(net) == [["a", "m"], ["b"]]


def test_positions_are_inside_the_canvas_and_repeatable(small_network: Network) -> None:
    first = flow_layout(small_network, 1920, 1080)
    assert first == flow_layout(small_network, 1920, 1080)
    assert set(first) == set(small_network.populations)
    assert all(0 < x < 1920 and 0 < y < 1080 for x, y in first.values())
    assert first["in"][0] < first["e"][0] < first["out"][0]
    assert first["e"][0] == first["i"][0] and first["e"][1] < first["i"][1]


def test_a_single_population_sits_in_the_middle_of_the_free_band() -> None:
    net = Network.build([Population("a", 2)])
    assert flow_layout(net, 1000, 1080) == {"a": (500.0, 520.0)}  # between 150 and 890
    assert flow_layout(net, 1000, 500, top=0.0, bottom=0.0) == {"a": (500.0, 250.0)}
