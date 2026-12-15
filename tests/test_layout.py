"""The flow layout (columns from input to output) and the motif layout (a column per loop)."""

from __future__ import annotations

from neurovisnn.core.layout import (
    flow_layers,
    flow_layout,
    motif_columns,
    motif_groups,
    motif_layout,
)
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


def _loops(*regions: tuple[str | None, str | None]) -> Network:
    """E1, E2... then I1, I2..., every E and every I projecting to each other."""
    n = len(regions)
    excitatory = [Population(f"e{k}", 8, "excitatory", region=regions[k][0]) for k in range(n)]
    inhibitory = [Population(f"i{k}", 2, "inhibitory", region=regions[k][1]) for k in range(n)]
    both = [
        projection
        for e in excitatory
        for i in inhibitory
        for projection in (Projection(e.id, i.id), Projection(i.id, e.id))
    ]
    return Network.build([*excitatory, *inhibitory], both)


def test_the_region_decides_the_partner() -> None:
    # Declared crosswise: i0 belongs with e1 and i1 with e0.
    net = _loops(("upper", "lower"), ("lower", "upper"))
    assert motif_groups(net) == [["e0", "i1"], ["e1", "i0"]]


def test_without_regions_each_excitatory_population_gets_a_partner() -> None:
    assert motif_groups(_loops((None, None), (None, None))) == [["e0", "i0"], ["e1", "i1"]]


def test_a_partner_needs_projections_both_ways() -> None:
    pops = [Population("e", 8, "excitatory"), Population("i", 2, "inhibitory")]
    assert motif_groups(Network.build(pops, [Projection("e", "i")])) == [["e"], ["i"]]
    modulatory = Projection("i", "e", nature="modulatory", modulates=("e", "i"))
    assert motif_groups(Network.build(pops, [Projection("e", "i"), modulatory])) == [["e"], ["i"]]


def test_a_recurrent_network_gets_one_column_per_loop() -> None:
    loops = _loops((None, None), (None, None))
    net = Network.build(
        [
            Population("a", 2, "stimulator"),
            Population("b", 2, "stimulator"),
            *loops.populations.values(),
            Population("rec", 1, "recorder"),
        ],
        [Projection("a", "e0"), Projection("b", "e1"), Projection("e1", "rec"), *loops.projections],
    )
    # flow stacks the four populations of the loops; motif separates the loops.
    assert flow_layers(net) == [["a", "b"], ["e0", "e1", "i0", "i1"], ["rec"]]
    assert motif_columns(net) == [["a", "b"], ["e0", "i0"], ["e1", "i1"], ["rec"]]
    places = motif_layout(net, 1920, 1080)
    assert places == motif_layout(net, 1920, 1080) and set(places) == set(net.populations)
    assert places["e0"][0] == places["i0"][0] < places["e1"][0] == places["i1"][0]
    assert places["e0"][1] == places["e1"][1] < places["i0"][1] == places["i1"][1]


def test_without_a_loop_motif_gives_the_columns_of_flow() -> None:
    net = Network.build(
        [Population(n, 2) for n in "abcd"],
        [Projection("a", "b"), Projection("a", "c"), Projection("b", "d"), Projection("c", "d")],
    )
    assert motif_columns(net) == flow_layers(net) == [["a"], ["b", "c"], ["d"]]
