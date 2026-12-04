"""The notation and the drawing: one source, well-formed, repeatable."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import get_args

import pytest

from neurovisnn.core import notation
from neurovisnn.core.draw import diagram_svg
from neurovisnn.core.layout import flow_layout
from neurovisnn.core.model import Network, Population, Projection
from neurovisnn.core.timeline import FrameState
from neurovisnn.core.vocab import PopulationKind

SVG = "{http://www.w3.org/2000/svg}"


@pytest.mark.parametrize("kind", get_args(PopulationKind))
def test_every_kind_has_a_shape_that_contains_its_centre(kind: str) -> None:
    shape = notation.node_shape(kind, 100.0, 200.0, 50.0)  # type: ignore[arg-type]
    assert shape.x_min < 100.0 < shape.x_max
    assert shape.y_min < 200.0 < shape.y_max
    for towards in [(500.0, 200.0), (100.0, -500.0), (-300.0, 600.0)]:
        assert 0 < shape.boundary((100.0, 200.0), towards) <= 60.0


def test_shapes_differ_between_kinds() -> None:
    paths = {notation.node_shape(k, 0.0, 0.0, 50.0).d for k in get_args(PopulationKind)}
    assert len(paths) == len(get_args(PopulationKind))


def test_boundary_of_a_square_and_of_a_circle() -> None:
    square = notation.node_shape("generic", 0.0, 0.0, 100.0)
    assert square.boundary((0.0, 0.0), (1.0, 0.0)) == pytest.approx(80.0)
    assert square.boundary((0.0, 0.0), (1.0, 1.0)) == pytest.approx(80.0 * 2**0.5)
    circle = notation.node_shape("inhibitory", 0.0, 0.0, 100.0)
    assert circle.boundary((0.0, 0.0), (3.0, 4.0)) == pytest.approx(88.0, rel=2e-3)


def test_population_frame_is_thicker_than_unit_frame() -> None:
    assert notation.frame_width(True) > 2 * notation.frame_width(False)


def test_legend_is_well_formed_and_names_every_element() -> None:
    svg = notation.legend_svg()
    root = ET.fromstring(svg)
    texts = " ".join(t.text or "" for t in root.iter(f"{SVG}text"))
    for word in [
        "generic",
        "excitatory",
        "inhibitory",
        "stimulating device",
        "recording device",
        "individual unit",
        "population",
        "deterministic",
        "probabilistic",
        "unidirectional",
        "bidirectional",
        "modulatory",
        "Senk",
    ]:
        assert word in texts
    # The annotation symbols of Fig 8 of Senk et al. (2022) are all listed.
    for symbol in ["δ", "Ω", "X", "p", "N_syn", "K_in", "K_out", "A, M", "w ~ D", "f(·)"]:
        assert symbol in texts
    assert len(root.findall(f".//{SVG}marker")) == 4


def _state(network: Network) -> FrameState:
    keys = [p.key for p in network.projections if p.nature != "modulatory"]
    return FrameState(
        index=0,
        t_ms=12.0,
        levels={pid: 0.5 for pid in network.populations},
        values_hz={pid: 12.34 for pid in network.populations},
        drive_levels={k: 0.5 for k in keys},
        bead_phase={k: 0.25 for k in keys},
    )


def test_diagram_is_well_formed_and_repeatable(small_network: Network) -> None:
    positions = flow_layout(small_network, 1920, 1080)
    svg = diagram_svg(small_network, positions, title="T", footer="F")
    assert svg == diagram_svg(small_network, positions, title="T", footer="F")
    root = ET.fromstring(svg)
    assert root.get("width") == "1920"
    names = [t.text for t in root.iter(f"{SVG}text")]
    assert {"in", "e", "i", "out", "T", "F"} <= set(names)


def test_dashes_mean_probabilistic_and_nothing_else(small_network: Network) -> None:
    positions = flow_layout(small_network, 1920, 1080)
    for state in (None, _state(small_network)):
        root = ET.fromstring(diagram_svg(small_network, positions, state=state))
        dashed = [p for p in root.iter(f"{SVG}path") if p.get("stroke-dasharray")]
        probabilistic = [p for p in small_network.projections if p.rule == "probabilistic"]
        assert len(dashed) == len(probabilistic) == 1


def test_activity_adds_fill_values_and_beads(small_network: Network) -> None:
    positions = flow_layout(small_network, 1920, 1080)
    static = ET.fromstring(diagram_svg(small_network, positions))
    live = ET.fromstring(diagram_svg(small_network, positions, state=_state(small_network)))

    def beads(root: ET.Element) -> list[ET.Element]:
        return [c for c in root.iter(f"{SVG}circle") if c.get("fill-opacity")]

    assert not beads(static)
    assert len(beads(live)) == 4 * 5  # 4 beads on each of 5 projections
    assert "12.3 Hz" in [t.text for t in live.iter(f"{SVG}text")]


def test_modulatory_projection_is_drawn_in_colour_with_its_own_tip() -> None:
    net = Network.build(
        [Population("a", 2), Population("b", 2), Population("m", 2)],
        [Projection("a", "b"), Projection("m", "b", nature="modulatory", modulates=("a", "b"))],
    )
    root = ET.fromstring(diagram_svg(net, flow_layout(net, 1920, 1080)))
    tips = [p.get("marker-end") for p in root.iter(f"{SVG}path") if p.get("marker-end")]
    assert "url(#nv-tip-modulatory)" in tips
    coloured = [
        p for p in root.iter(f"{SVG}path") if p.get("stroke") == notation.THEME["modulatory"]
    ]
    assert coloured


def test_text_is_escaped() -> None:
    net = Network.build([Population("a", 2, label="<A & B>")])
    svg = diagram_svg(net, flow_layout(net, 800, 600), title="x < y", size=(800, 600))
    root = ET.fromstring(svg)  # would fail on unescaped text
    assert "<A & B>" in [t.text for t in root.iter(f"{SVG}text")]


def test_a_self_loop_avoids_the_neighbour_above() -> None:
    net = Network.build(
        [Population("top", 2), Population("bottom", 2)],
        [Projection("top", "bottom"), Projection("bottom", "top"), Projection("bottom", "bottom")],
    )
    positions = flow_layout(net, 1920, 1080)
    root = ET.fromstring(diagram_svg(net, positions))
    loop = next(p for p in root.iter(f"{SVG}path") if "C" in (p.get("d") or ""))
    ys = [float(v) for v in loop.get("d").replace("M", " ").replace("C", " ").split()[1::2]]
    assert min(ys) > positions["bottom"][1]  # the loop is drawn below its node


def test_nodes_shrink_when_they_are_close() -> None:
    net = Network.build(
        [Population(n, 2) for n in "abcde"],
        [Projection(a, b) for a in "abcde" for b in "abcde" if a != b],
    )
    positions = flow_layout(net, 1920, 1080)
    root = ET.fromstring(diagram_svg(net, positions))
    assert root is not None
    from neurovisnn.core.draw import _auto_radius

    assert _auto_radius(positions) < 84.0
    assert _auto_radius({"a": (0.0, 0.0)}) == 84.0
