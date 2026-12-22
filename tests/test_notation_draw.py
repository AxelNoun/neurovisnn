"""The notation and the drawing: one source, well-formed, repeatable."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import get_args

import numpy as np
import pytest

from neurovisnn.core import notation
from neurovisnn.core.draw import _epoch_bar, annotation_svg, diagram_svg
from neurovisnn.core.layout import flow_layout
from neurovisnn.core.model import Epoch, Network, Population, Projection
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
        "named entry",
        "blue: excitatory",
        "red: inhibitory",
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


# Edge annotations (Senk et al. 2022, Fig 8: concept above, parameterization below)


def _text_at(elements: list[str]) -> dict[str, tuple[float, float]]:
    root = ET.fromstring("<g>" + "".join(elements) + "</g>")
    return {t.text or "": (float(t.get("x")), float(t.get("y"))) for t in root.iter("text")}


def test_on_a_horizontal_edge_the_concept_is_above_and_the_parameters_below() -> None:
    # Edge from (0, 100) to (200, 100): middle (100, 100). Font size 22, gap 14:
    # the boxes are centred 14 + 11 = 25 above and below, baselines 0.36 * 22 lower.
    for points in ([(0.0, 100.0), (200.0, 100.0)], [(200.0, 100.0), (0.0, 100.0)]):
        elements, covered = annotation_svg(points, "p = 0.1", "w ~ D")
        where = _text_at(elements)
        assert where["p = 0.1"] == pytest.approx((100.0, 75.0 + 7.92))
        assert where["w ~ D"] == pytest.approx((100.0, 125.0 + 7.92))
        assert len(covered) == 18
        # No covered point is closer to the line than the gap.
        assert min(abs(y - 100.0) for _, y in covered) == pytest.approx(14.0)


def test_on_a_vertical_edge_the_concept_is_on_the_left() -> None:
    # "K_in" has 4 characters: half-width 0.31 * 22 * 4 = 27.28, so its centre
    # is 14 + 27.28 to the left of the line, whatever the direction of the edge.
    for points in ([(50.0, 0.0), (50.0, 300.0)], [(50.0, 300.0), (50.0, 0.0)]):
        elements, _ = annotation_svg(points, "K_in", "w")
        where = _text_at(elements)
        assert where["K_in"] == pytest.approx((50.0 - 41.28, 150.0 + 7.92))
        assert where["w"][0] == pytest.approx(50.0 + 14.0 + 0.31 * 22)


def test_on_an_oblique_edge_the_concept_is_on_the_upper_side() -> None:
    for points in ([(0.0, 0.0), (300.0, 200.0)], [(300.0, 200.0), (0.0, 0.0)]):
        where = _text_at(annotation_svg(points, "p", "w")[0])
        # Middle of the edge: (150, 100). The line is y = 2x / 3.
        assert where["p"][1] < 100.0 < where["w"][1]
        assert where["p"][1] - 7.92 < 2 * where["p"][0] / 3  # above the line
        assert where["w"][1] - 7.92 > 2 * where["w"][0] / 3  # below the line


def test_an_edge_without_annotation_adds_nothing() -> None:
    assert annotation_svg([(0.0, 0.0), (10.0, 0.0)], None, None) == ([], [])
    elements, covered = annotation_svg([(0.0, 0.0), (10.0, 0.0)], None, "w")
    assert len(elements) == 1 and len(covered) == 9


def test_with_an_outward_direction_both_annotations_are_on_that_side() -> None:
    # Horizontal edge at y = 100, outward = down: two lines of 22 with 6 between
    # them make a block of 50, centred 14 + 25 under the line; the concept is the
    # first line (centre 100 + 14 + 11), the parameterization the second (+ 28).
    points = [(0.0, 100.0), (200.0, 100.0)]
    where = _text_at(annotation_svg(points, "p = 0.1", "w ~ D", outward=(0.3, 2.0))[0])
    assert where["p = 0.1"] == pytest.approx((100.0, 125.0 + 7.92))
    assert where["w ~ D"] == pytest.approx((100.0, 153.0 + 7.92))
    # Outward = up: the same block above the line, the concept still first.
    where = _text_at(annotation_svg(points, "p = 0.1", "w ~ D", outward=(0.0, -1.0))[0])
    assert where["p = 0.1"] == pytest.approx((100.0, 47.0 + 7.92))
    assert where["w ~ D"] == pytest.approx((100.0, 75.0 + 7.92))
    # One annotation only: one line, next to the edge.
    where = _text_at(annotation_svg(points, None, "w", outward=(0.0, 1.0))[0])
    assert where["w"] == pytest.approx((100.0, 125.0 + 7.92))


def test_annotations_of_a_reciprocal_pair_and_of_a_loop_are_outside() -> None:
    net = Network.build(
        [Population("top", 2), Population("bottom", 2)],
        [
            Projection("top", "bottom", concept="down"),
            Projection("bottom", "top", concept="up"),
            Projection("top", "top", concept="loop", parameterization="w"),
        ],
    )
    positions = flow_layout(net, 1920, 1080)
    root = ET.fromstring(diagram_svg(net, positions))
    where = {t.text: (float(t.get("x")), float(t.get("y"))) for t in root.iter(f"{SVG}text")}
    x_axis = positions["top"][0]
    assert positions["bottom"][0] == x_axis  # the pair is vertical
    # One annotation on each side of the pair, none between the two curves.
    assert (where["down"][0] - x_axis) * (where["up"][0] - x_axis) < 0
    assert min(abs(where["down"][0] - x_axis), abs(where["up"][0] - x_axis)) > 40.0
    # The loop is above its node; both of its annotations are above the loop.
    paths = [p.get("d") or "" for p in root.iter(f"{SVG}path")]
    loop = next(d for d in paths if "C" in d)
    ys = [float(v) for v in loop.replace("M", " ").replace("C", " ").split()[1::2]]
    assert min(ys) < positions["top"][1]
    assert where["loop"][1] < where["w"][1] < positions["top"][1]


def _annotated() -> Network:
    return Network.build(
        [Population("a", 2, "excitatory"), Population("b", 2, "inhibitory"), Population("m", 2)],
        [
            Projection("a", "b", rule="probabilistic", concept="p = 0.1", parameterization="w ~ D"),
            Projection("b", "a", rule="probabilistic", concept="K_in = 5"),
            Projection("a", "a", concept="δ"),
            Projection(
                "m", "b", nature="modulatory", modulates=("a", "b"), parameterization="g(t)"
            ),
        ],
    )


def test_annotations_are_drawn_on_the_diagram_static_and_animated() -> None:
    net = _annotated()
    positions = flow_layout(net, 1920, 1080)
    for state in (None, _state(net)):
        root = ET.fromstring(diagram_svg(net, positions, state=state))
        texts = [t.text for t in root.iter(f"{SVG}text")]
        for annotation in ("p = 0.1", "w ~ D", "K_in = 5", "δ", "g(t)"):
            assert texts.count(annotation) == 1
    # The free note of a projection is not an annotation of the notation.
    noted = Network.build(
        [Population("a", 2), Population("b", 2)], [Projection("a", "b", annotation="fc1:Linear")]
    )
    svg = diagram_svg(noted, flow_layout(noted, 1920, 1080))
    assert "fc1:Linear" not in svg


def test_a_diagram_without_annotations_is_unchanged_by_them(small_network: Network) -> None:
    # Same network with one annotation: every element that was there is still
    # there, written the same way, unless a node label had to move.
    positions = flow_layout(small_network, 1920, 1080)
    plain = diagram_svg(small_network, positions)
    assert "<text" in plain and "p = 0.4" not in plain
    projections = [
        Projection(**{**p.__dict__, "concept": "p = 0.4"}) if p.key == ("e", "i") else p
        for p in small_network.projections
    ]
    annotated = diagram_svg(
        Network.build(small_network.populations.values(), projections), positions
    )
    assert annotated.count("<path") == plain.count("<path")
    assert annotated.count("<text") == plain.count("<text") + 1


def test_the_legend_shows_an_annotated_edge_placed_like_on_a_diagram() -> None:
    root = ET.fromstring(notation.legend_svg())
    where = {t.text: (float(t.get("x")), float(t.get("y"))) for t in root.iter(f"{SVG}text")}
    expected = _text_at(annotation_svg([(979.0, 902.0), (1125.0, 902.0)], "p", "w ~ D")[0])
    assert where["p"] == expected["p"] and where["w ~ D"] == expected["w ~ D"]
    assert where["p"][1] < 902.0 < where["w ~ D"][1]
    assert "concept above, parameterization below" in where
    assert not any("annotations yet" in (t or "") for t in where)


def test_time_outside_the_epochs_does_not_look_like_an_epoch() -> None:
    svg = "\n".join(_epoch_bar([Epoch("pulse", 20.0, 30.0)], 80.0, None, 1920, 1080))
    bar, pulse = re.findall(r'<rect x="([\d.]+)".*?width="([\d.]+)".*?fill="(#\w+)"', svg)
    assert bar[2] != pulse[2]
    assert (float(pulse[0]), float(pulse[1])) == (120.0 + 1680.0 / 4, 1680.0 / 8)


@pytest.mark.parametrize(("t_ms", "shown"), [(19.67, 19), (20.0 - 1e-12, 20), (20.0, 20)])
def test_the_clock_never_names_a_time_that_is_not_reached(t_ms: float, shown: int) -> None:
    svg = "\n".join(_epoch_bar([Epoch("pulse", 20.0, 30.0)], 80.0, t_ms, 1920, 1080))
    assert f"t = {shown} ms" in svg


# Machado, Oliveira and Fernandes (2009), full severity, on linear RGB.
_COLOUR_BLINDNESS = {
    "protanopia": [
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281, 0.099216],
        [-0.003882, -0.048116, 1.051998],
    ],
    "deuteranopia": [
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ],
    "tritanopia": [
        [1.255528, -0.076749, -0.178779],
        [-0.078411, 0.930809, 0.147602],
        [0.004733, 0.691367, 0.303900],
    ],
}


def _lab(hex_colour: str, matrix: list[list[float]]) -> np.ndarray:
    """CIE L*a*b* (D65) of an sRGB colour seen through ``matrix``."""
    srgb = np.array([int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)])
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    to_xyz = [[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750]]
    to_xyz.append([0.0193339, 0.1191920, 0.9503041])
    xyz = np.array(to_xyz) @ np.clip(np.array(matrix) @ linear, 0, 1) / [0.95047, 1.0, 1.08883]
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


@pytest.mark.parametrize("vision", sorted(_COLOUR_BLINDNESS))
def test_excitatory_and_inhibitory_differ_for_colour_blind_readers(vision: str) -> None:
    def distance(a: str, b: str) -> float:
        matrix = _COLOUR_BLINDNESS[vision]
        return float(np.linalg.norm(_lab(a, matrix) - _lab(b, matrix)))

    theme = notation.THEME
    # 50 is our guard, not a published limit; the pair is at 91 or more today.
    assert distance(theme["excitatory"], theme["inhibitory"]) > 50
    # The measure does see a bad pair: this green and this red merge without green cones.
    if vision == "deuteranopia":
        assert distance("#3fe07a", "#ff3d63") < 20


def test_colour_never_replaces_the_tip() -> None:
    signs = ("excitatory", "inhibitory", "generic")
    assert {notation.edge_colour(s, "additive") for s in signs} == {notation.THEME["stroke"]}
