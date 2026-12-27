"""The anatomy layout: one frame per declared region, and what it refuses to place."""

from __future__ import annotations

import itertools
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neurovisnn import demo
from neurovisnn.core import pipeline
from neurovisnn.core.draw import _bezier, _network_elements, diagram_svg
from neurovisnn.core.layout import (
    LAYOUTS,
    SMALLEST_RADIUS,
    anatomy_frames,
    anatomy_layout,
)
from neurovisnn.core.model import Design, ModelError, Network, Population, Projection, Recording
from neurovisnn.core.notation import THEME
from neurovisnn.core.scene import Scene, SceneError


def _layers(n: int = 4, *, devices: bool = True) -> Network:
    """An E and an I population per layer, I declared first, everything inside a layer linked."""
    cells = [
        Population(f"{kind[0]}{k}", 10, kind, region=f"L{k}")
        for k in range(n)
        for kind in ("inhibitory", "excitatory")
    ]
    inside = [
        Projection(a, b)
        for k in range(n)
        for a, b in itertools.product((f"e{k}", f"i{k}"), repeat=2)
    ]
    if not devices:
        return Network.build(cells, inside)
    ends = [Population("in", 5, "stimulator"), Population("rec", 1, "recorder")]
    lone = [Projection("in", f"i{k}") for k in range(n)] + [Projection("e0", "rec")]
    return Network.build([ends[1], *cells, ends[0]], inside + lone)


def test_regions_are_stacked_in_the_order_of_declaration() -> None:
    net = _layers()
    frames = anatomy_frames(net, 1920, 1080)
    assert [frame.name for frame in frames] == ["L0", "L1", "L2", "L3"]
    # Excitation on the left although inhibition was declared first.
    assert [frame.members for frame in frames] == [(f"e{k}", f"i{k}") for k in range(4)]
    assert len({(f.left, f.width, round(f.height, 6)) for f in frames}) == 1
    for above, below in itertools.pairwise(frames):
        assert above.top + above.height < below.top
    reordered = Network.build(reversed(net.populations.values()), net.projections)
    names = [frame.name for frame in anatomy_frames(reordered, 1920, 1080)]
    assert names == ["L3", "L2", "L1", "L0"]


@pytest.mark.parametrize("width", [1920, 960, 640])
def test_cells_are_in_their_frame_and_devices_outside(width: int) -> None:
    net = _layers()
    places = anatomy_layout(net, width, 1080, margin=25)
    frames = anatomy_frames(net, width, 1080, margin=25)
    assert list(places) == list(net.populations)
    for frame in frames:
        for pid, (x, y) in places.items():
            inside = (
                frame.left < x < frame.left + frame.width
                and frame.top < y < frame.top + frame.height
            )
            assert inside == (pid in frame.members)
    assert places["in"][0] < places["rec"][0]
    # Under the subtitle and above the epoch bar, devices included.
    assert all(0 < x < width and 165 < y < 1080 - 205 for x, y in places.values())


def test_a_cell_population_without_a_region_is_refused() -> None:
    net = Network.build([Population("a", 2, region="V1"), Population("b", 2), Population("c", 2)])
    with pytest.raises(ModelError) as caught:
        anatomy_layout(net, 1920, 1080)
    assert len(caught.value.problems) == 2 and "'b' has no region" in caught.value.problems[0]
    with pytest.raises(ModelError, match="no population has a region"):
        anatomy_frames(Network.build([Population("s", 2, "stimulator")]), 1920, 1080)


# The last case is the room that narrative R5 leaves: frames too low for a label under a node.
@pytest.mark.parametrize(("n_layers", "bottom"), [(1, 205.0), (2, 205.0), (4, 205.0), (4, 480.0)])
def test_what_belongs_to_a_region_stays_in_its_frame(n_layers: int, bottom: float) -> None:
    """Nodes, loops and projections inside a region; labels are checked through their text."""
    net = _layers(n_layers)
    frames = anatomy_frames(net, 1920, 1080, bottom=bottom)
    svg = diagram_svg(net, anatomy_layout(net, 1920, 1080, bottom=bottom), frames=frames)
    paths = re.findall(r'<path d="M([^"]+)" fill="none" stroke="[^"]+" stroke-width="4.00"', svg)
    plain = [p for p in net.projections if p.nature != "modulatory"]
    assert len(paths) == len(plain)
    for proj, path in zip(plain, paths, strict=True):
        numbers = [float(v) for v in re.findall(r"-?\d+\.\d+", path)]
        points = list(zip(numbers[::2], numbers[1::2], strict=True))
        for frame in frames:
            if {proj.source, proj.target} <= set(frame.members):
                # Half the width of the thickest edge; a loop may touch the border.
                room = 0.0 if proj.source == proj.target else 5.0
                for x, y in (_bezier(points, k / 24) for k in range(25)):
                    assert frame.left <= x <= frame.left + frame.width, proj.key
                    assert frame.top + room <= y <= frame.top + frame.height - room, proj.key
    for frame in frames:
        for pid in frame.members:
            found = re.search(rf'x="([\d.]+)" y="([\d.]+)"[^>]*fill="{THEME["text"]}">{pid}<', svg)
            assert found, pid
            assert frame.top < float(found[2]) < frame.top + frame.height


def test_a_halo_never_hides_the_tip_of_a_projection() -> None:
    """The tip says the sign: every tip is drawn again after the last halo."""
    net = _layers()
    gate = Projection("e1", "e0", nature="modulatory", modulates=("i0", "e0"))
    net = Network.build(net.populations.values(), [*net.projections, gate])
    frames = anatomy_frames(net, 1920, 1080)
    svg = diagram_svg(net, anatomy_layout(net, 1920, 1080), frames=frames)
    after = svg[svg.rindex('<text stroke="') :]
    assert after.count("marker-end") == len(net.projections)


def test_frames_are_drawn_under_the_edges_and_only_with_this_layout() -> None:
    net = _layers()
    frames = anatomy_frames(net, 1920, 1080)
    _, body = _network_elements(
        net, anatomy_layout(net, 1920, 1080), None, 30.0, (1920, 1080), "c", frames
    )
    rects = [k for k, item in enumerate(body) if THEME["region"] in item and "<rect" in item]
    edges = [k for k, item in enumerate(body) if "marker-end" in item]
    assert len(rects) == 4 and max(rects) < min(edges)
    for name in ("flow", "motif"):
        assert THEME["region"] not in diagram_svg(net, LAYOUTS[name](net, 1920, 1080))


@pytest.mark.parametrize(("narrative", "panels"), [("R1", 1), ("R2", 2), ("R3", 3)])
def test_the_chain_draws_one_set_of_frames_per_panel(
    tmp_path: Path, narrative: str, panels: int
) -> None:
    net = demo.demo_network()
    net = Network.build(
        [
            # In R3 the devices too: without a row of devices above them, the frames
            # start right under the two lines of notes.
            replace(p, region="area")
            if narrative == "R3" or p.kind in ("excitatory", "inhibitory")
            else p
            for p in net.populations.values()
        ],
        net.projections,
    )
    scene = replace(demo.demo_scene(), layout="anatomy", narrative=narrative)
    if narrative == "R1":
        recording, design = demo.demo_recording(), demo.demo_design()
    else:
        recording, design = demo.demo_conditions(narrative)
        scene.conditions = list(dict.fromkeys(design.conditions))
    found = pipeline.render_all(net, recording, design, scene, tmp_path, video=False)
    assert not found.audit_problems
    for name in ("network.svg", "still.svg"):
        svg = (tmp_path / name).read_text(encoding="utf-8")
        frame = rf'<rect x="([\d.]+)" y="([\d.]+)"[^>]*rx="10" fill="{THEME["region"]}"'
        corners = [(float(x), float(y)) for x, y in re.findall(frame, svg)]
        tops = [y for _, y in corners]
        assert [int(x // (1920 / panels)) for x, _ in corners] == list(range(panels))
        # The lines that say what a condition does to the weights are above the frames.
        notes = [float(y) for y in re.findall(r'y="([\d.]+)"[^>]*>[^<]*w ×', svg)]
        assert bool(notes) == (narrative != "R1")
        assert all(y < min(tops) for y in notes)


def test_a_network_without_regions_gets_a_message_not_a_picture(tmp_path: Path) -> None:
    scene = replace(demo.demo_scene(), layout="anatomy")
    with pytest.raises(ModelError, match=r"set Population\.region"):
        pipeline.render_all(
            demo.demo_network(), demo.demo_recording(), demo.demo_design(), scene, tmp_path / "out"
        )
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(("n_layers", "fits"), [(3, True), (4, False)])
def test_panels_too_low_for_their_rates_are_refused(
    tmp_path: Path, n_layers: int, fits: bool
) -> None:
    net = _layers(n_layers)
    spikes = {
        pid: np.ones((6, 20, pop.size), dtype=np.uint8)
        for pid, pop in net.populations.items()
        if pop.kind != "recorder"
    }
    design = Design(
        conditions=["a", "b", "c"] * 2,
        reference="a",
        weight_factors={"c": {("in", "i0"): 0.5, ("i0", "e0"): 0.5}},
    )
    scene = Scene(layout="anatomy", narrative="R3", conditions=["a", "b", "c"])
    args = (net, Recording(1.0, spikes), design, scene, tmp_path / "out")
    if not fits:
        with pytest.raises(SceneError, match="no room for 4 regions"):
            pipeline.render_all(*args, video=False)
        assert not (tmp_path / "out").exists()
        return
    pipeline.render_all(*args, video=False)
    svg = (tmp_path / "out" / "still.svg").read_text(encoding="utf-8")
    assert "not a measured depth" in svg
    last_note = max(float(y) for y in re.findall(r'y="([\d.]+)"[^>]*>[^<]*w \u00d7', svg))
    inputs = [float(y) for y in re.findall(r'y="([\d.]+)"[^>]*>in<', svg)]
    assert len(inputs) == 3 and min(inputs) - 28 * 0.8 > last_note


def test_the_picture_says_that_the_order_of_the_regions_is_not_a_depth() -> None:
    scene = Scene(layout="anatomy")
    assert "order declared" in pipeline.region_note(_layers(2), scene)
    assert pipeline.region_note(_layers(1), scene) == ""  # one region has no order
    assert pipeline.region_note(_layers(2), Scene(layout="flow")) == ""


def test_a_footer_wider_than_the_picture_is_not_cut() -> None:
    footer = " - ".join(["what the picture leaves out"] * 10)
    net = _layers(1)
    svg = diagram_svg(net, anatomy_layout(net, 1920, 1080), footer=footer)
    lines = re.findall(r'y="([\d.]+)"[^>]*font-size="20.00"[^>]*>([^<]*)<', svg)
    assert " ".join(text for _, text in lines) == footer
    assert len(lines) == 2 and max(len(text) for _, text in lines) <= 171
    assert all(float(y) <= 1080 - 14 for y, _ in lines)


def test_a_label_under_a_node_keeps_its_axis_when_no_line_leaves_the_region() -> None:
    """The places beside the axis are for a line to another region, and for nothing else."""
    net = _layers(4, devices=False)
    places = anatomy_layout(net, 1920, 1080)
    svg = diagram_svg(net, places, frames=anatomy_frames(net, 1920, 1080))
    for pid, (x, y) in places.items():
        found = re.search(
            rf'<text x="([\d.]+)" y="([\d.]+)"[^>]*text-anchor="(\w+)"[^>]*>{pid}<', svg
        )
        assert found, pid
        under = float(found[2]) > y + SMALLEST_RADIUS
        assert not under or (found[3] == "middle" and float(found[1]) == pytest.approx(x)), pid
