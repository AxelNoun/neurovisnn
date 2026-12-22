"""Named entries: a projection from another region is a short line with the name of its source."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from neurovisnn.core.draw import diagram_svg
from neurovisnn.core.layout import FRAMES, LAYOUTS, between_loops
from neurovisnn.core.model import (
    Design,
    ModelError,
    Network,
    Population,
    Projection,
    Recording,
)
from neurovisnn.core.pipeline import (
    SIZE,
    drawn_network,
    left_out_note,
    named_entries,
    render_all,
)
from neurovisnn.core.scene import Scene

NAMED = Scene(layout="anatomy", projections_drawn="named")


def _layers(n: int = 3, sources: int = 1) -> Network:
    """``n`` regions of one excitatory and one inhibitory population, and an input.

    In each region: the four projections of the loop. The excitatory population
    of each of the ``sources`` regions before a region projects to both of its
    populations.
    """
    pops = [Population("in", 2, "stimulator")]
    projections = [Projection("in", "e1")]
    for k in range(1, n + 1):
        pops += [
            Population(f"e{k}", 4, "excitatory", region=f"R{k}"),
            Population(f"i{k}", 4, "inhibitory", region=f"R{k}"),
        ]
        cells = (f"e{k}", f"i{k}")
        projections += [Projection(a, b) for a in cells for b in cells]
        for back in range(1, sources + 1):
            if k - back >= 1:
                projections += [Projection(f"e{k - back}", cell) for cell in cells]
    return Network.build(pops, projections)


def _svg(net: Network, scene: Scene) -> str:
    drawn, _ = drawn_network(net, scene)
    return diagram_svg(
        drawn,
        LAYOUTS["anatomy"](net, *SIZE),
        size=SIZE,
        frames=FRAMES["anatomy"](net, *SIZE),
        named=named_entries(net, scene),
    )


def _paths(svg: str) -> list[list[tuple[float, float]]]:
    """The points of every path that ends with a tip."""
    out = []
    for d in re.findall(r'<path d="(M[^"]+)"[^>]*marker-end', svg):
        numbers = [float(v) for v in re.findall(r"-?\d+\.\d+", d)]
        out.append(list(zip(numbers[::2], numbers[1::2], strict=True)))
    return out


def test_every_projection_between_regions_is_named_and_none_is_left_out() -> None:
    net = _layers()
    between = {proj.key for proj in between_loops(net)}
    assert between == {("e1", "e2"), ("e1", "i2"), ("e2", "e3"), ("e2", "i3")}
    assert named_entries(net, NAMED) == between
    drawn, left_out = drawn_network(net, NAMED)
    assert left_out == [] and drawn is not net and len(drawn.projections) == len(net.projections)
    # Not asked for: nothing is named.
    assert named_entries(net, Scene(layout="anatomy")) == set()


def test_an_entry_is_a_short_level_line_with_the_name_of_its_source() -> None:
    net = _layers()
    svg = _svg(net, NAMED)
    frames = {f.name: f for f in FRAMES["anatomy"](net, *SIZE)}
    # The name of e1 at the free end of its two entries.
    assert len(re.findall(r'font-size="20\.00"[^>]*>e1</text>', svg)) == 2 * 2  # halo and text
    # Three points: the line itself; its tip is a path of its own, with two.
    level = {tuple(p) for p in _paths(svg) if len(p) == 3 and len({y for _, y in p}) == 1}
    # 4 entries, and the 2 lines that join the two populations of each of the 3 regions.
    assert len(level) == 4 + 2 * 3
    for points in level:
        inside = [f for f in frames.values() if f.top <= points[0][1] <= f.top + f.height]
        assert len(inside) == 1, "a line stays in the frame of its target"
        frame = inside[0]
        assert all(frame.left <= x <= frame.left + frame.width for x, _ in points)


def test_the_drawing_is_the_same_twice_and_the_default_is_untouched() -> None:
    net = _layers()
    assert _svg(net, NAMED) == _svg(net, NAMED)
    positions = LAYOUTS["anatomy"](net, *SIZE)
    frames = FRAMES["anatomy"](net, *SIZE)
    plain = diagram_svg(net, positions, size=SIZE, frames=frames)
    assert plain == diagram_svg(net, positions, size=SIZE, frames=frames, named=None)
    assert 'font-size="20.00" font-weight="bold"' not in plain


def test_the_scene_lists_the_entries_and_the_others_are_counted() -> None:
    net = _layers()
    scene = Scene(layout="anatomy", projections_drawn="named", named=[["e1", "e2"], ["in", "e1"]])
    assert named_entries(net, scene) == {("e1", "e2"), ("in", "e1")}
    _, left_out = drawn_network(net, scene)
    assert [p.key for p in left_out] == [("e1", "i2"), ("e2", "e3"), ("e2", "i3")]
    note = left_out_note(net, left_out, 2)
    assert note == (
        "2 of 17 projections are short lines named after their source, "
        "3 that join two loops are not drawn"
    )
    assert left_out_note(net, [], 4) == (
        "4 of 17 projections are short lines named after their source"
    )
    # The input, once named, has no curve left: every path with a tip is level or a loop.
    svg = _svg(net, scene)
    assert len(re.findall(r'font-size="20\.00"[^>]*>in</text>', svg)) == 2


def test_a_projection_that_cannot_be_an_entry_is_refused_with_all_the_others() -> None:
    net = _layers()
    scene = Scene(layout="anatomy", projections_drawn="named", named=[["e1", "i1"], ["e3", "e1"]])
    with pytest.raises(ModelError) as caught:
        named_entries(net, scene)
    text = str(caught.value)
    assert "'e1' -> 'i1'" in text and "'e3' -> 'e1'" in text
    assert "enters a region from outside it" in text
    # A condition may have cut the projection: the drawing passes over it.
    assert named_entries(net, scene, strict=False) == set()


def test_more_entries_than_a_node_has_room_for_are_refused() -> None:
    crowded = _layers(n=8, sources=6)
    with pytest.raises(ModelError, match="list fewer of them in the scene key named"):
        _svg(crowded, NAMED)
    # Five at most: two on the outer side, one under the base, two on the inner side.
    assert "<svg" in _svg(_layers(n=4, sources=3), NAMED)


def test_the_scene_says_what_named_needs() -> None:
    assert NAMED.problems() == []
    assert any("layout" in p for p in Scene(projections_drawn="named").problems())
    listed = Scene(layout="anatomy", named=[["a", "b"]])
    assert any("projections_drawn" in p for p in listed.problems())
    twice = Scene(layout="anatomy", projections_drawn="named", named=[["a", "b"], ["a", "b"]])
    assert any("twice" in p for p in twice.problems())
    malformed = Scene(layout="anatomy", projections_drawn="named", named=[["a"]])
    assert any("[source, target]" in p for p in malformed.problems())
    side_by_side = Scene(
        layout="anatomy", projections_drawn="named", narrative="R2", conditions=["a", "b"]
    )
    assert any("too narrow" in p for p in side_by_side.problems())


def test_the_picture_and_the_numbers_say_which_are_named(tmp_path: Path) -> None:
    net = _layers()
    rng = np.random.default_rng(0)
    recording = Recording(
        dt_ms=1.0,
        spikes={
            pid: (rng.random((2, 40, pop.size)) < 0.1).astype(np.uint8)
            for pid, pop in net.populations.items()
        },
    )
    scene = Scene(layout="anatomy", projections_drawn="named", named=[["e1", "e2"]], bin_ms=10.0)
    result = render_all(net, recording, Design(), scene, tmp_path, video=False)
    assert not result.audit_problems
    numbers = json.loads((tmp_path / "numbers.json").read_text(encoding="utf-8"))
    assert numbers["projections_named"] == ["e1->e2"]
    assert numbers["projections_not_drawn"] == ["e1->i2", "e2->e3", "e2->i3"]
    still = (tmp_path / "still.svg").read_text(encoding="utf-8")
    assert "1 of 17 projections are short lines named after their source" in still
    # One bead on the short line of an entry, four on every other projection drawn.
    assert still.count("<circle") > 0
