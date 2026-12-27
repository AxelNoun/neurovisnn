"""Draw a network, and optionally its activity at one instant, as SVG.

The drawing is written once, here. A still figure, a video frame and the
interactive page all come from this function, so they cannot disagree.

Every coordinate is written with two decimals, which makes the output
reproducible byte for byte.
"""

from __future__ import annotations

import itertools
import math
import textwrap
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

from neurovisnn.core import notation
from neurovisnn.core.layout import LABEL_ROOM, SMALLEST_RADIUS, Positions, RegionFrame
from neurovisnn.core.model import Epoch, ModelError, Network, Projection
from neurovisnn.core.notation import NodeShape
from neurovisnn.core.timeline import FrameState

__all__ = ["Series", "annotation_svg", "conditions_svg", "diagram_svg", "series_panel"]

Point = tuple[float, float]

_BEADS = 4
_START_GAP = 7.0  # between a frame and the start of an edge
_TIP_GAP = 6.0  # between the tip of an edge and the frame it points to
_LOOP_REACH = 2.7  # from the centre of a node to the far end of its self-loop, in radii
_NAME_SIZE = 28.0
_VALUE_SIZE = 26.0
_VALUE_GAP = 12.0  # least room kept between the values of two neighbouring nodes
_WIDEST_VALUE = "000.0 \u00b1 000.0 Hz"  # the longest value with its interval that is expected
_ANNOTATION_SIZE = 22.0
_ANNOTATION_GAP = 14.0  # between the middle of an edge and the box of its annotation
_ANNOTATION_LEADING = 6.0  # between two lines of annotation on the same side
_BESIDE_LINE = 18.0  # from the axis of a node to a label under it, beside a line going down
_USUAL_PLACES = 4  # of a label: below, above, right and left of its node
_HEADER_HEIGHT = 150.0  # title and subtitle
_FOOTER_HEIGHT = 190.0  # epoch bar and footer
_FOOTER_SIZE = 20.0
_FOOTER_LEADING = 26.0


def _footer_lines(footer: str, width: float, height: float) -> list[str]:
    """The footer, on several lines when it is wider than the picture.

    It states what the picture leaves out, so it must never be cut. There are no
    text metrics here: 0.515 of the font size per character, on average.
    """
    lines = textwrap.wrap(footer, max(1, int((width - 160) / (0.515 * _FOOTER_SIZE))))
    first = height - 40 - _FOOTER_LEADING * max(0, len(lines) - 2)
    return [
        notation.text(
            80, first + k * _FOOTER_LEADING, line, _FOOTER_SIZE, fill=notation.THEME["muted"]
        )
        for k, line in enumerate(lines)
    ]


def _towards(a: Point, b: Point, distance: float) -> Point:
    """The point at ``distance`` from ``a`` on the way to ``b``."""
    length = math.hypot(b[0] - a[0], b[1] - a[1]) or 1.0
    return (a[0] + (b[0] - a[0]) / length * distance, a[1] + (b[1] - a[1]) / length * distance)


def _bezier(points: Sequence[Point], t: float) -> Point:
    """De Casteljau evaluation of a quadratic or cubic Bezier curve."""
    pts = list(points)
    while len(pts) > 1:
        pts = [(a[0] * (1 - t) + b[0] * t, a[1] * (1 - t) + b[1] * t) for a, b in pairwise(pts)]
    return pts[0]


def _loop_side(pid: str, positions: Positions, radius: float) -> Point:
    """Side of a node on which its self-loop is drawn: the first free one."""
    cx, cy = positions[pid]
    for ax, ay in ((0.0, -1.0), (0.0, 1.0), (1.0, 0.0), (-1.0, 0.0)):
        free = True
        for other, (ox, oy) in positions.items():
            along = (ox - cx) * ax + (oy - cy) * ay
            across = abs((ox - cx) * -ay + (oy - cy) * ax)
            if other != pid and 0 < along < 5.0 * radius and across < 2.5 * radius:
                free = False
        if free:
            return (ax, ay)
    return (0.0, -1.0)


def _frame_loop_sides(
    frames: Sequence[RegionFrame], positions: Positions, radius: float
) -> dict[str, Point]:
    """Side of the self-loop of each node of a region, so that it stays in the frame.

    Above the node when the frame is tall enough, else on its outer side.
    """
    sides: dict[str, Point] = {}
    for frame in frames:
        for k, pid in enumerate(frame.members):
            last = k == len(frame.members) - 1
            if positions[pid][1] - frame.top >= _LOOP_REACH * radius + 8.0:
                sides[pid] = (0.0, -1.0)
            else:
                sides[pid] = (1.0, 0.0) if last else (-1.0, 0.0) if k == 0 else (0.0, -1.0)
    return sides


_BOWS = (0.16, 0.30, 0.45, 0.60, 0.80)

# Named entries (``projections_drawn = "named"``), all in radii of a node unless said.
_ENTRY_SIZE = 20.0  # font size of the name of the source, in user units
_ENTRY_LENGTH = 0.6  # the line of an entry, tip room not included
_ENTRY_SHORTEST = 44.0  # the same, at least, in user units: room for one bead
_ENTRY_NAME_GAP = 8.0  # between the free end of an entry and the name, in user units
_ENTRY_TOP = 0.10  # an entry arrives this far under the top of the shape, in heights of it
_ENTRY_BASE = 0.04  # and this far above its base
_PAIR_GAP = 0.80  # between the two lines of a reciprocal pair inside a region
_TIDY_LOOP = ((0.22, 1.0), (0.34, 1.75))  # a self-loop: where it leaves the node, how far it goes
_LOOP_FAR = 1.65  # where the compact self-loop ends, from the centre of its node
_ENTRY_UNDER = 31.0  # a third entry runs this far under the base of its target, in user units
_NAMED_MARGIN = 9.0  # between a node and its frame, above and under, in user units


def _outline_x(shape: NodeShape, y: float, side: float) -> float:
    """x of the outline of a shape at height ``y``, on its left (-1) or its right (+1)."""
    corners = shape.outline
    hits = [
        ax + (bx - ax) * (y - ay) / (by - ay)
        for (ax, ay), (bx, by) in zip(corners, (*corners[1:], corners[0]), strict=True)
        if (ay - y) * (by - y) <= 0 and ay != by
    ]
    if not hits:
        raise ValueError(f"no outline at height {y:.2f}")
    return max(hits) if side > 0 else min(hits)


def _centred(positions: Positions, frames: Sequence[RegionFrame]) -> Positions:
    """The nodes of each region at mid-height of its frame.

    The layout stands them higher, to leave room for a label under them; with
    named entries the label is beside the node.
    """
    middle = {pid: frame.top + frame.height / 2 for frame in frames for pid in frame.members}
    return {pid: (x, middle.get(pid, y)) for pid, (x, y) in positions.items()}


def _line(start: Point, end: Point) -> list[Point]:
    """A straight line as the control points of a curve, so that it is drawn like one."""
    return [start, ((start[0] + end[0]) / 2, (start[1] + end[1]) / 2), end]


@dataclass(frozen=True)
class _Entry:
    """A named entry: its line, and where the name of its source is written."""

    points: tuple[Point, ...]
    name_at: Point
    anchor: str


def _entry_sides(frames: Sequence[RegionFrame]) -> dict[str, tuple[float, ...]]:
    """Sides of each node of a region where entries arrive: the outer one, then the inner one.

    A node between two others in its region has none: both its sides face a neighbour
    and carry the lines that join them.
    """
    sides: dict[str, tuple[float, ...]] = {}
    for frame in frames:
        last = len(frame.members) - 1
        for k, pid in enumerate(frame.members):
            sides[pid] = (-1.0, 1.0) if k == 0 else (1.0, -1.0) if k == last else ()
    return sides


def _named_entries(
    network: Network,
    positions: Positions,
    shapes: dict[str, NodeShape],
    radius: float,
    frames: Sequence[RegionFrame],
    named: Collection[tuple[str, str]],
) -> dict[tuple[str, str], _Entry]:
    """The line and the name of every named entry; refuses those that have no room.

    On the outer side of its target the first entry arrives near the top of the
    shape and the second near its base, clear of the self-loop between them. A
    third runs under the base and turns up into it, where the frame leaves the
    room; the next ones arrive on the inner side, above and under the lines that
    join the neighbour. The entries of a node follow the order in which their
    sources are declared, those of an input last.
    """
    sides = _entry_sides(frames)
    bottom = {pid: frame.top + frame.height for frame in frames for pid in frame.members}
    room = notation.MARKER_LENGTH + _TIP_GAP
    length = max(_ENTRY_LENGTH * radius, _ENTRY_SHORTEST)
    order = list(network.populations)
    arriving: dict[str, list[Projection]] = {}
    for proj in network.projections:
        if proj.key in named and proj.nature != "modulatory":
            arriving.setdefault(proj.target, []).append(proj)
    entries: dict[tuple[str, str], _Entry] = {}
    problems: list[str] = []
    for target, projections in arriving.items():
        if target not in sides:
            problems.append(f"population '{target}' has no region: its entries cannot be named")
            continue
        shape = shapes[target]
        cx = positions[target][0]
        height = shape.y_max - shape.y_min
        heights = (shape.y_min + _ENTRY_TOP * height, shape.y_max - _ENTRY_BASE * height)
        # The sources that have a region first, in the order declared; then the inputs.
        projections.sort(key=lambda proj: (proj.source not in sides, order.index(proj.source)))
        # The outer side first, top then base; under the base when the frame has the
        # room; then the inner side, above and under the lines that join the neighbour.
        slots: list[tuple[float, float]] = []
        if sides[target]:
            outer = sides[target][0]
            slots = [(outer, y) for y in heights]
            under = shape.y_max + _ENTRY_UNDER
            if under + 3.0 <= bottom[target]:
                slots.append((outer, under))
            slots += [(-outer, y) for y in heights]
        if len(projections) > len(slots):
            problems.append(
                f"population '{target}' would receive {len(projections)} named entries and has "
                f"room for {len(slots)}: list fewer of them in the scene key named"
            )
            continue
        for proj, (side, y) in zip(projections, slots, strict=False):
            far = _outline_x(shape, heights[1], side) + side * (room + length)
            if y > shape.y_max:
                # Under the base, then up into it: the two control points in the corner.
                foot = cx + side * 0.30 * radius
                points = [(far, y), (foot, y), (foot, y), (foot, shape.y_max + room)]
            else:
                # Every entry of a node starts in the same column, where the names are read.
                points = _line((far, y), (_outline_x(shape, y, side) + side * room, y))
            entries[proj.key] = _Entry(
                tuple(points),
                (far + side * _ENTRY_NAME_GAP, y + 0.36 * _ENTRY_SIZE),
                "start" if side > 0 else "end",
            )
    if problems:
        raise ModelError(f"Network '{network.name}' with named entries", problems)
    return entries


def _tidy_points(
    proj: Projection,
    positions: Positions,
    shapes: dict[str, NodeShape],
    radius: float,
    frames: Sequence[RegionFrame],
    reciprocal: bool,
) -> list[Point] | None:
    """With named entries: a compact self-loop and straight lines inside a region.

    None for a projection that keeps the usual curve: one that leaves its
    region, or that would run through a node standing between its two ends.
    """
    frame = next((f for f in frames if {proj.source, proj.target} <= set(f.members)), None)
    if frame is None:
        return None
    room = notation.MARKER_LENGTH + _TIP_GAP
    src, tgt = positions[proj.source], positions[proj.target]
    if proj.source == proj.target:
        sides = _entry_sides([frame])[proj.source]
        if not sides:
            return None
        side = sides[0]
        (leave, near), (wide, far) = _TIDY_LOOP
        shape = shapes[proj.source]

        def at(across: float, along: float) -> Point:
            return (src[0] + side * along * radius, src[1] + across * radius)

        out, back = at(leave, near), at(-leave, near)
        return [
            _towards(src, out, shape.boundary(src, out) + _START_GAP),
            at(wide, far),
            at(-wide, far),
            _towards(src, back, shape.boundary(src, back) + room),
        ]
    members = list(frame.members)
    if abs(members.index(proj.source) - members.index(proj.target)) != 1:
        return None
    way = 1.0 if tgt[0] > src[0] else -1.0
    # As the curves do: the line that goes right is the lower one of a pair.
    y = src[1] + (way * _PAIR_GAP * radius / 2 if reciprocal else 0.0)
    start = (_outline_x(shapes[proj.source], y, way) + way * _START_GAP, y)
    end = (_outline_x(shapes[proj.target], y, -way) - way * room, y)
    return _line(start, end)


def _edge_points(
    proj: Projection,
    positions: Positions,
    shapes: dict[str, NodeShape],
    radius: float,
    *,
    loop_side: Point | None = None,
    bows: Sequence[float] = _BOWS,
) -> list[Point]:
    """Control points of the curve of a projection, tip room included.

    A projection bows to the left of its direction, so the two projections of a
    reciprocal pair separate without any special case. A projection from a
    population to itself is a loop above the node, or on ``loop_side``. A
    negative number in ``bows`` bends the curve to the other side.
    """
    src, tgt = positions[proj.source], positions[proj.target]
    room = notation.MARKER_LENGTH + _TIP_GAP
    if proj.source == proj.target:
        shape = shapes[proj.source]
        ax, ay = loop_side or _loop_side(proj.source, positions, radius)
        px, py = -ay, ax  # perpendicular to the side the loop grows on

        def at(across: float, along: float) -> Point:
            return (
                src[0] + across * radius * px + along * radius * ax,
                src[1] + across * radius * py + along * radius * ay,
            )

        leave, enter = at(0.55, 1.0), at(-0.55, 1.0)
        return [
            _towards(src, leave, shape.boundary(src, leave) + _START_GAP),
            at(1.9, 3.1),
            at(-1.9, 3.1),
            _towards(src, enter, shape.boundary(src, enter) + room),
        ]
    dx, dy = tgt[0] - src[0], tgt[1] - src[1]
    dist = math.hypot(dx, dy) or 1.0
    others = [positions[pid] for pid in positions if pid not in (proj.source, proj.target)]
    points: list[Point] = []
    # Bow more and more until the curve clears the other nodes.
    for bow in bows:
        control = (
            (src[0] + tgt[0]) / 2 - dy / dist * bow * dist,
            (src[1] + tgt[1]) / 2 + dx / dist * bow * dist,
        )
        start = _towards(src, control, shapes[proj.source].boundary(src, control) + _START_GAP)
        end = _towards(tgt, control, shapes[proj.target].boundary(tgt, control) + room)
        points = [start, control, end]
        samples = [_bezier(points, k / 16) for k in range(17)]
        if all(math.hypot(x - ox, y - oy) > 1.2 * radius for x, y in samples for ox, oy in others):
            break
    return points


def _path(points: Sequence[Point]) -> str:
    head, *rest = points
    cmd = "Q" if len(rest) == 2 else "C"
    return f"M{head[0]:.2f} {head[1]:.2f}{cmd}" + " ".join(f"{x:.2f} {y:.2f}" for x, y in rest)


def annotation_svg(
    points: Sequence[Point],
    concept: str | None,
    parameterization: str | None,
    *,
    outward: Point | None = None,
) -> tuple[list[str], list[Point]]:
    """The annotations of an edge, after Senk et al. (2022), Fig 8.

    ``points`` are the control points of the edge (two for a straight line).
    The concept is written above the middle of the edge and the
    parameterization below it. "Above" is the side of the edge towards the top
    of the picture; where the edge is vertical, it is its left side.

    With ``outward``, a direction, both annotations are written on that side of
    the edge, the concept on the first line and the parameterization on the
    second. The diagram uses it for a loop and for the two edges of a
    reciprocal pair, where the inner side has no room for a text.

    The text stays horizontal and is moved away from the line until its box
    clears it; its width is estimated from the number of characters.

    Returns the SVG elements and the points their boxes cover, for the
    placement of the node labels. The legend calls this function too.
    """
    mid = _bezier(points, 0.5)
    before, after = _bezier(points, 0.49), _bezier(points, 0.51)
    tx, ty = after[0] - before[0], after[1] - before[1]
    length = math.hypot(tx, ty) or 1.0
    nx, ny = ty / length, -tx / length  # a unit normal; turned to the wanted side below
    lines = [content for content in (concept, parameterization) if content]
    if outward is not None:
        if nx * outward[0] + ny * outward[1] < 0:
            nx, ny = -nx, -ny
        blocks = [(lines, 1.0)] if lines else []
    else:
        if ny > 1e-6 or (abs(ny) <= 1e-6 and nx > 0):
            nx, ny = -nx, -ny
        blocks = [([c], side) for c, side in ((concept, 1.0), (parameterization, -1.0)) if c]
    elements: list[str] = []
    covered: list[Point] = []
    for block, side in blocks:
        half_w = 0.31 * _ANNOTATION_SIZE * max(len(content) for content in block)
        half_h = 0.5 * (len(block) * _ANNOTATION_SIZE + (len(block) - 1) * _ANNOTATION_LEADING)
        offset = side * (_ANNOTATION_GAP + abs(nx) * half_w + abs(ny) * half_h)
        cx, cy = mid[0] + nx * offset, mid[1] + ny * offset
        for row, content in enumerate(block):
            centre = cy - half_h + (row + 0.5) * _ANNOTATION_SIZE + row * _ANNOTATION_LEADING
            elements.append(
                notation.text(
                    cx, centre + 0.36 * _ANNOTATION_SIZE, content, _ANNOTATION_SIZE, anchor="middle"
                )
            )
        covered += [(cx + i * half_w, cy + j * half_h) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    return elements, covered


def _auto_radius(
    positions: Positions, frames: Sequence[RegionFrame] = (), named: bool = False
) -> float:
    """Node size: as large as the closest pair of nodes allows, 84 at most.

    In a region the node leaves room, inside the frame, for its label under it
    and for a self-loop at its side, down to ``SMALLEST_RADIUS``.
    """
    points = list(positions.values())
    gaps = [
        math.hypot(a[0] - b[0], a[1] - b[1]) for i, a in enumerate(points) for b in points[i + 1 :]
    ]
    largest = min(84.0, min(gaps) / 3.3) if gaps else 84.0
    if frames and named:
        # The label stands beside the node, not under it: the node takes the height.
        room = min(frame.height for frame in frames) - 2 * _NAMED_MARGIN
        beside = min(gap for gap in gaps if gap > 0) / 2.2 if gaps else 84.0
        largest = min(84.0, beside, max(SMALLEST_RADIUS, room / 2))
    elif frames:
        room = min(frame.height for frame in frames) - LABEL_ROOM - 2 * 8.0
        beside = min(frame.width / (2 * len(frame.members)) for frame in frames)
        largest = min(largest, max(SMALLEST_RADIUS, min(room / 2, (beside - 8.0) / _LOOP_REACH)))
    return largest


@dataclass(frozen=True)
class _Label:
    x: float
    baseline: float
    anchor: str
    above: bool = False


def _points_in(box: tuple[float, float, float, float], points: Iterable[Point]) -> int:
    """How many of the points are in the box (left, top, right, bottom)."""
    return sum(box[0] <= px <= box[2] and box[1] <= py <= box[3] for px, py in points)


def _place_labels(
    network: Network,
    shapes: dict[str, NodeShape],
    obstacles: Sequence[Point],
    size: tuple[int, int],
    frames: Sequence[RegionFrame] = (),
    header: float = _HEADER_HEIGHT,
    leaving: Mapping[str, Sequence[Point]] | None = None,
) -> dict[str, _Label]:
    """Put each label where it covers the fewest edges.

    Four places are tried, in order of preference: below, above, right, left.
    Text width is estimated from the number of characters; two lines are always
    reserved (name and value) so that a label does not move between the static
    diagram and the animated one. A label that leaves the frame of its region
    would be read as part of the next one: such a place comes last.

    ``leaving`` holds, for a node in a frame, points of the lines that join it
    to a node outside its region. Such a line may leave the node downwards,
    through the room kept for the label, while the place above is lost (the
    node stands high in its frame) and the two sides hold the lines of the
    region. When one of these points is in the place under the node, two more
    places are tried, last: under the node still, on the right or on the left
    of its axis. They are taken only when they cover nothing: a label does not
    leave the axis of its node for a place that is merely less crossed. There
    the value runs away from the node instead of spreading on both sides of
    it, so the room is counted for the widest value, interval included: in a
    narrow panel a rate would otherwise leave its frame, or the picture.
    """
    width, height = size
    frame_of = {pid: frame for frame in frames for pid in frame.members}
    block_h = _NAME_SIZE + 10.0 + _VALUE_SIZE
    widest = 0.62 * _VALUE_SIZE * len(_WIDEST_VALUE)
    boxes = {pid: (s.x_min, s.y_min, s.x_max, s.y_max) for pid, s in shapes.items()}
    labels: dict[str, _Label] = {}
    for pid, pop in network.populations.items():
        shape = shapes[pid]
        cx = (shape.x_min + shape.x_max) / 2
        cy = (shape.y_min + shape.y_max) / 2
        block_w = max(0.70 * _NAME_SIZE * len(pop.name), 0.62 * _VALUE_SIZE * 8)
        candidates = [
            ("middle", cx, cx - block_w / 2, shape.y_max + 14.0),
            ("middle", cx, cx - block_w / 2, shape.y_min - 14.0 - block_h),
            ("start", shape.x_max + 18.0, shape.x_max + 18.0, cy - block_h / 2),
            ("end", shape.x_min - 18.0, shape.x_min - 18.0 - block_w, cy - block_h / 2),
        ]
        _, _, left, below = candidates[0]
        under = (left - 10.0, below - 10.0, left + block_w + 10.0, below + block_h + 10.0)
        if pid in frame_of and leaving and _points_in(under, leaving.get(pid, ())):
            east, west = cx + _BESIDE_LINE, cx - _BESIDE_LINE
            candidates += [("start", east, east, below), ("end", west, west - widest, below)]
        best: tuple[float, _Label] | None = None
        for rank, (anchor, x, left, top) in enumerate(candidates):
            beside = rank >= _USUAL_PLACES
            room = widest if beside else block_w
            box = (left - 10.0, top - 10.0, left + room + 10.0, top + block_h + 10.0)
            cost = float(_points_in(box, obstacles))
            if box[0] < 10 or box[2] > width - 10:
                cost += 1000.0
            frame = frame_of.get(pid)
            if not frame and (box[1] < header or box[3] > height - _FOOTER_HEIGHT):
                cost += 1000.0
            if frame and not (
                frame.left <= left
                and left + room <= frame.left + frame.width
                and frame.top <= top
                and top + block_h <= frame.top + frame.height
            ):
                cost += 1000.0
            for other, (x0, y0, x1, y1) in boxes.items():
                if other != pid and box[0] < x1 and box[2] > x0 and box[1] < y1 and box[3] > y0:
                    cost += 1000.0
            if beside and cost > 0:
                continue
            cost += 0.01 * rank
            if best is None or cost < best[0]:
                best = (cost, _Label(x, top + 0.80 * _NAME_SIZE, anchor, above=rank == 1))
        assert best is not None
        labels[pid] = best[1]
    return labels


def _epoch_bar(
    epochs: Sequence[Epoch], duration_ms: float, t_ms: float | None, width: int, height: int
) -> list[str]:
    theme = notation.THEME
    left, right, top, bar_h = 120.0, width - 120.0, height - 158.0, 30.0
    scale = (right - left) / duration_ms
    # Outlined, not filled: the time that belongs to no epoch must not look like one.
    out = [
        f'<rect x="{left + 1:.2f}" y="{top + 1:.2f}" width="{right - left - 2:.2f}" '
        f'height="{bar_h - 2:.2f}" fill="{theme["background"]}" stroke="{theme["panel_alt"]}" '
        'stroke-width="2"/>'
    ]
    for i, epoch in enumerate(epochs):
        x0, x1 = left + epoch.start_ms * scale, left + epoch.end_ms * scale
        fill = theme["panel_alt"] if i % 2 else theme["panel"]
        out.append(
            f'<rect x="{x0:.2f}" y="{top:.2f}" width="{x1 - x0:.2f}" height="{bar_h:.2f}" '
            f'fill="{fill}"/>'
        )
        out.append(notation.text((x0 + x1) / 2, top + bar_h + 32, epoch.name, 22, anchor="middle"))
    if t_ms is not None:
        x = left + min(max(t_ms, 0.0), duration_ms) * scale
        out.append(
            f'<path d="M{x:.2f} {top - 10:.2f}L{x:.2f} {top + bar_h + 10:.2f}" '
            f'stroke="{theme["stroke"]}" stroke-width="4"/>'
        )
        # Rounded down: just before a stimulus, the clock must not name its onset.
        clock = f"t = {int(t_ms + 1e-6)} ms"
        out.append(notation.text(right, top - 18, clock, 22, fill=theme["muted"], anchor="end"))
    return out


@dataclass(frozen=True)
class Series:
    """One curve of a panel: a name and one value per position on the x axis.

    Curves are told apart by the width and the grey level of their line, not
    by a hue: colours already carry the sign of a projection in the notation.
    """

    name: str
    values: Sequence[float]
    emphasis: bool = True


def series_panel(
    box: tuple[float, float, float, float],
    x_values: Sequence[float],
    series: Sequence[Series],
    *,
    upto: int | None = None,
    title: str = "",
    x_label: str = "",
    y_max: float = 1.0,
    percent: bool = True,
    marks: Sequence[tuple[float, str]] = (),
    show_values: bool = True,
    marks_at_top: bool = False,
    mark_halo: bool = False,
    marks_below: bool = False,
) -> list[str]:
    """Curves over a shared x axis, drawn up to position ``upto`` (included).

    ``box`` is ``(left, top, width, height)`` of the plotting area; the title
    and the names of the curves are written above it, the ticks below and on
    its left. The y axis runs from 0 to ``y_max``. With ``upto`` the curves
    stop there, a cursor is drawn, and the value of each curve at that
    position is written next to its name; a mark is drawn once it is reached.
    The values are joined by straight segments: nothing is measured between
    two positions. Without ``show_values`` the names of the curves are written
    alone, for a panel whose last position is not the one of interest. The
    labels of several marks are written one above the other, at the bottom of
    the panel or, with ``marks_at_top``, under its upper edge. With
    ``mark_halo`` they are written after all the lines of the marks, on a halo
    of the background colour, so that the line of another mark does not cross
    them; the curves are still drawn over them, a label never hides a value.
    With ``marks_below`` the labels are written together under the axis, on
    the left, and nothing is written inside the panel: for a small panel whose
    curves would cross them. The labels must then say where their mark is.
    """
    theme = notation.THEME
    left, top, width, height = box
    if len(x_values) == 0 or not y_max > 0:
        raise ValueError("a panel needs at least one position and y_max > 0")
    x_first, x_last = float(x_values[0]), float(x_values[-1])
    x_span = (x_last - x_first) or 1.0
    last = len(x_values) - 1 if upto is None else min(max(upto, 0), len(x_values) - 1)

    def px(x: float) -> float:
        return left + (x - x_first) / x_span * width

    def py(y: float) -> float:
        return top + height - min(max(y, 0.0), y_max) / y_max * height

    def shown(value: float) -> str:
        return f"{100.0 * value:.1f} %" if percent else f"{value:.1f}"

    out = [
        f'<rect x="{left:.2f}" y="{top:.2f}" width="{width:.2f}" height="{height:.2f}" '
        f'fill="{theme["background"]}" stroke="{theme["panel_alt"]}" stroke-width="2"/>'
    ]
    for k in range(5):
        y = y_max * k / 4
        if 0 < k < 4:
            out.append(
                f'<path d="M{left:.2f} {py(y):.2f}L{left + width:.2f} {py(y):.2f}" '
                f'stroke="{theme["panel"]}" stroke-width="2"/>'
            )
        # ``g``, not a fixed number of decimals: a panel that stops at 2 % has ticks at 0.5 %.
        label = f"{round(100.0 * y, 6):g} %" if percent else f"{y:g}"
        out.append(
            notation.text(left - 14, py(y) + 7, label, 20, fill=theme["muted"], anchor="end")
        )
    # The first position, then round values: at most six ticks.
    step = next(
        s
        for power in range(-3, 12)
        for s in (10.0**power, 2 * 10.0**power, 5 * 10.0**power)
        if x_span / s <= 5
    )
    ticks = [x_first]
    k = math.floor(x_first / step) + 1
    while k * step <= x_last + 1e-9:
        if k * step - x_first > 0.3 * step:
            ticks.append(k * step)
        k += 1
    for x in ticks:
        out.append(
            f'<path d="M{px(x):.2f} {top + height:.2f}L{px(x):.2f} {top + height + 8:.2f}" '
            f'stroke="{theme["muted"]}" stroke-width="2"/>'
        )
        out.append(
            notation.text(
                px(x), top + height + 32, f"{x:g}", 20, fill=theme["muted"], anchor="middle"
            )
        )
    if x_label:
        out.append(
            notation.text(
                left + width, top + height + 60, x_label, 20, fill=theme["muted"], anchor="end"
            )
        )
    if title:
        out.append(notation.text(left, top - 54, title, 24, weight="bold"))
    n_drawn_marks = 0
    late_labels: list[str] = []
    below: list[str] = []
    for x, label in marks:
        if x > float(x_values[last]):
            continue
        out.append(
            f'<path d="M{px(x):.2f} {top:.2f}L{px(x):.2f} {top + height:.2f}" '
            f'stroke="{theme["muted"]}" stroke-width="2"/>'
        )
        anchor = "end" if px(x) > left + width / 2 else "start"
        offset = -8.0 if anchor == "end" else 8.0
        label_y = (
            top + 26 + 26 * n_drawn_marks
            if marks_at_top
            else top + height - 12 - 26 * n_drawn_marks
        )
        written = notation.text(
            px(x) + offset, label_y, label, 20, fill=theme["muted"], anchor=anchor
        )
        if marks_below:
            below.append(label)
        elif mark_halo:
            halo = f'<text stroke="{theme["background"]}" stroke-width="7" stroke-linejoin="round" '
            late_labels += [written.replace("<text ", halo, 1), written]
        else:
            out.append(written)
        n_drawn_marks += 1
    out += late_labels
    if below:
        out.append(
            notation.text(left, top + height + 60, " - ".join(below), 20, fill=theme["muted"])
        )
    legend_x = left
    for curve in series:
        if len(curve.values) != len(x_values):
            raise ValueError(
                f"curve '{curve.name}' has {len(curve.values)} values for {len(x_values)} positions"
            )
        colour = theme["stroke"] if curve.emphasis else theme["generic"]
        stroke_width = 5.0 if curve.emphasis else 3.0
        points = " ".join(
            f"{px(float(x_values[i])):.2f},{py(float(curve.values[i])):.2f}"
            for i in range(last + 1)
        )
        if last == 0:
            x0, y0 = px(float(x_values[0])), py(float(curve.values[0]))
            out.append(
                f'<circle cx="{x0:.2f}" cy="{y0:.2f}" r="{stroke_width:.2f}" fill="{colour}"/>'
            )
        else:
            out.append(
                f'<polyline points="{points}" fill="none" stroke="{colour}" '
                f'stroke-width="{stroke_width:.2f}" stroke-linejoin="round"/>'
            )
        out.append(
            f'<path d="M{legend_x:.2f} {top - 24:.2f}L{legend_x + 44:.2f} {top - 24:.2f}" '
            f'stroke="{colour}" stroke-width="{stroke_width:.2f}"/>'
        )
        label = curve.name
        if show_values:
            label = f"{curve.name}: {shown(float(curve.values[last]))}"
        out.append(notation.text(legend_x + 54, top - 17, label, 20))
        # Room for the widest value, so that the names do not move between frames.
        legend_x += 54 + 0.62 * 20 * (len(curve.name) + (10 if show_values else 1)) + 30
    if upto is not None:
        x = px(float(x_values[last]))
        out.append(
            f'<path d="M{x:.2f} {top:.2f}L{x:.2f} {top + height:.2f}" '
            f'stroke="{theme["stroke"]}" stroke-width="2"/>'
        )
    return out


def diagram_svg(
    network: Network,
    positions: Positions,
    *,
    state: FrameState | None = None,
    epochs: Sequence[Epoch] = (),
    duration_ms: float | None = None,
    title: str = "",
    subtitle: str = "",
    footer: str = "",
    size: tuple[int, int] = (1920, 1080),
    radius: float | None = None,
    extra: Sequence[str] = (),
    frames: Sequence[RegionFrame] = (),
    only: Collection[tuple[str, str]] | None = None,
    named: Collection[tuple[str, str]] | None = None,
) -> str:
    """SVG of the network; with ``state``, of the network at that instant.

    Without ``state`` the diagram is static: nodes are empty and edges have a
    constant width. The annotations of a projection (``concept`` above the
    edge, ``parameterization`` below) are written in both cases. With it, the
    fill level of a node is its normalised firing rate, the width of an edge
    and the speed of its beads follow its drive.
    ``extra`` holds SVG elements drawn over the diagram, such as the panels of
    :func:`series_panel`; the caller keeps the nodes clear of them.
    ``frames`` are the regions of the ``anatomy`` layout, drawn under everything.
    With ``only``, the projections whose key is not in it are left out, and nothing
    else moves: the curves and the labels are placed as if every projection of
    ``network`` were drawn.
    ``named`` holds the keys of the projections drawn as named entries: a short
    line on the target, with the name of the source at its free end. When it is
    given, even empty, the lines inside a region are straight and the self-loops
    compact, which leaves the room the entries need.
    """
    width, height = size
    theme = notation.THEME
    if radius is None:
        radius = _auto_radius(positions, frames, named is not None)
    defs, body = _network_elements(
        network, positions, state, radius, size, "nv-clip", frames, only=only, named=named
    )
    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<defs>",
        notation.marker_defs(),
        *defs,
        "</defs>",
        f'<rect width="{width}" height="{height}" fill="{theme["background"]}"/>',
    ]
    if title:
        out.append(notation.text(80, 86, title, 40, weight="bold"))
    if subtitle:
        out.append(notation.text(80, 130, subtitle, 26, fill=theme["muted"]))
    out += body
    if epochs and duration_ms:
        out += _epoch_bar(epochs, duration_ms, state.t_ms if state else None, width, height)
    out += extra
    out += _footer_lines(footer, width, height)
    out.append("</svg>")
    return "".join(out)


def _value_text(state: FrameState, pid: str) -> str:
    """The rate of a node, with the half-width of its interval when the state has one."""
    value = f"{state.values_hz[pid]:.1f}"
    if pid in state.half_width_hz:
        value += f" \u00b1 {state.half_width_hz[pid]:.1f}"
    return f"{value} Hz"


def _value_lines(state: FrameState, pid: str, crowded: bool) -> list[str]:
    """The text under a node: one line, or the rate then its interval when there is no room."""
    if crowded and pid in state.half_width_hz:
        return [f"{state.values_hz[pid]:.1f}", f"\u00b1 {state.half_width_hz[pid]:.1f} Hz"]
    return [_value_text(state, pid)]


def _crowded_values(state: FrameState, labels: dict[str, _Label]) -> set[str]:
    """Nodes whose one-line value would run into the value of a neighbour on the same line.

    The width of a text is estimated from its length, the bundled font having
    no metrics here: 0.6 of the font size per character, which errs on the wide
    side for digits. A value with an interval is given the length of the
    longest one expected, whatever it reads now: the answer then depends on
    the positions only, and a label does not change shape during a video.
    """

    def width(pid: str) -> float:
        text = _WIDEST_VALUE if pid in state.half_width_hz else _value_text(state, pid)
        return 0.6 * _VALUE_SIZE * len(text)

    shown = [pid for pid in labels if pid in state.values_hz and labels[pid].anchor == "middle"]
    crowded: set[str] = set()
    for a, b in itertools.combinations(shown, 2):
        if abs(labels[a].baseline - labels[b].baseline) >= _VALUE_SIZE:
            continue
        if (width(a) + width(b)) / 2 + _VALUE_GAP > abs(labels[a].x - labels[b].x):
            crowded |= {a, b}
    return crowded


def _network_elements(
    network: Network,
    positions: Positions,
    state: FrameState | None,
    radius: float,
    size: tuple[int, int],
    clip_prefix: str,
    frames: Sequence[RegionFrame] = (),
    header: float = _HEADER_HEIGHT,
    only: Collection[tuple[str, str]] | None = None,
    named: Collection[tuple[str, str]] | None = None,
) -> tuple[list[str], list[str]]:
    """Edges, annotations, nodes and labels of one network, and the clip paths they need.

    The geometry is always that of all the projections of ``network``; ``only``
    names the ones that are drawn.

    ``clip_prefix`` keeps the clip paths of two networks drawn in one picture apart.
    """
    theme = notation.THEME
    if named is not None:
        positions = _centred(positions, frames)
    shapes = {
        pid: notation.node_shape(pop.kind, *positions[pid], radius)
        for pid, pop in network.populations.items()
    }
    defs = [
        f'<clipPath id="{clip_prefix}-{i}"><path d="{shapes[pid].d}"/></clipPath>'
        for i, pid in enumerate(network.populations)
    ]
    out: list[str] = []
    obstacles: list[Point] = []
    region_names: list[str] = []
    in_frame = {pid for frame in frames for pid in frame.members}
    for frame in frames:
        background, name = notation.region_svg(
            frame.left, frame.top, frame.width, frame.height, frame.name
        )
        out.append(background)
        region_names.append(name)
        # The room of the name, kept free of labels.
        reach = 0.62 * notation.REGION_SIZE * len(frame.name)
        obstacles += [
            (frame.left + 16.0 + reach * k / 4, frame.top + notation.REGION_SIZE) for k in range(5)
        ]

    # Geometry of every edge, computed before anything is drawn.
    curves: dict[tuple[str, str], list[Point]] = {}
    plain = [p for p in network.projections if p.nature != "modulatory"]
    keys = {proj.key for proj in plain}
    loop_sides = _frame_loop_sides(frames, positions, radius)
    entries = (
        _named_entries(network, positions, shapes, radius, frames, named)
        if named is not None
        else {}
    )
    for proj in plain:
        if proj.key in entries:
            curves[proj.key] = list(entries[proj.key].points)
            continue
        if named is not None:
            reciprocal = (proj.target, proj.source) in keys
            tidy = _tidy_points(proj, positions, shapes, radius, frames, reciprocal)
            if tidy is not None:
                curves[proj.key] = tidy
                continue
        # Between frames a lone projection may bend either way, the shorter detour
        # first; the two of a reciprocal pair keep to their own side.
        either_way = bool(frames) and (proj.target, proj.source) not in keys
        # Inside a frame the curve stays flatter, to remain in it.
        inside = any({proj.source, proj.target} <= set(frame.members) for frame in frames)
        tries = (0.10, *_BOWS) if inside else _BOWS
        curves[proj.key] = _edge_points(
            proj,
            positions,
            shapes,
            radius,
            loop_side=loop_sides.get(proj.source),
            bows=[b for bow in tries for b in (bow, -bow)] if either_way else tries,
        )
    modulators: list[tuple[Projection, Point, Point]] = []
    for proj in network.projections:
        if proj.nature != "modulatory" or proj.modulates is None:
            continue
        src = positions[proj.source]
        target = _bezier(curves[tuple(proj.modulates)], 0.5)
        start = _towards(src, target, shapes[proj.source].boundary(src, target) + _START_GAP)
        end = _towards(target, src, notation.MARKER_LENGTH + 4.0)
        modulators.append((proj, start, end))

    leaving: dict[str, list[Point]] = {}
    region_of = {pid: frame.name for frame in frames for pid in frame.members}
    for proj in plain:
        pts = curves[proj.key]
        samples = [_bezier(pts, k / 24) for k in range(25)]
        obstacles += samples
        if region_of.get(proj.source) != region_of.get(proj.target):
            for pid in proj.key:
                leaving.setdefault(pid, []).extend(samples)
        tip = _towards(pts[-1], positions[proj.target], notation.MARKER_LENGTH)
        obstacles.append(tip)
        if frames:
            # The tip carries the sign of the projection: writing over it costs
            # more than crossing a line.
            obstacles += [tip, _towards(pts[-1], tip, notation.MARKER_LENGTH / 2)] * 10
    for _, start, end in modulators:
        obstacles += [
            (start[0] + (end[0] - start[0]) * k / 24, start[1] + (end[1] - start[1]) * k / 24)
            for k in range(25)
        ]
    annotations: list[str] = []
    straight = {proj.key: [start, end] for proj, start, end in modulators}
    for proj in network.projections:
        points = straight[proj.key] if proj.nature == "modulatory" else curves[proj.key]
        # A loop and the two edges of a reciprocal pair have no room on their
        # inner side: both annotations go outside, away from the chord.
        outward: Point | None = None
        if proj.nature != "modulatory" and (
            proj.source == proj.target or (proj.target, proj.source) in curves
        ):
            src, tgt = positions[proj.source], positions[proj.target]
            mid = _bezier(points, 0.5)
            outward = (mid[0] - (src[0] + tgt[0]) / 2, mid[1] - (src[1] + tgt[1]) / 2)
        elements, covered = annotation_svg(
            points, proj.concept, proj.parameterization, outward=outward
        )
        if only is None or proj.key in only:
            annotations += elements
        obstacles += covered
    for key, entry in entries.items():
        # The name of the source of an entry: no label goes over it.
        reach = 0.62 * _ENTRY_SIZE * len(network.populations[key[0]].name)
        way = 1.0 if entry.anchor == "start" else -1.0
        obstacles += [
            (entry.name_at[0] + way * reach * k / 4, entry.name_at[1] - 0.36 * _ENTRY_SIZE)
            for k in range(5)
        ] * 10
    labels = _place_labels(network, shapes, obstacles, size, frames, header, leaving)
    if named is not None:
        # Beside the node, past its self-loop and between its entries: under it is
        # where a third entry runs.
        block = _NAME_SIZE + 10.0 + _VALUE_SIZE
        for pid, sides in _entry_sides(frames).items():
            if sides:
                cx, cy = positions[pid]
                labels[pid] = _Label(
                    cx + sides[0] * (_LOOP_FAR * radius + 16.0),
                    cy - block / 2 + 0.80 * _NAME_SIZE,
                    "start" if sides[0] > 0 else "end",
                )

    for proj in plain:
        if only is not None and proj.key not in only:
            continue
        level = state.drive_levels.get(proj.key, 0.0) if state else 0.0
        stroke_width = 3.0 + 7.0 * level if state else 4.0
        dash = ' stroke-dasharray="14 10"' if proj.rule == "probabilistic" else ""
        out.append(
            f'<path d="{_path(curves[proj.key])}" fill="none" '
            f'stroke="{notation.edge_colour(proj.sign, proj.nature)}" '
            f'stroke-width="{stroke_width:.2f}"{dash} '
            f'marker-end="url(#{notation.marker_id(proj.sign, proj.nature)})"/>'
        )
        if state and proj.key in state.bead_phase:
            colour = theme.get(proj.sign, theme["generic"])
            # One bead on the short line of a named entry: four would hide it.
            beads = 1 if proj.key in entries else _BEADS
            for i in range(beads):
                t = (i / beads + state.bead_phase[proj.key]) % 1.0
                x, y = _bezier(curves[proj.key], 0.04 + 0.92 * t)
                out.append(
                    f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{5.0 + 6.0 * level:.2f}" '
                    f'fill="{colour}" fill-opacity="{0.30 + 0.70 * level:.2f}"/>'
                )

    # A modulatory projection ends on the middle of the projection it scales.
    for proj, start, end in modulators:
        if only is not None and proj.key not in only:
            continue
        out.append(
            f'<path d="M{start[0]:.2f} {start[1]:.2f}L{end[0]:.2f} {end[1]:.2f}" fill="none" '
            f'stroke="{notation.edge_colour(proj.sign, proj.nature)}" stroke-width="4" '
            f'marker-end="url(#{notation.marker_id(proj.sign, proj.nature)})"/>'
        )

    out += annotations + region_names
    for key, entry in entries.items():
        if only is not None and key not in only:
            continue
        source = network.populations[key[0]]
        name = notation.text(
            *entry.name_at,
            source.name,
            _ENTRY_SIZE,
            weight="bold",
            fill=notation.fill_colour(source.kind),
            anchor=entry.anchor,
        )
        out += [notation.halo(name, theme["region"]), name]

    crowded = _crowded_values(state, labels) if state else set()
    halos: list[str] = []
    nodes: list[str] = []
    for i, (pid, pop) in enumerate(network.populations.items()):
        shape = shapes[pid]
        if state and pid in state.levels:
            level = min(max(state.levels[pid], 0.0), 1.0)
            top = shape.y_max - level * (shape.y_max - shape.y_min)
            nodes.append(
                f'<rect x="{shape.x_min - 4:.2f}" y="{top:.2f}" '
                f'width="{shape.x_max - shape.x_min + 8:.2f}" '
                f'height="{shape.y_max - top:.2f}" fill="{notation.fill_colour(pop.kind)}" '
                f'fill-opacity="0.38" clip-path="url(#{clip_prefix}-{i})"/>'
            )
        nodes.append(
            f'<path d="{shape.d}" fill="none" stroke="{theme["stroke"]}" '
            f'stroke-width="{notation.frame_width(pop.is_population):.2f}" '
            f'stroke-linejoin="round"/>'
        )
        label = labels[pid]
        has_value = bool(state and pid in state.values_hz)
        # A name alone above its node sits next to it, not one line higher.
        baseline = label.baseline + (0.0 if has_value or not label.above else 10.0 + _VALUE_SIZE)
        texts = [
            notation.text(
                label.x, baseline, pop.name, _NAME_SIZE, weight="bold", anchor=label.anchor
            )
        ]
        if has_value and state:
            for row, line in enumerate(_value_lines(state, pid, pid in crowded)):
                texts.append(
                    notation.text(
                        label.x,
                        label.baseline + 10.0 + _VALUE_SIZE + row * (_VALUE_SIZE + 6.0),
                        line,
                        _VALUE_SIZE,
                        fill=theme["muted"],
                        anchor=label.anchor,
                    )
                )
        if pid in in_frame:
            halos += [notation.halo(item, theme["region"]) for item in texts]
        nodes += texts

    if halos:
        out += halos
        # A halo hides a piece of a line, never a tip: the tips are drawn again over it.
        ends = [(proj, *curves[proj.key][-2:]) for proj in plain] + modulators
        for proj, start, end in ends:
            if only is not None and proj.key not in only:
                continue
            before = _towards(end, start, 1.0)
            out.append(
                f'<path d="M{before[0]:.2f} {before[1]:.2f}L{end[0]:.2f} {end[1]:.2f}" '
                f'fill="none" stroke="{notation.edge_colour(proj.sign, proj.nature)}" '
                f'stroke-width="1" '
                f'marker-end="url(#{notation.marker_id(proj.sign, proj.nature)})"/>'
            )
    return defs, out + nodes


def conditions_svg(
    network: Network,
    panels: Sequence[tuple[str, str, Positions, FrameState | None]],
    *,
    epochs: Sequence[Epoch] = (),
    duration_ms: float | None = None,
    title: str = "",
    subtitle: str = "",
    footer: str = "",
    size: tuple[int, int] = (1920, 1080),
    radius: float | None = None,
    networks: Sequence[Network] | None = None,
    notes: Sequence[Sequence[str]] | None = None,
    frames: Sequence[Sequence[RegionFrame]] | None = None,
) -> str:
    """The same network once per condition, side by side, at the same instant.

    Each panel is ``(heading, subheading, positions, state)``; the positions
    are already those of the panel on the whole canvas. All panels use one node
    size, and the caller scales their states on one scale: a fuller node or a
    thicker edge in one panel then means a higher value than in the other.
    The epoch bar is drawn once: the panels share their clock. ``networks``
    gives the network of each panel when a condition changes its projections,
    and ``notes`` the lines that say so under the heading of each panel.
    ``frames`` gives the regions of each panel, for the ``anatomy`` layout.
    """
    width, height = size
    theme = notation.THEME
    if not panels:
        raise ValueError("conditions_svg needs at least one panel")
    if radius is None:
        radius = min(
            _auto_radius(positions, frames[k] if frames else ())
            for k, (_, _, positions, _) in enumerate(panels)
        )
    defs: list[str] = []
    body: list[str] = []
    edges: list[float] = []
    header = _HEADER_HEIGHT
    if frames:
        # Devices may stand right under the headings: their labels stay below them.
        header += 86.0 + 26.0 * max(map(len, notes or [()]))
    for k, (heading, subheading, positions, state) in enumerate(panels):
        panel_defs, panel_body = _network_elements(
            networks[k] if networks else network,
            positions,
            state,
            radius,
            size,
            f"nv-clip-{k}",
            frames[k] if frames else (),
            header,
        )
        defs += panel_defs
        xs = [x for x, _ in positions.values()]
        centre = (min(xs) + max(xs)) / 2
        edges.append(centre)
        body.append(
            notation.text(centre, _HEADER_HEIGHT + 44, heading, 30, weight="bold", anchor="middle")
        )
        if subheading:
            body.append(
                notation.text(
                    centre,
                    _HEADER_HEIGHT + 78,
                    subheading,
                    22,
                    fill=theme["muted"],
                    anchor="middle",
                )
            )
        for row, line in enumerate(notes[k] if notes else ()):
            body.append(
                notation.text(centre, _HEADER_HEIGHT + 108 + 26 * row, line, 20, anchor="middle")
            )
        body += panel_body
    # A thin line half-way between two neighbouring panels.
    for left, right in itertools.pairwise(edges):
        x = (left + right) / 2
        y0, y1 = _HEADER_HEIGHT + 10.0, height - _FOOTER_HEIGHT - 10.0
        body.append(
            f'<path d="M{x:.2f} {y0:.2f}L{x:.2f} {y1:.2f}" '
            f'stroke="{theme["panel_alt"]}" stroke-width="2"/>'
        )
    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<defs>",
        notation.marker_defs(),
        *defs,
        "</defs>",
        f'<rect width="{width}" height="{height}" fill="{theme["background"]}"/>',
    ]
    if title:
        out.append(notation.text(80, 86, title, 40, weight="bold"))
    if subtitle:
        out.append(notation.text(80, 130, subtitle, 26, fill=theme["muted"]))
    out += body
    first_state = panels[0][3]
    if epochs and duration_ms:
        out += _epoch_bar(
            epochs, duration_ms, first_state.t_ms if first_state else None, width, height
        )
    out += _footer_lines(footer, width, height)
    out.append("</svg>")
    return "".join(out)
