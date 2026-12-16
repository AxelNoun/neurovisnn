"""Placement of the populations on the canvas.

Three layouts. ``flow`` arranges the populations in columns, from the inputs to
the outputs. ``motif`` gives a column to each local loop, the excitatory
population above its inhibitory partners. ``anatomy`` stacks the declared
regions, each in a frame.

Method of ``flow``: populations that feed back into each other (a strongly connected
component of the graph) share one column, stacked vertically, so that loops
read vertically and the feed-forward path reads from left to right. The columns
are then ordered by a longest-path layering of the resulting acyclic graph,
the first step of the layered method of Sugiyama, Tagawa and Toda (1981).
Crossing reduction is not implemented yet. A network that is recurrent as a
whole therefore ends up in a single column; ``motif`` spreads such a network
over one column per excitatory population that has an inhibitory partner.

Method of ``motif``: see :func:`motif_groups` for the pairing rule. It reads the
structure only (kinds, regions, projections), never the activity, so the
grouping cannot depend on a result.

Method of ``anatomy``: see :func:`anatomy_frames`. The regions are stacked in the
order in which they are first declared. The model holds no coordinates, so the
picture shows an order, never a depth or a distance.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from neurovisnn.core.model import ModelError, Network, Projection

__all__ = [
    "FRAMES",
    "LABEL_ROOM",
    "LAYOUTS",
    "LOWEST_FRAME",
    "SMALLEST_RADIUS",
    "Positions",
    "RegionFrame",
    "anatomy_frames",
    "anatomy_layout",
    "between_loops",
    "flow_layers",
    "flow_layout",
    "motif_columns",
    "motif_groups",
    "motif_layout",
]

Positions = dict[str, tuple[float, float]]


def _components(ids: list[str], successors: dict[str, list[str]]) -> dict[str, int]:
    """Strongly connected components (Tarjan), numbered in a stable order."""
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    component: dict[str, int] = {}
    counter = [0, 0]  # next index, next component number

    def visit(node: str) -> None:
        index[node] = low[node] = counter[0]
        counter[0] += 1
        stack.append(node)
        on_stack.add(node)
        for nxt in successors[node]:
            if nxt not in index:
                visit(nxt)
                low[node] = min(low[node], low[nxt])
            elif nxt in on_stack:
                low[node] = min(low[node], index[nxt])
        if low[node] == index[node]:
            while True:
                member = stack.pop()
                on_stack.discard(member)
                component[member] = counter[1]
                if member == node:
                    break
            counter[1] += 1

    for pid in ids:
        if pid not in index:
            visit(pid)
    return component


def flow_layers(network: Network) -> list[list[str]]:
    """Group population ids into columns, inputs first.

    Recording devices always go to a last column of their own. Within a column,
    populations keep the order in which they were declared.
    """
    ids = list(network.populations)
    successors: dict[str, list[str]] = {pid: [] for pid in ids}
    for proj in network.projections:
        if (
            proj.source != proj.target
            and proj.nature != "modulatory"
            and proj.target not in successors[proj.source]
        ):
            successors[proj.source].append(proj.target)

    component = _components(ids, successors)
    comp_successors: dict[int, set[int]] = {c: set() for c in set(component.values())}
    for src, targets in successors.items():
        for tgt in targets:
            if component[src] != component[tgt]:
                comp_successors[component[src]].add(component[tgt])

    # Longest-path layering of the acyclic graph of components.
    layer_of: dict[int, int] = {}

    def depth(comp: int) -> int:
        if comp not in layer_of:
            preds = [c for c, nxt in comp_successors.items() if comp in nxt]
            layer_of[comp] = 1 + max((depth(p) for p in preds), default=-1)
        return layer_of[comp]

    layer = {pid: depth(component[pid]) for pid in ids}

    kinds = {pid: network.populations[pid].kind for pid in ids}
    recorders = [p for p in ids if kinds[p] == "recorder"]
    others = [p for p in ids if kinds[p] != "recorder"]
    if recorders and others:
        last = max(layer[p] for p in others) + 1
        for pid in recorders:
            layer[pid] = last

    columns: dict[int, list[str]] = {}
    for pid in ids:
        columns.setdefault(layer[pid], []).append(pid)
    return [columns[k] for k in sorted(columns)]


def flow_layout(
    network: Network,
    width: float,
    height: float,
    margin: float = 220.0,
    *,
    top: float = 150.0,
    bottom: float = 190.0,
) -> Positions:
    """Coordinates of each population for the ``flow`` layout.

    ``top`` and ``bottom`` keep the nodes clear of the title and of the epoch
    bar; they are scaled down on a canvas smaller than 1080 pixels.
    """
    return _in_columns(flow_layers(network), width, height, margin, top, bottom)


def _in_columns(
    columns: list[list[str]],
    width: float,
    height: float,
    margin: float,
    top: float,
    bottom: float,
) -> Positions:
    """Evenly spaced columns, each with its members evenly spaced from top to bottom."""
    scale = min(1.0, height / 1080.0)
    top, bottom = top * scale, bottom * scale
    positions: Positions = {}
    n_cols = len(columns)
    for col, members in enumerate(columns):
        x = width / 2 if n_cols == 1 else margin + col * (width - 2 * margin) / (n_cols - 1)
        for row, pid in enumerate(members):
            y = top + (height - top - bottom) * (row + 1) / (len(members) + 1)
            positions[pid] = (x, y)
    return positions


def motif_groups(network: Network) -> list[list[str]]:
    """Local loops: each excitatory population followed by its inhibitory partners.

    An inhibitory population is a partner of an excitatory one when they project
    to each other (modulatory projections do not count). With several
    candidates, the first rule that separates them decides: the same declared
    ``region``, then the fewest partners so far, then the order of declaration.
    Declare the regions when the pairing matters. A population without a partner
    is a group of its own. Groups follow the order of declaration.
    """
    pops = network.populations
    linked = {p.key for p in network.projections if p.nature != "modulatory"}
    partners: dict[str, list[str]] = {
        pid: [] for pid, pop in pops.items() if pop.kind == "excitatory"
    }
    paired: set[str] = set()
    for pid, pop in pops.items():
        if pop.kind != "inhibitory":
            continue
        candidates = [e for e in partners if (e, pid) in linked and (pid, e) in linked]
        if not candidates:
            continue

        def rank(e: str, region: str | None = pop.region) -> tuple[bool, int]:
            return (region is None or pops[e].region != region, len(partners[e]))

        # min keeps the first of equals: the order of declaration.
        partners[min(candidates, key=rank)].append(pid)
        paired.add(pid)
    return [[pid, *partners.get(pid, [])] for pid in pops if pid not in paired]


def between_loops(network: Network) -> list[Projection]:
    """Projections that join two different local loops of :func:`motif_groups`.

    A local loop is a group of several populations. A projection from or to a
    population without a partner (an input, a recorder) is not in the list. A
    modulatory projection follows the projection it acts on.
    """
    loop_of = {pid: group[0] for group in motif_groups(network) if len(group) > 1 for pid in group}

    def crosses(source: str, target: str) -> bool:
        return source in loop_of and target in loop_of and loop_of[source] != loop_of[target]

    return [
        proj
        for proj in network.projections
        if crosses(*(proj.modulates if proj.nature == "modulatory" else proj.key))
    ]


def motif_columns(network: Network) -> list[list[str]]:
    """Columns of the ``motif`` layout, inputs first.

    The groups of :func:`motif_groups` are ordered as ``flow`` orders
    populations. A group of several populations has a column to itself;
    populations without a partner that fall at the same depth share one.
    """
    groups = {group[0]: group for group in motif_groups(network)}
    head = {pid: first for first, group in groups.items() for pid in group}
    between = dict.fromkeys(
        (head[p.source], head[p.target])
        for p in network.projections
        if p.nature != "modulatory" and head[p.source] != head[p.target]
    )
    reduced = Network(
        {first: network.populations[first] for first in groups},
        [Projection(source, target) for source, target in between],
        network.name,
    )
    columns: list[list[str]] = []
    for layer in flow_layers(reduced):
        alone = [first for first in layer if len(groups[first]) == 1]
        if alone:
            columns.append(alone)
        columns.extend(groups[first] for first in layer if len(groups[first]) > 1)
    return columns


def motif_layout(
    network: Network,
    width: float,
    height: float,
    margin: float = 300.0,
    *,
    top: float = 150.0,
    bottom: float = 190.0,
) -> Positions:
    """Coordinates of each population for the ``motif`` layout.

    The margin is wider than in ``flow``: the edges of a loop leave above and
    below the nodes, so the labels of the last column go to its right.
    """
    return _in_columns(motif_columns(network), width, height, margin, top, bottom)


@dataclass(frozen=True)
class RegionFrame:
    """The rectangle of a region and the populations it holds, from left to right."""

    name: str
    members: tuple[str, ...]
    left: float
    top: float
    width: float
    height: float

    def shifted(self, dx: float) -> RegionFrame:
        return replace(self, left=self.left + dx)


#: Kinds from left to right inside a region: excitation, then inhibition.
_KIND_ORDER = ("stimulator", "excitatory", "generic", "inhibitory", "recorder")
_FRAME_GAP = 14.0
#: Below this width of a cell, the devices go above the frames and not beside them.
_NARROW_CELL = 200.0
#: Height of the two lines of a label under its node, with the space above them.
LABEL_ROOM = 78.0
#: Smallest radius of a node in a frame: below it a fill level can no longer be read.
SMALLEST_RADIUS = 24.0
#: Height of a frame under which a label no longer fits under its node.
LOWEST_FRAME = LABEL_ROOM + 2 * SMALLEST_RADIUS


def _anatomy_parts(
    network: Network,
) -> tuple[dict[str, list[str]], list[str], list[str]]:
    """Members of each region, then the devices on the left and on the right of the frames."""
    regions: dict[str, list[str]] = {}
    left: list[str] = []
    right: list[str] = []
    problems: list[str] = []
    for pid, pop in network.populations.items():
        if pop.region:
            regions.setdefault(pop.region, []).append(pid)
        elif pop.kind == "stimulator":
            left.append(pid)
        elif pop.kind == "recorder":
            right.append(pid)
        else:
            problems.append(
                f"population '{pid}' has no region: set Population.region, or use the layout "
                "'flow' or 'motif'"
            )
    if not regions and not problems:
        problems.append("no population has a region")
    if problems:
        # Placed anywhere, such a population would seem to belong somewhere.
        raise ModelError(f"Network '{network.name}' in the layout 'anatomy'", problems)
    for members in regions.values():
        members.sort(key=lambda pid: _KIND_ORDER.index(network.populations[pid].kind))
    return regions, left, right


def _devices_beside(
    width: float, margin: float, widest: int, left: list[str], right: list[str]
) -> bool:
    return (width - 2 * margin) / (widest + bool(left) + bool(right)) >= _NARROW_CELL


def anatomy_frames(
    network: Network,
    width: float,
    height: float,
    margin: float = 80.0,
    *,
    top: float = 165.0,
    bottom: float = 205.0,
) -> list[RegionFrame]:
    """One frame per declared region, stacked in the order of declaration.

    Every frame has the same size, whatever the number of cells. Inside, the
    excitatory populations are on the left and the inhibitory ones on the
    right; two populations of one kind keep the order of declaration. Devices
    without a region stand outside: stimulators on the left, recorders on the
    right; on a narrow canvas (the panels of R3) they share a row above the
    frames, in the same order. A population of cells without a region is refused.
    """
    regions, left, right = _anatomy_parts(network)
    scale = min(1.0, height / 1080.0)
    top, bottom = top * scale, bottom * scale
    widest = max(len(members) for members in regions.values())
    beside = _devices_beside(width, margin, widest, left, right)
    cell = (width - 2 * margin) / (widest + (bool(left) + bool(right) if beside else 0))
    # Above and not under: the label of a node is under it, where an edge coming
    # from below would run through it.
    above = bool(left or right) and not beside
    pitch = (height - top - bottom + _FRAME_GAP) / (len(regions) + above)
    return [
        RegionFrame(
            name,
            tuple(members),
            margin + (cell if left and beside else 0.0),
            top + (row + above) * pitch,
            widest * cell,
            pitch - _FRAME_GAP,
        )
        for row, (name, members) in enumerate(regions.items())
    ]


def anatomy_layout(
    network: Network,
    width: float,
    height: float,
    margin: float = 80.0,
    *,
    top: float = 165.0,
    bottom: float = 205.0,
) -> Positions:
    """Coordinates of each population for the ``anatomy`` layout.

    ``margin`` is the room left outside the frames and the devices. The
    populations of a region are evenly spaced in its frame, above the middle
    of its height: the label goes under the node, inside the frame. In a frame
    too low for both, the node is in the middle and its label beside it.
    """
    frames = anatomy_frames(network, width, height, margin, top=top, bottom=bottom)
    _, left, right = _anatomy_parts(network)
    places: Positions = {}
    for frame in frames:
        under = LABEL_ROOM if frame.height >= LOWEST_FRAME else 0.0
        for k, pid in enumerate(frame.members):
            x = frame.left + frame.width * (k + 0.5) / len(frame.members)
            places[pid] = (x, frame.top + (frame.height - under) / 2)
    first, last = frames[0], frames[-1]
    widest = max(len(frame.members) for frame in frames)
    if not _devices_beside(width, margin, widest, left, right):
        devices = left + right
        y = first.top - _FRAME_GAP - first.height / 2
        for k, pid in enumerate(devices):
            places[pid] = (margin + (width - 2 * margin) * (k + 0.5) / len(devices), y)
        return {pid: places[pid] for pid in network.populations}
    band = last.top + last.height - first.top
    inner_right = first.left + first.width
    for devices, x in (
        (left, (margin + first.left) / 2),
        (right, (inner_right + width - margin) / 2),
    ):
        for row, pid in enumerate(devices):
            places[pid] = (x, first.top + band * (row + 1) / (len(devices) + 1))
    return {pid: places[pid] for pid in network.populations}


LAYOUTS: dict[str, Callable[..., Positions]] = {
    "flow": flow_layout,
    "motif": motif_layout,
    "anatomy": anatomy_layout,
}

#: Layouts that also draw frames; called with the arguments given to the layout.
FRAMES: dict[str, Callable[..., list[RegionFrame]]] = {"anatomy": anatomy_frames}
