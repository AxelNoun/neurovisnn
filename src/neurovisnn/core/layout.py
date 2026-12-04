"""Placement of the populations on the canvas.

Only the ``flow`` layout is implemented: populations are arranged in columns,
from the inputs to the outputs. Two more layouts are planned (``anatomy`` and
``motif``); see :mod:`neurovisnn.core.propose`.

Method: populations that feed back into each other (a strongly connected
component of the graph) share one column, stacked vertically, so that loops
read vertically and the feed-forward path reads from left to right. The columns
are then ordered by a longest-path layering of the resulting acyclic graph,
the first step of the layered method of Sugiyama, Tagawa and Toda (1981).
Crossing reduction is not implemented yet. A network that is recurrent as a
whole therefore ends up in a single column: use another layout for it once
one exists.
"""

from __future__ import annotations

from collections.abc import Callable

from neurovisnn.core.model import Network

__all__ = ["LAYOUTS", "Positions", "flow_layers", "flow_layout"]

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
    scale = min(1.0, height / 1080.0)
    top, bottom = top * scale, bottom * scale
    layers = flow_layers(network)
    positions: Positions = {}
    n_cols = len(layers)
    for col, members in enumerate(layers):
        x = width / 2 if n_cols == 1 else margin + col * (width - 2 * margin) / (n_cols - 1)
        for row, pid in enumerate(members):
            y = top + (height - top - bottom) * (row + 1) / (len(members) + 1)
            positions[pid] = (x, y)
    return positions


LAYOUTS: dict[str, Callable[..., Positions]] = {"flow": flow_layout}
