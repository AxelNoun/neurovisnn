"""NIR and NIRData adapter (experimental).

NIR (Pedersen et al. 2024, Nat Commun, doi:10.1038/s41467-024-52259-9) describes
a network as a graph of computational primitives. This adapter reads it as
populations and projections:

* neuron primitives (LIF, CubaLIF, IF, LI, CubaLI, I) become populations;
* ``Input`` becomes a stimulating device and ``Output`` a recording device;
* every other primitive (Linear, Affine, Conv, Flatten, Scale, pooling, Delay,
  Threshold) is a transform: a chain of transforms between two populations
  becomes one projection.

NIR does not say whether a population is excitatory or inhibitory. With
``refine_kinds=True`` a population whose weighted outgoing projections are all
positive is drawn as excitatory, and as inhibitory when they are all negative,
the convention NEST Desktop also uses for its diagrams.

A nested graph is inlined: its nodes are named ``<graph>.<node>``, the way
snnTorch names them when it exports a flat graph, and its own ``Input`` and
``Output`` nodes are crossed like wires instead of becoming devices.

Limits, on purpose and for now: every projection is additive and deterministic,
because NIR has no modulated or probabilistic connection; the sign of a
projection that crosses several weighted transforms is left generic; an edge to
or from a nested graph reaches all of its ``Input`` or ``Output`` nodes, because
a NIR edge does not name a port.

NIRData spikes are read on a time grid or as events. An event at time ``t``
goes to the time step ``floor(t / dt)``. Nothing is dropped silently: an event
outside the window ``[0, t_max)`` is left out and counted, several events of
one unit in one time step give one spike and the extra ones are counted, and
a warning gives both counts (see :func:`events_to_grid`).

Requires the optional dependency: ``pip install "neurovisnn[nir]"``.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from neurovisnn.core.errors import MissingExtra
from neurovisnn.core.model import Network, Population, Projection, Recording
from neurovisnn.core.vocab import PopulationKind, Sign

__all__ = [
    "EventCount",
    "EventsNotOnGrid",
    "events_to_grid",
    "from_nir",
    "load",
    "recording_from_nir_data",
]

# An event this close (in time steps) under a step boundary belongs to the next
# step: k * dt / dt is not always k in floating point, and NIR itself writes the
# time of a gridded spike as k * dt.
_STEP_TOLERANCE = 1e-9


def _nir() -> Any:
    try:
        import nir
    except ImportError as exc:
        raise MissingExtra("nir", "nir") from exc
    return nir


def _size(node: Any) -> int:
    for attr in ("output_type", "input_type"):
        shapes = getattr(node, attr, None)
        if isinstance(shapes, dict) and shapes:
            return int(np.prod(next(iter(shapes.values()))))
    raise ValueError(f"cannot infer the size of NIR node {type(node).__name__}")


def _summarise(weights: list[np.ndarray]) -> tuple[Sign, float | None]:
    """Sign and mean absolute weight of a chain of weighted transforms."""
    if len(weights) != 1:
        return "generic", None
    w = np.asarray(weights[0], dtype=float)
    mean_abs = float(np.mean(np.abs(w))) if w.size else None
    if w.size and (w >= 0).all() and (w > 0).any():
        return "excitatory", mean_abs
    if w.size and (w <= 0).all() and (w < 0).any():
        return "inhibitory", mean_abs
    return "generic", mean_abs


def _flatten(
    graph: Any, nir: Any, prefix: str = ""
) -> tuple[dict[str, Any], list[tuple[str, str]], set[str]]:
    """Nodes and edges of ``graph`` with every nested graph inlined.

    Also returns the names of the ``Input`` and ``Output`` nodes of the nested
    graphs: they are the ports of a block, not devices of the network.
    """
    nodes: dict[str, Any] = {}
    edges: list[tuple[str, str]] = []
    ports: set[str] = set()
    entries: dict[str, list[str]] = {}
    exits: dict[str, list[str]] = {}
    for node_name, node in graph.nodes.items():
        full = prefix + node_name
        if not isinstance(node, nir.NIRGraph):
            inner_nodes: dict[str, Any] = {full: node}
        else:
            inner_nodes, inner_edges, inner_ports = _flatten(node, nir, full + ".")
            edges.extend(inner_edges)
            ports |= inner_ports
            entries[full] = [
                f"{full}.{n}" for n, m in node.nodes.items() if isinstance(m, nir.Input)
            ]
            exits[full] = [
                f"{full}.{n}" for n, m in node.nodes.items() if isinstance(m, nir.Output)
            ]
            if not entries[full] or not exits[full]:
                raise ValueError(
                    f"nested graph '{full}' needs an Input and an Output node to be connected; "
                    "add them or remove the nested graph"
                )
            ports.update(entries[full], exits[full])
        clash = sorted(set(inner_nodes) & set(nodes))
        if clash:
            raise ValueError(
                f"node name '{clash[0]}' is used twice once nested graphs are inlined; "
                "rename one of the two nodes"
            )
        nodes.update(inner_nodes)
    for src, tgt in graph.edges:
        sources = exits.get(prefix + src, [prefix + src])
        targets = entries.get(prefix + tgt, [prefix + tgt])
        edges.extend((s, t) for s in sources for t in targets)
    return nodes, edges, ports


def from_nir(graph: Any, *, name: str = "nir-graph", refine_kinds: bool = True) -> Network:
    """Convert a ``nir.NIRGraph`` into a :class:`Network`."""
    nir = _nir()
    neuron_types = (nir.LIF, nir.CubaLIF, nir.IF, nir.LI, nir.CubaLI, nir.I)
    nodes, edges, ports = _flatten(graph, nir)

    def kind_of(node_name: str) -> PopulationKind | None:
        node = nodes[node_name]
        if node_name in ports:
            return None
        if isinstance(node, nir.Input):
            return "stimulator"
        if isinstance(node, nir.Output):
            return "recorder"
        return "generic" if isinstance(node, neuron_types) else None

    kinds = {n: kind_of(n) for n in nodes}
    pop_names = [n for n in nodes if kinds[n] is not None]
    successors: dict[str, list[str]] = {n: [] for n in nodes}
    for src, tgt in edges:
        successors[src].append(tgt)

    projections: dict[tuple[str, str], Projection] = {}
    for start in pop_names:
        # Walk through transforms until the next population is reached.
        stack: list[tuple[str, tuple[str, ...]]] = [(nxt, ()) for nxt in successors[start]]
        visited: set[tuple[str, tuple[str, ...]]] = set()
        while stack:
            current, chain = stack.pop()
            if (current, chain) in visited or current in chain:
                continue
            visited.add((current, chain))
            if kinds[current] is not None:
                weights = [
                    nodes[t].weight for t in chain if getattr(nodes[t], "weight", None) is not None
                ]
                sign, mean_abs = _summarise(weights)
                via = ", ".join(f"{t}:{type(nodes[t]).__name__}" for t in chain if t not in ports)
                key = (start, current)
                if key in projections:  # two parallel chains: keep one, drop the sign
                    sign, mean_abs = "generic", None
                    via = f"{projections[key].annotation}; {via}"
                projections[key] = Projection(
                    source=start, target=current, sign=sign, weight=mean_abs, annotation=via or None
                )
            else:
                stack.extend((nxt, (*chain, current)) for nxt in successors[current])

    final_kinds: dict[str, PopulationKind] = {n: kinds[n] for n in pop_names}  # type: ignore[misc]
    if refine_kinds:
        for pop in pop_names:
            if final_kinds[pop] != "generic":
                continue
            signs = {p.sign for p in projections.values() if p.source == pop and p.weight}
            if signs == {"excitatory"}:
                final_kinds[pop] = "excitatory"
            elif signs == {"inhibitory"}:
                final_kinds[pop] = "inhibitory"

    populations = [Population(id=n, size=_size(nodes[n]), kind=final_kinds[n]) for n in pop_names]
    return Network.build(populations, projections.values(), name=name)


def load(path: str | Path, *, refine_kinds: bool = True) -> Network:
    """Read a ``.nir`` file and convert it."""
    nir = _nir()
    graph = nir.read(str(path))
    return from_nir(graph, name=Path(path).stem, refine_kinds=refine_kinds)


class EventsNotOnGrid(UserWarning):
    """Some events could not be kept one by one when put on the time grid."""


@dataclass(frozen=True)
class EventCount:
    """What became of the events of one population on the time grid.

    ``n_events`` events were stored (padding excluded). ``n_outside_window`` of
    them fall before 0 or at or after ``t_max`` (an infinite time included) and
    are not in the grid. ``n_merged`` are in a cell that another event of the
    same unit already fills: the cell holds 1, not the number of events.
    """

    n_events: int
    n_outside_window: int
    n_merged: int

    @property
    def n_spikes(self) -> int:
        """Cells of the grid that hold a spike."""
        return self.n_events - self.n_outside_window - self.n_merged


def events_to_grid(
    events: Any, *, dt_ms: float, time_unit_ms: float
) -> tuple[np.ndarray, EventCount]:
    """Put the events of a ``nir.EventData`` on a time grid.

    Returns an array of 0 and 1 of shape ``(n_samples, n_steps, n_neurons)`` and
    the count of what did not fit. ``time_unit_ms`` is the length in
    milliseconds of one unit of the event times and of ``t_max`` (1000 when
    they are in seconds): NIR does not store the unit. The grid has
    ``floor(t_max / dt)`` steps, as in ``EventData.to_time_gridded``; when
    ``t_max`` is not a multiple of the step, the events of the last, incomplete
    step are outside the window. An entry whose index is ``-1`` is padding.

    Raises ``ValueError`` for what cannot be an event: an index that is not a
    unit of the population, or a time that is not a number.
    """
    if not (np.isfinite(dt_ms) and dt_ms > 0 and np.isfinite(time_unit_ms) and time_unit_ms > 0):
        raise ValueError(f"dt_ms and time_unit_ms must be > 0, got {dt_ms!r} and {time_unit_ms!r}")
    raw_idx = np.asarray(events.idx)
    time_ms = np.asarray(events.time, dtype=float) * time_unit_ms
    if raw_idx.ndim != 2 or raw_idx.shape != time_ms.shape:
        raise ValueError(
            "idx and time must both have the shape (n_samples, n_events), got "
            f"{raw_idx.shape} and {time_ms.shape}"
        )
    idx = raw_idx.astype(np.int64)
    n_units = int(events.n_neurons)
    if not np.isfinite(events.t_max):
        raise ValueError(
            f"t_max = {events.t_max!r} is not a finite number: the grid needs the length of "
            "the recording; set t_max in the event data"
        )
    n_steps = math.floor(float(events.t_max) * time_unit_ms / dt_ms + _STEP_TOLERANCE)
    if n_steps < 1:
        raise ValueError(
            f"t_max = {events.t_max!r} holds no time step of {dt_ms} ms with one time unit = "
            f"{time_unit_ms} ms; check time_unit_ms"
        )
    stored = idx != -1
    wrong = stored & ((idx < 0) | (idx >= n_units) | (idx != raw_idx))
    if wrong.any():
        raise ValueError(
            f"{int(wrong.sum())} event(s) name a unit outside 0..{n_units - 1} "
            f"(first: {raw_idx[wrong][0]}); -1 is the only padding value"
        )
    if np.isnan(time_ms[stored]).any():
        raise ValueError(
            f"{int(np.isnan(time_ms[stored]).sum())} event(s) have a time that is not a number"
        )
    sample = np.nonzero(stored)[0]
    step = np.floor(time_ms[stored] / dt_ms + _STEP_TOLERANCE)
    inside = (step >= 0) & (step < n_steps)
    grid = np.zeros((idx.shape[0], n_steps, n_units), dtype=np.uint8)
    grid[sample[inside], step[inside].astype(np.int64), idx[stored][inside]] = 1
    n_inside = int(inside.sum())
    count = EventCount(
        n_events=int(stored.sum()),
        n_outside_window=int(stored.sum()) - n_inside,
        n_merged=n_inside - int(grid.sum()),
    )
    return grid, count


def _flatten_data(graph_data: Any, prefix: str = "") -> list[tuple[str, Any]]:
    """Node data of a ``NIRGraphData``, nested ones named ``<graph>.<node>`` like the nodes."""
    out: list[tuple[str, Any]] = []
    for node_name, node_data in graph_data.nodes.items():
        if hasattr(node_data, "nodes"):
            out += _flatten_data(node_data, f"{prefix}{node_name}.")
        else:
            out.append((prefix + node_name, node_data))
    return out


def recording_from_nir_data(
    graph_data: Any,
    network: Network,
    *,
    dt_ms: float,
    observable: str = "spikes",
    time_unit_ms: float | None = None,
    event_counts: dict[str, EventCount] | None = None,
) -> Recording:
    """Convert a ``nir.NIRGraphData`` into a :class:`Recording`.

    Spikes are read from time-gridded data, arrays of shape
    ``(n_samples, n_time_steps, n_neurons)``, which is also the shape of the
    common model, or from event data (see :func:`events_to_grid`). The time
    step is given by the caller, in milliseconds: the unit of ``dt`` stored in
    the data is not assumed. For the same reason event data need
    ``time_unit_ms``, the length of one unit of their times in milliseconds.

    When events fall outside the window or share a cell, an
    :class:`EventsNotOnGrid` warning says how many, population by population.
    Pass a dictionary as ``event_counts`` to get the counts of every population
    read from events, whether or not something was lost.

    The data of a nested graph are read under the names ``<graph>.<node>``, the
    names :func:`from_nir` gives to the nodes of that graph.
    """
    nir = _nir()
    spikes: dict[str, np.ndarray] = {}
    gridded = False
    for node_name, node_data in _flatten_data(graph_data):
        # Data of a node that is not a population (a weight node) are not spikes of the model.
        if node_name not in network.populations:
            continue
        data = node_data.observables.get(observable)
        if data is None:
            continue
        if isinstance(data, nir.TimeGriddedData):
            gridded = True
            spikes[node_name] = (np.asarray(data.data) != 0).astype(np.uint8)
        elif isinstance(data, nir.EventData) and not isinstance(data, nir.ValuedEventData):
            if time_unit_ms is None:
                raise ValueError(
                    f"node '{node_name}' holds events: pass time_unit_ms, the length of one "
                    "unit of their times in milliseconds (1000 if the times are in seconds)"
                )
            spikes[node_name], count = events_to_grid(data, dt_ms=dt_ms, time_unit_ms=time_unit_ms)
            if event_counts is not None:
                event_counts[node_name] = count
            if count.n_outside_window or count.n_merged:
                warnings.warn(
                    f"node '{node_name}': of {count.n_events} events, "
                    f"{count.n_outside_window} are outside the window [0, t_max) and were "
                    f"left out, {count.n_merged} share a time step with another event of the "
                    f"same unit and were merged with it (dt = {dt_ms} ms)",
                    EventsNotOnGrid,
                    stacklevel=2,
                )
        else:
            # Valued events carry a magnitude: a recording holds 0 and 1 only.
            raise NotImplementedError(
                f"node '{node_name}': {type(data).__name__} is not supported yet; "
                "convert it to time-gridded data first"
            )
    # Events were rounded down to the grid, gridded spikes were not. A recording that mixes
    # them keeps the convention of the grid: its events then act up to one step late.
    phase = 1.0 if gridded else 0.5
    return Recording(dt_ms=dt_ms, spikes=spikes, spike_phase=phase).validate(network)
