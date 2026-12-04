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

Limits, on purpose and for now: nested graphs are refused; every projection is
additive and deterministic, because NIR has no modulated or probabilistic
connection; the sign of a projection that crosses several weighted transforms
is left generic.

Requires the optional dependency: ``pip install "neurovisnn[nir]"``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from neurovisnn.core.errors import MissingExtra
from neurovisnn.core.model import Network, Population, Projection, Recording
from neurovisnn.core.vocab import PopulationKind, Sign

__all__ = ["from_nir", "load", "recording_from_nir_data"]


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


def from_nir(graph: Any, *, name: str = "nir-graph", refine_kinds: bool = True) -> Network:
    """Convert a ``nir.NIRGraph`` into a :class:`Network`."""
    nir = _nir()
    neuron_types = (nir.LIF, nir.CubaLIF, nir.IF, nir.LI, nir.CubaLI, nir.I)
    nodes: dict[str, Any] = dict(graph.nodes)
    for node_name, node in nodes.items():
        if isinstance(node, nir.NIRGraph):
            raise NotImplementedError(
                f"node '{node_name}' is a nested graph: flatten the graph before loading it"
            )

    def kind_of(node: Any) -> PopulationKind | None:
        if isinstance(node, nir.Input):
            return "stimulator"
        if isinstance(node, nir.Output):
            return "recorder"
        return "generic" if isinstance(node, neuron_types) else None

    kinds = {n: kind_of(node) for n, node in nodes.items()}
    pop_names = [n for n in nodes if kinds[n] is not None]
    successors: dict[str, list[str]] = {n: [] for n in nodes}
    for src, tgt in graph.edges:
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
                via = ", ".join(f"{t}:{type(nodes[t]).__name__}" for t in chain)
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


def recording_from_nir_data(
    graph_data: Any, network: Network, *, dt_ms: float, observable: str = "spikes"
) -> Recording:
    """Convert a ``nir.NIRGraphData`` into a :class:`Recording`.

    Only time-gridded spikes are supported for now: arrays of shape
    ``(n_samples, n_time_steps, n_neurons)``, which is also the shape of the
    common model. The time step is given by the caller, in milliseconds: the
    unit of ``dt`` stored in the data is not assumed.
    """
    nir = _nir()
    spikes: dict[str, np.ndarray] = {}
    for node_name, node_data in graph_data.nodes.items():
        if node_name not in network.populations or not hasattr(node_data, "observables"):
            continue
        data = node_data.observables.get(observable)
        if data is None:
            continue
        if not isinstance(data, nir.TimeGriddedData):
            raise NotImplementedError(
                f"node '{node_name}': {type(data).__name__} is not supported yet; "
                "convert it to time-gridded data first"
            )
        array = np.asarray(data.data)
        spikes[node_name] = (array != 0).astype(np.uint8)
    return Recording(dt_ms=dt_ms, spikes=spikes).validate(network)
