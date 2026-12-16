"""Common data model: what every input adapter must produce.

Three objects describe an experiment on a network:

* :class:`Network`: populations and the projections between them;
* :class:`Recording`: the spikes each population produced, trial by trial;
* :class:`Design`: how time is cut into epochs and which condition each trial
  belongs to.

The model is deliberately richer than NIR. A projection carries a *nature*
(additive, modulatory or plastic). NIR has no primitive for a connection whose
effect is set by another population, so the NIR adapter only ever produces
additive projections; anything beyond NIR is declared explicitly.

Validation never stops at the first error: ``problems()`` returns every problem
found, so that a user fixes a file in one pass.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import get_args

import numpy as np

from neurovisnn.core.vocab import CONCEPT_RULES, Nature, PopulationKind, Rule, Sign

__all__ = [
    "Design",
    "Epoch",
    "ModelError",
    "Network",
    "Population",
    "Projection",
    "Recording",
    "Synapse",
]


class ModelError(ValueError):
    """Raised when a network, a recording or a design is inconsistent."""

    def __init__(self, what: str, problems: list[str]) -> None:
        self.problems = list(problems)
        lines = "\n".join(f"  - {p}" for p in self.problems)
        super().__init__(f"{what} is not valid ({len(self.problems)} problem(s)):\n{lines}")


@dataclass(frozen=True)
class Population:
    """A group of cells drawn as one node.

    ``kind`` decides the shape of the node (see :mod:`neurovisnn.core.notation`).
    A population of size 1 is drawn with a thin frame, a larger one with a thick
    frame.
    """

    id: str
    size: int
    kind: PopulationKind = "generic"
    label: str | None = None
    region: str | None = None

    @property
    def name(self) -> str:
        return self.label or self.id

    @property
    def is_population(self) -> bool:
        return self.size > 1


@dataclass(frozen=True)
class Synapse:
    """How a projection turns a spike into an input: an exponential synapse.

    ``delay_ms`` after a spike, the input of a target cell jumps by the weight of the
    connection, then decays with ``tau_ms``. ``unit`` is the unit of that jump, hence
    of the weight of the projection (``"pA"`` for a current, ``"nS"`` for a
    conductance). A synapse with a rise time, or whose weight changes over time, is
    not described by this class.
    """

    tau_ms: float
    unit: str
    delay_ms: float = 0.0

    def problems(self) -> list[str]:
        out: list[str] = []
        if not (np.isfinite(self.tau_ms) and self.tau_ms > 0):
            out.append(f"synapse: tau_ms must be > 0, got {self.tau_ms!r}")
        if not (np.isfinite(self.delay_ms) and self.delay_ms >= 0):
            out.append(f"synapse: delay_ms must be >= 0, got {self.delay_ms!r}")
        if not (isinstance(self.unit, str) and self.unit.strip()):
            out.append(f"synapse: unit must name the unit of the weight, got {self.unit!r}")
        return out


@dataclass(frozen=True)
class Projection:
    """A set of connections from one population to another.

    ``weight`` is a summary, the mean absolute weight, used only to scale what is
    drawn. ``modulates`` is set for modulatory projections only: it names the
    ``(source, target)`` projection whose effect this one scales.

    ``concept`` and ``parameterization`` are the two annotations of Senk et al.
    (2022), Fig 8, written as they must appear: the connectivity concept and
    its constraints (``"p = 0.1"``, ``"K_in = 100"``, ``"δ"``), drawn above the
    edge, and the parameters (``"w ~ D"``), drawn below it. A concept that
    starts with a symbol of the article must agree with ``rule``. ``annotation``
    is a free note about where the projection comes from; it is not drawn.

    ``synapse`` lets the drive of the projection be computed as a synaptic input
    instead of a proxy. ``weight`` must then be the mean absolute weight over all
    pairs of cells, the unconnected ones counted as zero. Either every projection
    that is not modulatory has a synapse, or none: the two drives have different
    units and cannot share a scale.
    """

    source: str
    target: str
    sign: Sign = "generic"
    nature: Nature = "additive"
    rule: Rule = "deterministic"
    weight: float | None = None
    annotation: str | None = None
    modulates: tuple[str, str] | None = None
    concept: str | None = None
    parameterization: str | None = None
    synapse: Synapse | None = None

    @property
    def key(self) -> tuple[str, str]:
        return (self.source, self.target)


@dataclass
class Network:
    """Populations and projections."""

    populations: dict[str, Population]
    projections: list[Projection] = field(default_factory=list)
    name: str = "network"

    @classmethod
    def build(
        cls,
        populations: Iterable[Population],
        projections: Iterable[Projection] = (),
        name: str = "network",
    ) -> Network:
        """Build and validate a network from plain sequences."""
        pops = list(populations)
        problems = _duplicates((p.id for p in pops), "population id")
        if problems:
            raise ModelError(f"Network '{name}'", problems)
        net = cls({p.id: p for p in pops}, list(projections), name)
        return net.validate()

    def problems(self) -> list[str]:
        out: list[str] = []
        if not self.populations:
            out.append("the network has no population")
        for key, pop in self.populations.items():
            if key != pop.id:
                out.append(f"population stored under '{key}' has id '{pop.id}'")
            if not pop.id:
                out.append("a population has an empty id")
            if not isinstance(pop.size, (int, np.integer)) or pop.size < 1:
                out.append(f"population '{pop.id}': size must be an integer >= 1, got {pop.size!r}")
            if pop.kind not in get_args(PopulationKind):
                out.append(f"population '{pop.id}': unknown kind '{pop.kind}'")

        additive = {p.key for p in self.projections if p.nature != "modulatory"}
        seen: set[tuple[str, str, str]] = set()
        for proj in self.projections:
            where = f"projection {proj.source} -> {proj.target}"
            for end in (proj.source, proj.target):
                if end not in self.populations:
                    out.append(f"{where}: unknown population '{end}'")
            if proj.sign not in get_args(Sign):
                out.append(f"{where}: unknown sign '{proj.sign}'")
            if proj.nature not in get_args(Nature):
                out.append(f"{where}: unknown nature '{proj.nature}'")
            if proj.rule not in get_args(Rule):
                out.append(f"{where}: unknown rule '{proj.rule}'")
            if proj.weight is not None and not (np.isfinite(proj.weight) and proj.weight >= 0):
                out.append(f"{where}: weight is a mean absolute weight, got {proj.weight!r}")
            ident = (proj.source, proj.target, proj.nature)
            if ident in seen:
                out.append(f"{where}: declared twice with nature '{proj.nature}'")
            seen.add(ident)
            src = self.populations.get(proj.source)
            tgt = self.populations.get(proj.target)
            if src is not None and src.kind == "recorder":
                out.append(f"{where}: a recording device cannot be a source")
            if tgt is not None and tgt.kind == "stimulator":
                out.append(f"{where}: a stimulating device cannot be a target")
            if proj.nature == "modulatory":
                if proj.modulates is None:
                    out.append(f"{where}: a modulatory projection must say what it modulates")
                elif tuple(proj.modulates) not in additive:
                    a, b = proj.modulates
                    out.append(f"{where}: modulates {a} -> {b}, which is not a declared projection")
            elif proj.modulates is not None:
                out.append(f"{where}: only a modulatory projection can set 'modulates'")
            for name in ("concept", "parameterization"):
                value = getattr(proj, name)
                if value is not None and not (isinstance(value, str) and value.strip()):
                    out.append(f"{where}: {name} must be a non-empty text or None, got {value!r}")
            symbol = _leading_symbol(proj.concept)
            if symbol in CONCEPT_RULES and CONCEPT_RULES[symbol] != proj.rule:
                out.append(
                    f"{where}: concept '{proj.concept}' is a {CONCEPT_RULES[symbol]} rule in "
                    f"Senk et al. (2022), the projection says rule='{proj.rule}'; "
                    f"set rule='{CONCEPT_RULES[symbol]}' or change the concept"
                )
            if proj.synapse is not None:
                out += [f"{where}: {problem}" for problem in proj.synapse.problems()]
                if proj.nature != "additive":
                    out.append(
                        f"{where}: a {proj.nature} projection cannot have a synapse, "
                        "which is an input of constant weight"
                    )
                elif proj.weight is None:
                    out.append(
                        f"{where}: a synapse needs the weight of the projection, the mean "
                        "absolute weight over all pairs of cells"
                    )
        return out + self._synapse_problems()

    def _synapse_problems(self) -> list[str]:
        """What prevents the drives of the projections from sharing one scale."""
        inputs = [p for p in self.projections if p.nature != "modulatory"]
        units = {p.synapse.unit for p in inputs if p.synapse is not None}
        if not units:
            return []
        out = []
        without = ["->".join(p.key) for p in inputs if p.synapse is None]
        if without:
            out.append(
                "some projections have a synapse and others do not; give one to every "
                f"projection or to none. Without: {', '.join(without)}"
            )
        if len(units) > 1:
            out.append(f"the synapses have different units: {sorted(map(str, units))}")
        return out

    def validate(self) -> Network:
        problems = self.problems()
        if problems:
            raise ModelError(f"Network '{self.name}'", problems)
        return self

    def outgoing(self, pop_id: str) -> list[Projection]:
        return [p for p in self.projections if p.source == pop_id]

    def incoming(self, pop_id: str) -> list[Projection]:
        return [p for p in self.projections if p.target == pop_id]


@dataclass
class Recording:
    """Spikes of each population on a common time grid.

    ``spikes[pop_id]`` has shape ``(n_trials, n_steps, n_units)`` and holds 0 or 1.
    Devices that produce no spikes (recorders) are simply absent.

    ``spike_phase`` says where a spike sits in its time step, from 0 (start) to 1 (end);
    only the synaptic inputs depend on it. A simulation on this grid emits its spikes
    at the end of a step: 1, the default. Spike times rounded down to the grid lie
    anywhere in the step: 0.5 is then right on average, and the adapters that read
    spike times set it.
    """

    dt_ms: float
    spikes: dict[str, np.ndarray]
    spike_phase: float = 1.0

    @property
    def n_trials(self) -> int:
        return int(next(iter(self.spikes.values())).shape[0])

    @property
    def n_steps(self) -> int:
        return int(next(iter(self.spikes.values())).shape[1])

    @property
    def duration_ms(self) -> float:
        return self.n_steps * self.dt_ms

    def problems(self, network: Network | None = None) -> list[str]:
        out: list[str] = []
        if not (np.isfinite(self.dt_ms) and self.dt_ms > 0):
            out.append(f"dt_ms must be > 0, got {self.dt_ms!r}")
        if not 0.0 <= self.spike_phase <= 1.0:
            out.append(f"spike_phase must be between 0 and 1, got {self.spike_phase!r}")
        if not self.spikes:
            out.append("the recording holds no spikes")
            return out
        shapes: set[tuple[int, int]] = set()
        for pid, arr in self.spikes.items():
            if not isinstance(arr, np.ndarray) or arr.ndim != 3:
                shape = getattr(arr, "shape", None)
                out.append(f"spikes['{pid}']: expected (trials, steps, units), got shape {shape}")
                continue
            shapes.add((arr.shape[0], arr.shape[1]))
            if arr.size and not np.isin(arr, (0, 1)).all():
                out.append(f"spikes['{pid}']: values must be 0 or 1")
            if network is not None:
                pop = network.populations.get(pid)
                if pop is None:
                    out.append(f"spikes['{pid}']: no such population in network '{network.name}'")
                elif arr.shape[2] != pop.size:
                    out.append(
                        f"spikes['{pid}']: {arr.shape[2]} units recorded, population has {pop.size}"
                    )
        if len(shapes) > 1:
            out.append(f"populations disagree on (trials, steps): {sorted(shapes)}")
        return out

    def validate(self, network: Network | None = None) -> Recording:
        problems = self.problems(network)
        if problems:
            raise ModelError("Recording", problems)
        return self


@dataclass(frozen=True)
class Epoch:
    """A named stretch of time within a trial."""

    name: str
    start_ms: float
    end_ms: float


@dataclass
class Design:
    """Epochs of a trial and the condition of each trial.

    ``weight_factors`` says what a condition does to the network: for a
    condition, the factor applied to the weights of a ``(source, target)``
    projection, 0 when it is cut. A manipulation of the weights that is not
    declared here would leave the edges drawn as in the intact network.
    """

    epochs: list[Epoch] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    reference: str | None = None
    weight_factors: dict[str, dict[tuple[str, str], float]] = field(default_factory=dict)

    def problems(self, recording: Recording | None = None) -> list[str]:
        out = _duplicates((e.name for e in self.epochs), "epoch name")
        for ep in self.epochs:
            if not ep.start_ms < ep.end_ms:
                out.append(f"epoch '{ep.name}': start must come before end")
            if ep.start_ms < 0:
                out.append(f"epoch '{ep.name}': starts before 0 ms")
            if recording is not None and ep.end_ms > recording.duration_ms + 1e-9:
                out.append(
                    f"epoch '{ep.name}': ends at {ep.end_ms} ms, "
                    f"the recording lasts {recording.duration_ms} ms"
                )
        if recording is not None and self.conditions and len(self.conditions) != recording.n_trials:
            out.append(f"{len(self.conditions)} condition labels for {recording.n_trials} trials")
        if self.reference is not None and self.reference not in self.conditions:
            out.append(f"reference condition '{self.reference}' labels no trial")
        for name, factors in self.weight_factors.items():
            if name not in self.conditions:
                out.append(f"weight_factors: condition '{name}' labels no trial")
            for key, factor in factors.items():
                if not (np.isfinite(factor) and factor >= 0):
                    out.append(
                        f"weight_factors of '{name}', {'->'.join(key)}: "
                        f"a factor is a finite number >= 0, got {factor!r}"
                    )
        return out

    def validate(self, recording: Recording | None = None) -> Design:
        problems = self.problems(recording)
        if problems:
            raise ModelError("Design", problems)
        return self


def _leading_symbol(concept: object) -> str | None:
    """What a concept annotation starts with, up to a space, ``=``, ``(``, ``,`` or ``;``."""
    if not isinstance(concept, str):
        return None
    match = re.match(r"\s*([^\s=(,;]+)", concept)
    return match.group(1) if match else None


def _duplicates(values: Iterable[str], what: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if value in seen:
            out.append(f"duplicate {what} '{value}'")
        seen.add(value)
    return out
