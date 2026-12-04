"""Module contract and discovery.

A module answers one scientific question. It declares what it needs, what it
computes and how far each quantity is validated; nothing else ties it to the
core. Modules are found through the ``neurovisnn.modules`` entry-point group, so
a third-party module is an ordinary Python package: installing it is enough,
and the core is never edited.

In another package's ``pyproject.toml``::

    [project.entry-points."neurovisnn.modules"]
    energy = "my_package:MODULE"

where ``MODULE`` is a :class:`ModuleSpec`.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata
from typing import Literal

__all__ = ["ENTRY_POINT_GROUP", "INPUTS", "ModuleSpec", "Quantity", "applicable", "discover"]

ENTRY_POINT_GROUP = "neurovisnn.modules"

#: What a module may require. ``inspect`` compares this with what a data set holds.
INPUTS = ("network", "recording", "design", "training_log", "weights")

ModuleStatus = Literal["planned", "experimental", "validated"]


@dataclass(frozen=True)
class Quantity:
    """One derived quantity a module can compute.

    ``validated`` is true only when a test checks the quantity against a case
    whose answer is known by construction. ``reference`` cites the paper or
    definition the quantity follows.
    """

    name: str
    unit: str
    description: str
    reference: str = ""
    validated: bool = False


@dataclass(frozen=True)
class ModuleSpec:
    """Everything the core needs to know about a module."""

    name: str
    question: str
    requires: tuple[str, ...]
    quantities: tuple[Quantity, ...] = ()
    narratives: tuple[str, ...] = ()
    status: ModuleStatus = "planned"
    summary: str = ""

    def problems(self) -> list[str]:
        out: list[str] = []
        if not self.name or not self.name.isidentifier():
            out.append(f"module name must be a Python identifier, got {self.name!r}")
        if not self.question.strip().endswith("?"):
            out.append("a module states the question it answers, ending with '?'")
        unknown = [r for r in self.requires if r not in INPUTS]
        if unknown:
            out.append(f"unknown required input(s) {unknown}; allowed: {list(INPUTS)}")
        names = [q.name for q in self.quantities]
        if len(set(names)) != len(names):
            out.append("two quantities share a name")
        if self.status == "validated" and not all(q.validated for q in self.quantities):
            out.append("status 'validated' requires every quantity to be validated")
        return out


def discover() -> tuple[dict[str, ModuleSpec], list[str]]:
    """Find installed modules.

    Returns the valid modules and a list of problems. A broken third-party
    module is reported, never fatal: it must not take the tool down.
    """
    found: dict[str, ModuleSpec] = {}
    problems: list[str] = []
    for entry in sorted(metadata.entry_points(group=ENTRY_POINT_GROUP), key=lambda e: e.name):
        try:
            spec = entry.load()
        except Exception as exc:  # a plug-in may fail in any way
            problems.append(f"module '{entry.name}' failed to load: {type(exc).__name__}: {exc}")
            continue
        if not isinstance(spec, ModuleSpec):
            problems.append(f"module '{entry.name}' does not expose a ModuleSpec")
            continue
        issues = spec.problems()
        if spec.name != entry.name:
            issues.append(f"entry point is named '{entry.name}', the spec '{spec.name}'")
        if spec.name in found:
            issues.append("name already taken by another installed module")
        if issues:
            problems.extend(f"module '{entry.name}': {issue}" for issue in issues)
            continue
        found[spec.name] = spec
    return found, problems


def applicable(spec: ModuleSpec, available: set[str]) -> bool:
    """Whether a data set holding ``available`` inputs can feed this module."""
    return set(spec.requires) <= set(available)
