"""The scene: every choice an author makes, written down in one file.

A scene is a small TOML file. It records the presentation choices (layout,
speed, normalisation) and the answers to the questions the tool asks when a
choice changes the scientific meaning of a rendering. A complete scene makes a
rendering repeatable without any interaction.

Two regimes exist:

* ``illustration``: anything goes; the output says it is an illustration;
* ``evidence``: the grouping of cells must not have been chosen after looking
  at the result. This is the "double dipping" problem described by
  Kriegeskorte et al. (2009), Nat Neurosci 12: 535-540. A scene that breaks the
  rule cannot be marked as evidence.
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import get_args

from neurovisnn.core.vocab import Normalisation, Status

__all__ = [
    "CONDITIONS_SHOWN",
    "GROUPINGS",
    "NARRATIVES",
    "PROJECTIONS_DRAWN",
    "R3_ROLES",
    "Scene",
    "SceneError",
    "dump_scene",
    "load_scene",
    "save_scene",
]

#: Standard narratives. A module may add its own.
NARRATIVES = {
    "R1": "One condition over time",
    "R2": "Two conditions side by side",
    "R3": "Reference, perturbation, rescue",
    "R4": "One route of the circuit at a time",
    "R5": "Over the course of training",
}

#: Narratives that show conditions side by side, and how many.
CONDITIONS_SHOWN = {"R2": 2, "R3": 3}

#: What each panel of R3 is, in the order of ``Scene.conditions``.
R3_ROLES = ("reference", "perturbation", "rescue")

#: Standard grouping rules, and whether each may support a claim of evidence.
GROUPINGS = {
    "label": "Labels shipped with the data (cell type, layer, channel)",
    "input_weights": "Quantiles of an index computed on the weights",
    "selectivity": "Preference measured on activity",
    "clustering": "Clusters found in activity",
}

#: Which projections the diagram draws. The choice never reads the activity.
PROJECTIONS_DRAWN = {
    "all": "Every projection",
    "within_loops": "Projections between two different local loops are counted, not drawn",
    "named": (
        "Projections between two different local loops are short lines on their target, "
        "with the name of their source"
    ),
}

_SAFE_FOR_EVIDENCE = {"label", "input_weights"}


class SceneError(ValueError):
    """Raised when a scene file is not valid."""


@dataclass
class Scene:
    title: str = ""
    status: Status = "illustration"
    layout: str = "flow"
    normalisation: Normalisation = "global"
    fps: int = 30
    slowdown: float = 10.0
    bin_ms: float = 10.0
    narrative: str = "R1"
    grouping: str = "label"
    grouping_fixed_before_results: bool = False
    reference_condition: str | None = None
    #: Conditions shown by the narratives R2 and R3, in the order of the panels.
    #: R3 reads them as reference, perturbation, rescue.
    conditions: list[str] = field(default_factory=list)
    #: ``within_loops`` leaves out the projections between two local loops; the
    #: footer of the picture and ``numbers.json`` then say how many and which.
    projections_drawn: str = "all"
    #: With ``projections_drawn = "named"``: the projections between two local loops
    #: that are drawn as named entries, each as ``[source, target]``. Empty: all of
    #: them. The others are counted, not drawn.
    named: list[list[str]] = field(default_factory=list)
    #: Routes shown by the narrative R4, one after the other: each is a list of
    #: populations, and two neighbours must be joined by a projection of the network.
    routes: list[list[str]] = field(default_factory=list)
    #: A route chosen after the activity was seen is already a result.
    routes_fixed_before_results: bool = False

    def problems(self) -> list[str]:
        out: list[str] = []
        if self.status not in get_args(Status):
            out.append(f"status must be one of {get_args(Status)}, got '{self.status}'")
        if self.normalisation not in get_args(Normalisation):
            out.append(f"normalisation must be one of {get_args(Normalisation)}")
        if self.narrative not in NARRATIVES:
            out.append(f"unknown narrative '{self.narrative}'; known: {sorted(NARRATIVES)}")
        if self.grouping not in GROUPINGS:
            out.append(f"unknown grouping '{self.grouping}'; known: {sorted(GROUPINGS)}")
        if not (isinstance(self.fps, int) and 1 <= self.fps <= 120):
            out.append("fps must be an integer between 1 and 120")
        if not self.slowdown > 0:
            out.append("slowdown must be > 0")
        if not self.bin_ms > 0:
            out.append("bin_ms must be > 0")
        if self.projections_drawn not in PROJECTIONS_DRAWN:
            out.append(
                f"unknown projections_drawn '{self.projections_drawn}'; "
                f"known: {sorted(PROJECTIONS_DRAWN)}"
            )
        names = self.conditions
        if not (isinstance(names, list) and all(isinstance(n, str) and n for n in names)):
            out.append("conditions must be a list of non-empty texts")
        else:
            if len(set(names)) != len(names):
                out.append(f"conditions holds a name twice: {names}")
            wanted = CONDITIONS_SHOWN.get(self.narrative)
            if names and wanted is None:
                out.append(
                    f"conditions is set, but narrative '{self.narrative}' shows no conditions "
                    f"side by side; use one of {sorted(CONDITIONS_SHOWN)}"
                )
            elif names and len(names) != wanted:
                out.append(
                    f"narrative '{self.narrative}' shows {wanted} conditions, "
                    f"conditions names {len(names)}"
                )
            if names and self.reference_condition not in (None, names[0]):
                out.append(
                    f"reference_condition is '{self.reference_condition}', but the first of "
                    f"conditions is '{names[0]}': the reference comes first"
                )
        out += self._named_problems()
        out += self._route_problems()
        if self.status == "evidence":
            if self.narrative == "R4" and not self.routes_fixed_before_results:
                out.append(
                    "the routes of narrative 'R4' are chosen by the author: to be evidence, they "
                    "must be fixed before the results are seen (routes_fixed_before_results = true)"
                )
            if self.grouping == "clustering":
                out.append("clusters found in activity are exploratory: they cannot be evidence")
            elif self.grouping not in _SAFE_FOR_EVIDENCE and not self.grouping_fixed_before_results:
                out.append(
                    f"grouping '{self.grouping}' depends on activity: to be evidence, it must be "
                    "fixed before the results are seen (grouping_fixed_before_results = true) "
                    "or measured on held-out trials"
                )
        return out

    def _named_problems(self) -> list[str]:
        named = self.named
        well_formed = isinstance(named, list) and all(
            isinstance(pair, list)
            and len(pair) == 2
            and all(isinstance(pid, str) and pid for pid in pair)
            for pair in named
        )
        if not well_formed:
            return ["named must be a list of projections, each as [source, target]"]
        out: list[str] = []
        if len({tuple(pair) for pair in named}) != len(named):
            out.append(f"named holds a projection twice: {named}")
        if named and self.projections_drawn != "named":
            out.append(
                "named is set, but projections_drawn is "
                f"'{self.projections_drawn}': set projections_drawn = \"named\""
            )
        if self.projections_drawn == "named" and self.narrative in CONDITIONS_SHOWN:
            out.append(
                f"narrative '{self.narrative}' shows the conditions side by side, in panels too "
                'narrow for named entries: set projections_drawn = "within_loops"'
            )
        if self.projections_drawn == "named" and self.layout != "anatomy":
            out.append(
                "projections_drawn = 'named' places the entries around the frames of the "
                f"regions: set layout = \"anatomy\", not '{self.layout}'"
            )
        return out

    def _route_problems(self) -> list[str]:
        routes = self.routes
        well_formed = isinstance(routes, list) and all(
            isinstance(route, list)
            and len(route) >= 2
            and all(isinstance(pid, str) and pid for pid in route)
            for route in routes
        )
        if not well_formed:
            return ["routes must be a list of routes, each a list of at least two populations"]
        out: list[str] = []
        if len({tuple(route) for route in routes}) != len(routes):
            out.append(f"routes holds a route twice: {routes}")
        if routes and self.narrative != "R4":
            out.append(
                f"routes is set, but only narrative 'R4' shows routes, not '{self.narrative}'"
            )
        if self.narrative == "R4":
            if not routes:
                out.append(
                    "narrative 'R4' shows one route at a time: name them in routes, "
                    'for example routes = [["input", "exc", "readout"]]'
                )
            if self.projections_drawn != "all":
                out.append(
                    "narrative 'R4' draws the projections of one route at a time: "
                    "leave projections_drawn at 'all'"
                )
        return out

    def validate(self) -> Scene:
        problems = self.problems()
        if problems:
            raise SceneError("scene is not valid:\n" + "\n".join(f"  - {p}" for p in problems))
        return self


def load_scene(path: str | Path) -> Scene:
    """Read and validate a scene from a TOML file."""
    with open(path, "rb") as handle:
        data = tomllib.load(handle)
    known = {f.name for f in fields(Scene)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise SceneError(f"unknown key(s) in {path}: {unknown}; known keys: {sorted(known)}")
    return Scene(**data).validate()


def dump_scene(scene: Scene) -> str:
    """The scene as the text of a TOML file that :func:`load_scene` reads back equal.

    Every key is written, in the order of the fields, so that two scenes can be
    compared line by line. A key without a value (``reference_condition`` when
    there is none) is left out: TOML has no empty value.
    """
    scene.validate()
    lines: list[str] = []
    for item in fields(Scene):
        value = getattr(scene, item.name)
        if value is None:
            continue
        lines.append(f"{item.name} = {_toml_value(item.name, value)}")
    return "\n".join(lines) + "\n"


def _toml_value(name: str, value: object) -> str:
    # bool before int: True is an int in Python.
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return repr(value)
    if isinstance(value, str):
        # A JSON string is a valid TOML basic string.
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return "[" + ", ".join(json.dumps(v, ensure_ascii=False) for v in value) + "]"
    if isinstance(value, list) and all(isinstance(v, list) for v in value):
        return "[" + ", ".join(_toml_value(name, v) for v in value) + "]"
    raise SceneError(f"scene key '{name}' holds a value that cannot be written: {value!r}")


def save_scene(scene: Scene, path: str | Path) -> Path:
    """Write a scene file. An existing file is never replaced."""
    path = Path(path)
    if path.exists():
        raise SceneError(f"{path} exists already; choose another name, nothing was written")
    path.write_text(dump_scene(scene), encoding="utf-8", newline="\n")
    return path
