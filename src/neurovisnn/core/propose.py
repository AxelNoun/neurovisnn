"""Proposals: several variants of a rendering, each explained.

The tool never returns a single picture. For a given choice it proposes
variants, says what each one shows well and what it hides, and attaches
suggestions. A suggestion is a patch of one to three keys of the scene file,
so applying it is editing a few lines.

State of this file: the data structures and the layout variants are in place,
and a suggestion can be applied to a scene (:func:`apply_suggestion`). The three
layouts are implemented; variants of anything but the layout are not.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

from neurovisnn.core.scene import Scene, SceneError

__all__ = ["Suggestion", "Variant", "apply_suggestion", "find_suggestion", "layout_variants"]


@dataclass(frozen=True)
class Suggestion:
    """A targeted change, expressed as scene keys to set."""

    text: str
    patch: dict[str, object]


@dataclass(frozen=True)
class Variant:
    id: str
    title: str
    shows: str
    hides: str
    implemented: bool
    suggestions: tuple[Suggestion, ...] = ()


def layout_variants() -> tuple[Variant, ...]:
    """The three layouts the tool proposes for a diagram.

    ``anatomy`` needs the region of every population of cells; a network that
    does not declare them is refused when it is drawn, not here.
    """
    return (
        Variant(
            id="flow",
            title="Flow: populations in columns, from input to output",
            shows="the path of the signal through the network",
            hides="loops and recurrence, which appear as edges going backwards",
            implemented=True,
            suggestions=(
                Suggestion("Slow the video down twice as much", {"slowdown": 20.0}),
                Suggestion(
                    "Let every population use its full range (levels are then not comparable "
                    "between populations)",
                    {"normalisation": "local"},
                ),
                Suggestion("Use finer time bins", {"bin_ms": 5.0}),
            ),
        ),
        Variant(
            id="anatomy",
            title="Anatomy: one frame per declared region, stacked from top to bottom",
            shows="the structure as papers usually draw it",
            hides="the order of processing; the order of the regions is the one declared, "
            "not a measured depth",
            implemented=True,
            suggestions=(
                Suggestion(
                    "Draw the local loops only, when the projections between regions hide "
                    "everything (the picture says how many are left out)",
                    {"projections_drawn": "within_loops"},
                ),
                Suggestion(
                    "Look at which region responds first: finer bins, slower video",
                    {"bin_ms": 5.0, "slowdown": 20.0},
                ),
                Suggestion(
                    "Compare the time courses of the regions rather than their levels "
                    "(levels are then not comparable between populations)",
                    {"normalisation": "local"},
                ),
            ),
        ),
        Variant(
            id="motif",
            title="Motif: each excitatory population above its inhibitory partners",
            shows="local loops, one column each, and excitation next to inhibition",
            hides="long-range pathways, which cross between the columns",
            implemented=True,
            suggestions=(
                Suggestion(
                    "Look at the order of excitation and inhibition in a loop: finer bins, "
                    "slower video",
                    {"bin_ms": 5.0, "slowdown": 20.0},
                ),
                Suggestion(
                    "Compare the time courses of the partners rather than their levels "
                    "(levels are then not comparable between populations)",
                    {"normalisation": "local"},
                ),
                Suggestion(
                    "Draw the loops only, when the projections between them hide everything "
                    "(the picture says how many are left out)",
                    {"projections_drawn": "within_loops"},
                ),
            ),
        ),
    )


def find_suggestion(reference: str) -> Suggestion:
    """The suggestion named ``<variant>.<number>``, numbered from 1 as ``propose`` lists them.

    The name of a variant alone stands for the variant itself: its patch sets
    the layout and nothing else. A numbered suggestion sets its own keys only,
    it does not switch the scene to its variant.
    """
    variants = {variant.id: variant for variant in layout_variants()}
    name, dot, number = reference.partition(".")
    if name in variants and not dot:
        if not variants[name].implemented:
            raise SceneError(f"layout '{name}' is planned, not implemented yet")
        return Suggestion(variants[name].title, {"layout": name})
    if name not in variants or not number.isdigit():
        raise SceneError(
            f"'{reference}' names no suggestion; write <variant> or <variant>.<number>, for "
            f"instance motif or flow.1, with a variant among {sorted(variants)} "
            "(see 'neurovisnn propose')"
        )
    suggestions = variants[name].suggestions
    if not 1 <= int(number) <= len(suggestions):
        raise SceneError(
            f"variant '{name}' has {len(suggestions)} suggestion(s), there is no number {number}"
        )
    return suggestions[int(number) - 1]


def apply_suggestion(scene: Scene, suggestion: Suggestion) -> tuple[Scene, dict[str, tuple]]:
    """A new scene with the keys of the suggestion set, and what changed.

    The scene given is left as it is. The second value maps each key that
    changed to ``(before, after)``; a key that already had the value is not in
    it. The new scene is validated: a suggestion that would break a rule of
    the scene file (an evidence scene, for instance) is refused with every
    problem listed, and nothing is returned.
    """
    known = {item.name for item in fields(Scene)}
    unknown = sorted(set(suggestion.patch) - known)
    if unknown:
        raise SceneError(f"the suggestion sets key(s) the scene does not have: {unknown}")
    changed = {
        key: (getattr(scene, key), value)
        for key, value in suggestion.patch.items()
        if getattr(scene, key) != value
    }
    new = replace(scene, **suggestion.patch)
    new.conditions = list(new.conditions)  # the two scenes share no list
    return new.validate(), changed
