"""Proposals: several variants of a rendering, each explained.

The tool never returns a single picture. For a given choice it proposes
variants, says what each one shows well and what it hides, and attaches
suggestions. A suggestion is a patch of one to three keys of the scene file,
so applying it is editing a few lines.

State of this file: the data structures and the layout variants are in place,
and a suggestion can be applied to a scene (:func:`apply_suggestion`). Only the
``flow`` layout is implemented; the others are declared so that the interface
is stable, and are marked as not implemented.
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
    """The three layouts the tool proposes for a diagram."""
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
            title="Anatomy: regions as frames, layers from top to bottom",
            shows="the structure as papers usually draw it",
            hides="the order of processing",
            implemented=False,
        ),
        Variant(
            id="motif",
            title="Motif: excitatory and inhibitory partners grouped",
            shows="local loops and the balance of excitation and inhibition",
            hides="long-range pathways",
            implemented=False,
        ),
    )


def find_suggestion(reference: str) -> Suggestion:
    """The suggestion named ``<variant>.<number>``, numbered from 1 as ``propose`` lists them."""
    variants = {variant.id: variant for variant in layout_variants()}
    name, _, number = reference.partition(".")
    if name not in variants or not number.isdigit():
        raise SceneError(
            f"'{reference}' names no suggestion; write <variant>.<number>, for instance flow.1, "
            f"with a variant among {sorted(variants)} (see 'neurovisnn propose')"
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
