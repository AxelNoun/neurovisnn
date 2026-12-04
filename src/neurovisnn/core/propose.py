"""Proposals: several variants of a rendering, each explained.

The tool never returns a single picture. For a given choice it proposes
variants, says what each one shows well and what it hides, and attaches
suggestions. A suggestion is a patch of one to three keys of the scene file,
so applying it is editing a few lines.

State of this file: the data structures and the layout variants are in place.
Only the ``flow`` layout is implemented; the others are declared so that the
interface is stable, and are marked as not implemented.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Suggestion", "Variant", "layout_variants"]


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
