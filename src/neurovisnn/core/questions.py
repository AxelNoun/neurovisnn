"""The five standard questions: what only the author of a figure can answer.

Every other choice of a scene has a default that changes how a picture looks.
These five change what it means, so the tool asks instead of deciding. A
question is asked only when the scene file does not answer it and when the
answer would change the meaning of this rendering; a complete scene file is
never questioned.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from neurovisnn.core.scene import CONDITIONS_SHOWN, Scene

__all__ = ["QUESTIONS", "Question", "keys_in_file", "open_questions"]


@dataclass(frozen=True)
class Question:
    """One question, the scene keys that answer it, and why it is asked."""

    id: str
    text: str
    keys: tuple[str, ...]
    why: str


QUESTIONS = (
    Question(
        "status",
        "Is this picture an illustration, or evidence for a claim?",
        ("status",),
        "evidence forbids groups that were chosen by looking at the result shown",
    ),
    Question(
        "grouping",
        "What puts two cells in the same population?",
        ("grouping",),
        "a group measured on the activity is already a result",
    ),
    Question(
        "grouping_time",
        "Were the groups fixed before the results were seen?",
        ("grouping_fixed_before_results",),
        "selecting and showing on the same data is circular (Kriegeskorte et al. 2009)",
    ),
    Question(
        "conditions",
        "Which conditions are compared, and which one is the reference?",
        ("conditions", "reference_condition"),
        "the reader takes the first panel as the baseline of the others",
    ),
    Question(
        "scale",
        "Must the levels of two populations be comparable?",
        ("normalisation",),
        "with one scale per population, equal fill levels are not equal rates",
    ),
)


def keys_in_file(path: str | Path) -> set[str]:
    """The keys a scene file sets itself, as opposed to the defaults it leaves."""
    with open(path, "rb") as handle:
        return set(tomllib.load(handle))


def open_questions(
    scene: Scene, answered: set[str], *, n_populations: int | None = None
) -> list[Question]:
    """The standard questions this scene leaves open, in their fixed order.

    ``answered`` holds the keys the author set. ``n_populations`` is the number
    of recorded populations when it is known: a single one raises no question
    of scale.
    """
    asked = {
        "status": True,
        "grouping": True,
        # A label shipped with the data, or the weights, cannot depend on the activity
        # shown. Clusters cannot be evidence whatever the answer: the scene refuses them.
        "grouping_time": scene.grouping == "selectivity",
        "conditions": scene.narrative in CONDITIONS_SHOWN,
        "scale": n_populations is None or n_populations > 1,
    }
    return [q for q in QUESTIONS if asked[q.id] and not answered.intersection(q.keys)]
