"""The five standard questions: asked only when the answer is missing and matters."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest

from neurovisnn.cli import main
from neurovisnn.core.questions import QUESTIONS, open_questions
from neurovisnn.core.scene import Scene


def _ids(scene: Scene, *answered: str, n_populations: int | None = None) -> list[str]:
    return [q.id for q in open_questions(scene, set(answered), n_populations=n_populations)]


def test_there_are_five_and_each_is_answered_by_scene_keys() -> None:
    assert len(QUESTIONS) == 5
    keys = {f.name for f in fields(Scene)}
    assert all(set(q.keys) <= keys for q in QUESTIONS)


def test_a_question_is_asked_only_when_the_answer_changes_the_meaning() -> None:
    assert _ids(Scene()) == ["status", "grouping", "scale"]
    assert _ids(Scene(), n_populations=1) == ["status", "grouping"]
    assert "conditions" in _ids(Scene(narrative="R2"))
    assert "grouping_time" in _ids(Scene(grouping="selectivity"), "grouping")


def test_an_answer_equal_to_the_default_is_still_an_answer() -> None:
    assert _ids(Scene(), "status", "grouping", "normalisation") == []
    answered = ("status", "grouping", "normalisation")
    assert _ids(Scene(narrative="R3"), *answered, "conditions") == []


def test_the_command_lists_what_the_file_leaves_open(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "scene.toml"
    path.write_text('status = "illustration"\n', encoding="utf-8")
    assert main(["scene", str(path)]) == 0
    out = capsys.readouterr().out
    assert "2 question(s)" in out and "key normalisation (now 'global')" in out
    assert out.isascii()
    path.write_text(
        'status = "illustration"\ngrouping = "label"\nnormalisation = "global"\n',
        encoding="utf-8",
    )
    assert main(["scene", str(path)]) == 0
    assert "question" not in capsys.readouterr().out
