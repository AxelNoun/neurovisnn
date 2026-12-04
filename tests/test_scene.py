"""The scene file and the rule that separates illustration from evidence."""

from __future__ import annotations

from pathlib import Path

import pytest

from neurovisnn.core.scene import Scene, SceneError, load_scene

EXAMPLE = Path(__file__).parent.parent / "examples" / "scene.example.toml"


def test_default_scene_is_a_valid_illustration() -> None:
    scene = Scene().validate()
    assert scene.status == "illustration" and scene.layout == "flow"


def test_bad_values_are_all_reported() -> None:
    scene = Scene(
        status="proof",
        normalisation="x",
        narrative="R9",
        grouping="mood",
        fps=0,
        slowdown=0.0,
        bin_ms=-1.0,
    )  # type: ignore[arg-type]
    assert len(scene.problems()) == 7


def test_labels_and_weights_can_support_evidence() -> None:
    Scene(status="evidence", grouping="label").validate()
    Scene(status="evidence", grouping="input_weights").validate()


def test_groups_chosen_on_activity_need_to_be_fixed_before_the_results() -> None:
    with pytest.raises(SceneError, match="fixed before the results"):
        Scene(status="evidence", grouping="selectivity").validate()
    Scene(status="evidence", grouping="selectivity", grouping_fixed_before_results=True).validate()


def test_clusters_are_never_evidence() -> None:
    with pytest.raises(SceneError, match="exploratory"):
        Scene(
            status="evidence", grouping="clustering", grouping_fixed_before_results=True
        ).validate()
    Scene(status="illustration", grouping="clustering").validate()


def test_example_scene_loads() -> None:
    scene = load_scene(EXAMPLE)
    assert scene.status == "illustration"
    assert scene.fps == 30


def test_unknown_keys_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "scene.toml"
    path.write_text('title = "x"\nspeed = 3\n', encoding="utf-8")
    with pytest.raises(SceneError, match="unknown key"):
        load_scene(path)
