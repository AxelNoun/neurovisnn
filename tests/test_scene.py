"""The scene file and the rule that separates illustration from evidence."""

from __future__ import annotations

from pathlib import Path

import pytest

from neurovisnn.core.layout import LAYOUTS
from neurovisnn.core.propose import (
    Suggestion,
    apply_suggestion,
    find_suggestion,
    layout_variants,
)
from neurovisnn.core.scene import Scene, SceneError, dump_scene, load_scene, save_scene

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


def test_a_scene_written_to_a_file_is_read_back_equal(tmp_path: Path) -> None:
    scene = Scene(
        title='Quotes " and \\ and accents: é',
        narrative="R2",
        conditions=["a b", "c"],
        reference_condition="a b",
        slowdown=2.5,
        fps=24,
        grouping_fixed_before_results=True,
    )
    path = save_scene(scene, tmp_path / "scene.toml")
    assert load_scene(path) == scene
    # Every key that has a value is written, in the order of the fields.
    keys = [line.split(" = ")[0] for line in dump_scene(Scene()).splitlines()]
    assert keys[:3] == ["title", "status", "layout"] and "reference_condition" not in keys
    assert load_scene(save_scene(Scene(), tmp_path / "default.toml")) == Scene()
    with pytest.raises(SceneError, match="exists already"):
        save_scene(scene, path)


def test_a_scene_that_is_not_valid_is_not_written(tmp_path: Path) -> None:
    with pytest.raises(SceneError, match="fps"):
        save_scene(Scene(fps=0), tmp_path / "bad.toml")
    assert not (tmp_path / "bad.toml").exists()


def test_a_suggestion_gives_a_new_scene_and_says_what_changed() -> None:
    scene = Scene(title="x", bin_ms=5.0, conditions=[])
    new, changed = apply_suggestion(
        scene, Suggestion("finer and local", {"bin_ms": 5.0, "normalisation": "local"})
    )
    # bin_ms had the value already: it is not among the changes.
    assert changed == {"normalisation": ("global", "local")}
    assert (new.normalisation, new.bin_ms, new.title) == ("local", 5.0, "x")
    assert scene.normalisation == "global" and new.conditions is not scene.conditions
    assert find_suggestion("flow.1").patch == {"slowdown": 20.0}
    assert find_suggestion("motif").patch == {"layout": "motif"}


def test_what_is_proposed_can_be_drawn() -> None:
    for variant in layout_variants():
        assert variant.implemented == (variant.id in LAYOUTS)
        assert len(variant.suggestions) == (3 if variant.implemented else 0)
        for suggestion in variant.suggestions:
            new, changed = apply_suggestion(Scene(layout=variant.id), suggestion)
            assert changed and new.layout in LAYOUTS


def test_a_suggestion_that_breaks_the_scene_is_refused() -> None:
    with pytest.raises(SceneError, match="does not have"):
        apply_suggestion(Scene(), Suggestion("no such key", {"speed": 3}))
    evidence = Scene(status="evidence", grouping="label")
    with pytest.raises(SceneError, match="exploratory"):
        apply_suggestion(evidence, Suggestion("cluster", {"grouping": "clustering"}))
    for bad in ("anatomy", "flow.", "flow.0", "flow.x", "nowhere.1", "anatomy.1"):
        with pytest.raises(SceneError):
            find_suggestion(bad)
