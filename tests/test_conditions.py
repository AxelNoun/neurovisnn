"""Narratives R2 and R3: conditions side by side. Oracles and behaviour."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from neurovisnn import demo
from neurovisnn.cli import main
from neurovisnn.core import audit, conditions, render
from neurovisnn.core.model import Design, Epoch, Network, Population, Projection, Recording
from neurovisnn.core.pipeline import build_timeline, render_all, render_conditions
from neurovisnn.core.scene import Scene, SceneError, load_scene
from neurovisnn.core.timeline import Timeline, frame_states


def _network() -> Network:
    return Network.build(
        [Population("a", 2, "excitatory"), Population("b", 1, "inhibitory")],
        [Projection("a", "b", sign="excitatory", weight=1.0)],
        name="made-up",
    )


def _recording() -> Recording:
    """4 trials of 20 steps of 1 ms, built by hand.

    Population a (2 units): in the trials 0 and 2 both units spike at every
    step of the first half; in the trials 1 and 3 one unit spikes at every
    step of the whole trial. Population b never spikes in the trials 0 and 2
    and always spikes in the trials 1 and 3.
    """
    a = np.zeros((4, 20, 2), dtype=np.uint8)
    a[[0, 2], :10, :] = 1
    a[[1, 3], :, 0] = 1
    b = np.zeros((4, 20, 1), dtype=np.uint8)
    b[[1, 3]] = 1
    return Recording(dt_ms=1.0, spikes={"a": a, "b": b})


def _design(labels: tuple[str, ...] = ("x", "y", "x", "y"), reference: str | None = None) -> Design:
    return Design(epochs=[Epoch("all", 0.0, 20.0)], conditions=list(labels), reference=reference)


def _scene(**changes: object) -> Scene:
    return Scene(**{"title": "Made-up", "narrative": "R2", "bin_ms": 10.0, "fps": 5, **changes})


def test_the_order_of_r2_follows_the_scene_then_the_reference_then_the_trials() -> None:
    assert conditions.condition_order(_scene(), _design()) == ["x", "y"]
    assert conditions.condition_order(_scene(), _design(reference="y")) == ["y", "x"]
    assert conditions.condition_order(_scene(conditions=["y", "x"]), _design()) == ["y", "x"]
    three = _design(("x", "y", "z", "y"))
    assert conditions.condition_order(_scene(conditions=["z", "y"]), three) == ["z", "y"]


@pytest.mark.parametrize(
    ("scene", "design", "message"),
    [
        (_scene(), Design(), "needs the condition of each trial"),
        (_scene(narrative="R1"), _design(), "shows no conditions side by side"),
        (_scene(), _design(("x", "y", "z", "y")), "R2 shows two"),
        (_scene(), _design(("x", "x", "x", "x")), "R2 shows two"),
        (_scene(conditions=["x", "w"]), _design(), "'w' labels no trial"),
        (_scene(conditions=["x", "y"]), _design(reference="y"), "the reference comes first"),
        (_scene(narrative="R3"), _design(("x", "y", "z", "y")), "R3 needs conditions"),
    ],
)
def test_what_cannot_be_shown_is_refused_with_the_reason(
    scene: Scene, design: Design, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        conditions.condition_order(scene, design)


def test_a_scene_checks_its_conditions(tmp_path: Path) -> None:
    assert _scene(conditions=["x", "y"]).problems() == []
    assert "holds a name twice" in "".join(_scene(conditions=["x", "x"]).problems())
    assert "shows 2 conditions" in "".join(_scene(conditions=["x", "y", "z"]).problems())
    assert "shows no conditions" in "".join(_scene(narrative="R1", conditions=["x"]).problems())
    wrong_reference = _scene(conditions=["x", "y"], reference_condition="y")
    assert "the reference comes first" in "".join(wrong_reference.problems())
    path = tmp_path / "scene.toml"
    path.write_text('narrative = "R3"\nconditions = ["x", "y", "z"]\n', encoding="utf-8")
    assert load_scene(path).conditions == ["x", "y", "z"]
    path.write_text('narrative = "R3"\nconditions = "x"\n', encoding="utf-8")
    with pytest.raises(SceneError, match="must be a list"):
        load_scene(path)


def test_each_condition_holds_its_own_trials_and_the_audit_sees_a_wrong_split() -> None:
    recording, design = _recording(), _design()
    parts = conditions.split_recording(recording, design, ["x", "y"])
    assert conditions.trials_of(design, "y") == [1, 3]
    assert np.array_equal(parts["y"].spikes["a"], recording.spikes["a"][[1, 3]])
    assert audit.check_conditions_against_design(recording, design, parts) == []
    swapped = {"x": parts["y"], "y": parts["x"]}
    assert "is not trial 0" in audit.check_conditions_against_design(recording, design, swapped)[0]
    short = {
        "x": parts["x"],
        "y": Recording(1.0, {pid: s[:1] for pid, s in parts["y"].spikes.items()}),
    }
    found = audit.check_conditions_against_design(recording, design, short)
    assert found and "condition 'y'" in found[0]


def test_one_scale_for_all_conditions() -> None:
    # Hand-made rates: the largest value anywhere is 40 (population b, condition y).
    timelines = {
        "x": Timeline(10.0, {"a": np.array([10.0, 20.0]), "b": np.array([0.0, 0.0])}),
        "y": Timeline(10.0, {"a": np.array([5.0, 5.0]), "b": np.array([40.0, 8.0])}),
    }
    scaled, norms = conditions.shared_scale(timelines, "global")
    assert norms == {"rate_hz:a": 40.0, "rate_hz:b": 40.0}
    assert scaled["x"][0]["a"].tolist() == [0.25, 0.5]
    assert scaled["y"][0]["b"].tolist() == [1.0, 0.2]
    # Local: each population by its own maximum over both conditions.
    scaled, norms = conditions.shared_scale(timelines, "local")
    assert norms == {"rate_hz:a": 20.0, "rate_hz:b": 40.0}
    assert scaled["x"][0]["a"].tolist() == [0.5, 1.0]
    assert scaled["y"][0]["a"].tolist() == [0.25, 0.25]
    # A population that never spikes anywhere is divided by 1, not by 0.
    silent = {"x": Timeline(10.0, {"a": np.zeros(2)}), "y": Timeline(10.0, {"a": np.zeros(2)})}
    scaled, norms = conditions.shared_scale(silent, "local")
    assert norms == {"rate_hz:a": 1.0} and scaled["x"][0]["a"].tolist() == [0.0, 0.0]


def test_frames_use_the_levels_they_are_given() -> None:
    timeline = Timeline(10.0, {"a": np.array([10.0, 20.0])})
    scaled = ({"a": np.array([0.25, 0.5])}, {})
    states = list(frame_states(timeline, fps=5, slowdown=10.0, scaled=scaled))
    assert states[0].levels == {"a": 0.25} and states[0].values_hz == {"a": 10.0}
    own = list(frame_states(timeline, fps=5, slowdown=10.0))
    assert own[0].levels == {"a": 0.5}


def test_r2_writes_the_rates_of_each_condition(tmp_path: Path) -> None:
    result = render_conditions(_network(), _recording(), _design(), _scene(), tmp_path, video=False)
    assert result.audit_problems == []
    numbers = json.loads((tmp_path / "numbers.json").read_text(encoding="utf-8"))
    x, y = numbers["conditions"]
    # Oracle, counted by hand on the made-up spikes, in bins of 10 ms.
    # x: both units of a spike at every step of the first bin: 1000 Hz, then 0.
    # y: one unit of two spikes at every step: 500 Hz in both bins; b: 1000 Hz.
    assert (x["name"], x["n_trials"], x["trials"]) == ("x", 2, [0, 2])
    assert x["rates_hz"] == {"a": [1000.0, 0.0], "b": [0.0, 0.0]}
    assert (y["name"], y["n_trials"], y["trials"]) == ("y", 2, [1, 3])
    assert y["rates_hz"] == {"a": [500.0, 500.0], "b": [1000.0, 1000.0]}
    assert numbers["normalisation_divisors"]["rate_hz:a"] == 1000.0
    assert numbers["trials_not_shown"] == 0
    assert "no statistical test" in numbers["what_this_is"]
    still = (tmp_path / "still.svg").read_text(encoding="utf-8")
    assert still.count("2 trials") == 2 and "all conditions" in still
    # The picture of one condition alone gives the same rates.
    alone = conditions.split_recording(_recording(), _design(), ["y"])["y"]
    rates = build_timeline(_network(), alone, _design(), 10.0).rates_hz
    assert rates["a"].tolist() == y["rates_hz"]["a"]


def test_r3_names_the_three_roles_and_leaves_out_the_other_trials(tmp_path: Path) -> None:
    recording = _recording()
    design = _design(("x", "y", "z", "w"), reference="x")
    scene = _scene(narrative="R3", conditions=["x", "z", "y"])
    result = render_all(_network(), recording, design, scene, tmp_path, video=False)
    assert result.audit_problems == []
    numbers = json.loads((tmp_path / "numbers.json").read_text(encoding="utf-8"))
    assert [(c["name"], c["role"]) for c in numbers["conditions"]] == [
        ("x", "reference"),
        ("z", "perturbation"),
        ("y", "rescue"),
    ]
    assert numbers["trials_not_shown"] == 1
    still = (tmp_path / "still.svg").read_text(encoding="utf-8")
    assert all(f"{role} - 1 trials" in still for role in ("reference", "perturbation", "rescue"))
    # One trial each: no interval anywhere, and the picture does not announce one.
    assert still.count("no interval") == 3 and "\u00b1" not in still


def test_render_all_draws_r2_and_refuses_what_it_does_not_draw(tmp_path: Path) -> None:
    render_all(_network(), _recording(), _design(), _scene(), tmp_path / "r2", video=False)
    numbers = json.loads((tmp_path / "r2" / "numbers.json").read_text(encoding="utf-8"))
    assert [c["name"] for c in numbers["conditions"]] == ["x", "y"]
    with pytest.raises(NotImplementedError, match="'R4', it is not implemented yet"):
        render_all(_network(), _recording(), _design(), _scene(narrative="R4"), tmp_path / "r4")
    with pytest.raises(NotImplementedError, match="render_training"):
        render_all(_network(), _recording(), _design(), _scene(narrative="R5"), tmp_path / "r5")
    assert not (tmp_path / "r4").exists() and not (tmp_path / "r5").exists()


def test_the_rendering_of_conditions_is_reproducible(tmp_path: Path) -> None:
    for name in ("one", "two"):
        recording, design = demo.demo_conditions("R3")
        scene = Scene(narrative="R3", conditions=list(demo.CONDITIONS))
        render_all(demo.demo_network(), recording, design, scene, tmp_path / name, video=False)
    first = (tmp_path / "one" / "still.svg").read_bytes()
    assert first == (tmp_path / "two" / "still.svg").read_bytes()
    assert first.count(b"<clipPath") == 3 * len(demo.demo_network().populations)
    # Every clip path has its own name: three networks are in one picture.
    ids = [part.split(b'"')[1] for part in first.split(b"<clipPath id=")[1:]]
    assert len(set(ids)) == len(ids)


def test_the_demo_conditions_are_valid_and_differ_where_the_model_was_changed() -> None:
    recording, design = demo.demo_conditions("R3", n_trials=40)
    recording.validate(demo.demo_network())
    design.validate(recording)
    assert design.conditions.count("control") == 40 and design.reference == "control"
    parts = conditions.split_recording(recording, design, list(demo.CONDITIONS))
    during = slice(250, 400)  # the stimulus, once the rates have settled
    exc = {name: float(part.spikes["exc"][:, during].mean()) for name, part in parts.items()}
    # Less inhibition raises the excitatory rate; a weaker input lowers it again.
    assert exc["weak inhibition"] > exc["control"]
    assert exc["weak inhibition, weak input"] < exc["weak inhibition"]
    with pytest.raises(ValueError, match="R2 and R3"):
        demo.demo_conditions("R1")


@pytest.mark.parametrize(("narrative", "n_conditions"), [("R2", 2), ("R3", 3)])
def test_the_demo_command_renders_conditions(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], narrative: str, n_conditions: int
) -> None:
    assert main(["demo", "-o", str(tmp_path), "--no-video", "--narrative", narrative]) == 0
    printed = capsys.readouterr().out
    assert "audit: rates recounted from spikes, pass" in printed and printed.isascii()
    numbers = json.loads((tmp_path / "numbers.json").read_text(encoding="utf-8"))
    assert len(numbers["conditions"]) == n_conditions
    assert numbers["provenance"]["scene"]["narrative"] == narrative


def test_the_video_of_conditions_has_one_frame_per_instant(tmp_path: Path) -> None:
    pytest.importorskip("resvg_py")
    pytest.importorskip("imageio_ffmpeg")
    if not render.has_h264():
        pytest.skip("this ffmpeg has no H.264 encoder")
    result = render_conditions(_network(), _recording(), _design(), _scene(), tmp_path)
    # 20 ms slowed 10 times at 5 frames per second: one frame.
    assert result.n_frames == 1 and (tmp_path / "video.mp4").stat().st_size > 0
    assert (tmp_path / "still.png").read_bytes().startswith(b"\x89PNG")
