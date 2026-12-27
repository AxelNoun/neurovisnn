"""Training log and narrative R5: oracles and behaviour.

The expected values of the oracles are obtained by counting, written out in
each test. No value below comes from running the functions under test.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from neurovisnn.core import render
from neurovisnn.core.draw import Series, series_panel
from neurovisnn.core.model import Network, Population, Projection
from neurovisnn.core.scene import Scene
from neurovisnn.modules.train.indicators import dead_neuron_ratio, spike_fraction
from neurovisnn.modules.train.log import (
    TrainingLog,
    TrainingLogError,
    check_series_against_log,
    dead_neuron_ratio_by_epoch,
    load_training_log,
    mean_rate_hz_by_epoch,
    save_training_log,
    silent_unit_ratio_by_epoch,
)
from neurovisnn.modules.train.narrative import MAX_TRACES, EpochTrace, render_training


def _fractions() -> np.ndarray:
    """3 epochs, 4 units, built by hand around the threshold 0.01."""
    return np.array(
        [
            [0.0, 0.0, 0.0, 0.0],  # all silent
            [0.0, 0.005, 0.01, 0.02],  # one silent, two strictly below 0.01
            [0.01, 0.02, 0.03, 0.04],  # none below: the threshold is strict
        ]
    )


def test_dead_neuron_ratio_by_epoch_counts_units_strictly_below_the_threshold():
    assert dead_neuron_ratio_by_epoch(_fractions(), tau_dead=0.01).tolist() == [1.0, 0.5, 0.0]


def test_silent_unit_ratio_by_epoch_counts_units_without_a_spike():
    assert silent_unit_ratio_by_epoch(_fractions()).tolist() == [1.0, 0.25, 0.0]


def test_mean_rate_follows_the_time_step():
    # Mean fraction of the last epoch: 0.025 spike per step. At 0.5 ms a second
    # holds 2000 steps, so 50 Hz; at 1 ms, 25 Hz.
    assert mean_rate_hz_by_epoch(_fractions(), 0.5).tolist() == pytest.approx([0.0, 17.5, 50.0])
    assert mean_rate_hz_by_epoch(_fractions(), 1.0)[2] == pytest.approx(25.0)


def test_one_epoch_agrees_with_the_indicator_on_spikes():
    # 2 trials of 100 steps, 5 units; unit k spikes on k steps of the first trial.
    spikes = np.zeros((2, 100, 5), dtype=np.uint8)
    for k in range(5):
        spikes[0, :k, k] = 1
    by_epoch = dead_neuron_ratio_by_epoch(spike_fraction(spikes)[None, :], tau_dead=0.01)
    # Fractions are 0, 1/200, 2/200, 3/200, 4/200: two are strictly below 0.01.
    assert by_epoch.tolist() == [0.4]
    assert dead_neuron_ratio(spikes, tau_dead=0.01) == 0.4


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError, match="tau_dead"):
        dead_neuron_ratio_by_epoch(_fractions(), tau_dead=1.5)
    with pytest.raises(ValueError, match="at least one unit"):
        silent_unit_ratio_by_epoch(np.zeros((3, 0)))
    with pytest.raises(ValueError, match="dt_ms"):
        mean_rate_hz_by_epoch(_fractions(), 0.0)


def _log(**changes) -> TrainingLog:
    values = {
        "epochs": np.array([1, 2, 3]),
        "dt_ms": 0.5,
        "spike_fraction": {"hidden": _fractions()},
        "scalars": {"validation": np.array([0.1, 0.5, 0.8])},
        "evaluated_on": "4 made-up recordings",
    }
    return TrainingLog(**{**values, **changes})


def test_a_valid_log_has_no_problem():
    assert _log().problems() == []


def test_every_problem_of_a_log_is_listed():
    log = _log(
        epochs=np.array([1, 1, 3]),
        dt_ms=0.0,
        scalars={"validation": np.array([0.1, np.nan, 0.8]), "short": np.array([0.1])},
        spike_fraction={"hidden": np.array([[0.0], [1.5], [0.2]]), "other": np.zeros((2, 4))},
    )
    problems = log.problems()
    assert len(problems) == 6
    with pytest.raises(TrainingLogError, match="strictly increasing"):
        log.validate()


def test_an_empty_log_is_refused():
    assert _log(epochs=np.array([], dtype=int)).problems() == [
        "the log holds no epoch: give at least one"
    ]


def test_the_audit_passes_on_the_right_series_and_names_a_wrong_one():
    log = _log()
    fractions = log.spike_fraction["hidden"]
    series = {
        "dead": dead_neuron_ratio_by_epoch(fractions),
        "silent": silent_unit_ratio_by_epoch(fractions),
        "rate_hz": mean_rate_hz_by_epoch(fractions, log.dt_ms),
    }
    assert check_series_against_log(log, "hidden", **series) == []
    series["dead"] = series["dead"].copy()
    series["dead"][1] = 0.75
    problems = check_series_against_log(log, "hidden", **series)
    assert len(problems) == 1
    assert "epoch 2" in problems[0] and "dead neuron ratio" in problems[0]


def test_a_panel_draws_its_curves_up_to_the_cursor():
    full = "".join(
        series_panel((100, 100, 400, 200), [1, 2, 3, 4, 5], [Series("a", [0, 0.25, 0.5, 0.75, 1])])
    )
    part = "".join(
        series_panel(
            (100, 100, 400, 200),
            [1, 2, 3, 4, 5],
            [Series("a", [0, 0.25, 0.5, 0.75, 1])],
            upto=2,
            marks=[(2, "early"), (4, "late")],
        )
    )
    # Epoch 1 is on the left edge and 0 at the bottom; epoch 5 and 1 are opposite.
    assert 'points="100.00,300.00 200.00,250.00 300.00,200.00 400.00,150.00 500.00,100.00"' in full
    assert 'points="100.00,300.00 200.00,250.00 300.00,200.00"' in part
    assert "a: 100.0 %" in full and "a: 50.0 %" in part
    assert "early" in part and "late" not in part
    assert "stroke-dasharray" not in full + part


def test_a_panel_refuses_a_curve_of_the_wrong_length():
    with pytest.raises(ValueError, match="2 values for 3 positions"):
        series_panel((0, 0, 10, 10), [1, 2, 3], [Series("a", [0, 1])])


def _network() -> Network:
    return Network.build(
        [
            Population(id="input", size=3, kind="stimulator"),
            Population(id="hidden", size=4, kind="generic"),
        ],
        [Projection(source="input", target="hidden"), Projection(source="hidden", target="hidden")],
        name="made-up",
    )


def test_render_training_writes_the_numbers_it_shows(tmp_path):
    scene = Scene(title="Made-up run", narrative="R5")
    result = render_training(
        _network(),
        _log(),
        scene,
        tmp_path,
        population="hidden",
        accuracies=("validation",),
        marks={"kept": 2},
        video=False,
        still_at_epoch=2,
        extra_numbers={"note": "made up"},
    )
    assert result.audit_problems == []
    assert result.n_frames == 9
    numbers = json.loads((tmp_path / "numbers.json").read_text(encoding="utf-8"))
    assert numbers["dead_neuron_ratio"] == [1.0, 0.5, 0.0]
    assert numbers["silent_unit_ratio"] == [1.0, 0.25, 0.0]
    assert numbers["mean_rate_hz"] == pytest.approx([0.0, 17.5, 50.0])
    assert numbers["tau_dead_in_hz_at_this_dt"] == 20.0
    assert numbers["still_at_epoch"] == 2
    assert numbers["extra"] == {"note": "made up"}
    assert numbers["audit"] == {"series_recounted_from_spike_fractions": "pass"}
    still = (tmp_path / "still.svg").read_text(encoding="utf-8")
    assert "epoch 2 of 3" in still
    assert "below 20 Hz: 50.0 %" in still and "silent: 25.0 %" in still
    assert "validation: 50.0 %" in still and "kept: epoch 2" in still
    assert "17.5 Hz" in still
    assert "ILLUSTRATION" in still


def test_render_training_is_reproducible(tmp_path):
    scene = Scene(title="Made-up run", narrative="R5")
    for name in ("a", "b"):
        render_training(
            _network(), _log(), scene, tmp_path / name, population="hidden", video=False
        )
    assert (tmp_path / "a" / "still.svg").read_bytes() == (
        tmp_path / "b" / "still.svg"
    ).read_bytes()


def test_render_training_lists_what_is_wrong():
    with pytest.raises(ValueError) as error:
        render_training(
            _network(),
            _log(),
            Scene(narrative="R1"),
            "unused",
            population="readout",
            accuracies=("test",),
            marks={"kept": 7},
            video=False,
        )
    message = str(error.value)
    for expected in ("'R5'", "'readout' is not in the network", "no scalar 'test'", "epoch 7"):
        assert expected in message


@pytest.mark.parametrize("drawn", ["within_loops", "named"])
def test_render_training_refuses_a_drawing_that_leaves_projections_out(tmp_path, drawn):
    """R5 draws every projection (D059): the scene alone accepts 'named' with 'anatomy'."""
    scene = Scene(narrative="R5", layout="anatomy", projections_drawn=drawn)
    assert scene.problems() == []
    with pytest.raises(ValueError, match="draws every projection"):
        render_training(_network(), _log(), scene, tmp_path, population="hidden", video=False)
    assert list(tmp_path.iterdir()) == []


def test_render_training_video_holds_each_epoch(tmp_path):
    pytest.importorskip("resvg_py")
    pytest.importorskip("imageio_ffmpeg")
    if not render.has_h264():
        pytest.skip("this ffmpeg has no H.264 encoder")
    scene = Scene(title="Made-up run", narrative="R5", fps=5)
    result = render_training(
        _network(), _log(), scene, tmp_path, population="hidden", frames_per_epoch=2
    )
    assert result.n_frames == 6
    assert (tmp_path / "video.mp4").stat().st_size > 0
    assert (tmp_path / "still.png").read_bytes().startswith(b"\x89PNG")


def test_a_panel_puts_its_ticks_on_the_first_position_and_on_round_values():
    import re

    svg = "".join(series_panel((0, 0, 398, 100), list(range(1, 201)), [Series("a", [0.5] * 200)]))
    ticks = re.findall(r'text-anchor="middle"[^>]*>([^<]+)</text>', svg)
    assert ticks == ["1", "50", "100", "150", "200"]


def test_a_log_written_to_a_file_is_read_back_identical(tmp_path):
    # 0.1 + 0.2 is not 0.3 in floating point: the file must keep every digit.
    log = _log(scalars={"validation": np.array([0.1 + 0.2, 1 / 3, 0.8])})
    back = load_training_log(save_training_log(log, tmp_path / "log.json"))
    assert np.array_equal(back.epochs, log.epochs) and back.dt_ms == log.dt_ms
    assert back.evaluated_on == log.evaluated_on
    assert np.array_equal(back.scalars["validation"], log.scalars["validation"])
    assert np.array_equal(back.spike_fraction["hidden"], log.spike_fraction["hidden"])


def test_a_log_file_can_be_written_without_neurovisnn(tmp_path):
    path = tmp_path / "by_hand.json"
    path.write_text(
        '{"format": "neurovisnn-training-log", "version": 1, "dt_ms": 0.5, "epochs": [1, 2], '
        '"spike_fraction": {"hidden": [[0.0, 0.01], [0.0, 0.02]]}}',
        encoding="utf-8",
    )
    log = load_training_log(path)
    assert log.n_epochs == 2 and log.scalars == {} and log.evaluated_on == ""
    assert dead_neuron_ratio_by_epoch(log.spike_fraction["hidden"]).tolist() == [0.5, 0.5]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("not json", "is not a JSON file"),
        ("[1, 2]", "is not a training log"),
        ('{"format": "something else"}', "is not a training log"),
        ('{"format": "neurovisnn-training-log", "version": 2}', "reads version 1"),
        (
            '{"format": "neurovisnn-training-log", "version": 1, "epoch": [1], "dt_ms": "x"}',
            "unknown key 'epoch'",
        ),
        (
            '{"format": "neurovisnn-training-log", "version": 1, "dt_ms": 1, "epochs": [1, 2], '
            '"spike_fraction": {"hidden": [[0.1, 0.2], [0.1]]}}',
            "could not be read|expected",
        ),
        (
            '{"format": "neurovisnn-training-log", "version": 1, "dt_ms": 1, "epochs": [1], '
            '"spike_fraction": {"hidden": [[1.5]]}}',
            r"must be in \[0, 1\]",
        ),
    ],
)
def test_a_bad_log_file_is_refused_with_the_reason(tmp_path, content, message):
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(TrainingLogError, match=message):
        load_training_log(path)


def test_a_bad_log_file_lists_all_its_structural_problems(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(
        '{"format": "neurovisnn-training-log", "version": 1, "epoch": [1], "dt_ms": "x"}',
        encoding="utf-8",
    )
    with pytest.raises(TrainingLogError) as caught:
        load_training_log(path)
    text = str(caught.value)
    assert all(part in text for part in ("unknown key 'epoch'", "missing key 'epochs'", "'dt_ms'"))


def test_a_panel_can_hide_its_values_and_write_its_marks_at_the_top():
    box, xs, curve = (100, 100, 400, 200), [1, 2, 3, 4, 5], [Series("a", [0, 0.01, 0.02, 0.01, 0])]
    plain = "".join(series_panel(box, xs, curve, y_max=0.02, marks=[(2, "one"), (4, "two")]))
    quiet = "".join(
        series_panel(
            box,
            xs,
            curve,
            y_max=0.02,
            marks=[(2, "one"), (4, "two")],
            show_values=False,
            marks_at_top=True,
        )
    )
    assert "a: 0.0 %" in plain and "a: " not in quiet and ">a<" in quiet
    # A panel that stops at 2 % has its ticks at 0.5 %, not at a rounded "0 %" twice.
    for label in ("0 %", "0.5 %", "1 %", "1.5 %", "2 %"):
        assert f">{label}<" in plain
    # Bottom: 12 above the lower edge, the second label 26 higher. Top: 26 and 52 under the edge.
    assert 'y="288.00"' in plain and 'y="262.00"' in plain
    assert 'y="126.00"' in quiet and 'y="152.00"' in quiet
    assert 'y="288.00"' not in quiet
    assert 'stroke-width="7"' not in plain + quiet
    haloed = series_panel(box, xs, curve, y_max=0.02, marks=[(2, "one")], mark_halo=True)
    joined = "".join(haloed)
    # The halo, then the label, both before the curve: a label never hides a value.
    assert joined.count(">one<") == 2 and joined.count('stroke="#ffffff" stroke-width="7"') == 1
    assert joined.rindex(">one<") < joined.index("<polyline")
    under = "".join(
        series_panel(box, xs, curve, y_max=0.02, marks=[(2, "one"), (4, "two")], marks_below=True)
    )
    # Both labels on one line under the axis (300 + 60), none inside the panel.
    assert 'x="100.00" y="360.00"' in under and ">one - two<" in under
    assert ">one<" not in under and ">two<" not in under


def _traces(n_epochs: int = 3) -> list[EpochTrace]:
    steps = np.arange(1, 6)
    rising = np.outer(np.arange(1, n_epochs + 1) / n_epochs, np.linspace(0.0, 1.0, 5))
    return [
        EpochTrace(
            title="Made-up trace",
            x_values=steps,
            x_label="time step",
            curves={"first": rising, "second": rising / 2},
            marks={"here": np.arange(2, 2 + n_epochs)},
            note="made up",
        )
    ]


def test_render_training_draws_the_traces_of_the_current_epoch(tmp_path):
    scene = Scene(title="Made-up run", narrative="R5")
    common = dict(population="hidden", video=False, still_at_epoch=2)
    render_training(_network(), _log(), scene, tmp_path / "plain", **common)
    result = render_training(
        _network(),
        _log(),
        scene,
        tmp_path / "traces",
        traces=_traces(),
        not_shown=["something else"],
        **common,
    )
    assert result.audit_problems == []
    still = (tmp_path / "traces" / "still.svg").read_text(encoding="utf-8")
    plain = (tmp_path / "plain" / "still.svg").read_text(encoding="utf-8")
    assert "Made-up trace" in still and "Made-up trace" not in plain
    assert ">first<" in still and ">second<" in still and ">here<" in still
    # Epoch 2 of 3: the first curve ends at 2/3 of the panel, the mark is at step 3.
    panel_left, panel_width, top, height = 150.0, 400.0, 824.0, 120.0
    assert f"{panel_left + panel_width:.2f},{top + height - 2 / 3 * height:.2f}" in still
    assert f'd="M{panel_left + panel_width / 2:.2f} {top:.2f}L' in still
    assert "stroke-dasharray" not in still
    numbers = json.loads((tmp_path / "traces" / "numbers.json").read_text(encoding="utf-8"))
    assert numbers["not_shown"] == ["something else"]
    assert numbers["traces"] == [
        {
            "title": "Made-up trace",
            "x_label": "time step",
            "note": "made up",
            "audit": "drawn as given by the caller, not recounted",
            "curves": ["first", "second"],
            "marks_by_epoch": {"here": [2.0, 3.0, 4.0]},
        }
    ]
    plain_numbers = json.loads((tmp_path / "plain" / "numbers.json").read_text(encoding="utf-8"))
    assert "traces" not in plain_numbers and len(plain_numbers["not_shown"]) == 2


def test_render_training_refuses_a_trace_it_would_have_to_change():
    good = _traces()[0]
    bad = [
        EpochTrace("too high", good.x_values, "x", {"a": np.full((3, 5), 1.5)}),
        EpochTrace("wrong shape", good.x_values, "x", {"a": np.zeros((2, 5))}),
        EpochTrace("no curve", good.x_values, "x", {}),
        EpochTrace("bad mark", good.x_values, "x", {"a": np.zeros((3, 5))}, marks={"m": [1.0]}),
    ]
    with pytest.raises(ValueError) as error:
        render_training(
            _network(),
            _log(),
            Scene(narrative="R5"),
            "unused",
            population="hidden",
            video=False,
            traces=bad,
        )
    message = str(error.value)
    assert f"at most {MAX_TRACES} traces" in message
    for expected in (
        "'too high', curve 'a' must be finite and in [0, 1]",
        "'wrong shape', curve 'a' has shape (2, 5), expected (3, 5)",
        "'no curve' holds no curve",
        "'bad mark', mark 'm' needs one finite position per epoch",
    ):
        assert expected in message
