"""The audit recounts what is shown; the pipeline refuses to render on a failed audit."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from neurovisnn import demo
from neurovisnn.core import audit, pipeline
from neurovisnn.core.model import Design, Recording
from neurovisnn.core.scene import Scene


def test_audit_passes_on_rates_computed_from_the_spikes() -> None:
    network, recording = demo.demo_network(), demo.demo_recording()
    timeline = pipeline.build_timeline(network, recording, demo.demo_design(), bin_ms=10.0)
    assert audit.check_rates_against_counts(recording, timeline) == []


def test_audit_catches_a_rate_that_does_not_match_the_spikes() -> None:
    network, recording = demo.demo_network(), demo.demo_recording()
    timeline = pipeline.build_timeline(network, recording, demo.demo_design(), bin_ms=10.0)
    timeline.rates_hz["exc"] = timeline.rates_hz["exc"].copy()
    timeline.rates_hz["exc"][7] += 0.5
    problems = audit.check_rates_against_counts(recording, timeline)
    assert len(problems) == 1 and "population 'exc', bin 7" in problems[0]


def test_audit_catches_a_missing_population_and_a_bad_step() -> None:
    network, recording = demo.demo_network(), demo.demo_recording()
    timeline = pipeline.build_timeline(network, recording, demo.demo_design(), bin_ms=10.0)
    del timeline.rates_hz["inh"]
    assert any("'inh'" in p for p in audit.check_rates_against_counts(recording, timeline))
    timeline.step_ms = 2.5
    assert "whole number" in audit.check_rates_against_counts(recording, timeline)[0]


def test_demo_data_is_repeatable_and_valid() -> None:
    first, second = demo.demo_recording(seed=3), demo.demo_recording(seed=3)
    assert all(np.array_equal(first.spikes[k], second.spikes[k]) for k in first.spikes)
    assert not np.array_equal(first.spikes["exc"], demo.demo_recording(seed=4).spikes["exc"])
    first.validate(demo.demo_network())
    demo.demo_design().validate(first)


def test_the_stimulus_raises_the_rates_of_the_demo() -> None:
    timeline = pipeline.build_timeline(
        demo.demo_network(), demo.demo_recording(), demo.demo_design(), bin_ms=100.0
    )
    for pid in ("input", "exc", "inh"):
        baseline, stimulus = timeline.rates_hz[pid][1], timeline.rates_hz[pid][3]
        assert stimulus > 2 * baseline


def test_pipeline_writes_svg_and_numbers_without_the_video_extra(tmp_path: Path) -> None:
    result = pipeline.render_all(
        demo.demo_network(),
        demo.demo_recording(),
        demo.demo_design(),
        demo.demo_scene(),
        tmp_path,
        footer=demo.FOOTER,
        video=False,
    )
    assert result.audit_problems == []
    assert result.n_frames == 180
    assert set(result.files) == {"network", "still_svg", "numbers"}
    still = (tmp_path / "still.svg").read_text(encoding="utf-8")
    ET.fromstring(still)
    assert "ILLUSTRATION - Synthetic demo data" in still
    numbers = json.loads((tmp_path / "numbers.json").read_text(encoding="utf-8"))
    assert numbers["provenance"]["scene"]["status"] == "illustration"
    assert len(numbers["rates_hz"]["exc"]) == 60
    assert numbers["normalisation_divisors"]["rate_hz:exc"] == pytest.approx(
        max(max(v) for v in numbers["rates_hz"].values())
    )
    assert "extra" not in numbers


def test_extra_numbers_are_written_as_given(tmp_path: Path) -> None:
    extra = {"train": {"dead_neuron_ratio": 0.25, "units": [1, 2]}}
    pipeline.render_all(
        demo.demo_network(),
        demo.demo_recording(),
        demo.demo_design(),
        demo.demo_scene(),
        tmp_path,
        video=False,
        extra_numbers=extra,
    )
    numbers = json.loads((tmp_path / "numbers.json").read_text(encoding="utf-8"))
    assert numbers["extra"] == extra


def test_pipeline_is_repeatable(tmp_path: Path) -> None:
    for name in ("a", "b"):
        pipeline.render_all(
            demo.demo_network(),
            demo.demo_recording(),
            demo.demo_design(),
            demo.demo_scene(),
            tmp_path / name,
            video=False,
        )
    for file in ("network.svg", "still.svg"):
        assert (tmp_path / "a" / file).read_bytes() == (tmp_path / "b" / file).read_bytes()


def test_pipeline_renders_nothing_when_the_audit_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def wrong_rate(spikes: np.ndarray, dt_ms: float, bin_ms: float) -> np.ndarray:
        return real_rate(spikes, dt_ms, bin_ms) * 1.01

    real_rate = pipeline.population_rate
    monkeypatch.setattr(pipeline, "population_rate", wrong_rate)
    result = pipeline.render_all(
        demo.demo_network(),
        demo.demo_recording(),
        demo.demo_design(),
        demo.demo_scene(),
        tmp_path / "nothing",
        video=False,
    )
    assert result.audit_problems and result.files == {}
    assert not (tmp_path / "nothing").exists()


def test_a_bin_that_does_not_fit_the_time_step_is_refused(tmp_path: Path) -> None:
    recording = Recording(4.0, {"exc": np.zeros((1, 50, 80), dtype=np.uint8)})
    with pytest.raises(ValueError, match="whole number of steps"):
        pipeline.render_all(
            demo.demo_network(), recording, Design(), Scene(bin_ms=10.0), tmp_path, video=False
        )


def test_unknown_layout_is_refused(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="not implemented yet"):
        pipeline.render_all(
            demo.demo_network(),
            demo.demo_recording(),
            demo.demo_design(),
            Scene(layout="anatomy"),
            tmp_path,
            video=False,
        )
