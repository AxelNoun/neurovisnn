"""scripts/compare_renders.py: what must be the same on two machines, and what need not."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import compare_renders

    yield compare_renders
    sys.modules.pop("compare_renders", None)


def _rendering(folder: Path, **changes: object) -> Path:
    """A made-up output folder; ``changes`` replace keys of its provenance or its files."""
    folder.mkdir(parents=True)
    provenance = {
        "python": "3.13.0",
        "platform": folder.name,
        "numpy": "2.5.5",
        "scene": {"title": "t", "bin_ms": 10.0},
        "n_frames": 3,
        "frames_sha256": "aa" * 32,
        "video_sha256": folder.name.encode().hex().ljust(64, "0"),
    }
    files = {"still.svg": "<svg/>", "still.png": "png", "network.svg": "<svg></svg>"}
    rates = changes.pop("rates", [1.0, 2.0])
    for key, value in changes.items():
        target = files if key in files or "." in key else provenance
        if value is None:
            target.pop(key, None)
        else:
            target[key] = value
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    numbers = {"provenance": provenance, "rates_hz": {"exc": rates}}
    (folder / "numbers.json").write_text(json.dumps(numbers), encoding="utf-8")
    return folder


def test_two_machines_agree_whatever_their_video_file(script, tmp_path: Path) -> None:
    folders = [_rendering(tmp_path / name) for name in ("linux", "windows", "macos")]
    problems, report = script.compare(folders)
    assert problems == []
    assert report[1] == "sha256 of the frames: " + "aa" * 32
    assert "video.mp4, not required to be the same: 3 different file(s)" in report
    assert script.main([str(folder) for folder in folders]) == 0


def test_every_difference_is_named_with_the_machines_that_hold_it(script, tmp_path: Path) -> None:
    folders = [
        _rendering(tmp_path / "linux"),
        _rendering(tmp_path / "windows", frames_sha256="bb" * 32, rates=[1.0, 2.5]),
        _rendering(tmp_path / "macos", **{"still.png": "other"}),
    ]
    problems, report = script.compare(folders)
    assert problems == [
        "numbers.json/provenance/frames_sha256 is not the same everywhere",
        "numbers.json/rates_hz/exc is not the same everywhere",
        "still.png is not the same everywhere",
    ]
    text = "\n".join(report)
    assert '"bbbbbbbbbbbbbbb in windows' in text and "in linux, macos" in text
    assert "sha256 of the frames" not in text
    assert script.main([str(folder) for folder in folders]) == 1


def test_a_file_that_one_machine_lacks_is_a_difference(script, tmp_path: Path) -> None:
    folders = [_rendering(tmp_path / "a"), _rendering(tmp_path / "b", **{"network.svg": None})]
    problems, report = script.compare(folders)
    assert problems == ["network.svg is not the same everywhere"]
    assert "  network.svg: absent in b" in report


def test_folders_are_named_by_what_tells_them_apart(script, tmp_path: Path) -> None:
    # The layout of the continuous integration: one folder per system, one per narrative.
    folders = [tmp_path / system / "demo-r4" for system in ("demo-linux-py3.13", "demo-macos")]
    assert script.labels(folders) == ["demo-linux-py3.13", "demo-macos"]
    assert script.labels([tmp_path / "a", tmp_path / "b" / "c"]) == ["a", "b/c"]
    for folder in folders:
        _rendering(folder)
    assert script.compare(folders)[0] == []


def test_what_cannot_be_compared_is_refused(script, tmp_path: Path) -> None:
    one = _rendering(tmp_path / "one")
    assert "at least two folders" in script.compare([one])[0][0]
    (tmp_path / "empty").mkdir()
    assert "no numbers.json" in script.compare([one, tmp_path / "empty"])[0][0]
    assert "is given twice" in script.compare([one, tmp_path / "x" / ".." / "one"])[0][0]
    # Without the video no frame was rasterised: the main claim cannot be checked.
    silent = [
        _rendering(tmp_path / name, frames_sha256=None, video_sha256=None) for name in ("c", "d")
    ]
    problems, report = script.compare(silent)
    assert problems == [
        "no hash of the frames in ['c', 'd']: render with the video "
        "(pip install 'neurovisnn[video]', no --no-video)"
    ]
    assert not any("video.mp4" in line for line in report)


def test_two_real_renderings_of_the_demo_agree(script, tmp_path: Path) -> None:
    pytest.importorskip("resvg_py")
    pytest.importorskip("imageio_ffmpeg")
    from dataclasses import replace

    from neurovisnn import demo
    from neurovisnn.core.pipeline import render_all

    scene = replace(demo.demo_scene(), fps=5, slowdown=1.0)
    for name in ("first", "second"):
        render_all(
            demo.demo_network(),
            demo.demo_recording(),
            demo.demo_design(),
            scene,
            tmp_path / name,
        )
    problems, report = script.compare([tmp_path / "first", tmp_path / "second"])
    assert problems == []
    assert "video.mp4, not required to be the same: 1 different file(s)" in report
