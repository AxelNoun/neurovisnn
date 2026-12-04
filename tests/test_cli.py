"""The command line, end to end, without the optional extras."""

from __future__ import annotations

from pathlib import Path

import pytest

from neurovisnn import __version__
from neurovisnn.cli import main


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["--version"])
    assert caught.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_modules_lists_the_two_questions(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["modules"]) == 0
    out = capsys.readouterr().out
    assert "Is the network training properly?" in out
    assert "How does the network compute" in out
    assert "NOT validated" in out
    assert out.isascii()


def test_legend_writes_an_svg(tmp_path: Path) -> None:
    target = tmp_path / "sub" / "legend.svg"
    assert main(["legend", "-o", str(target)]) == 0
    assert target.read_text(encoding="utf-8").startswith("<svg")


def test_propose_lists_three_layouts_with_suggestions(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["propose"]) == 0
    out = capsys.readouterr().out
    assert all(word in out for word in ("flow:", "anatomy:", "motif:", "R1:", "clustering:"))
    assert out.count("suggestion:") == 3
    assert out.isascii()


def test_demo_without_video(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["demo", "-o", str(tmp_path), "--no-video"]) == 0
    assert "audit: rates recounted from spikes, pass" in capsys.readouterr().out
    assert (tmp_path / "still.svg").is_file() and (tmp_path / "numbers.json").is_file()
    assert not (tmp_path / "video.mp4").exists()


def test_scene_command_accepts_a_good_file_and_explains_a_bad_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good, bad = tmp_path / "good.toml", tmp_path / "bad.toml"
    good.write_text('title = "ok"\n', encoding="utf-8")
    bad.write_text('status = "evidence"\ngrouping = "clustering"\n', encoding="utf-8")
    assert main(["scene", str(good)]) == 0
    assert main(["scene", str(bad)]) == 2
    assert "exploratory" in capsys.readouterr().err


def test_a_missing_file_is_an_error_not_a_traceback(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["scene", "does-not-exist.toml"]) == 2
    assert "error:" in capsys.readouterr().err


def test_doctor_runs(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "[ok] modules found" in out and out.isascii()
