"""The interactive page: the SVG frames of a rendering, one file, with a timeline."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest

from neurovisnn import demo
from neurovisnn.cli import main
from neurovisnn.core.model import Network, Population, Projection
from neurovisnn.core.page import page_html, write_page
from neurovisnn.core.pipeline import render_all
from neurovisnn.core.scene import Scene
from neurovisnn.modules.train.log import TrainingLog
from neurovisnn.modules.train.narrative import render_training


def _data(page: str) -> dict:
    """What the page holds, read back as its own script reads it."""
    found = re.search(r'<script type="application/json" id="frames">\n(.*)\n</script>', page)
    assert found is not None
    return json.loads(found.group(1))


def _frames(page: str) -> list[str]:
    data = _data(page)
    return [data["pictures"][index] for index in data["order"]]


class _Tags(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.loaded: list[tuple[str, str]] = []
        self.ids: list[str] = []
        self.open: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag not in ("meta", "input"):
            self.open.append(tag)
        for name, value in attrs:
            if name in ("src", "href", "action"):
                self.loaded.append((tag, value or ""))
            if name == "id":
                self.ids.append(value or "")

    def handle_endtag(self, tag: str) -> None:
        assert self.open.pop() == tag


def test_the_page_holds_its_frames_unchanged_and_writes_a_repeated_one_once() -> None:
    # A frame may hold anything, even what would close the script that carries it.
    frames = ["<svg>a</svg>", "<svg>b</script><!-- é --></svg>", "<svg>a</svg>", "<svg>a</svg>"]
    page = page_html(frames, title="A & B", fps=12, start=2)
    data = _data(page)
    assert _frames(page) == frames
    assert data["order"] == [0, 1, 0, 0] and len(data["pictures"]) == 2
    assert data["fps"] == 12 and data["start"] == 2
    assert "<title>A &amp; B</title>" in page
    assert page.count("</script>") == 3 and 'max="3"' in page and 'value="2"' in page


def test_the_page_is_one_file_that_loads_nothing() -> None:
    page = page_html(["<svg/>"], title="t", fps=30)
    tags = _Tags()
    tags.feed(page)
    assert tags.open == [] and tags.loaded == []
    assert sorted(tags.ids) == ["at", "font-licence", "frames", "play", "stage", "where"]
    # The two fonts of the package and their licence travel with the page.
    assert page.count("@font-face") == 2 and "Bitstream Vera" in page
    assert "url(http" not in page and "@import" not in page
    assert page == page_html(["<svg/>"], title="t", fps=30)


def test_a_page_that_cannot_be_played_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one frame"):
        page_html([], title="t", fps=30)
    with pytest.raises(ValueError, match="start is 2, the page has frames 0 to 1"):
        page_html(["a", "b"], title="t", fps=30, start=2)
    with pytest.raises(ValueError, match="fps must be at least 1"):
        page_html(["a"], title="t", fps=0)
    path = write_page(tmp_path / "page.html", ["<svg/>"], title="t", fps=30)
    assert b"\r" not in path.read_bytes()


def _render(tmp_path: Path, scene: Scene, **options: object):
    if scene.narrative in ("R2", "R3"):
        recording, design = demo.demo_conditions(scene.narrative)
        scene = replace(scene, conditions=list(dict.fromkeys(design.conditions)))
    else:
        recording, design = demo.demo_recording(), demo.demo_design()
    result = render_all(
        demo.demo_network(), recording, design, scene, tmp_path, video=False, **options
    )
    assert result.audit_problems == []
    return result


def test_the_page_of_r1_opens_on_the_still(tmp_path: Path) -> None:
    scene = demo.demo_scene()
    result = _render(tmp_path, scene, page=True, still_at_ms=300.0)
    assert result.files["page"] == "page.html"
    page = (tmp_path / "page.html").read_text(encoding="utf-8")
    frames, data = _frames(page), _data(page)
    assert len(frames) == result.n_frames == 180 and data["fps"] == scene.fps
    assert frames[data["start"]] == (tmp_path / "still.svg").read_text(encoding="utf-8")
    assert "t = 0 ms" in frames[0] and "t = 0 ms" not in frames[-1]


@pytest.mark.parametrize("narrative", ["R1", "R2", "R4"])
def test_the_frames_of_the_page_are_those_of_the_video(tmp_path: Path, narrative: str) -> None:
    """Rasterised one by one, the frames of the page give the hash of the frames of the video."""
    pytest.importorskip("resvg_py")
    pytest.importorskip("imageio_ffmpeg")
    from neurovisnn.core import render

    scene = replace(demo.demo_scene(), narrative=narrative, fps=5, slowdown=1.0)
    if narrative == "R4":
        scene = replace(scene, routes=[list(route) for route in demo.ROUTES])
    if narrative == "R2":
        recording, design = demo.demo_conditions("R2")
        scene = replace(scene, conditions=list(dict.fromkeys(design.conditions)))
    else:
        recording, design = demo.demo_recording(), demo.demo_design()
    result = render_all(demo.demo_network(), recording, design, scene, tmp_path, page=True)
    frames = _frames((tmp_path / "page.html").read_text(encoding="utf-8"))
    hashes = [render.sha256_of([render.rasterize(frame)]).encode() for frame in frames]
    assert len(frames) == result.n_frames
    assert render.sha256_of(hashes) == result.frames_sha256


@pytest.mark.parametrize(
    ("narrative", "still", "n_frames"),
    [("R2", "still.svg", 180), ("R3", "still.svg", 180), ("R4", "still_route_1.svg", 360)],
)
def test_every_narrative_of_render_all_writes_its_page(
    tmp_path: Path, narrative: str, still: str, n_frames: int
) -> None:
    scene = replace(demo.demo_scene(), narrative=narrative)
    if narrative == "R4":
        scene = replace(scene, routes=[list(route) for route in demo.ROUTES])
    result = _render(tmp_path, scene, page=True, still_at_ms=300.0)
    page = (tmp_path / "page.html").read_text(encoding="utf-8")
    frames, data = _frames(page), _data(page)
    assert len(frames) == result.n_frames == n_frames
    assert frames[data["start"]] == (tmp_path / still).read_text(encoding="utf-8")
    if narrative == "R4":
        assert "Route 1 of 2" in frames[0] and "Route 2 of 2" in frames[-1]


def test_no_page_unless_asked(tmp_path: Path) -> None:
    result = _render(tmp_path, demo.demo_scene())
    assert "page" not in result.files and not (tmp_path / "page.html").exists()


def _training(tmp_path: Path, **options: object):
    network = Network.build(
        [Population("input", 3, "stimulator"), Population("hidden", 4, "generic")],
        [Projection("input", "hidden"), Projection("hidden", "hidden")],
        name="made-up",
    )
    fractions = np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 0.005, 0.01, 0.02], [0.01, 0.02, 0.03, 0.04]])
    log = TrainingLog(
        epochs=np.array([1, 2, 3]),
        dt_ms=0.5,
        spike_fraction={"hidden": fractions},
        scalars={"validation": np.array([0.1, 0.5, 0.8])},
        evaluated_on="4 made-up recordings",
    )
    scene = Scene(title="Made-up run", narrative="R5", fps=5)
    return render_training(
        network, log, scene, tmp_path, population="hidden", frames_per_epoch=3, page=True, **options
    )


def test_the_page_of_a_training_run_holds_each_epoch_once(tmp_path: Path) -> None:
    result = _training(tmp_path, video=False, still_at_epoch=2)
    data = _data((tmp_path / "page.html").read_text(encoding="utf-8"))
    assert result.files["page"] == "page.html" and result.n_frames == 9
    assert data["order"] == [0, 0, 0, 1, 1, 1, 2, 2, 2] and len(data["pictures"]) == 3
    assert data["pictures"][data["order"][data["start"]]] == (tmp_path / "still.svg").read_text(
        encoding="utf-8"
    )


def test_the_frames_of_a_training_page_are_those_of_its_video(tmp_path: Path) -> None:
    pytest.importorskip("resvg_py")
    pytest.importorskip("imageio_ffmpeg")
    from neurovisnn.core import render

    result = _training(tmp_path)
    frames = _frames((tmp_path / "page.html").read_text(encoding="utf-8"))
    hashes = [render.sha256_of([render.rasterize(frame)]).encode() for frame in frames]
    assert render.sha256_of(hashes) == result.frames_sha256


def test_demo_page_from_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert main(["demo", "--no-video", "--page", "-o", str(tmp_path)]) == 0
    assert "page.html" in capsys.readouterr().out
    assert (tmp_path / "page.html").read_bytes().startswith(b"<!DOCTYPE html>")
