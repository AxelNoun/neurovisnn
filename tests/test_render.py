"""Pixels and video. Skipped when the 'video' extra is not installed."""

from __future__ import annotations

from pathlib import Path

import pytest

from neurovisnn.core import notation, render

pytest.importorskip("resvg_py")


def test_fonts_are_shipped_with_the_package() -> None:
    files = render.font_files()
    assert len(files) == 2 and all(Path(f).is_file() for f in files)


def _svg(width: int, height: int, body: str = "") -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
        f'<rect width="{width}" height="{height}" fill="#fff"/>{body}</svg>'
    )


def test_rasterize_returns_a_png_of_the_declared_size() -> None:
    png = render.rasterize(_svg(64, 32))
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert int.from_bytes(png[16:20], "big") == 64 and int.from_bytes(png[20:24], "big") == 32


def test_rasterize_is_repeatable_and_uses_the_bundled_font() -> None:
    svg = notation.legend_svg()
    assert render.rasterize(svg) == render.rasterize(svg)
    with_text = _svg(200, 60, notation.text(10, 40, "Hz", 30))
    assert render.rasterize(with_text) != render.rasterize(_svg(200, 60))


def test_encode_mp4_is_repeatable_on_one_machine(tmp_path: Path) -> None:
    pytest.importorskip("imageio_ffmpeg")
    if not render.has_h264():
        pytest.skip("this ffmpeg build has no libx264")
    frames = [
        render.rasterize(_svg(128, 72, f'<circle cx="{20 + 8 * i}" cy="36" r="10"/>'))
        for i in range(6)
    ]
    first = render.encode_mp4(frames, tmp_path / "a.mp4", fps=6)
    second = render.encode_mp4(frames, tmp_path / "b.mp4", fps=6)
    data = first.read_bytes()
    assert len(data) > 500 and b"ftyp" in data[:32]
    assert data == second.read_bytes()


def test_encode_mp4_reports_ffmpeg_errors(tmp_path: Path) -> None:
    pytest.importorskip("imageio_ffmpeg")
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        render.encode_mp4([b"this is not a png"], tmp_path / "bad.mp4")
