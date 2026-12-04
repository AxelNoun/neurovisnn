"""From SVG frames to pixels and to an MP4 file. No browser involved.

Each frame is rasterised by resvg (through ``resvg_py``) with the fonts shipped
in this package, never the system fonts, so text looks the same everywhere.
Frames are then piped to ffmpeg (through ``imageio-ffmpeg``) and encoded in
H.264, yuv420p, the combination that plays almost everywhere.

Both dependencies are optional: ``pip install "neurovisnn[video]"``.
"""

from __future__ import annotations

import hashlib
import subprocess
from collections.abc import Iterable
from importlib import resources
from pathlib import Path

from neurovisnn.core.errors import MissingExtra

__all__ = [
    "MissingExtra",
    "encode_mp4",
    "ffmpeg_executable",
    "font_files",
    "has_h264",
    "rasterize",
    "require_video",
    "sha256_of",
]

_FONTS = ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")


def font_files() -> list[str]:
    """Paths of the fonts shipped with the package."""
    root = resources.files("neurovisnn") / "fonts"
    paths = [str(root / name) for name in _FONTS]
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"bundled font(s) not found: {missing}")
    return paths


def rasterize(svg: str) -> bytes:
    """Render an SVG string to PNG bytes at its own pixel size."""
    try:
        import resvg_py
    except ImportError as exc:
        raise MissingExtra("resvg_py", "video") from exc
    png = resvg_py.svg_to_bytes(
        svg_string=svg,
        skip_system_fonts=True,
        font_files=font_files(),
        sans_serif_family="DejaVu Sans",
    )
    return bytes(png)


def require_video() -> None:
    """Fail early, before anything is written, if the video extra is missing."""
    try:
        import resvg_py  # noqa: F401
    except ImportError as exc:
        raise MissingExtra("resvg_py", "video") from exc
    ffmpeg_executable()


def ffmpeg_executable() -> str:
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise MissingExtra("imageio-ffmpeg", "video") from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def has_h264() -> bool:
    """Whether the available ffmpeg can encode H.264 with libx264."""
    result = subprocess.run(
        [ffmpeg_executable(), "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
    )
    return "libx264" in result.stdout


def encode_mp4(frames: Iterable[bytes], path: str | Path, *, fps: int = 30, crf: int = 18) -> Path:
    """Encode PNG frames into an H.264 MP4 file.

    The flags aim at a file that depends only on its frames: one thread, no
    metadata, bit-exact muxing. On one machine, encoding the same frames twice
    gives the same bytes; identity across machines is not guaranteed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg_executable(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "image2pipe",
        "-framerate",
        str(fps),
        "-c:v",
        "png",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-threads",
        "1",
        "-movflags",
        "+faststart",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-map_metadata",
        "-1",
        str(path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for frame in frames:
            process.stdin.write(frame)
        process.stdin.close()
    except BrokenPipeError:
        pass  # ffmpeg stopped early; its error message is reported below
    stderr = process.stderr.read().decode("utf-8", "replace") if process.stderr else ""
    code = process.wait()
    if code != 0 or not path.is_file():
        raise RuntimeError(f"ffmpeg failed (exit code {code}): {stderr.strip() or 'no message'}")
    return path


def sha256_of(chunks: Iterable[bytes]) -> str:
    """SHA-256 of a sequence of byte strings, in order."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk)
    return digest.hexdigest()
