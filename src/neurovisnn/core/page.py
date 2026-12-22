"""The frames of a rendering in one HTML page, with a timeline to move through them.

The page holds the SVG frames as :mod:`neurovisnn.core.draw` wrote them and shows
one at a time. Nothing is drawn or computed in the page: its script only puts the
frame asked for on screen. The page is therefore the same drawing as the video,
before the rasteriser and the encoder.

One file, no network access: the two fonts of the package are written into it, so
that the text has the widths the layout counted on, whatever fonts the reader has.
A browser is needed to read the page, not to make it.
"""

from __future__ import annotations

import base64
import html
import json
from collections.abc import Iterable
from importlib import resources
from pathlib import Path

__all__ = ["page_html", "write_page"]

_FONTS = (("DejaVuSans.ttf", 400), ("DejaVuSans-Bold.ttf", 700))
_LICENCE = "LICENSE-DejaVu.txt"

_STYLE = """
body{margin:0;background:#fdfdfc;color:#1c1c1c;font-family:"DejaVu Sans",sans-serif}
main{max-width:1280px;margin:0 auto;padding:16px}
#stage svg{display:block;width:100%;height:auto}
.bar{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-top:8px}
.bar input{flex:1 1 220px;min-width:0}
.bar button{font:inherit;min-width:5.5em;padding:4px 8px}
.bar output{min-width:9em;text-align:right;font-variant-numeric:tabular-nums}
.note{color:#5a5a5a;font-size:14px;line-height:1.4}
"""

_SCRIPT = """
"use strict";
const data = JSON.parse(document.getElementById("frames").textContent);
const stage = document.getElementById("stage");
const at = document.getElementById("at");
const play = document.getElementById("play");
const where = document.getElementById("where");
const last = data.order.length - 1;
let timer = null;
function show(index) {
  at.value = index;
  stage.innerHTML = data.pictures[data.order[index]];
  where.textContent = "frame " + (index + 1) + " of " + (last + 1);
}
function stop() {
  clearInterval(timer);
  timer = null;
  play.textContent = "Play";
}
function step() {
  const index = Number(at.value);
  if (index >= last) { stop(); } else { show(index + 1); }
}
play.addEventListener("click", () => {
  if (timer !== null) { stop(); return; }
  if (Number(at.value) >= last) { show(0); }
  play.textContent = "Pause";
  timer = setInterval(step, 1000 / data.fps);
});
at.addEventListener("input", () => { stop(); show(Number(at.value)); });
show(data.start);
"""


def _in_script(text: str) -> str:
    """``text`` made safe inside a script element: no tag can open or close in it."""
    return text.replace("<", "\\u003c")


def _font_faces() -> tuple[str, str]:
    """The CSS that declares the bundled fonts, and their licence."""
    root = resources.files("neurovisnn") / "fonts"
    faces = []
    for name, weight in _FONTS:
        encoded = base64.b64encode((root / name).read_bytes()).decode("ascii")
        faces.append(
            f'@font-face{{font-family:"DejaVu Sans";font-weight:{weight};'
            f'src:url(data:font/ttf;base64,{encoded}) format("truetype")}}'
        )
    return "\n".join(faces), (root / _LICENCE).read_text(encoding="utf-8")


def page_html(frames: Iterable[str], *, title: str, fps: int, start: int = 0) -> str:
    """The page that shows ``frames``, in order, ``fps`` of them per second when it plays.

    ``start`` is the frame on screen when the page opens. A frame that comes back
    several times (a training run holds each picture for several frames) is
    written once.
    """
    pictures: list[str] = []
    seen: dict[str, int] = {}
    order: list[int] = []
    for frame in frames:
        if frame not in seen:
            seen[frame] = len(pictures)
            pictures.append(frame)
        order.append(seen[frame])
    if not order:
        raise ValueError("a page needs at least one frame")
    if not 0 <= start < len(order):
        raise ValueError(f"start is {start}, the page has frames 0 to {len(order) - 1}")
    if fps < 1:
        raise ValueError(f"fps must be at least 1, got {fps}")
    data = {"fps": fps, "start": start, "order": order, "pictures": pictures}
    faces, licence = _font_faces()
    name = html.escape(title or "Neurovisnn")
    note = (
        f"The {len(order)} pictures of this page are the frames of the video, as SVG: the same "
        "drawing, and nothing is computed here. With the slider selected, the left and right "
        "arrows move by one frame."
    )
    return "\n".join(
        [
            "<!DOCTYPE html>",
            '<html lang="en">',
            "<head>",
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            f"<title>{name}</title>",
            f"<style>{faces}{_STYLE}</style>",
            "</head>",
            "<body>",
            "<main>",
            f'<div id="stage" role="img" aria-label="{name}"></div>',
            '<div class="bar">',
            '<button id="play" type="button">Play</button>',
            f'<input id="at" type="range" min="0" max="{len(order) - 1}" step="1" '
            f'value="{start}" aria-label="Frame">',
            '<output id="where" for="at"></output>',
            "</div>",
            f'<p class="note">{note}</p>',
            "</main>",
            '<script type="text/plain" id="font-licence">',
            _in_script(licence),
            "</script>",
            '<script type="application/json" id="frames">',
            _in_script(json.dumps(data, ensure_ascii=False, separators=(",", ":"))),
            "</script>",
            f"<script>{_SCRIPT}</script>",
            "</body>",
            "</html>",
            "",
        ]
    )


def write_page(
    path: str | Path, frames: Iterable[str], *, title: str, fps: int, start: int = 0
) -> Path:
    """Write the page; the same bytes on every system."""
    path = Path(path)
    text = page_html(frames, title=title, fps=fps, start=start)
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))
    return path
