"""Regenerate the pictures used by the README and the documentation.

Run from the repository root:  python scripts/make_assets.py
Needs: pip install -e ".[video,nir]"

Every picture in the repository is produced by the tool itself, from this
script, so the documentation cannot show something the code does not do.
"""

from __future__ import annotations

import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path

from neurovisnn import demo
from neurovisnn.core import notation, render
from neurovisnn.core.pipeline import render_all

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "docs" / "assets"


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)

    legend = notation.legend_svg()
    (ASSETS / "legend.svg").write_text(legend, encoding="utf-8")
    (ASSETS / "legend.png").write_bytes(render.rasterize(legend))

    with tempfile.TemporaryDirectory() as tmp:
        result = render_all(
            demo.demo_network(),
            demo.demo_recording(),
            demo.demo_design(),
            demo.demo_scene(),
            tmp,
            footer=demo.FOOTER,
            still_at_ms=300.0,
        )
        assert not result.audit_problems, result.audit_problems
        shutil.copy(Path(tmp) / "still.png", ASSETS / "demo-still.png")
        # A small looping GIF for the README; the reference output stays the MP4.
        subprocess.run(
            [
                render.ffmpeg_executable(),
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(Path(tmp) / "video.mp4"),
                "-vf",
                "fps=12,scale=960:-1:flags=lanczos,split[a][b];"
                "[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none",
                str(ASSETS / "demo.gif"),
            ],
            check=True,
        )

    for example, name in (
        ("01_build_a_network.py", "ei_network"),
        ("02_from_nir.py", "feedforward"),
    ):
        runpy.run_path(str(ROOT / "examples" / example), run_name="__main__")
        svg = (Path("out/examples") / f"{name}.svg").read_text(encoding="utf-8")
        (ASSETS / f"example-{name}.svg").write_text(svg, encoding="utf-8")
        (ASSETS / f"example-{name}.png").write_bytes(render.rasterize(svg))

    for path in sorted(ASSETS.iterdir()):
        print(f"{path.relative_to(ROOT)}  {path.stat().st_size / 1024:.0f} kB")


if __name__ == "__main__":
    main()
