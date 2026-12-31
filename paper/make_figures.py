"""Gather the figures of the article from the renderings that the package wrote.

Consumes: the legend, drawn by the package, and the file ``still.svg`` of four renderings
(``STILLS``), which are not committed.
Produces: ``paper/figures/figure_<n>.svg`` and ``.png`` (committed).
Working hypothesis: a figure is a still as rendered. Nothing is redrawn or retouched here.

Needs ``pip install -e ".[video]"``. Run from the root of the repository, after the scripts
that write the stills (``--no-video`` is enough):

    python references/shd/make_training_video.py --seed 0 --no-video
    python references/shd/make_rescue_video.py --seed 0 --no-video
    python references/pd14/draw_activity.py SPONTANEOUS.nwb THALAMIC.nwb --only R1 --no-video
    python references/order/make_videos.py --no-video
    python paper/make_figures.py

The first and the fourth run from a clone. The second needs the spikes that
``perturb_srnn.py`` writes from the trained weights, the third the two simulations of
``references/pd14``: neither is in the repository. These scripts also rewrite the committed
``numbers.json`` next to the stills, without the hash of the video: restore it with git.
"""

from __future__ import annotations

from pathlib import Path

from neurovisnn.core import notation, render

HERE = Path(__file__).resolve().parent
REFERENCES = HERE.parent / "references"
FIGURES = HERE / "figures"
STILLS = {
    2: "shd/video/seed_0_training/still.svg",
    3: "shd/video/seed_0_rescue/still.svg",
    4: "pd14/figures/activity/R1/still.svg",
    5: "order/video/seed_0_orders/still.svg",
}


def main() -> None:
    missing = [path for path in STILLS.values() if not (REFERENCES / path).is_file()]
    if missing:
        raise SystemExit(f"render these first (see the head of this file): {missing}")
    pictures = {1: notation.legend_svg()}
    pictures |= {n: (REFERENCES / p).read_text(encoding="utf-8") for n, p in STILLS.items()}
    FIGURES.mkdir(exist_ok=True)
    for number, svg in pictures.items():
        target = FIGURES / f"figure_{number}.svg"
        target.write_text(svg, encoding="utf-8", newline="\n")
        target.with_suffix(".png").write_bytes(render.rasterize(svg))
        print(f"wrote {target.name} and {target.with_suffix('.png').name}")


if __name__ == "__main__":
    main()
