"""Read the mean firing rates of Figure 6B of Potjans and Diesmann (2014).

Consumes: the PDF of the article, doi:10.1093/cercor/bhs358 (not in this
repository; give its path).
Produces: the eight rates on the screen; ``compare.py`` holds them.
Working hypothesis: the stars of the figure mark the mean rates, as its caption
says, and the axis is linear. Table 6 gives four of the eight means as numbers:
they set the scale, and the residuals of the fit say how well the stars are read.

The stars are vector drawings, so their position is read from the file and not
from an image. Needs ``pip install pypdfium2``.

    python references/pd14/read_figure_6b.py bhs358.pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pypdfium2
from pypdfium2 import raw

#: Page 796 of the journal, counted from 0 in the PDF of the publisher.
PAGE = 11
#: From top to bottom in the figure.
POPULATIONS = ("L2/3e", "L2/3i", "L4e", "L4i", "L5e", "L5i", "L6e", "L6i")
#: Table 6 of the article, row "Model, Reference", in Hz.
KNOWN_HZ = {"L2/3e": 0.86, "L4e": 4.45, "L5e": 7.59, "L6e": 1.09}
#: Path segments of a star, and its width in points (filled shape, without its outline).
STAR_SEGMENTS = 11
STAR_WIDTH = (3.7, 3.9)


def star_centres(pdf: Path) -> np.ndarray:
    """Horizontal centres of the stars, from the top of the page to the bottom."""
    page = pypdfium2.PdfDocument(pdf)[PAGE]
    stars = []
    for item in page.get_objects(filter=[raw.FPDF_PAGEOBJ_PATH], max_depth=5):
        if raw.FPDFPath_CountSegments(item) != STAR_SEGMENTS:
            continue
        left, bottom, right, _ = item.get_bounds()
        if STAR_WIDTH[0] < right - left < STAR_WIDTH[1]:
            stars.append((-bottom, (left + right) / 2))
    if len(stars) != len(POPULATIONS):
        raise SystemExit(f"{len(stars)} stars found, {len(POPULATIONS)} expected: another PDF?")
    return np.array([centre for _, centre in sorted(stars)])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pdf", type=Path)
    centres = star_centres(parser.parse_args().pdf)
    known = [POPULATIONS.index(name) for name in KNOWN_HZ]
    slope, offset = np.polyfit(centres[known], list(KNOWN_HZ.values()), 1)
    for name, rate in zip(POPULATIONS, slope * centres + offset, strict=True):
        table = f"  Table 6: {KNOWN_HZ[name]}" if name in KNOWN_HZ else ""
        print(f"{name:6} {rate:.3f} Hz{table}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
