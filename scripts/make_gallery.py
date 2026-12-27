"""Render the pictures of the gallery of the documentation site.

Consumes: what ``scripts/render_check_set.py`` consumes, that is the synthetic
demo of the package, a made-up network of two layers and, for the narrative R5,
the committed training run of seed 8 of the first reference network.
Produces: one folder per rendering in ``docs/_generated/renders/`` (not
committed), each with its stills (``still.png``, or one ``still_route_<n>.png``
per route for the narrative R4), ``video.mp4``, ``page.html`` and
``numbers.json``, copied as rendered. ``docs/gallery.md`` shows them.

Working hypothesis: the gallery shows the set that continuous integration
compares across systems, and nothing else. No picture is drawn for the site
only, so the site cannot show what the tool does not do, and every member of the
gallery has its frames compared on Linux, Windows and macOS at every push
(``docs/reproducibility.md``). The reference networks whose data are not
committed (the first video of the network trained on SHD, the cortical
microcircuit) are therefore not in the gallery.

Run from the root of the repository, before building the site (about 7 minutes
when nothing is rendered yet):

    python scripts/make_gallery.py
    sphinx-build -W -b html docs out/site

``--rendered FOLDER`` takes a folder that ``render_check_set.py`` already wrote
and only copies from it.

Needs ``pip install -e ".[video,nir]"``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import render_check_set

ROOT = Path(__file__).resolve().parent.parent
GALLERY = ROOT / "docs" / "_generated" / "renders"
#: The files that every rendering holds and that the gallery links.
LINKED = ("video.mp4", "page.html", "numbers.json")
#: The stills of a rendering: one, or one per route (narrative R4).
STILLS = "still*.png"


def shown(folder: Path) -> list[str]:
    """The names of the files of a rendering that go to the gallery."""
    return sorted(path.name for path in folder.glob(STILLS)) + list(LINKED)


def missing(folder: Path) -> list[str]:
    """What the gallery needs and a rendering does not hold."""
    absent = [name for name in LINKED if not (folder / name).is_file()]
    if not any(folder.glob(STILLS)):
        absent.append(STILLS)
    return absent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--rendered",
        type=Path,
        help="a folder written by render_check_set.py: copy from it, render nothing",
    )
    parser.add_argument(
        "--work",
        type=Path,
        default=ROOT / "out" / "gallery",
        help="where the set is rendered before the copy (default: out/gallery)",
    )
    args = parser.parse_args()
    rendered = args.rendered or args.work

    problems: list[str] = []
    for name in render_check_set.COVERS:
        if args.rendered is None:
            stopped = render_check_set.render(name, rendered / name)
            problems += [f"{name}: {problem}" for problem in stopped]
            print(f"{name}: {'NOT RENDERED' if stopped else 'rendered'}", flush=True)
        problems += [f"{name}: no {file} in {rendered / name}" for file in missing(rendered / name)]
    if problems:
        # Nothing is copied: a gallery with a member missing would look complete.
        print("The gallery was not written:")
        print("\n".join(f"  - {problem}" for problem in problems))
        return 1

    # The folder is generated and owned by this script: it is written anew, so
    # that a member removed from the set does not stay on the site.
    if GALLERY.exists():
        shutil.rmtree(GALLERY)
    for name in render_check_set.COVERS:
        target = GALLERY / name
        target.mkdir(parents=True)
        files = shown(rendered / name)
        for file in files:
            shutil.copyfile(rendered / name / file, target / file)
        size = sum((target / file).stat().st_size for file in files)
        print(f"{target.relative_to(ROOT).as_posix()}  {size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
