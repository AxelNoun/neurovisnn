"""Compare renderings of one scene made on several machines.

Consumes: two or more output folders of ``neurovisnn demo`` or of ``render_all``,
each with its ``numbers.json``, rendered with the video.
Produces: a report on the standard output, and the exit code 1 when something that
must be the same on every machine is not.
Working hypothesis: what must be the same is what is computed before the video
encoder runs, that is the SVG files, the PNG stills, the page of the SVG frames,
the hash of the PNG frames and every number of ``numbers.json`` except the
description of the machine. The MP4 file is the work of the ffmpeg build of each
machine: its hash is reported and never fails the comparison (see
``docs/reproducibility.md``).

Needs the standard library only. Run from anywhere:

    python scripts/compare_renders.py out/linux out/windows out/macos
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

#: Keys of ``provenance`` that describe the machine, not the result.
MACHINE_KEYS = ("python", "platform", "numpy", "video_sha256")
#: Files that hold the picture before any encoding; the page holds the SVG frames.
PICTURES = (".svg", ".png", ".html")


def _leaves(value: object, path: str = "") -> dict[str, str]:
    """Every leaf of a JSON value, by its path."""
    if isinstance(value, dict):
        out: dict[str, str] = {}
        for key, item in value.items():
            out |= _leaves(item, f"{path}/{key}")
        return out
    return {path: json.dumps(value, sort_keys=True)}


def fingerprint(folder: Path) -> tuple[dict[str, str], str | None]:
    """What must be the same everywhere, by name, and the hash of the video if any."""
    numbers = json.loads((folder / "numbers.json").read_text(encoding="utf-8"))
    provenance = numbers.get("provenance", {})
    video = provenance.get("video_sha256")
    kept = {key: item for key, item in provenance.items() if key not in MACHINE_KEYS}
    items = _leaves({**numbers, "provenance": kept}, "numbers.json")
    for path in sorted(folder.iterdir()):
        if path.suffix in PICTURES:
            items[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return items, video


def labels(folders: list[Path]) -> list[str]:
    """A short name per folder: its path without what all the paths share."""
    parts = [folder.resolve().parts for folder in folders]
    shortest = min(len(p) for p in parts)
    head = 0
    while head < shortest - 1 and len({p[head] for p in parts}) == 1:
        head += 1
    tail = 0
    while tail < shortest - head - 1 and len({p[-1 - tail] for p in parts}) == 1:
        tail += 1
    return ["/".join(p[head : len(p) - tail]) for p in parts]


def compare(folders: list[Path]) -> tuple[list[str], list[str]]:
    """The problems found, and the lines of the report."""
    problems: list[str] = []
    if len(folders) < 2:
        return ["give at least two folders: one rendering has nothing to be compared with"], []
    prints: dict[str, dict[str, str]] = {}
    videos: dict[str, str | None] = {}
    for folder, name in zip(folders, labels(folders), strict=True):
        if name in prints:
            problems.append(f"the folder '{name}' is given twice")
        elif not (folder / "numbers.json").is_file():
            problems.append(f"{folder}: no numbers.json, this is not a rendering")
        else:
            prints[name], videos[name] = fingerprint(folder)
    if problems:
        return problems, []

    frames = "numbers.json/provenance/frames_sha256"
    without = sorted(name for name, items in prints.items() if frames not in items)
    if without:
        problems.append(
            f"no hash of the frames in {without}: render with the video "
            "(pip install 'neurovisnn[video]', no --no-video)"
        )
    report: list[str] = []
    same = 0
    for item in sorted(set().union(*prints.values())):
        groups: dict[str | None, list[str]] = {}
        for name, items in prints.items():
            groups.setdefault(items.get(item), []).append(name)
        if len(groups) == 1:
            same += 1
            continue
        problems.append(f"{item} is not the same everywhere")
        for value, names in groups.items():
            shown = "absent" if value is None else value[:16]
            report.append(f"  {item}: {shown} in {', '.join(names)}")
    report.insert(0, f"{same} items are the same in the {len(prints)} renderings")
    if frames in next(iter(prints.values())) and not any(frames in p for p in problems):
        value = json.loads(next(iter(prints.values()))[frames])
        report.insert(1, f"sha256 of the frames: {value}")

    by_video: dict[str, list[str]] = {}
    for name, value in videos.items():
        if value is not None:
            by_video.setdefault(value, []).append(name)
    if by_video:
        report.append(f"video.mp4, not required to be the same: {len(by_video)} different file(s)")
        report += [f"  {value[:16]} in {', '.join(names)}" for value, names in by_video.items()]
    return problems, report


def main(arguments: list[str]) -> int:
    problems, report = compare([Path(argument) for argument in arguments])
    print("\n".join(report))
    if problems:
        print("\n".join(f"DIFFERENT: {problem}" for problem in problems), file=sys.stderr)
        return 1
    print("the renderings agree")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
