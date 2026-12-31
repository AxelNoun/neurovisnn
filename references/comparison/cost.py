"""How long does the largest rendering of the article take, and what does its audit cost?

Consumes: the two NWB files of the Zenodo deposit (doi:10.5281/zenodo.25827397).
Produces: a JSON file (``--output``); the rendering itself goes to ``--drawing``.
Working hypothesis: one run on one machine, described and not tested. The time depends on the
computer; what each stage takes beside the others is of interest.

    python references/comparison/cost.py SPONTANEOUS.nwb THALAMIC.nwb --drawing DIR --output F.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from collections.abc import Callable
from pathlib import Path

PD14 = Path(__file__).resolve().parents[1] / "pd14"
sys.path.insert(0, str(PD14))

import draw_activity  # noqa: E402

from neurovisnn.core import audit, pipeline  # noqa: E402

seconds: dict[str, float] = {}


def timed(owner: object, name: str, label: str) -> None:
    """Replace a function by itself, with its time added to ``seconds[label]``."""
    function: Callable = getattr(owner, name)

    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            seconds[label] = seconds.get(label, 0.0) + time.perf_counter() - start

    setattr(owner, name, wrapper)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("spontaneous", type=Path)
    parser.add_argument("thalamic", type=Path)
    parser.add_argument("--drawing", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    timed(draw_activity, "recording_from_nwb", "reading the two files")
    timed(pipeline, "build_timeline", "rates and synaptic inputs")
    timed(audit, "check_rates_against_counts", "audit of the rates")
    timed(audit, "check_inputs_against_spikes", "audit of the synaptic inputs")
    sys.argv = ["draw_activity.py", str(args.spontaneous), str(args.thalamic)]
    sys.argv += ["--only", "R1", "--no-video", "--output", str(args.drawing)]
    start = time.perf_counter()
    status = draw_activity.main()
    total = time.perf_counter() - start
    checked = sum(value for label, value in seconds.items() if label.startswith("audit"))
    out = {
        "what": "narrative R1 of references/pd14, figures and numbers only, one run",
        "machine": {"platform": platform.platform(), "python": platform.python_version()},
        "seconds": {label: round(value, 1) for label, value in seconds.items()},
        "total_seconds": round(total, 1),
        "audit_share": round(checked / total, 3),
    }
    print(json.dumps(out, indent=2))
    if args.output:
        args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    return status


if __name__ == "__main__":
    sys.exit(main())
