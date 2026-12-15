"""Summarise the cut and the compensation of the recurrence over the trained seeds.

Consumes: ``references/shd/results/rescue_seed_<seed>.json`` (``perturb_srnn.py``).
Produces: ``references/shd/results/rescue_summary.json`` (committed).

Analysis, written on 15 December 2026 after seed 0 was read and before seeds 1
to 9 were run: for each condition, mean, sample standard deviation and 95 %
Student interval of the mean, over the ten networks, of the test accuracy and
of the mean hidden rate on the test file; the same for the differences between
the conditions, taken network by network. No test and no threshold: the result
is a description. A seed for which no gain was found is refused here, not
left out in silence.

Working hypothesis: the ten networks are independent and their values roughly
normal, which ten values cannot establish.

Not part of the installed package. Run from the root of the repository:

    python references/shd/aggregate_rescue.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate_seeds import sample_sd, student_interval

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = range(10)
MEASURES = ("accuracy", "mean_hidden_rate_hz")


def describe(values: list[float]) -> dict:
    return {
        "mean": sum(values) / len(values),
        "sd": sample_sd(values),
        "min": min(values),
        "max": max(values),
        "student_95": student_interval(values),
    }


def summarise(runs: dict[int, dict]) -> dict:
    names = [condition["name"] for condition in runs[0]["conditions"]]
    values = {
        (k, measure): [run["conditions"][k]["test_file"][measure] for run in runs.values()]
        for k in range(len(names))
        for measure in MEASURES
    }
    return {
        "script": "references/shd/aggregate_rescue.py",
        "what_this_is": "a description over the trained networks; no statistical test",
        "seeds": list(runs),
        "gains": {seed: run["calibration"]["gain"] for seed, run in runs.items()},
        "conditions": {
            name: {measure: describe(values[k, measure]) for measure in MEASURES}
            for k, name in enumerate(names)
        },
        "differences_within_network": {
            f"{names[a]} minus {names[b]}": {
                measure: describe(
                    [x - y for x, y in zip(values[a, measure], values[b, measure], strict=True)]
                )
                for measure in MEASURES
            }
            for a, b in ((1, 0), (2, 0), (2, 1))
        },
    }


def main() -> int:
    paths = {seed: RESULTS / f"rescue_seed_{seed}.json" for seed in SEEDS}
    missing = [seed for seed, path in paths.items() if not path.is_file()]
    if missing:
        print(f"no result for seeds {missing}: run perturb_srnn.py --seed N for each")
        return 1
    runs = {s: json.loads(p.read_text(encoding="utf-8")) for s, p in paths.items()}
    for seed, run in runs.items():
        counted = run["conditions"][0]["test_file"]["accuracy"]
        if run["seed"] != seed or counted != run["test_accuracy_in_the_training_file"]:
            print(f"seed {seed}: the intact network does not give the accuracy of its training")
            return 1
    summary = summarise(runs)
    out = RESULTS / "rescue_summary.json"
    out.write_bytes((json.dumps(summary, indent=1) + "\n").encode("utf-8"))
    for name, found in summary["conditions"].items():
        a, r = found["accuracy"], found["mean_hidden_rate_hz"]
        print(
            f"{name}: accuracy {100 * a['mean']:.1f} % (sd {100 * a['sd']:.1f}, "
            f"{100 * a['min']:.1f} to {100 * a['max']:.1f}), rate {r['mean']:.1f} Hz "
            f"(sd {r['sd']:.1f})"
        )
    print(f"wrote {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
