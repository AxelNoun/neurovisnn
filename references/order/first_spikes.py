"""Count, for every seed, the recordings answered before the second of the events A and B.

Consumes: ``references/order/results/seed_<n>.npz`` (weights written by ``train_order.py``)
and ``hparams.toml``.
Produces: ``references/order/results/first_spikes.json``.
Working hypothesis: a network whose first output spike comes before the second event has
answered to the first one alone. Exploratory: the count was made on seed 0 after its video
had been seen, then extended to the ten seeds on 31 December 2026.

The test recordings are drawn again with the streams of ``train_order.py`` and the network is
simulated with NumPy: PyTorch is not needed. Not part of the installed package. Needs
``pip install -e ".[video]"``, like ``make_videos.py``. Run from the root of the repository
(about half a minute):

    python references/order/first_spikes.py
"""

from __future__ import annotations

import json

import numpy as np
from make_videos import answers_before_the_second_event
from order_task import HERE, draw_recordings, load_hparams, random_streams, simulate

TARGET = HERE / "results" / "first_spikes.json"


def count(seed: int, hp: dict) -> dict[str, int]:
    """The counts of one seed on its own test recordings."""
    task = hp["task"]
    test = draw_recordings(hp["data"]["n_test"], task, random_streams(seed)["test"])
    with np.load(HERE / "results" / f"seed_{seed}.npz") as weights:
        x = test.dense(task["n_steps"], task["n_codes"])
        _, output = simulate(dict(weights), x, hp["network"])
    return answers_before_the_second_event(output, test)


def main() -> None:
    hp = load_hparams()
    seeds = {str(seed): count(seed, hp) for seed in hp["seeds"]["values"]}
    total = {name: sum(row[name] for row in seeds.values()) for name in seeds["0"]}
    text = json.dumps({"seeds": seeds, "all_seeds": total}, indent=1) + "\n"
    TARGET.write_text(text, encoding="utf-8", newline="\n")
    print(total)


if __name__ == "__main__":
    main()
