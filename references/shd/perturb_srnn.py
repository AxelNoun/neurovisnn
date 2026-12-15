"""Cut the recurrence of the trained network, then compensate its mean rate (for narrative R3).

Consumes: ``references/shd/data/srnn_seed_<seed>.pt`` (``train_srnn.py``),
``shd_train.h5`` and ``shd_test.h5``.
Produces: ``references/shd/data/srnn_seed_<seed>_rescue.npz`` (hidden and input
spikes of the three conditions on the twenty exported recordings; not
committed) and ``references/shd/results/rescue_seed_<seed>.json`` (committed).

Protocol, written on 15 December 2026 before any of these simulations was run:

* reference: the trained network;
* perturbation: every recurrent weight of the hidden population set to 0;
* rescue: recurrence still cut, and all input weights multiplied by one gain.
  The gain is the one for which the mean hidden rate equals that of the
  reference, within ``RATE_TOLERANCE``, on the first validation recording of
  each class. It is found by bisection on a logarithmic scale between
  ``GAIN_BOUNDS``; if the bounds do not bracket the reference rate, the script
  stops and says so. No test recording and no accuracy enters the choice.

The gain restores the mean rate by construction, on the calibration
recordings. What is not given in advance, and is reported whatever it is: the
rate on the test recordings, the time course, and the accuracy of the three
conditions on the whole test file.

Working hypothesis: none is tested. One trained network and one manipulation;
the intervals of the accuracies describe the test recordings, not the
networks one would get with other seeds.

Not part of the installed package. Run from the root of the repository:

    python references/shd/perturb_srnn.py --seed 0
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_srnn as srnn
from export_nir import first_of_each_class

CONDITIONS = ("intact", "recurrence cut", "cut, stronger input")
GAIN_BOUNDS = (0.1, 10.0)
RATE_TOLERANCE = 1e-3  # relative
MAX_BISECTIONS = 40


def manipulated(weights: dict, recurrence: float, input_gain: float) -> dict:
    return {
        "w_in": weights["w_in"] * input_gain,
        "v_rec": weights["v_rec"] * recurrence,
        "w_out": weights["w_out"],
    }


def find_gain(rate_at, target: float) -> tuple[float, list[dict]]:
    """Bisection on the logarithm of the gain; the steps are returned with the result."""
    low, high = GAIN_BOUNDS
    steps = [{"gain": g, "rate_hz": rate_at(g)} for g in (low, high)]
    if not steps[0]["rate_hz"] < target < steps[1]["rate_hz"]:
        raise ValueError(f"the gains {GAIN_BOUNDS} do not bracket {target:.3f} Hz: {steps}")
    for _ in range(MAX_BISECTIONS):
        middle = math.sqrt(low * high)
        rate = rate_at(middle)
        steps.append({"gain": middle, "rate_hz": rate})
        if abs(rate - target) <= RATE_TOLERANCE * target:
            return middle, steps
        low, high = (middle, high) if rate < target else (low, middle)
    raise ValueError(f"no gain within {RATE_TOLERANCE:g} of {target:.3f} Hz: {steps[-1]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--data", type=Path, default=srnn.DATA_DIR)
    parser.add_argument("--results", type=Path, default=srnn.RESULTS_DIR)
    args = parser.parse_args()

    state = torch.load(
        args.data / f"srnn_seed_{args.seed}.pt", map_location="cpu", weights_only=False
    )
    hp = state["hparams"]
    if len(state["log"]) != state["n_epochs"]:
        sys.exit("the training is not finished")
    net, sim, extra = hp["network"], hp["simulation"], hp["not_in_the_article"]
    weights = {k: v.to(torch.float32) for k, v in state["best"]["weights"].items()}
    n_steps = round(sim["duration_ms"] / sim["dt_ms"])
    cfg = {
        "network": net,
        "n_steps": n_steps,
        "device": torch.device("cpu"),
        "dynamics": {
            "kappa": math.exp(-sim["dt_ms"] / net["tau_syn_ms"]),
            "lam": math.exp(-sim["dt_ms"] / net["tau_mem_ms"]),
            "beta": extra["surrogate_beta"],
            "detach_reset": extra["detach_reset"],
        },
    }

    def rate_hz(fraction: np.ndarray) -> float:
        return float(np.mean(fraction, dtype=np.float64) * 1000.0 / sim["dt_ms"])

    with torch.no_grad():
        train = srnn.read_events(args.data / "shd_train.h5", sim["dt_ms"], sim["duration_ms"])
        # The same split as the training: the first draw of the same generator.
        _, valid_idx = srnn.stratified_split(
            train.labels, extra["validation_fraction"], np.random.default_rng(args.seed)
        )
        calibration = valid_idx[first_of_each_class(train.labels[valid_idx])]

        def rate_at(gain: float, recurrence: float = 0.0) -> float:
            found = srnn.evaluate(manipulated(weights, recurrence, gain), train, calibration, cfg)
            return rate_hz(found["spike_fraction"])

        target = rate_at(1.0, recurrence=1.0)
        cut = rate_at(1.0)
        print(f"calibration: intact {target:.3f} Hz, recurrence cut {cut:.3f} Hz", flush=True)
        gain, steps = find_gain(rate_at, target)
        print(f"gain of the input weights: {gain:.4f} ({len(steps)} simulations)", flush=True)

        test = srnn.read_events(args.data / "shd_test.h5", sim["dt_ms"], sim["duration_ms"])
        chosen = first_of_each_class(test.labels)
        x, _ = srnn.make_batch(test, chosen, n_steps, net["n_inputs"], cfg["device"])
        arrays = {"input": x.dense(0, n_steps).numpy().astype(bool)}
        conditions = []
        for k, (name, recurrence, input_gain) in enumerate(
            zip(CONDITIONS, (1.0, 0.0, 0.0), (1.0, 1.0, gain), strict=True)
        ):
            changed = manipulated(weights, recurrence, input_gain)
            _, spikes = srnn.forward(changed, x, **cfg["dynamics"])
            arrays[f"hidden_{k}"] = spikes.numpy().astype(bool)
            whole = srnn.evaluate(changed, test, np.arange(len(test.labels)), cfg)
            low, high = srnn.wilson_interval(whole["n_correct"], whole["n"])
            conditions.append(
                {
                    "name": name,
                    "recurrent_weight_factor": recurrence,
                    "input_weight_factor": input_gain,
                    "test_file": {
                        "n": whole["n"],
                        "n_correct": whole["n_correct"],
                        "accuracy": whole["accuracy"],
                        "wilson_95": [low, high],
                        "mean_hidden_rate_hz": rate_hz(whole["spike_fraction"]),
                    },
                    "drawn_recordings": {
                        "n": len(chosen),
                        "mean_hidden_rate_hz": rate_hz(arrays[f"hidden_{k}"].mean(axis=(0, 1))),
                    },
                }
            )
            print(
                f"{name}: {whole['n_correct']} of {whole['n']} correct, "
                f"{conditions[-1]['test_file']['mean_hidden_rate_hz']:.3f} Hz",
                flush=True,
            )

    trained = json.loads((args.results / f"seed_{args.seed}.json").read_text(encoding="utf-8"))
    summary = {
        "script": "references/shd/perturb_srnn.py",
        "seed": args.seed,
        "kept_epoch": state["best"]["epoch"],
        "test_accuracy_in_the_training_file": trained["test"]["accuracy"],
        "calibration": {
            "recordings": "first validation recording of each class, in the order of shd_train.h5",
            "indices": calibration.tolist(),
            "intact_rate_hz": target,
            "cut_rate_hz": cut,
            "relative_tolerance": RATE_TOLERANCE,
            "gain": gain,
            "simulations": steps,
        },
        "conditions": conditions,
        "drawn_recordings": {
            "rule": "first recording of each class, in the order of shd_test.h5",
            "indices": chosen.tolist(),
            "labels": test.labels[chosen].tolist(),
        },
        "torch": torch.__version__,
        "device": "cpu",
    }
    np.savez_compressed(args.data / f"srnn_seed_{args.seed}_rescue.npz", **arrays)
    out = args.results / f"rescue_seed_{args.seed}.json"
    out.write_bytes((json.dumps(summary, indent=1) + "\n").encode("utf-8"))
    print(f"wrote srnn_seed_{args.seed}_rescue.npz and {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
