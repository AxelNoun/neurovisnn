"""Train reference network 3: which of two events came first.

Consumes: ``references/order/hparams.toml``. The data are drawn, not read.
Produces: ``references/order/results/seed_<seed>.json`` (accuracies, one line per
epoch), ``results/seed_<seed>.npz`` (weights of the last epoch) and, once every
seed of the protocol is there, ``results/summary.json`` with the verdict.
Working hypothesis: that of ``order_task.py``. The criterion was committed before
the first run (``README.md``); this script applies it and never changes it.

The validation recordings are read after each epoch for the curves and select
nothing. The test recordings are read once, after the last epoch.

Not part of the installed package. Needs ``torch`` (see ``requirements.txt``). Run
from the root of the repository; about a minute per seed on the processor:

    python references/order/train_order.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
from order_task import (
    HERE,
    draw_recordings,
    load_hparams,
    predict,
    random_streams,
    scramble_order,
    simulate,
)

RESULTS = HERE / "results"
DELAY_BINS = ((1, 2), (3, 5), (6, 10), (11, 31))  # steps between A and B, bounds included


class FastSigmoidSpike(torch.autograd.Function):
    """Step function forward; derivative of ``x / (1 + slope |x|)`` backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, slope: float) -> torch.Tensor:  # type: ignore[override]
        ctx.save_for_backward(x)
        ctx.slope = slope
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        (x,) = ctx.saved_tensors
        return grad_output / (1.0 + ctx.slope * x.abs()) ** 2, None


class OrderNetwork(torch.nn.Module):
    """Two layers of leaky integrate-and-fire neurons, no recurrent connection."""

    def __init__(self, n_in: int, n_hidden: int, beta: float, threshold: float, slope: float):
        super().__init__()
        self.fc_in = torch.nn.Linear(n_in, n_hidden)
        self.fc_out = torch.nn.Linear(n_hidden, 2)
        self.beta, self.threshold, self.slope = beta, threshold, slope

    def _step(self, u, spikes, current):
        # No gradient through the reset, as in the original code.
        u = self.beta * u + current - self.threshold * spikes.detach()
        return u, FastSigmoidSpike.apply(u - self.threshold, self.slope)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Spike counts of the outputs, and hidden spikes (recordings, steps, units)."""
        u1 = s1 = x.new_zeros((len(x), self.fc_in.out_features))
        u2 = s2 = x.new_zeros((len(x), 2))
        counts, hidden = 0, []
        for current in self.fc_in(x).unbind(dim=1):
            u1, s1 = self._step(u1, s1, current)
            u2, s2 = self._step(u2, s2, self.fc_out(s1))
            counts = counts + s2
            hidden.append(s1)
        return counts, torch.stack(hidden, dim=1)

    def arrays(self) -> dict[str, np.ndarray]:
        """The weights as arrays, one row per source."""
        return {
            "w_in": self.fc_in.weight.detach().numpy().T.copy(),
            "b_in": self.fc_in.bias.detach().numpy().copy(),
            "w_out": self.fc_out.weight.detach().numpy().T.copy(),
            "b_out": self.fc_out.bias.detach().numpy().copy(),
        }


def file_sha256(path: Path) -> str:
    # Line ends differ between systems; the content is what identifies the file.
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def run_seed(seed: int, hp: dict) -> tuple[dict, dict[str, np.ndarray]]:
    """Train one network, then read its test recordings once."""
    task, data, net, tr = hp["task"], hp["data"], hp["network"], hp["training"]
    streams = random_streams(seed)
    generator = torch.Generator().manual_seed(int(streams["torch"].integers(2**31)))
    torch.manual_seed(int(streams["torch"].integers(2**31)))  # initial weights
    train = draw_recordings(data["n_train"], task, streams["train"])
    valid = draw_recordings(data["n_valid"], task, streams["valid"])

    def tensor(recordings) -> torch.Tensor:
        return torch.from_numpy(recordings.dense(task["n_steps"], task["n_codes"])).float()

    x, y, x_valid = tensor(train), torch.from_numpy(train.labels), tensor(valid)
    model = OrderNetwork(
        task["n_codes"], net["n_hidden"], net["beta"], net["threshold"], tr["surrogate_slope"]
    )
    optimiser = torch.optim.Adam(model.parameters(), lr=tr["learning_rate"])
    epochs = []
    for epoch in range(1, tr["epochs"] + 1):
        correct, total_loss = 0, 0.0
        for batch in torch.randperm(len(x), generator=generator).split(tr["batch_size"]):
            optimiser.zero_grad()
            counts, _ = model(x[batch])
            loss = torch.nn.functional.cross_entropy(counts, y[batch])
            loss.backward()
            optimiser.step()
            correct += int((counts.argmax(dim=1) == y[batch]).sum())
            total_loss += float(loss.detach()) * len(batch)
        with torch.no_grad():
            counts, hidden = model(x_valid)
        epochs.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / len(x),
                "train_accuracy_running": correct / len(x),
                "valid_accuracy": float((counts.argmax(dim=1).numpy() == valid.labels).mean()),
                "valid_hidden_spike_fraction": [
                    round(v, 6) for v in hidden.double().mean(dim=(0, 1)).tolist()
                ],
            }
        )

    test = draw_recordings(data["n_test"], task, streams["test"])
    scrambled = scramble_order(test, streams["scramble"])
    with torch.no_grad():
        predicted = model(tensor(test))[0].argmax(dim=1).numpy()
        predicted_scrambled = model(tensor(scrambled))[0].argmax(dim=1).numpy()
    weights = model.arrays()
    second = predict(simulate(weights, test.dense(task["n_steps"], task["n_codes"]), net)[1])
    delay = test.delay()
    result = {
        "seed": seed,
        "sha256": {
            n: file_sha256(HERE / n) for n in ("hparams.toml", "order_task.py", "train_order.py")
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "test": {
            "n": len(test),
            "correct": int((predicted == test.labels).sum()),
            "accuracy": float((predicted == test.labels).mean()),
            "order_found": float((predicted == test.a_first).mean()),
            "accuracy_of_the_perfect_rule": float((test.a_first == test.labels).mean()),
            "accuracy_order_scrambled": float((predicted_scrambled == test.labels).mean()),
            "numpy_simulation_disagrees_on": int((second != predicted).sum()),
            "by_delay": [
                {
                    "steps": [low, high],
                    "n": int(inside.sum()),
                    "order_found": float((predicted == test.a_first)[inside].mean()),
                }
                for low, high in DELAY_BINS
                for inside in [(delay >= low) & (delay <= high)]
            ],
        },
        "epochs": epochs,
    }
    return result, weights


def summarise(results: list[dict], hp: dict) -> dict:
    """Mean over the seeds, and the verdict of the criterion of ``hparams.toml``."""
    seeds = sorted(r["seed"] for r in results)
    if seeds != hp["seeds"]["values"]:
        raise ValueError(f"the verdict needs the seeds {hp['seeds']['values']}, got {seeds}")
    if len({json.dumps(r["sha256"], sort_keys=True) for r in results}) > 1:
        raise ValueError("the seeds were not all run with the same files")
    accuracy = np.array([r["test"]["accuracy"] for r in results])
    scrambled = np.array([r["test"]["accuracy_order_scrambled"] for r in results])
    limits = hp["criterion"]
    low, high = limits["scrambled_accuracy"]
    checks = {
        "mean_accuracy_high_enough": bool(accuracy.mean() >= limits["min_mean_accuracy"]),
        "no_seed_above_the_ceiling": bool(accuracy.max() <= limits["max_seed_accuracy"]),
        "chance_without_the_order": bool(low <= scrambled.mean() <= high),
    }
    return {
        "n_seeds": len(results),
        "accuracy": {
            "mean": float(accuracy.mean()),
            "sample_sd": float(accuracy.std(ddof=1)),
            "lowest": float(accuracy.min()),
            "highest": float(accuracy.max()),
        },
        "accuracy_order_scrambled_mean": float(scrambled.mean()),
        "ceiling": hp["task"]["label_agreement"],
        "criterion": limits,
        "checks": checks,
        "accepted": all(checks.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    hp = load_hparams()
    # One thread: the order of the sums, hence the last digits, does not depend on the machine load.
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in hp["seeds"]["values"]:
        result, weights = run_seed(seed, hp)
        results.append(result)
        path = args.output / f"seed_{seed}.json"
        path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
        np.savez(args.output / f"seed_{seed}.npz", **weights)
        test = result["test"]
        print(
            f"seed {seed}: test {100 * test['accuracy']:.2f} %, order scrambled "
            f"{100 * test['accuracy_order_scrambled']:.2f} %, NumPy disagrees on "
            f"{test['numpy_simulation_disagrees_on']}",
            flush=True,
        )
    summary = summarise(results, hp)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
