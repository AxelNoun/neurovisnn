"""The task of reference network 3, and the network simulated in NumPy.

Consumes: ``references/order/hparams.toml``.
Produces: nothing by itself; imported by ``train_order.py`` and ``make_videos.py``.
Working hypothesis: the label depends on the input through the order of A and B
only, so that the accuracy of any rule is at most ``label_agreement`` on average.

The network, in discrete time, for a layer with input current ``I``::

    u[n] = beta * u[n-1] + I[n] - threshold * S[n-1]
    S[n] = 1 if u[n] > threshold else 0

The hidden spikes of a step reach the output layer in the same step. NumPy only:
this second implementation checks the one that is trained, and lets the videos be
rendered without PyTorch.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE_A, CODE_B, FIRST_BACKGROUND = 0, 1, 2
PARTS = ("train", "valid", "test", "scramble", "torch")  # one random stream for each


def load_hparams(path: Path = HERE / "hparams.toml") -> dict:
    with open(path, "rb") as handle:
        return tomllib.load(handle)


def random_streams(seed: int) -> dict[str, np.random.Generator]:
    """Independent generators for the parts of a run, all from one seed."""
    children = np.random.SeedSequence(seed).spawn(len(PARTS))
    return {name: np.random.default_rng(s) for name, s in zip(PARTS, children, strict=True)}


@dataclass
class Recordings:
    """Events of a set of recordings: ``codes[i, k]`` occurs at step ``times[i, k]``."""

    times: np.ndarray  # (recordings, events), increasing along a row
    codes: np.ndarray  # (recordings, events)
    a_first: np.ndarray  # 1 if A came before B
    labels: np.ndarray  # a_first, reversed for a share 1 - label_agreement

    def __len__(self) -> int:
        return len(self.labels)

    def dense(self, n_steps: int, n_codes: int) -> np.ndarray:
        """Input spikes, shape (recordings, steps, codes)."""
        x = np.zeros((len(self), n_steps, n_codes), dtype=np.uint8)
        x[np.arange(len(self))[:, None], self.times, self.codes] = 1
        return x

    def delay(self) -> np.ndarray:
        """Number of steps between A and B."""
        rows = np.arange(len(self))
        at_a = self.times[rows, (self.codes == CODE_A).argmax(axis=1)]
        at_b = self.times[rows, (self.codes == CODE_B).argmax(axis=1)]
        return np.abs(at_a - at_b)


def draw_recordings(n: int, task: dict, rng: np.random.Generator) -> Recordings:
    """Draw ``n`` recordings of the task."""
    n_events = task["n_background"] + 2
    if n_events > task["n_steps"]:
        raise ValueError(f"{n_events} events do not fit in {task['n_steps']} steps")
    # The first columns of a random ordering are a draw without replacement.
    times = np.sort(rng.random((n, task["n_steps"])).argsort(axis=1)[:, :n_events], axis=1)
    slots = np.sort(rng.random((n, n_events)).argsort(axis=1)[:, :2], axis=1)
    codes = rng.integers(FIRST_BACKGROUND, task["n_codes"], size=(n, n_events))
    a_first = rng.integers(0, 2, size=n)
    rows = np.arange(n)
    codes[rows, slots[:, 0]] = np.where(a_first == 1, CODE_A, CODE_B)
    codes[rows, slots[:, 1]] = np.where(a_first == 1, CODE_B, CODE_A)
    wrong = rng.random(n) >= task["label_agreement"]
    return Recordings(times, codes, a_first, np.where(wrong, 1 - a_first, a_first))


def scramble_order(recordings: Recordings, rng: np.random.Generator) -> Recordings:
    """Shuffle the codes of each recording among its event times; the labels stay."""
    codes = rng.permuted(recordings.codes, axis=1)
    return Recordings(recordings.times, codes, recordings.a_first, recordings.labels)


def _layer(current: np.ndarray, beta: float, threshold: float) -> np.ndarray:
    """Spikes of a layer of independent neurons driven by ``current`` (recordings, steps, units)."""
    spikes = np.zeros(current.shape, dtype=np.uint8)
    u = np.zeros_like(current[:, 0])
    previous = np.zeros_like(u)
    for n in range(current.shape[1]):
        u = beta * u + current[:, n] - threshold * previous
        previous = (u > threshold).astype(current.dtype)
        spikes[:, n] = previous
    return spikes


def simulate(weights: dict, x: np.ndarray, net: dict) -> tuple[np.ndarray, np.ndarray]:
    """Hidden and output spikes for the input ``x`` (recordings, steps, codes)."""
    dtype = weights["w_in"].dtype
    hidden = _layer(
        x.astype(dtype) @ weights["w_in"] + weights["b_in"], net["beta"], net["threshold"]
    )
    output = _layer(
        hidden.astype(dtype) @ weights["w_out"] + weights["b_out"], net["beta"], net["threshold"]
    )
    return hidden, output


def predict(output: np.ndarray) -> np.ndarray:
    """The output unit that spikes most; class 0 on a tie."""
    return output.sum(axis=1, dtype=np.int64).argmax(axis=1)
