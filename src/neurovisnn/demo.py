"""A small synthetic data set, so that the tool runs before any real data exists.

The network is a toy: one excitatory and one inhibitory population driven by an
input, with a recording device. Its spikes come from a two-line rate model and
a seeded random generator. It is NOT a model of any brain area and NOT one of
the reference networks of the project; it only exercises the whole chain. Every
rendering made from it says "Synthetic demo data".
"""

from __future__ import annotations

import numpy as np

from neurovisnn.core.model import Design, Epoch, Network, Population, Projection, Recording
from neurovisnn.core.scene import Scene

__all__ = [
    "CONDITIONS",
    "FOOTER",
    "ROUTES",
    "demo_conditions",
    "demo_design",
    "demo_network",
    "demo_recording",
    "demo_scene",
]

FOOTER = "Synthetic demo data (toy rate model, seeded). Not a published network."

_DT_MS, _N_STEPS = 1.0, 600

#: Made-up conditions of the toy model, as changes of two of its numbers: the
#: weight of inhibition on the excitatory rate and the gain of the input.
#: In order: the reference, the perturbation, the rescue.
CONDITIONS: dict[str, dict[str, float]] = {
    "control": {"inhibition": 0.6, "input_gain": 0.9},
    "weak inhibition": {"inhibition": 0.2, "input_gain": 0.9},
    "weak inhibition, weak input": {"inhibition": 0.2, "input_gain": 0.45},
}


def demo_network() -> Network:
    return Network.build(
        [
            Population("input", 40, "stimulator", label="Input"),
            Population("exc", 80, "excitatory", label="Excitatory"),
            Population("inh", 20, "inhibitory", label="Inhibitory"),
            Population("readout", 1, "recorder", label="Readout"),
        ],
        [
            Projection("input", "exc", sign="excitatory", weight=0.50),
            Projection("exc", "exc", sign="excitatory", rule="probabilistic", weight=0.10),
            Projection("exc", "inh", sign="excitatory", rule="probabilistic", weight=0.40),
            Projection("inh", "exc", sign="inhibitory", rule="probabilistic", weight=0.80),
            Projection("exc", "readout", sign="generic", weight=0.20),
        ],
        name="demo-ei",
    )


def demo_design() -> Design:
    return Design(
        epochs=[
            Epoch("baseline", 0.0, 200.0),
            Epoch("stimulus", 200.0, 400.0),
            Epoch("recovery", 400.0, 600.0),
        ]
    )


def _rates(inhibition: float = 0.6, input_gain: float = 0.9) -> tuple[np.ndarray, ...]:
    """Rates of the toy network at each millisecond: input, excitatory, inhibitory."""
    t = np.arange(_N_STEPS) * _DT_MS
    rate_in = np.where((t >= 200.0) & (t < 400.0), 40.0, 5.0)

    # Two coupled first-order rate equations, integrated with Euler steps.
    rate_e = np.empty(_N_STEPS)
    rate_i = np.empty(_N_STEPS)
    e, i = 4.0, 6.0
    tau_e, tau_i = 20.0, 10.0
    for k in range(_N_STEPS):
        e += _DT_MS / tau_e * (-e + max(0.0, 2.0 + input_gain * rate_in[k] - inhibition * i))
        i += _DT_MS / tau_i * (-i + max(0.0, 1.5 * e))
        rate_e[k], rate_i[k] = e, i
    return rate_in, rate_e, rate_i


def _spikes(
    rng: np.random.Generator, rates: tuple[np.ndarray, ...], n_trials: int
) -> dict[str, np.ndarray]:
    def draw(rate_hz: np.ndarray, n_units: int) -> np.ndarray:
        p = np.clip(rate_hz * _DT_MS / 1000.0, 0.0, 1.0)[None, :, None]
        return (rng.random((n_trials, _N_STEPS, n_units)) < p).astype(np.uint8)

    rate_in, rate_e, rate_i = rates
    return {"input": draw(rate_in, 40), "exc": draw(rate_e, 80), "inh": draw(rate_i, 20)}


def demo_recording(seed: int = 0, n_trials: int = 20) -> Recording:
    """Spikes of the toy network: 600 ms at 1 ms, the input steps up at 200 ms."""
    return Recording(dt_ms=_DT_MS, spikes=_spikes(np.random.default_rng(seed), _rates(), n_trials))


def demo_conditions(
    narrative: str = "R2", seed: int = 0, n_trials: int = 20
) -> tuple[Recording, Design]:
    """The toy network under two (R2) or three (R3) made-up conditions.

    The conditions change one or two numbers of the toy rate model (see
    ``CONDITIONS``); they stand for no experiment. ``n_trials`` trials are
    drawn for each condition, one after the other, each condition from its own
    random stream.
    """
    if narrative not in ("R2", "R3"):
        raise ValueError(f"the demo has conditions for the narratives R2 and R3, not {narrative!r}")
    names = list(CONDITIONS)[: 2 if narrative == "R2" else 3]
    parts = [
        _spikes(np.random.default_rng([seed, k]), _rates(**CONDITIONS[name]), n_trials)
        for k, name in enumerate(names)
    ]
    recording = Recording(
        dt_ms=_DT_MS,
        spikes={pid: np.concatenate([part[pid] for part in parts]) for pid in parts[0]},
    )
    design = demo_design()
    design.conditions = [name for name in names for _ in range(n_trials)]
    design.reference = names[0]
    intact = CONDITIONS[names[0]]
    design.weight_factors = {
        name: {
            key: CONDITIONS[name][number] / intact[number]
            for number, key in (("inhibition", ("inh", "exc")), ("input_gain", ("input", "exc")))
            if CONDITIONS[name][number] != intact[number]
        }
        for name in names[1:]
    }
    return recording, design


#: Routes of the toy network for the narrative R4: the way through, then the inhibitory loop.
ROUTES = [["input", "exc", "readout"], ["exc", "inh", "exc"]]


def demo_scene() -> Scene:
    return Scene(title="Neurovisnn demo: an excitatory-inhibitory loop", bin_ms=10.0)
