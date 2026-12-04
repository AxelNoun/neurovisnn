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

__all__ = ["FOOTER", "demo_design", "demo_network", "demo_recording", "demo_scene"]

FOOTER = "Synthetic demo data (toy rate model, seeded). Not a published network."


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


def demo_recording(seed: int = 0, n_trials: int = 20) -> Recording:
    """Spikes of the toy network: 600 ms at 1 ms, the input steps up at 200 ms."""
    dt_ms, n_steps = 1.0, 600
    t = np.arange(n_steps) * dt_ms
    rate_in = np.where((t >= 200.0) & (t < 400.0), 40.0, 5.0)

    # Two coupled first-order rate equations, integrated with Euler steps.
    rate_e = np.empty(n_steps)
    rate_i = np.empty(n_steps)
    e, i = 4.0, 6.0
    tau_e, tau_i = 20.0, 10.0
    for k in range(n_steps):
        e += dt_ms / tau_e * (-e + max(0.0, 2.0 + 0.9 * rate_in[k] - 0.6 * i))
        i += dt_ms / tau_i * (-i + max(0.0, 1.5 * e))
        rate_e[k], rate_i[k] = e, i

    rng = np.random.default_rng(seed)

    def draw(rate_hz: np.ndarray, n_units: int) -> np.ndarray:
        p = np.clip(rate_hz * dt_ms / 1000.0, 0.0, 1.0)[None, :, None]
        return (rng.random((n_trials, n_steps, n_units)) < p).astype(np.uint8)

    return Recording(
        dt_ms=dt_ms,
        spikes={"input": draw(rate_in, 40), "exc": draw(rate_e, 80), "inh": draw(rate_i, 20)},
    )


def demo_scene() -> Scene:
    return Scene(title="Neurovisnn demo: an excitatory-inhibitory loop", bin_ms=10.0)
