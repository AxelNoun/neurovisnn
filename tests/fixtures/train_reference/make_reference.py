"""Write ``reference.json``: outputs of the neurovis3d indicators on seeded inputs.

Consumes: a checkout of neurovis3d (read only), given on the command line.
Produces: ``reference.json`` next to this file, holding the inputs and what
neurovis3d returns for them.
Working hypothesis: one sample per frame, the only regime in which the dead
neuron ratio and the sparsity of neurovis3d do not merge samples with a logical
OR, hence the only one in which the port is expected to give the same numbers.

Needs ``torch`` and ``numpy``; neurovisnn is not imported. Run from the root of
the repository:

    python tests/fixtures/train_reference/make_reference.py <path to neurovis3d>

Python does not write bytecode into the neurovis3d checkout
(``sys.dont_write_bytecode``), so the checkout is left untouched.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

SEED = 20261204
N_SPIKE_CASES = 6
N_UNITS = 30
N_STEPS = 300  # at most the 1000 frames the neurovis3d buffer keeps
MAX_SPIKE_PROBABILITY = 0.04  # so that the default threshold of 0.01 splits the units
TAUS_DEAD = (0.01, 0.05)
SPARSITY_WINDOW = 50
ALERT_WINDOW = 150
TAUS_SAT = (0.50, 0.99)
TRACE_LENGTHS = (2, 3, 10, 40, 51)
SLOPES = (-0.9, -0.8, -0.1, 0.0, 0.03, 0.2)
LOG_NOISE_SIGMA = 0.15
SMALL_AMPLITUDE = 1e-9  # with a slope of -0.9, some values fall under the floor


def main(neurovis3d: Path) -> None:
    sys.path.insert(0, str(neurovis3d / "src"))
    import torch
    from neurovis3d.monitor.buffer import LayerSpikeBuffer
    from neurovis3d.monitor.indicators.dnr import compute_dnr
    from neurovis3d.monitor.indicators.sparsity import compute_layer_sparsity, compute_sparsity
    from neurovis3d.monitor.indicators.tgs import compute_tgs_from_norms

    commit = subprocess.run(
        ["git", "-C", str(neurovis3d), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    rng = np.random.default_rng(SEED)

    spike_cases = []
    for _ in range(N_SPIKE_CASES):
        probability = rng.uniform(0.0, MAX_SPIKE_PROBABILITY, size=N_UNITS)
        probability[rng.integers(0, N_UNITS, size=3)] = 0.9  # a few busy units
        spikes = (rng.random((N_STEPS, N_UNITS)) < probability).astype(np.uint8)
        buffer = LayerSpikeBuffer(layer_name="layer")
        for frame in spikes:
            buffer.append(torch.from_numpy(frame.astype(bool)))
        dnr = {}
        for tau in TAUS_DEAD:
            result = compute_dnr(buffer, window=N_STEPS, tau_dead=tau)
            dnr[str(tau)] = {
                "ratio": result.ratio,
                "dead_mask": result.dead_mask.to(torch.int64).tolist(),
            }
        trace = [compute_sparsity(torch.from_numpy(frame.astype(bool))) for frame in spikes]
        layer = {}
        for tau in TAUS_SAT:
            result = compute_layer_sparsity(
                buffer, window=SPARSITY_WINDOW, tau_sat=tau, alert_window=ALERT_WINDOW
            )
            layer[str(tau)] = {
                "instant": result.instant,
                "rolling_avg": result.rolling_avg,
                "alert": result.alert,
            }
        spike_cases.append(
            {"spikes": spikes.tolist(), "dnr": dnr, "sparsity_trace": trace, "layer": layer}
        )

    norm_cases = []
    for length in TRACE_LENGTHS:
        for slope in SLOPES:
            for amplitude in (1.0, SMALL_AMPLITUDE):
                t = np.arange(1, length + 1, dtype=np.float64)
                noise = rng.normal(0.0, LOG_NOISE_SIGMA, size=length)
                norms = amplitude * np.exp(slope * t + noise)
                result = compute_tgs_from_norms({"layer": torch.from_numpy(norms)})["layer"]
                norm_cases.append(
                    {
                        "norms": norms.tolist(),
                        "slope": result.slope,
                        "num_terms": result.num_terms,
                        "window_start": result.window_start,
                        "window_end": result.window_end,
                        "regime": result.regime,
                        "alert": result.alert,
                        "num_floored": result.num_floored,
                    }
                )

    reference = {
        "neurovis3d_commit": commit,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "seed": SEED,
        "sparsity_window": SPARSITY_WINDOW,
        "alert_window": ALERT_WINDOW,
        "spike_cases": spike_cases,
        "norm_cases": norm_cases,
    }
    out = Path(__file__).with_name("reference.json")
    # Bytes, not text: the file must end with LF on every system.
    out.write_bytes((json.dumps(reference, separators=(",", ":")) + "\n").encode("utf-8"))
    print(f"wrote {out.name}: {len(spike_cases)} spike cases, {len(norm_cases)} norm cases")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
