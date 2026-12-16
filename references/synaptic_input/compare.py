"""Compare the synaptic inputs recomputed from spikes with the currents recorded by NEST.

Consumes: the files written by ``record_with_nest.py``.
Produces: ``results.json``: for each file, case and projection, the difference in bins of 5 ms.
Working hypothesis: the mean over a bin of a current known at every step is obtained by
integrating its exponential decay between two steps, which is exact here because a spike
arrives on the grid of the simulation.

    python references/synaptic_input/compare.py nest_currents.npz [times_10.npz ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from neurovisnn.modules.circuit.derive import synaptic_input

BIN_MS = 5.0
CRITERION = {"exact": ("max_gap_over_max", 1e-9), "random": ("rms_over_mean", 0.10)}


def compare(path: Path, bin_ms: float = BIN_MS) -> dict:
    with np.load(path) as stored:
        data = dict(stored)
    info = json.loads(str(data["info"]))
    dt, n_steps = info["dt_ms"], round(info["duration_ms"] / info["dt_ms"])
    per_bin = round(bin_ms / dt)
    out: dict = {"nest": info["nest"], "sizes": info["sizes"], "bin_ms": bin_ms}
    for case, (measure, limit) in CRITERION.items():
        out[case] = {"criterion": f"{measure} < {limit:g}", "projections": {}}
        for source, size in info["sizes"].items():
            spikes = np.zeros((1, n_steps, size), dtype=np.uint8)
            spikes[0, data[f"{case}/step:{source}"], data[f"{case}/unit:{source}"]] = 1
            tau = info["tau_ms"][source]
            for target in info["sizes"]:
                key = f"{source}>{target}"
                decay = tau * -np.expm1(-dt / tau) / dt
                recorded = np.abs(data[f"{case}/current:{key}"]) * decay
                recorded = recorded.reshape(-1, per_bin).mean(axis=1)
                found = synaptic_input(
                    spikes,
                    dt,
                    bin_ms,
                    mean_abs_weight=float(data[f"{case}/weight:{key}"]),
                    tau_ms=tau,
                    delay_ms=float(data[f"{case}/delay:{key}"]),
                )
                gap = found - recorded
                result = {
                    "mean_recorded_pa": float(recorded.mean()),
                    "max_gap_over_max": float(np.abs(gap).max() / recorded.max()),
                    "rms_over_mean": float(np.sqrt((gap**2).mean()) / recorded.mean()),
                    "mean_difference": float(found.mean() / recorded.mean() - 1.0),
                }
                result["criterion_met"] = result[measure] < limit
                out[case]["projections"][key] = result
    return out


def main() -> None:
    results = {Path(name).name: compare(Path(name)) for name in sys.argv[1:]}
    path = Path(__file__).resolve().parent / "results.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for name, result in results.items():
        for case in CRITERION:
            for key, found in result[case]["projections"].items():
                print(
                    f"{name} {case} {key}: largest gap {found['max_gap_over_max']:.1e}, "
                    f"rms {found['rms_over_mean']:.1%}, met: {found['criterion_met']}"
                )


if __name__ == "__main__":
    main()
