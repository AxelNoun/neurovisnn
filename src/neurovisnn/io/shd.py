"""Reader for the Spiking Heidelberg Digits files (experimental).

The data set is described in Cramer et al. (2022), IEEE TNNLS 33(7): 2744-2757,
doi:10.1109/TNNLS.2020.3044364, and distributed under CC BY 4.0. A file holds,
for each recording, a list of spike times in seconds (``spikes/times``), the
matching list of input channels (``spikes/units``) and a digit label
(``labels``). There are 700 input channels.

The files are read directly with h5py. Download them with
``references/shd/fetch_shd.py``.

Requires the optional dependency: ``pip install "neurovisnn[nir]"`` (for h5py).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from neurovisnn.core.errors import MissingExtra

__all__ = ["N_CHANNELS", "read_shd"]

N_CHANNELS = 700
_MAX_BYTES = 1 << 30


def read_shd(
    path: str | Path,
    *,
    indices: Sequence[int] | None = None,
    dt_ms: float = 1.0,
    duration_ms: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Read recordings as a dense array of 0 and 1.

    Returns ``(spikes, labels)`` where ``spikes`` has shape
    ``(n_recordings, n_steps, 700)``. Two spikes of one channel that fall in the
    same time step count as one, and spikes after ``duration_ms`` are dropped:
    choose ``dt_ms`` and ``duration_ms`` accordingly.

    The whole training file does not fit in memory at 1 ms: pass ``indices``.
    """
    try:
        import h5py
    except ImportError as exc:
        raise MissingExtra("h5py", "nir") from exc

    n_steps = round(duration_ms / dt_ms)
    with h5py.File(path, "r") as handle:
        labels = np.asarray(handle["labels"])
        chosen = list(range(len(labels))) if indices is None else list(indices)
        needed = len(chosen) * n_steps * N_CHANNELS
        if needed > _MAX_BYTES:
            raise MemoryError(
                f"{len(chosen)} recordings at dt = {dt_ms} ms need {needed / 2**30:.1f} GiB: "
                "pass fewer 'indices' or a larger 'dt_ms'"
            )
        spikes = np.zeros((len(chosen), n_steps, N_CHANNELS), dtype=np.uint8)
        times, units = handle["spikes/times"], handle["spikes/units"]
        for row, index in enumerate(chosen):
            steps = np.floor(np.asarray(times[index], dtype=float) * 1000.0 / dt_ms).astype(int)
            channels = np.asarray(units[index], dtype=int)
            keep = (steps >= 0) & (steps < n_steps)
            spikes[row, steps[keep], channels[keep]] = 1
    return spikes, labels[chosen]
