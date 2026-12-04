"""The SHD reader, on a small file with the same structure as the real ones."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from neurovisnn.io.shd import N_CHANNELS, read_shd  # noqa: E402


@pytest.fixture
def shd_file(tmp_path: Path) -> Path:
    path = tmp_path / "shd_tiny.h5"
    times = [np.array([0.0005, 0.0100, 0.0104, 0.5000, 1.2000]), np.array([0.2500]), np.array([])]
    units = [np.array([0, 3, 3, 699, 5]), np.array([42]), np.array([], dtype=int)]
    with h5py.File(path, "w") as handle:
        group = handle.create_group("spikes")
        t = group.create_dataset("times", (3,), dtype=h5py.vlen_dtype(np.float16))
        u = group.create_dataset("units", (3,), dtype=h5py.vlen_dtype(np.uint16))
        for i in range(3):
            t[i], u[i] = times[i], units[i]
        handle.create_dataset("labels", data=np.array([7, 12, 0], dtype=np.uint16))
    return path


def test_spikes_land_in_the_right_step_and_channel(shd_file: Path) -> None:
    spikes, labels = read_shd(shd_file)
    assert spikes.shape == (3, 1000, N_CHANNELS) and spikes.dtype == np.uint8
    assert labels.tolist() == [7, 12, 0]
    # Recording 0: two spikes of channel 3 share step 10 and count once; the spike
    # at 1.2 s is beyond the window.
    assert sorted(zip(*np.nonzero(spikes[0]), strict=True)) == [(0, 0), (10, 3), (500, 699)]
    assert list(zip(*np.nonzero(spikes[1]), strict=True)) == [(250, 42)]
    assert spikes[2].sum() == 0


def test_indices_and_time_step(shd_file: Path) -> None:
    spikes, labels = read_shd(shd_file, indices=[1], dt_ms=10.0, duration_ms=500.0)
    assert spikes.shape == (1, 50, N_CHANNELS) and labels.tolist() == [12]
    assert list(zip(*np.nonzero(spikes[0]), strict=True)) == [(25, 42)]


def test_a_request_that_does_not_fit_in_memory_is_refused(shd_file: Path) -> None:
    with pytest.raises(MemoryError, match="pass fewer 'indices'"):
        read_shd(shd_file, dt_ms=0.001)
