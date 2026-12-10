"""The ``render-training`` command, end to end, from a log file and a .nir file."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

nir = pytest.importorskip("nir")

from neurovisnn.cli import main  # noqa: E402
from neurovisnn.modules.train.log import (  # noqa: E402
    TrainingLog,
    dead_neuron_ratio_by_epoch,
    save_training_log,
)

FRACTIONS = np.array(
    [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.005, 0.01, 0.02],
        [0.01, 0.02, 0.03, 0.04],
    ]
)


def _files(tmp_path: Path, **spike_fraction: np.ndarray) -> tuple[str, str]:
    """A made-up log of 3 epochs and a .nir file with a hidden layer of 4 units."""
    ones = np.ones(4)
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([3])}),
            "fc": nir.Linear(weight=np.full((4, 3), 0.2)),
            "hidden": nir.LIF(tau=ones * 0.01, r=ones, v_leak=ones * 0.0, v_threshold=ones),
            "output": nir.Output(output_type={"output": np.array([4])}),
        },
        edges=[("input", "fc"), ("fc", "hidden"), ("hidden", "output")],
    )
    nir.write(str(tmp_path / "net.nir"), graph)
    log = TrainingLog(
        epochs=np.array([1, 2, 3]),
        dt_ms=0.5,
        spike_fraction=spike_fraction or {"hidden": FRACTIONS},
        scalars={"validation": np.array([0.1, 0.5, 0.8]), "loss": np.array([3.0, 2.0, 1.5])},
        evaluated_on="4 made-up recordings",
    )
    save_training_log(log, tmp_path / "log.json")
    return str(tmp_path / "log.json"), str(tmp_path / "net.nir")


def test_render_training_writes_the_series_of_the_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log, net = _files(tmp_path)
    out = tmp_path / "out"
    code = main(
        [
            "render-training",
            log,
            net,
            "-o",
            str(out),
            "--no-video",
            "--accuracy",
            "validation",
            "--mark",
            "kept=2",
            "--still-at-epoch",
            "2",
            "--title",
            "T",
        ]
    )
    printed = capsys.readouterr()
    assert code == 0, printed.err
    assert "audit: series recounted from the spike fractions, pass" in printed.out
    assert printed.out.isascii()
    assert (out / "still.svg").is_file() and not (out / "video.mp4").exists()
    numbers = json.loads((out / "numbers.json").read_text(encoding="utf-8"))
    # The oracle is the definition applied to the made-up fractions: 4/4, 2/4, 0/4.
    expected = dead_neuron_ratio_by_epoch(FRACTIONS).tolist()
    assert expected == [1.0, 0.5, 0.0]
    assert json.dumps(expected)[1:-1] in json.dumps(numbers)
    assert numbers["extra"] == {"log_file": "log.json", "network_file": "net.nir"}


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--mark", "kept"], "--mark expects LABEL=EPOCH"),
        (["--mark", "kept=9"], "which is not in the log"),
        (["--accuracy", "loss"], "must be in [0, 1]"),
        (["--accuracy", "test"], "holds no scalar 'test'"),
        (["--population", "readout"], "not in the network"),
        (["--still-at-epoch", "7"], "is not an epoch of the log"),
    ],
)
def test_render_training_says_what_is_wrong(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str], message: str
) -> None:
    log, net = _files(tmp_path)
    out = tmp_path / "out"
    assert main(["render-training", log, net, "-o", str(out), "--no-video", *extra]) == 2
    assert message in capsys.readouterr().err
    assert not out.exists()


def test_render_training_asks_which_population_when_the_log_has_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log, net = _files(tmp_path, hidden=FRACTIONS, other=FRACTIONS)
    assert main(["render-training", log, net, "-o", str(tmp_path / "o"), "--no-video"]) == 2
    assert "choose one with --population" in capsys.readouterr().err
    code = main(
        [
            "render-training",
            log,
            net,
            "-o",
            str(tmp_path / "o"),
            "--no-video",
            "--population",
            "hidden",
        ]
    )
    assert code == 0


def test_render_training_refuses_a_missing_or_bad_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, net = _files(tmp_path)
    assert main(["render-training", str(tmp_path / "none.json"), net, "--no-video"]) == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    assert main(["render-training", str(bad), net, "--no-video"]) == 2
    assert "is not a training log" in capsys.readouterr().err
