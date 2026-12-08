"""Aggregation of the SHD seeds (``references/shd/aggregate_seeds.py``).

The script is outside the package: it is loaded from its file. No test reads
the real result files. Every expected value is known before the code runs: a
closed form, a count done by hand, or a table value quoted in the test.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "references" / "shd" / "aggregate_seeds.py"
if not SCRIPT.is_file():  # a source distribution ships the tests without references/
    pytest.skip("references/shd is not in this tree", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("aggregate_seeds", SCRIPT)
assert _spec is not None and _spec.loader is not None
agg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agg)

N_TEST = 1000


def _run(seed: int, n_correct: int, /, **changes: object) -> dict:
    """A result file reduced to the fields the script reads."""
    run = {
        "sha256": {"train_srnn.py": "aaa", "hparams": "bbb"},
        "reference": {"test_accuracy_mean": 0.714, "test_accuracy_sd": 0.019, "n_experiments": 10},
        "seed": seed,
        "hparams": {"not_in_the_article": {"n_epochs": 200}},
        "n_epochs_run": 200,
        "n_epochs_overridden": False,
        "test": {"accuracy": n_correct / N_TEST, "n_correct": n_correct, "n": N_TEST},
        "kept_epoch": 100 + seed,
        "epochs": [{"epoch": k + 1} for k in range(200)],
    }
    run.update(changes)
    return run


def _ten(total_correct: int) -> dict[int, dict]:
    """Ten runs whose correct answers add up to ``total_correct`` (mean = total / 10,000)."""
    counts = [total_correct // 10 + (5 - s if s != 5 else 0) for s in range(10)]
    counts[5] = total_correct - sum(counts) + counts[5]
    assert sum(counts) == total_correct
    return {s: _run(s, counts[s]) for s in range(10)}


# Oracles of the statistics


def test_student_quantile_matches_the_closed_forms() -> None:
    # One degree of freedom is the Cauchy distribution: quantile = tan(pi (p - 1/2)).
    assert agg.student_t_quantile(0.975, 1) == pytest.approx(math.tan(0.475 * math.pi), abs=1e-6)
    # Two degrees of freedom: quantile = (2p - 1) / sqrt(2 p (1 - p)).
    expected = 0.95 / math.sqrt(2 * 0.975 * 0.025)
    assert agg.student_t_quantile(0.975, 2) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    ("df", "table"), [(3, 3.182446), (4, 2.776445), (9, 2.262157), (30, 2.042272)]
)
def test_student_quantile_matches_the_usual_table(df: int, table: float) -> None:
    # Two-sided 95 % critical values as printed in statistics textbooks.
    assert agg.student_t_quantile(0.975, df) == pytest.approx(table, abs=2e-6)


def test_student_quantile_refuses_what_it_cannot_compute() -> None:
    with pytest.raises(ValueError, match="p must be"):
        agg.student_t_quantile(0.5, 3)
    with pytest.raises(ValueError, match="df must be"):
        agg.student_t_quantile(0.975, 0)


def test_sample_sd_divides_by_n_minus_one() -> None:
    # Squared deviations from the mean 5: 9, 1, 1, 1, 0, 0, 4, 16 = 32; 32 / 7.
    values = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
    assert agg.sample_sd(values) == pytest.approx(math.sqrt(32 / 7))
    assert agg.sample_sd([3.0]) is None and agg.sample_sd([]) is None


def test_student_interval_on_three_values() -> None:
    # Mean 2, sd 1, n 3, t(0.975, 2) = 0.95 / sqrt(0.04875): half-width t / sqrt(3).
    half = 0.95 / math.sqrt(0.04875) / math.sqrt(3)
    interval = agg.student_interval([1.0, 2.0, 3.0])
    assert interval["df"] == 2
    assert interval["low"] == pytest.approx(2 - half, abs=1e-6)
    assert interval["high"] == pytest.approx(2 + half, abs=1e-6)
    assert agg.student_interval([1.0]) is None


def test_bootstrap_interval_on_cases_with_a_known_answer() -> None:
    # Resampling (0, 1) gives a mean of 0, 1/2 or 1 with probabilities 1/4, 1/2, 1/4:
    # more than 2.5 % of the means are 0 and more than 2.5 % are 1.
    interval = agg.bootstrap_interval([0.0, 1.0], n_resamples=2000)
    assert (interval["low"], interval["high"]) == (0.0, 1.0)
    # Equal values: every resample has the same mean.
    flat = agg.bootstrap_interval([0.7] * 10, n_resamples=500)
    assert flat["low"] == pytest.approx(0.7) and flat["high"] == pytest.approx(0.7)
    # Same seed, same interval.
    values = [0.1, 0.4, 0.5, 0.9]
    assert agg.bootstrap_interval(values, n_resamples=500) == agg.bootstrap_interval(
        values, n_resamples=500
    )
    assert agg.bootstrap_interval([0.5]) is None


# The summary


def test_fewer_than_ten_seeds_give_a_provisional_summary_without_verdict() -> None:
    runs = {0: _run(0, 690), 1: _run(1, 710), 2: _run(2, 700)}
    summary = agg.summarise(runs)
    assert summary["status"] == "provisional"
    assert summary["criterion_D027"] is None
    assert summary["seeds_missing"] == [3, 4, 5, 6, 7, 8, 9]
    assert summary["mean"] == pytest.approx(0.700)
    assert summary["sd_sample"] == pytest.approx(0.010)  # deviations -0.01, 0.01, 0
    assert summary["mean_minus_reference"] == pytest.approx(-0.014)
    assert summary["per_seed"][1] == {
        "seed": 1,
        "test_accuracy": 0.71,
        "n_correct": 710,
        "kept_epoch": 101,
    }
    assert "no verdict on D027" in agg.report(summary)


def test_one_seed_has_a_mean_and_no_spread() -> None:
    summary = agg.summarise({0: _run(0, 690)})
    assert summary["status"] == "provisional" and summary["mean"] == pytest.approx(0.69)
    assert summary["sd_sample"] is None
    assert summary["student_interval_of_the_mean"] is None
    assert summary["bootstrap_percentile_interval_of_the_mean"] is None
    agg.report(summary)  # does not fail without a spread


@pytest.mark.parametrize(
    ("total_correct", "within"),
    [
        (7140, True),  # the mean of the article
        (6760, True),  # 67.6 %: the lower bound is included
        (7520, True),  # 75.2 %: the upper bound is included
        (6759, False),  # one answer under the lower bound
        (7521, False),  # one answer over the upper bound
    ],
)
def test_ten_seeds_give_the_verdict_of_d027(total_correct: int, within: bool) -> None:
    summary = agg.summarise(_ten(total_correct))
    assert summary["status"] == "final" and summary["seeds_missing"] == []
    assert summary["mean"] == pytest.approx(total_correct / 10_000)
    verdict = summary["criterion_D027"]
    assert (verdict["low"], verdict["high"]) == (pytest.approx(0.676), pytest.approx(0.752))
    assert verdict["mean_within"] is within
    assert ("inside" if within else "OUTSIDE") in agg.report(summary)
    assert summary["student_interval_of_the_mean"]["df"] == 9


def test_ten_seeds_statistics_on_a_hand_made_case() -> None:
    # Five runs at 70 % and five at 72 %: mean 71 %, deviations of 0.01 each,
    # sd = sqrt(10 * 0.0001 / 9); t(0.975, 9) = 2.262157 (table).
    runs = {s: _run(s, 700 if s < 5 else 720) for s in range(10)}
    summary = agg.summarise(runs)
    sd = math.sqrt(0.001 / 9)
    assert summary["sd_sample"] == pytest.approx(sd)
    half = 2.262157 * sd / math.sqrt(10)
    interval = summary["student_interval_of_the_mean"]
    assert interval["low"] == pytest.approx(0.71 - half, abs=1e-7)
    assert interval["high"] == pytest.approx(0.71 + half, abs=1e-7)
    boot = summary["bootstrap_percentile_interval_of_the_mean"]
    assert 0.70 <= boot["low"] < 0.71 < boot["high"] <= 0.72


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"sha256": {"train_srnn.py": "zzz", "hparams": "bbb"}}, "sha256 of train_srnn.py"),
        ({"sha256": {"train_srnn.py": "aaa", "hparams": "zzz"}}, "sha256 of hparams.toml"),
        ({"n_epochs_run": 150}, "150 epochs run"),
        ({"epochs": [{"epoch": 1}]}, "1 in the log"),
        ({"hparams": {"not_in_the_article": {"n_epochs": 100}}}, "200 expected"),
        ({"n_epochs_overridden": True}, "overridden"),
        ({"seed": 7}, "the file says seed 7"),
        ({"test": {"accuracy": 0.5, "n_correct": 700, "n": N_TEST}}, "is not 700/1000"),
        ({"test": {"accuracy": 0.7, "n_correct": 1400, "n": 2000}}, "number of test recordings"),
        ({"kept_epoch": 201}, "outside the run"),
        ({"test": {"accuracy": 0.7}}, "field missing"),
    ],
)
def test_inconsistent_runs_are_refused(changes: dict, message: str) -> None:
    runs = _ten(7140)
    runs[3] = _run(3, 700, **changes)
    summary = agg.summarise(runs)
    assert summary["status"] == "refused"
    assert any(message in p for p in summary["problems"]), summary["problems"]
    for key in ("mean", "criterion_D027", "per_seed"):
        assert key not in summary
    assert agg.report(summary).startswith("status: refused")


def test_a_seed_outside_the_expected_ones_is_refused() -> None:
    runs = _ten(7140) | {10: _run(10, 700)}
    summary = agg.summarise(runs)
    assert summary["status"] == "refused"
    assert any("seed 10 is not one of the expected seeds" in p for p in summary["problems"])


def test_every_problem_is_listed() -> None:
    runs = {0: _run(0, 700, n_epochs_run=10), 1: _run(1, 700, seed=4)}
    assert len(agg.summarise(runs)["problems"]) == 2
    assert agg.summarise({})["problems"] == ["no seed_<n>.json file was found"]


# The command


def _write(directory: Path, name: str, run: dict) -> None:
    (directory / name).write_text(json.dumps(run), encoding="utf-8")


def test_command_writes_a_provisional_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for seed in range(4):
        _write(tmp_path, f"seed_{seed}.json", _run(seed, 700 + seed))
    _write(tmp_path, "seed_0_trial.json", _run(0, 100))  # a tagged trial run: left aside
    _write(tmp_path, "export_seed_0.json", {"anything": 1})
    monkeypatch.setattr("sys.argv", ["aggregate_seeds.py", "--results", str(tmp_path)])
    assert agg.main() == 0
    raw = (tmp_path / "summary.json").read_bytes()
    assert raw.endswith(b"\n") and b"\r" not in raw
    summary = json.loads(raw)
    assert summary["status"] == "provisional" and summary["seeds_present"] == [0, 1, 2, 3]
    assert summary["ignored_files"] == ["seed_0_trial.json"]
    assert summary["mean"] == pytest.approx(0.7015)
    out = capsys.readouterr().out
    assert out.isascii() and "status: provisional" in out
    # Running again gives the same bytes.
    assert agg.main() == 0 and (tmp_path / "summary.json").read_bytes() == raw


def test_command_refuses_and_says_why(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path, "seed_0.json", _run(0, 700))
    _write(tmp_path, "seed_1.json", _run(1, 700, sha256={"train_srnn.py": "x", "hparams": "bbb"}))
    (tmp_path / "seed_2.json").write_text("{not json", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["aggregate_seeds.py", "--results", str(tmp_path)])
    assert agg.main() == 1
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "refused" and "mean" not in summary
    assert any("seed_2.json: cannot be read" in p for p in summary["problems"])
    assert any("sha256 of train_srnn.py" in p for p in summary["problems"])
