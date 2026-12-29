"""The thalamic pulse given to the authors' implementation: settings, pulses and comparison.

NEST and the authors' package are not installed here: a stand-in records what the script asks
of them. The real runs are described in references/pd14/README.md.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tomllib
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

PD14 = Path(__file__).resolve().parents[1] / "references" / "pd14"


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, PD14 / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def yaml_values() -> dict[str, str]:
    """The settings, which are plain ``name: value`` lines."""
    text = (PD14 / "inm6" / "thalamic_120_hz.yaml").read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    return dict(line.split(": ", 1) for line in lines)


def test_the_settings_are_those_of_our_runs():
    ours = tomllib.loads((PD14 / "simulation.toml").read_text(encoding="utf-8"))
    pulse = tomllib.loads((PD14 / "thalamic_120_hz.toml").read_text(encoding="utf-8"))["thalamic"]
    theirs = yaml_values()
    assert float(theirs["th_rate"]) == pulse["rate_hz"]
    assert float(theirs["th_duration"]) == ours["thalamic"]["duration_ms"]
    assert float(theirs["t_presim"]) == ours["run"]["warmup_ms"]
    assert int(theirs["local_num_threads"]) == ours["run"]["threads"]
    assert (theirs["V0_type"], theirs["CC_type"]) == ("original", "poisson")
    assert float(theirs["N_scaling"]) == float(theirs["K_scaling"]) == 1.0


class Nodes(list):
    """Nodes of the stand-in: a list of objects that have an identifier."""

    def __getitem__(self, index):
        return SimpleNamespace(global_id=super().__getitem__(index))


@pytest.fixture
def stand_in(monkeypatch):
    """Modules that take the place of NEST and of the authors' package."""
    seen = SimpleNamespace(generators=[], connected=[], delay=1.0, order=[], simulated=[])

    class Recorder:
        def get(self, _):
            # Kernel steps, named by their end: 10001 is the first one after the warm-up.
            return {"times": np.array([10001, 15001]), "senders": np.array([1, 1])}

    def create(model, params):
        if model == "poisson_generator":
            seen.generators.append(params)
            return params
        return Recorder()

    nest = ModuleType("nest")
    nest.__version__ = "stand-in"
    nest.num_connections = 0
    nest.Create = create
    nest.Connect = lambda source, target: seen.connected.append((source, target))
    nest.GetConnections = lambda source: SimpleNamespace(get=lambda _: [seen.delay] * 3)

    class Parameters:
        def __init__(self, **settings):
            self.__dict__.update(settings, sim_resolution=0.1)
            self.model_fields_set = set(settings)

        @classmethod
        def from_yaml(cls, _):
            words = {"V0_type", "CC_type"}
            numbers = {k: v if k in words else json.loads(v) for k, v in yaml_values().items()}
            return cls(**numbers)

        def model_dump_json(self):
            return json.dumps({k: getattr(self, k) for k in self.model_fields_set})

    class Model:
        def __init__(self, params):
            seen.params = params

        def create_nodes(self):
            seen.order.append("create")
            self.pops = [Nodes([1]) for _ in range(8)]
            self.thalamic_population = seen.thalamus = Nodes([1])
            self.poisson_th = "first generator"

        def connect(self):
            seen.order.append("connect")

        def simulate(self, duration):
            seen.simulated.append(duration)

    package = ModuleType("microcircuit")
    model, definitions = ModuleType("microcircuit.model"), ModuleType("definitions")
    model.Model, definitions.Parameters = Model, Parameters
    monkeypatch.setitem(sys.modules, "nest", nest)
    monkeypatch.setitem(sys.modules, "microcircuit", package)
    monkeypatch.setitem(sys.modules, "microcircuit.model", model)
    monkeypatch.setitem(sys.modules, "microcircuit.parameter_definitions", definitions)
    return seen


def run(monkeypatch, folder: Path) -> int:
    monkeypatch.setattr(sys, "argv", ["inm6_thalamic.py", "--seed", "3", "--output", str(folder)])
    return load("inm6_thalamic").main()


def test_twenty_pulses_start_one_delay_before_the_onsets(stand_in, monkeypatch, tmp_path):
    assert run(monkeypatch, tmp_path) == 0
    with np.load(tmp_path / "inm6_thalamic_120_hz_seed3.npz") as data:
        info = json.loads(str(data["info"]))
        steps = data["step:L2/3e"].tolist()
    starts = [stand_in.params.th_start] + [g["start"] for g in stand_in.generators]
    assert starts == [1000.0 + onset - 1.0 for onset in info["onsets_ms"]]
    assert len(starts) == 20
    assert {g["rate"] for g in stand_in.generators} == {120.0}
    assert {round(g["stop"] - g["start"], 9) for g in stand_in.generators} == {10.0}
    pulses = [target for source, target in stand_in.connected if isinstance(source, dict)]
    assert len(pulses) == 19
    assert all(target is stand_in.thalamus for target in pulses)
    assert stand_in.simulated == [1000.0, 20000.0]
    # A step is named by its start and counted from the end of the warm-up.
    assert steps == [0, 5000]
    assert info["parameters"]["thalamic"]["rate_hz"] == 120.0
    assert (info["seed"], stand_in.params.rng_seed) == (3, 3)
    assert "data_path" not in info["parameters"]["inm6"]


def test_another_delay_of_the_generator_is_refused(stand_in, monkeypatch, tmp_path):
    stand_in.delay = 1.5
    with pytest.raises(SystemExit, match="delays from the generator"):
        run(monkeypatch, tmp_path)


def reports(values: tuple[float, ...]) -> tuple[dict, dict]:
    compare = load("inm6_thalamic_compare")

    def populations(value):
        return {"populations": {name: {compare.MEASURE: value} for name in compare.DESCRIBED}}

    ours = {compare.OURS.format(s): populations(v) for s, v in ((2, 15), (3, 16), (4, 17))}
    ours["Figure 10"] = populations(5.5)
    seeds = range(2, 2 + len(values))
    return ours, {
        f"inm6_thalamic_120_hz_seed{s}": populations(v) for s, v in zip(seeds, values, strict=True)
    }


@pytest.mark.parametrize(
    ("values", "words"),
    [
        ((15, 16, 17), "not the origin"),
        ((5, 6, 7), "must be examined"),
        ((5.6, 9, 16), "must be examined"),  # mean above the figure, interval around it
    ],
)
def test_the_verdict_reads_the_interval_of_the_authors_code(values, words):
    summary = load("inm6_thalamic_compare").summarise(*reports(values))
    assert words in summary["verdict_L2/3e"]


def test_a_missing_run_is_refused():
    with pytest.raises(SystemExit, match="expected"):
        load("inm6_thalamic_compare").summarise(*reports((15, 16)))


def test_the_committed_summary_follows_from_the_committed_figures():
    def read(name):
        return json.loads((PD14 / "results" / f"{name}.json").read_text(encoding="utf-8"))

    ours, theirs, summary = map(read, ("figure_10_networks", "figure_10_inm6", "inm6_thalamic"))
    assert ours["Figure 10"] == theirs["Figure 10"]
    again = load("inm6_thalamic_compare").summarise(ours, theirs)
    assert again["verdict_L2/3e"] == summary["verdict_L2/3e"]
    for name, row in summary["populations"].items():
        for group in ("authors", "authors_minus_ours"):
            assert again["populations"][name][group] == pytest.approx(row[group])


def test_welch_interval_on_a_case_worked_by_hand():
    # Variances of the means 1/3 and 4/3; df = (5/3)^2 / ((1/3)^2/2 + (4/3)^2/2) = 50/17,
    # rounded down to 2, whose 97.5 % quantile is 4.302653 in the tables.
    found = load("inm6_thalamic_compare").welch([1, 2, 3], [2, 4, 6])
    half = 4.302653 * (5 / 3) ** 0.5
    assert found["df"] == pytest.approx(50 / 17)
    assert found["difference"] == pytest.approx(-2.0)
    assert (found["low"], found["high"]) == pytest.approx((-2 - half, -2 + half), abs=1e-5)


def test_welch_without_spread_is_refused():
    with pytest.raises(ValueError, match="no spread"):
        load("inm6_thalamic_compare").welch([1, 1, 1], [2, 2, 2])
