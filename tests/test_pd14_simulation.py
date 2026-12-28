"""Scripts of ``references/pd14``: what can be checked without NEST."""

from __future__ import annotations

import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest

REFERENCE = Path(__file__).resolve().parents[1] / "references" / "pd14"
pytestmark = pytest.mark.skipif(
    not REFERENCE.is_dir(), reason="references/ is not in the source distribution"
)


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"pd14_{name}", REFERENCE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read(name: str) -> dict:
    return tomllib.loads((REFERENCE / name).read_text(encoding="utf-8"))


def test_synapse_count_gives_back_the_connection_probability():
    count = load("simulate").synapse_count
    k = count(0.101, 20683, 20683)
    # Equation (1) of the article, in the direction in which it is written.
    assert 1 - (1 - 1 / 20683**2) ** k == pytest.approx(0.101, rel=1e-6)
    assert count(0.0, 100, 100) == 0


def test_full_scale_network_has_the_size_announced_by_the_article():
    sizes, synapses = load("simulate").scaled_network(read("connectivity.toml"), 1.0)
    assert sum(n for name, n in sizes.items() if name != "Th") == 77169
    cortical = sum(k for (source, _), k in synapses.items() if source != "Th")
    assert cortical == pytest.approx(0.3e9, rel=0.01)
    assert len(synapses) == 59


def test_scale_reduces_neurons_and_synapses_per_neuron():
    scaled = load("simulate").scaled_network
    sizes, synapses = scaled(read("connectivity.toml"), 1.0)
    small, fewer = scaled(read("connectivity.toml"), 0.1)
    pair = ("L4e", "L2/3e")
    in_degree = synapses[pair] / sizes["L2/3e"]
    assert fewer[pair] / small["L2/3e"] == pytest.approx(0.1 * in_degree, rel=1e-3)


def simulation_file(folder: Path, *, scale: float = 1.0) -> Path:
    """Two neurons in L4e, the second silent, over two windows of 1 s at 0.1 ms."""
    info = {
        "condition": "spontaneous",
        "scale": scale,
        "seed": 1,
        "resolution_ms": 0.1,
        "duration_ms": 2000.0,
        "onsets_ms": [],
        "sizes": {"L4e": 2},
        "versions": {},
        "parameters": read("simulation.toml"),
    }
    # First and last step of the run, and both sides of the limit between the windows.
    step = np.array([0, 9999, 10000, 19999], dtype=np.int32)
    path = folder / "run.npz"
    np.savez(
        path,
        info=np.array(json.dumps(info)),
        **{"step:L4e": step, "unit:L4e": np.zeros(4, dtype=np.int32)},
    )
    return path


def test_the_package_reads_every_spike_and_the_silent_neuron(tmp_path):
    pytest.importorskip("pynwb")
    from neurovisnn.io.nwb_adapter import recording_from_nwb

    target = load("to_nwb").to_nwb(simulation_file(tmp_path))
    recording = recording_from_nwb(
        target, population="population", window_ms=(0.0, 1000.0), dt_ms=0.1
    )
    grid = recording.spikes["L4e"]
    assert grid.shape == (2, 10000, 2)
    assert [tuple(map(int, hit)) for hit in np.argwhere(grid)] == [
        (0, 0, 0),
        (0, 9999, 0),
        (1, 0, 0),
        (1, 9999, 0),
    ]


def test_a_spike_outside_the_run_is_refused(tmp_path):
    pytest.importorskip("pynwb")
    source = simulation_file(tmp_path)
    with np.load(source) as data:
        arrays = dict(data)
    arrays["step:L4e"] = np.array([0, 5, 6, 20000], dtype=np.int32)
    np.savez(source, **arrays)
    with pytest.raises(ValueError, match="outside the run"):
        load("to_nwb").to_nwb(source)


def test_coefficient_of_variation_of_known_trains():
    mean_cv = load("compare").mean_cv
    regular = np.arange(0, 100, 10)
    # Intervals 10 and 30 in turn: mean 20, standard deviation 10.
    uneven = np.concatenate([[0], np.cumsum([10, 30] * 5)])
    step = np.concatenate([regular, uneven, [3]])
    unit = np.repeat([0, 1, 2], [regular.size, uneven.size, 1])
    assert mean_cv(step, unit, 10) == (pytest.approx(0.25), 2)
    assert mean_cv(np.array([1]), np.array([0]), 10) == (None, 0)


def test_no_published_rate_next_to_a_reduced_run(tmp_path):
    pytest.importorskip("pynwb")
    to_nwb, compare = load("to_nwb").to_nwb, load("compare")
    reduced = compare.spontaneous(to_nwb(simulation_file(tmp_path, scale=0.1)))
    assert reduced["criterion"] == "not applied: reduced scale"
    assert "published_hz" not in reduced["populations"]["L4e"]
    assert reduced["populations"]["L4e"]["rate_hz"] == 1.0


def test_the_criterion_is_not_applied_to_a_run_shorter_than_60_s(tmp_path):
    pytest.importorskip("pynwb")
    short = load("compare").spontaneous(load("to_nwb").to_nwb(simulation_file(tmp_path)))
    assert short["criterion"] == "not applied: run shorter than 60 s"


def test_thalamic_response_of_known_trains(tmp_path):
    pytest.importorskip("pynwb")
    source = simulation_file(tmp_path)
    with np.load(source) as data:
        arrays = dict(data)
    info = json.loads(str(arrays["info"]))
    info |= {"condition": "thalamic", "onsets_ms": [500.0, 1500.0]}
    arrays["info"] = np.array(json.dumps(info))
    # Pulses at steps 5000 and 15000: one spike before, then 4.1 ms after each pulse.
    arrays["step:L4e"] = np.array([1000, 5041, 15041], dtype=np.int32)
    arrays["unit:L4e"] = np.zeros(3, dtype=np.int32)
    np.savez(source, **arrays)
    row = load("compare").thalamic(load("to_nwb").to_nwb(source))["populations"]["L4e"]
    assert row["rate_before_hz"] == 0.5  # 1 spike, 2 neurons, 2 x 0.5 s
    assert row["peak_ms"] == 4.0
    assert row["max_2_ms_hz"] == pytest.approx(250.0)  # 2 spikes, 2 neurons, 2 x 2 ms
    assert np.flatnonzero(row["course_2_ms_hz"]).tolist() == [2]
    assert len(row["course_2_ms_hz"]) == 25


def test_the_four_decimal_table_rounds_to_the_table_of_the_article():
    article, fine = read("connectivity.toml"), read("connectivity_4_decimals.toml")
    assert fine["populations"] == article["populations"]
    assert fine["sizes"] == article["sizes"]
    for target, row in article["probability"].items():
        # Half of the last decimal of the article; 0.0755 is printed 0.075 there.
        assert fine["probability"][target] == pytest.approx(row, abs=0.00051)


def test_changes_replace_values_and_refuse_an_unknown_section():
    with_changes, config = load("simulate").with_changes, read("simulation.toml")
    changed = with_changes(config, read("authors_parameters.toml"))
    assert changed["synapse"]["delay_i_ms"] == 0.75
    assert changed["synapse"]["weight_pa"] == config["synapse"]["weight_pa"]
    assert config["synapse"]["delay_i_ms"] == 0.8  # the original is left as it was
    with pytest.raises(ValueError, match="does not have"):
        with_changes(config, {"synapses": {}})


def test_standard_error_of_a_sample_without_replacement():
    standard_error = load("compare_authors").standard_error
    rates = np.arange(10.0)
    # Oracle: the means of all samples of 2 neurons among 10.
    means = [(rates[i] + rates[j]) / 2 for i in range(10) for j in range(i)]
    assert standard_error(rates, 2) == pytest.approx(np.std(means))
    assert standard_error(rates, 10) == 0.0


def test_the_120_hz_file_changes_the_thalamic_rate_only():
    config = read("simulation.toml")
    changed = load("simulate").with_changes(config, read("thalamic_120_hz.toml"))
    assert changed["thalamic"].pop("rate_hz") == 120.0
    assert config["thalamic"].pop("rate_hz") == 15.0
    assert changed == config


def test_response_is_measured_above_the_mean_before_the_pulse():
    figure = load("compare_figure_10")
    time = figure.bin_centres()
    curve = np.full(time.size, 2.0)
    curve[time == 5.25] = 9.0
    curve[time == 6.25] = 1.0
    curve[time == 25.25] = 50.0  # after the response: not counted
    row = figure.describe(curve)
    assert (row["peak_spikes"], row["peak_ms"], row["extra_spikes"]) == (7.0, 5.25, 6.0)


def _figure_10_report(by_seed: dict[int, float], figure: float) -> dict:
    networks = load("thalamic_networks")

    def populations(value):
        return {"populations": {name: {networks.MEASURE: value} for name in networks.DESCRIBED}}

    variant = "connectivity_4_decimals_authors_parameters_thalamic_120_hz"
    runs = {f"thalamic_scale1_seed{s}_{variant}": populations(v) for s, v in by_seed.items()}
    return {"Figure 10": populations(figure), **runs}


@pytest.mark.parametrize(
    ("new", "words"),
    [((12, 13, 14), "above"), ((2, 6, 12), "not excluded"), ((1, 1.1, 1.2), "below")],
)
def test_the_network_that_raised_the_question_does_not_answer_it(new, words):
    networks = load("thalamic_networks")
    answers = {
        networks.summarise(_figure_10_report({1: first, 2: new[0], 3: new[1], 4: new[2]}, 5.0))[
            "verdict_L2/3e"
        ]
        for first in (0.0, 99.0)
    }
    assert len(answers) == 1
    assert words in answers.pop()


def test_a_missing_network_is_refused():
    with pytest.raises(SystemExit, match="expected 1 to 4"):
        load("thalamic_networks").summarise(_figure_10_report({1: 9.0, 2: 9.0, 3: 9.0}, 5.0))


def test_the_committed_summary_follows_from_the_committed_figures():
    results = REFERENCE / "results"
    report = json.loads((results / "figure_10_networks.json").read_text(encoding="utf-8"))
    summary = json.loads((results / "thalamic_networks.json").read_text(encoding="utf-8"))
    again = json.loads(json.dumps(load("thalamic_networks").summarise(report)))
    assert again["verdict_L2/3e"] == summary["verdict_L2/3e"]
    for name, row in summary["populations"].items():
        for group in ("new_networks", "all_networks"):
            assert again["populations"][name][group] == pytest.approx(row[group])


def _write_realization(folder: Path, published_l23e: list[float]) -> None:
    """A realization in the format of the INM-6 reference data: two neurons per population."""
    folder.mkdir(parents=True)
    names = ["L23E", "L23I", "L4E", "L4I", "L5E", "L5I", "L6E", "L6I"]
    bounds = [(1 + 2 * i, 2 + 2 * i) for i in range(len(names))]
    np.savetxt(folder / "population_nodeids.dat", bounds, fmt="%d")
    (folder / "sim_dict.json").write_text(
        json.dumps({"t_presim": 500.0, "t_sim": 1000.0, "rng_seed": 1}), encoding="utf-8"
    )
    (folder / "net_dict.json").write_text(
        json.dumps({"V0_type": "optimized", "bg_input_type": "dc"}), encoding="utf-8"
    )
    # Neuron 1 fires twice in the window and once during the warm-up, which must not count.
    lines = ["# NEST version: 3.8.0", "# RecordingBackendASCII version: 2", "sender\ttime_ms"]
    lines += ["1\t100.0", "1\t600.0", "1\t1500.0"]
    (folder / "spike_recorder-1-000.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")
    published = {name: [0.0, 0.0] for name in names}
    published["L23E"] = published_l23e
    (folder / "rates.json").write_text(json.dumps(published), encoding="utf-8")


def test_inm6_recount_keeps_the_window_after_the_warm_up(tmp_path):
    compare = load("compare_inm6_reference")
    _write_realization(tmp_path / "seed-1", [2.0, 0.0])
    rates, settings = compare.realization_rates(tmp_path / "seed-1")
    # Two spikes of one of two neurons in 1 s: 1 Hz; the spike at 100 ms is left out.
    assert rates["L2/3e"] == pytest.approx(1.0)
    assert rates["L4e"] == 0.0
    assert settings["window_ms"] == [500.0, 1500.0]


def test_inm6_recount_stops_when_rates_json_disagrees(tmp_path):
    compare = load("compare_inm6_reference")
    _write_realization(tmp_path / "seed-1", [3.0, 0.0])
    with pytest.raises(SystemExit, match=r"recount differs from rates\.json"):
        compare.realization_rates(tmp_path / "seed-1")


def _write_run(folder: Path, last_spike_ms: float, malformed: bool = False) -> None:
    """A run of the authors' current implementation: two neurons per population."""
    folder.mkdir(parents=True)
    bounds = [(1 + 2 * i, 2 + 2 * i) for i in range(8)]
    np.savetxt(folder / "population_nodeids.dat", bounds, fmt="%d")
    params = {"CC_type": "poisson", "V0_type": "optimized", "rng_seed": 1}
    params |= {"N_scaling": 1.0, "K_scaling": 1.0, "t_presim": 500.0, "t_sim": 1000.0}
    (folder / "params.json").write_text(json.dumps(params), encoding="utf-8")
    lines = ["# NEST version: 3.10.0", "# RecordingBackendASCII version: 2", "sender\ttime_ms"]
    lines += ["1\t100.0", "1\t600.0", f"3\t{last_spike_ms}"]
    if malformed:
        lines.append("3\t")
    (folder / "spike_recorder-1-0.dat").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_inm6_run_rates_counts_the_window_after_the_warm_up(tmp_path):
    rates = load("inm6_run_rates")
    _write_run(tmp_path / "run", last_spike_ms=1500.0)
    run = rates.run_rates(tmp_path / "run")
    assert run["rates_hz"]["L2/3e"] == pytest.approx(0.5)  # one spike of two neurons in 1 s
    assert run["rates_hz"]["L2/3i"] == pytest.approx(0.5)
    assert run["nest"] == "3.10.0"
    assert run["settings"]["CC_type"] == "poisson"


@pytest.mark.parametrize(
    ("last_spike_ms", "malformed", "message"),
    [(900.0, False, "last spike at 900.0 ms"), (1500.0, True, "malformed line")],
)
def test_inm6_run_rates_refuses_a_run_cut_short(tmp_path, last_spike_ms, malformed, message):
    rates = load("inm6_run_rates")
    _write_run(tmp_path / "run", last_spike_ms=last_spike_ms, malformed=malformed)
    with pytest.raises(SystemExit, match=message):
        rates.run_rates(tmp_path / "run")


def test_inm6_run_rates_refuses_a_run_without_params(tmp_path):
    rates = load("inm6_run_rates")
    _write_run(tmp_path / "run", last_spike_ms=1500.0)
    (tmp_path / "run" / "params.json").unlink()
    with pytest.raises(SystemExit, match=r"no params\.json"):
        rates.run_rates(tmp_path / "run")
