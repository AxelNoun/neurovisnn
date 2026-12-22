"""The weights that references/pd14/draw_activity.py gives to the projections."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytest.importorskip("h5py")

FOLDER = Path(__file__).resolve().parent.parent / "references" / "pd14"


@pytest.fixture
def scripts(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(FOLDER))
    import draw_activity

    yield draw_activity
    for name in ("draw_activity", "draw_structure"):
        sys.modules.pop(name, None)


def test_weight_is_the_mean_over_all_pairs_of_neurons(scripts) -> None:
    structure = scripts.microcircuit(FOLDER / "connectivity.toml")
    sizes = {pid: pop.size for pid, pop in structure.populations.items()}
    # Three synapses per target neuron in every projection.
    synapses = {">".join(p.key): 3 * sizes[p.target] for p in structure.projections}
    synapse = {"weight_pa": 10.0, "g": -4.0, "l4e_to_l23e_factor": 2.0}
    synapse |= {"delay_e_ms": 1.5, "delay_i_ms": 0.8}
    info = {"sizes": sizes, "n_synapses": synapses, "parameters": {"synapse": synapse}}
    info["parameters"]["neuron"] = {"tau_syn_ms": 0.5}
    network = scripts.weighted(structure, info)
    assert len(network.projections) == 59
    for proj in network.projections:
        # pA in each target neuron for one spike of each source.
        strength = 40.0 if proj.source.endswith("i") else 10.0
        if proj.key == ("L4e", "L2/3e"):
            strength = 20.0
        assert proj.weight * sizes[proj.source] == pytest.approx(3 * strength), proj.key
        delay = 0.8 if proj.source.endswith("i") else 1.5
        assert proj.synapse == scripts.Synapse(0.5, "pA", delay)


def test_the_routes_are_chains_of_projections_of_the_article(scripts) -> None:
    from neurovisnn.core.pipeline import route_networks
    from neurovisnn.core.scene import Scene

    structure = scripts.microcircuit(FOLDER / "connectivity.toml")
    scene = Scene(narrative="R4", routes=scripts.ROUTES)
    drawn = route_networks(structure, scene)
    assert [len(network.projections) for network in drawn] == [4, 2, 2]


def test_a_reduced_run_is_refused(scripts) -> None:
    structure = scripts.microcircuit(FOLDER / "connectivity.toml")
    sizes = {pid: pop.size for pid, pop in structure.populations.items()}
    info = {"condition": "thalamic", "scale": 1.0, "sizes": sizes}
    scripts.check(info, "thalamic", structure)
    for wrong in ({"scale": 0.1}, {"condition": "spontaneous"}, {"sizes": {"Th": 1}}):
        with pytest.raises(SystemExit, match="full-scale 'thalamic' run"):
            scripts.check({**info, **wrong}, "thalamic", structure)
