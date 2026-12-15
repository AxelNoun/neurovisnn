"""Leaving out the projections between loops: never silent, never a change of scale."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from neurovisnn.core.layout import between_loops
from neurovisnn.core.model import Design, Network, Population, Projection, Recording
from neurovisnn.core.pipeline import drawn_network, render_all
from neurovisnn.core.scene import Scene, SceneError

ROOT = Path(__file__).resolve().parents[1]


def _two_loops() -> Network:
    pops = [Population("in", 2, "stimulator")]
    for k in "12":
        pops.append(Population(f"e{k}", 4, "excitatory", region=k))
        pops.append(Population(f"i{k}", 4, "inhibitory", region=k))
    cells = [p.id for p in pops[1:]]
    return Network.build(
        pops,
        [
            Projection("in", "e1"),
            *(Projection(a, b) for a in cells for b in cells),
            Projection("in", "e2", nature="modulatory", modulates=("e1", "e2")),
        ],
    )


def test_only_what_joins_two_loops_is_left_out() -> None:
    net = _two_loops()
    left_out = between_loops(net)
    # 16 projections between the 4 cells, 4 in each loop; the modulatory one follows e1 -> e2.
    assert len(left_out) == 9 and left_out[-1].nature == "modulatory"
    drawn, also = drawn_network(net, Scene(projections_drawn="within_loops"))
    assert also == left_out and len(drawn.projections) == len(net.projections) - 9
    assert drawn.problems() == []
    assert drawn_network(net, Scene()) == (net, [])


def test_the_picture_and_the_numbers_say_what_is_left_out(tmp_path: Path) -> None:
    net = _two_loops()
    rng = np.random.default_rng(0)
    recording = Recording(
        dt_ms=1.0,
        spikes={
            pid: (rng.random((2, 40, pop.size)) < 0.1).astype(np.uint8)
            for pid, pop in net.populations.items()
        },
    )
    numbers = {}
    for choice in ("all", "within_loops"):
        out = tmp_path / choice
        scene = Scene(layout="motif", projections_drawn=choice, bin_ms=10.0)
        result = render_all(net, recording, Design(), scene, out, video=False)
        assert not result.audit_problems
        numbers[choice] = json.loads((out / "numbers.json").read_text(encoding="utf-8"))
        for name in ("network.svg", "still.svg"):
            said = "9 of 18 projections join two loops" in (out / name).read_text(encoding="utf-8")
            assert said == (choice == "within_loops")
    assert "projections_not_drawn" not in numbers["all"]
    assert len(numbers["within_loops"]["projections_not_drawn"]) == 9
    for key in ("drive_proxy", "normalisation_divisors", "rates_hz"):
        assert numbers["all"][key] == numbers["within_loops"][key]


def test_an_unknown_choice_is_refused() -> None:
    with pytest.raises(SceneError, match="projections_drawn"):
        Scene(projections_drawn="strong").validate()


def test_the_published_microcircuit() -> None:
    """Counts that can be checked by eye on Table 5 of Potjans and Diesmann (2014)."""
    folder = ROOT / "references" / "pd14"
    spec = importlib.util.spec_from_file_location("draw_structure", folder / "draw_structure.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    net = module.microcircuit(folder / "connectivity.toml")
    assert sum(p.size for p in net.populations.values() if p.kind != "stimulator") == 77169
    # 64 recurrent probabilities, 9 of them zero, and 4 thalamic targets.
    assert len(net.projections) == 64 - 9 + 4
    assert len(between_loops(net)) == 39
