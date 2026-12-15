"""A condition that changes the weights must change the edges that are drawn."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from neurovisnn import demo
from neurovisnn.core.conditions import condition_network, factor_lines
from neurovisnn.core.model import Design, ModelError, Network, Population, Projection
from neurovisnn.core.pipeline import render_all
from neurovisnn.core.scene import Scene


def _net() -> Network:
    return Network.build(
        [Population("a", 2), Population("b", 2), Population("m", 2)],
        [
            Projection("a", "b", weight=0.5),
            Projection("b", "b"),
            Projection("m", "b", nature="modulatory", modulates=("b", "b")),
        ],
    )


def test_zero_cuts_a_projection_and_what_modulates_it() -> None:
    design = Design(conditions=["x"], weight_factors={"x": {("b", "b"): 0.0}})
    assert [p.key for p in condition_network(_net(), design, "x").projections] == [("a", "b")]


def test_a_factor_scales_the_weight_and_is_written_above_the_panel() -> None:
    design = Design(conditions=["x"], weight_factors={"x": {("a", "b"): 3.0, ("b", "b"): 2.0}})
    first, second, _ = condition_network(_net(), design, "x").projections
    assert first.weight == 1.5
    assert factor_lines(_net(), design, "x") == [
        "a \u2192 b: w \u00d7 3.00",
        "b \u2192 b: w \u00d7 2.00",
    ]
    design.weight_factors["x"][("m", "b")] = 0.5
    assert factor_lines(_net(), design, "x")[1] == "and 2 more changes"
    del design.weight_factors["x"][("m", "b")]
    assert second.weight == 2.0  # no weight counts as 1, as in build_timeline
    assert condition_network(_net(), design, "other").projections == _net().projections


def test_wrong_factors_are_refused() -> None:
    with pytest.raises(ModelError, match="labels no trial"):
        Design(conditions=["x"], weight_factors={"y": {}}).validate()
    for factor in (-1.0, float("nan")):
        with pytest.raises(ModelError, match="finite number"):
            Design(conditions=["x"], weight_factors={"x": {("a", "b"): factor}}).validate()
    design = Design(conditions=["x"], weight_factors={"x": {("b", "a"): 0.0}})
    with pytest.raises(ValueError, match="b->a"):
        condition_network(_net(), design, "x")


def _render(tmp_path: Path, factors: dict) -> tuple[dict, str]:
    recording, design = demo.demo_conditions("R3")
    names = list(demo.CONDITIONS)
    design.weight_factors = {names[1]: factors}
    result = render_all(
        demo.demo_network(),
        recording,
        design,
        Scene(narrative="R3", conditions=names),
        tmp_path,
        video=False,
    )
    assert not result.audit_problems
    numbers = json.loads((tmp_path / "numbers.json").read_text(encoding="utf-8"))
    return numbers, (tmp_path / "still.svg").read_text(encoding="utf-8")


def test_a_cut_edge_is_not_drawn_and_the_picture_says_so(tmp_path: Path) -> None:
    intact, whole = _render(tmp_path / "a", {})
    cut, missing = _render(tmp_path / "b", {("inh", "exc"): 0.0})
    assert whole.count("marker-end") - missing.count("marker-end") == 1
    line = "Inhibitory \u2192 Excitatory: cut"
    assert line in missing and line not in whole
    assert "inh->exc" in intact["conditions"][1]["drive_proxy"]
    assert "inh->exc" not in cut["conditions"][1]["drive_proxy"]
    assert cut["conditions"][1]["weight_factors"] == {"inh->exc": 0.0}


def test_the_drive_of_a_weakened_projection_is_weakened(tmp_path: Path) -> None:
    intact, _ = _render(tmp_path / "a", {})
    weak, _ = _render(tmp_path / "b", {("inh", "exc"): 0.5})
    before, after = (
        np.array(n["conditions"][1]["drive_proxy"]["inh->exc"]) for n in (intact, weak)
    )
    assert before.max() > 0
    np.testing.assert_allclose(after, before / 2, atol=1e-6)


def test_the_demo_declares_what_its_conditions_change() -> None:
    _, design = demo.demo_conditions("R3")
    _, weak, rescue = demo.CONDITIONS
    assert design.weight_factors == {
        weak: {("inh", "exc"): pytest.approx(1 / 3)},
        rescue: {("inh", "exc"): pytest.approx(1 / 3), ("input", "exc"): pytest.approx(0.5)},
    }
