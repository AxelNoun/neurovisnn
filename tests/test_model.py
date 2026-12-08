"""The common data model refuses inconsistent input and says everything that is wrong."""

from __future__ import annotations

import numpy as np
import pytest

from neurovisnn.core.model import (
    Design,
    Epoch,
    ModelError,
    Network,
    Population,
    Projection,
    Recording,
)


def test_valid_network_builds(small_network: Network) -> None:
    assert list(small_network.populations) == ["in", "e", "i", "out"]
    assert [p.target for p in small_network.outgoing("e")] == ["i", "e", "out"]
    assert [p.source for p in small_network.incoming("e")] == ["in", "i", "e"]


def test_frame_follows_size() -> None:
    assert not Population("a", 1).is_population
    assert Population("a", 2).is_population


def test_all_problems_are_reported_at_once() -> None:
    with pytest.raises(ModelError) as caught:
        Network.build(
            [Population("a", 0), Population("b", 3, "recorder")],
            [Projection("b", "a"), Projection("a", "nowhere", weight=-1.0)],
        )
    problems = "\n".join(caught.value.problems)
    assert "size must be an integer >= 1" in problems
    assert "recording device cannot be a source" in problems
    assert "unknown population 'nowhere'" in problems
    assert "mean absolute weight" in problems


def test_duplicate_population_id_is_refused() -> None:
    with pytest.raises(ModelError, match="duplicate population id 'a'"):
        Network.build([Population("a", 1), Population("a", 2)])


def test_stimulator_cannot_be_a_target() -> None:
    with pytest.raises(ModelError, match="stimulating device cannot be a target"):
        Network.build(
            [Population("s", 1, "stimulator"), Population("a", 2)], [Projection("a", "s")]
        )


def test_modulatory_projection_must_name_an_existing_projection() -> None:
    pops = [Population("a", 2), Population("b", 2), Population("m", 2)]
    with pytest.raises(ModelError, match="must say what it modulates"):
        Network.build(pops, [Projection("a", "b"), Projection("m", "b", nature="modulatory")])
    with pytest.raises(ModelError, match="not a declared projection"):
        Network.build(
            pops,
            [Projection("a", "b"), Projection("m", "b", nature="modulatory", modulates=("b", "a"))],
        )
    net = Network.build(
        pops,
        [Projection("a", "b"), Projection("m", "b", nature="modulatory", modulates=("a", "b"))],
    )
    assert net.projections[1].modulates == ("a", "b")


def test_only_modulatory_projections_set_modulates() -> None:
    with pytest.raises(ModelError, match="only a modulatory projection"):
        Network.build(
            [Population("a", 2), Population("b", 2)],
            [Projection("a", "b", modulates=("a", "b"))],
        )


def test_recording_is_checked_against_the_network(small_network: Network) -> None:
    good = Recording(1.0, {"e": np.zeros((3, 10, 8), dtype=np.uint8)})
    assert good.validate(small_network).n_trials == 3
    assert good.duration_ms == 10.0

    bad = Recording(
        1.0,
        {
            "e": np.zeros((3, 10, 7), dtype=np.uint8),
            "i": np.full((2, 10, 2), 2, dtype=np.uint8),
            "ghost": np.zeros((3, 10, 1), dtype=np.uint8),
        },
    )
    problems = "\n".join(bad.problems(small_network))
    assert "7 units recorded, population has 8" in problems
    assert "values must be 0 or 1" in problems
    assert "no such population" in problems
    assert "disagree on (trials, steps)" in problems


def test_design_is_checked_against_the_recording() -> None:
    recording = Recording(1.0, {"a": np.zeros((2, 100, 1), dtype=np.uint8)})
    Design([Epoch("early", 0, 50), Epoch("late", 50, 100)], ["x", "y"], "x").validate(recording)
    design = Design([Epoch("late", 50, 150), Epoch("late", 60, 20)], ["x"], reference="z")
    problems = "\n".join(design.problems(recording))
    assert "duplicate epoch name" in problems
    assert "ends at 150 ms" in problems
    assert "start must come before end" in problems
    assert "1 condition labels for 2 trials" in problems
    assert "reference condition 'z'" in problems


@pytest.mark.parametrize(
    ("concept", "rule"),
    [
        ("p = 0.1", "probabilistic"),
        ("K_in = 100, A", "probabilistic"),
        ("N_syn", "probabilistic"),
        ("K_out(r)", "probabilistic"),
        ("δ", "deterministic"),
        ("Ω", "deterministic"),
        ("X", "deterministic"),
        ("my own rule", "deterministic"),  # not a symbol of the article: not checked
        ("my own rule", "probabilistic"),
    ],
)
def test_a_concept_that_agrees_with_the_rule_is_accepted(concept: str, rule: str) -> None:
    pops = [Population("a", 2), Population("b", 2)]
    net = Network.build(pops, [Projection("a", "b", rule=rule, concept=concept)])  # type: ignore[arg-type]
    assert net.projections[0].concept == concept


@pytest.mark.parametrize(
    ("concept", "rule", "wanted"),
    [
        ("p = 0.1", "deterministic", "probabilistic"),
        ("K_in = 100", "deterministic", "probabilistic"),
        ("δ", "probabilistic", "deterministic"),
        ("X", "probabilistic", "deterministic"),
    ],
)
def test_a_concept_that_contradicts_the_rule_is_refused(
    concept: str, rule: str, wanted: str
) -> None:
    pops = [Population("a", 2), Population("b", 2)]
    with pytest.raises(ModelError, match=f"set rule='{wanted}' or change the concept"):
        Network.build(pops, [Projection("a", "b", rule=rule, concept=concept)])  # type: ignore[arg-type]


def test_an_empty_annotation_is_refused() -> None:
    pops = [Population("a", 2), Population("b", 2)]
    with pytest.raises(ModelError) as caught:
        Network.build(pops, [Projection("a", "b", concept=" ", parameterization="")])
    assert len(caught.value.problems) == 2
    assert all("must be a non-empty text or None" in p for p in caught.value.problems)
