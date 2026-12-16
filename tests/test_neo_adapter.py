"""Neo blocks. The blocks are built with Neo itself; the expected cells are written by hand."""

from __future__ import annotations

import numpy as np
import pytest

neo = pytest.importorskip("neo")
pq = pytest.importorskip("quantities")

from neurovisnn.io.neo_adapter import recording_from_neo  # noqa: E402
from neurovisnn.io.nir_adapter import EventsNotOnGrid  # noqa: E402


def _train(times, population="exc", *, start=0.0, stop=10.0, unit="ms", name=None):
    notes = {} if population is None else {"population": population}
    return neo.SpikeTrain(
        np.array(times) * getattr(pq, unit),
        t_start=start * getattr(pq, unit),
        t_stop=stop * getattr(pq, unit),
        name=name,
        **notes,
    )


def _block(*segments):
    block = neo.Block()
    for trains in segments:
        segment = neo.Segment()
        segment.spiketrains.extend(trains)
        block.segments.append(segment)
    return block


def _cells(grid):
    return {tuple(int(v) for v in row) for row in np.argwhere(grid)}


def test_segments_are_trials_and_trains_are_units() -> None:
    # The populations are interleaved; the second segment starts at 100 ms.
    block = _block(
        [_train([1.5], "exc"), _train([3.0], "inh"), _train([9.9], "exc")],
        [
            _train([100.0], "exc", start=100.0, stop=110.0),
            _train([], "inh", start=100.0, stop=110.0),
            _train([104.2, 107.0], "exc", start=100.0, stop=110.0),
        ],
    )
    rec = recording_from_neo(block, dt_ms=1.0)
    assert list(rec.spikes) == ["exc", "inh"] and rec.dt_ms == 1.0
    assert rec.spikes["exc"].shape == (2, 10, 2) and rec.spikes["inh"].shape == (2, 10, 1)
    assert _cells(rec.spikes["exc"]) == {(0, 1, 0), (0, 9, 1), (1, 0, 0), (1, 4, 1), (1, 7, 1)}
    assert _cells(rec.spikes["inh"]) == {(0, 3, 0)}


def test_the_unit_of_time_is_the_one_neo_holds() -> None:
    rec = recording_from_neo(_block([_train([0.002], stop=0.01, unit="s")]), dt_ms=1.0)
    assert rec.spikes["exc"].shape == (1, 10, 1) and _cells(rec.spikes["exc"]) == {(0, 2, 0)}


def test_a_function_can_name_the_population() -> None:
    block = _block([_train([1.0], None, name="E_1"), _train([2.0], None, name="I_1")])
    rec = recording_from_neo(block, dt_ms=1.0, population=lambda train: train.name[0])
    assert list(rec.spikes) == ["E", "I"]


def test_a_shorter_window_leaves_spikes_out_and_says_so() -> None:
    with pytest.warns(EventsNotOnGrid, match="1 are outside"):
        rec = recording_from_neo(_block([_train([1.0, 8.0])]), dt_ms=1.0, duration_ms=5.0)
    assert rec.spikes["exc"].shape == (1, 5, 1)


def test_every_problem_is_listed() -> None:
    block = _block(
        [_train([1.0]), _train([1.0], None)],
        [_train([1.0], "inh"), _train([1.0], None, stop=12.0)],
    )
    with pytest.raises(ValueError) as error:
        recording_from_neo(block, dt_ms=1.0)
    text = str(error.value)
    assert "2 segment(s) (0, 1): 1 spike train(s) get no population from annotation" in text
    assert "segment 1: its 2 spike trains do not match" in text
    assert "segment 1: its spike trains do not share t_start and t_stop" in text


def test_a_block_without_annotations_says_what_to_do() -> None:
    # As in a published file: no annotation, empty names, the same in every segment.
    block = _block(
        *([_train([1.0], None, name=""), _train([2.0], None, name="")] for _ in range(36))
    )
    with pytest.raises(ValueError) as error:
        recording_from_neo(block, dt_ms=1.0)
    lines = str(error.value).splitlines()
    assert len(lines) == 2  # one line for the 36 segments, not one each
    assert "36 segment(s) (0, 1, 2, ...): 2 spike train(s)" in lines[1]
    assert "train.annotate(population=...)" in lines[1]
    with pytest.raises(ValueError, match="the function: it must return a text"):
        recording_from_neo(block, dt_ms=1.0, population=lambda train: None)
    # Following the advice tells apart two units that only their place distinguishes.
    for segment in block.segments:
        for train, name in zip(segment.spiketrains, ("a", "b"), strict=True):
            train.annotate(population=name)
    rec = recording_from_neo(block, dt_ms=1.0)
    assert {name: grid.shape for name, grid in rec.spikes.items()} == {
        "a": (36, 10, 1),
        "b": (36, 10, 1),
    }


def test_a_spike_at_the_end_of_the_segment_is_reported() -> None:
    # Neo accepts a spike at t_stop; the grid stops just before it.
    counts = {}
    with pytest.warns(EventsNotOnGrid, match="of 2 spikes, 1 are outside"):
        recording_from_neo(_block([_train([1.0, 10.0])]), dt_ms=1.0, counts=counts)
    assert counts["exc"].n_outside_window == 1


def test_segments_of_different_lengths_need_a_duration() -> None:
    block = _block([_train([1.0])], [_train([1.0], stop=20.0)])
    with pytest.raises(ValueError, match="pass duration_ms"):
        recording_from_neo(block, dt_ms=1.0)
    assert recording_from_neo(block, dt_ms=1.0, duration_ms=10.0).n_steps == 10
    # Longer than the first segment: the end would be drawn as silence.
    with pytest.raises(ValueError, match="longer than the shortest segment"):
        recording_from_neo(block, dt_ms=1.0, duration_ms=15.0)


def test_an_empty_block_is_refused() -> None:
    with pytest.raises(ValueError, match="no spike train"):
        recording_from_neo(neo.Block(), dt_ms=1.0)
