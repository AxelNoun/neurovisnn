"""Task and network of reference network 3 (``references/order``), outside the package."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent.parent / "references" / "order"
if not (HERE / "order_task.py").is_file():  # a source distribution has no references/
    pytest.skip("references/order is not in this tree", allow_module_level=True)

sys.path.insert(0, str(HERE))
order_task = importlib.import_module("order_task")
HP = order_task.load_hparams()
TASK = HP["task"]


def _draw(n: int = 20000, seed: int = 1):
    return order_task.draw_recordings(n, TASK, np.random.default_rng(seed))


def test_a_recording_has_one_a_one_b_and_the_background_on_distinct_steps() -> None:
    rec = _draw(500)
    x = rec.dense(TASK["n_steps"], TASK["n_codes"])
    assert (x[:, :, order_task.CODE_A].sum(axis=1) == 1).all()
    assert (x[:, :, order_task.CODE_B].sum(axis=1) == 1).all()
    assert (x.sum(axis=(1, 2)) == TASK["n_background"] + 2).all()
    assert (x.sum(axis=2) <= 1).all()


def test_the_order_read_from_the_input_is_right_as_often_as_announced() -> None:
    rec = _draw()
    x = rec.dense(TASK["n_steps"], TASK["n_codes"])
    a_first = x[:, :, order_task.CODE_A].argmax(axis=1) < x[:, :, order_task.CODE_B].argmax(axis=1)
    assert (a_first == rec.a_first).all()
    # 20000 draws: four standard errors are 0.0101.
    assert abs((a_first == rec.labels).mean() - TASK["label_agreement"]) < 0.0101


def test_scrambling_destroys_the_order_and_keeps_the_events() -> None:
    rec = _draw()
    out = order_task.scramble_order(rec, np.random.default_rng(2))
    assert (np.sort(out.codes, axis=1) == np.sort(rec.codes, axis=1)).all()
    assert (out.times == rec.times).all()
    first = (out.codes == order_task.CODE_A).argmax(axis=1) < (
        out.codes == order_task.CODE_B
    ).argmax(axis=1)
    assert abs((first == rec.labels).mean() - 0.5) < 0.0142  # four standard errors


def test_the_delay_is_the_distance_between_a_and_b() -> None:
    rec = order_task.Recordings(
        times=np.array([[2, 5, 9]]),
        codes=np.array([[1, 7, 0]]),
        a_first=np.array([0]),
        labels=np.array([0]),
    )
    assert rec.delay().tolist() == [7]


def test_one_neuron_follows_the_recursion_worked_out_by_hand() -> None:
    # beta 0.5, threshold 1, constant input 0.8: u = 0.8, 1.2 (spike), 0.4, 1.0, 1.3 (spike).
    spikes = order_task._layer(np.full((1, 5, 1), 0.8), 0.5, 1.0)
    assert spikes[0, :, 0].tolist() == [0, 1, 0, 0, 1]


def test_too_many_events_are_refused() -> None:
    with pytest.raises(ValueError, match="do not fit"):
        order_task.draw_recordings(1, {**TASK, "n_background": 31}, np.random.default_rng(0))


def test_the_trained_network_and_its_second_simulation_agree() -> None:
    torch = pytest.importorskip("torch")
    train_order = importlib.import_module("train_order")
    net = HP["network"]
    torch.manual_seed(0)
    model = train_order.OrderNetwork(TASK["n_codes"], net["n_hidden"], net["beta"], 1.0, 25.0)
    with torch.no_grad():
        model.fc_in.weight *= 4  # enough spikes for the comparison to mean something
        model.fc_out.weight *= 4
    model = model.double()
    x = _draw(200).dense(TASK["n_steps"], TASK["n_codes"])
    counts, hidden = model(torch.from_numpy(x).double())
    hidden_np, output_np = order_task.simulate(model.arrays(), x, net)
    assert hidden_np.sum() > 100 and output_np.sum() > 100
    assert (hidden.detach().numpy() == hidden_np).all()
    assert (counts.detach().numpy() == output_np.sum(axis=1)).all()


def test_the_verdict_needs_every_seed_and_applies_each_limit() -> None:
    pytest.importorskip("torch")
    train_order = importlib.import_module("train_order")

    def results(accuracy: float, scrambled: float = 0.5) -> list[dict]:
        test = {"accuracy": accuracy, "accuracy_order_scrambled": scrambled}
        return [{"seed": s, "sha256": {}, "test": test} for s in HP["seeds"]["values"]]

    assert train_order.summarise(results(0.83), HP)["accepted"]
    assert not train_order.summarise(results(0.81), HP)["accepted"]
    assert not train_order.summarise(results(0.87), HP)["accepted"]
    assert not train_order.summarise(results(0.83, 0.6), HP)["accepted"]
    with pytest.raises(ValueError, match="needs the seeds"):
        train_order.summarise(results(0.83)[1:], HP)


def test_an_answer_is_early_when_it_comes_before_the_second_event() -> None:
    make_videos = importlib.import_module("make_videos")
    rec = order_task.Recordings(
        times=np.array([[1, 3, 6]] * 3),
        codes=np.array([[0, 5, 1]] * 3),
        a_first=np.ones(3, dtype=int),
        labels=np.ones(3, dtype=int),
    )
    output = np.zeros((3, 8, 2), dtype=np.uint8)
    output[0, 5, 1] = 1  # before the second event, at step 6
    output[1, 6, 0] = 1  # with it: not before
    assert make_videos.answers_before_the_second_event(output, rec) == {
        "recordings": 3,
        "with_an_output_spike": 2,
        "first_output_spike_before_the_second_event": 1,
    }


def test_the_first_spikes_of_a_seed_are_those_of_the_committed_file() -> None:
    first_spikes = importlib.import_module("first_spikes")
    written = json.loads(first_spikes.TARGET.read_text(encoding="utf-8"))
    # Seed 3 is one of the two with an exception.
    assert first_spikes.count(3, HP) == written["seeds"]["3"]
    for name, total in written["all_seeds"].items():
        assert total == sum(row[name] for row in written["seeds"].values())
