# Reference network 3: which of two events came first

A small spiking network of the author, trained on made-up data. The best accuracy that any method can reach is known in advance, which the two other reference networks cannot offer.

**Nothing here is a measurement.** The data are drawn by a random generator, and the time steps are abstract.

## Task

A recording has 32 time steps and 20 input channels. Eight events fall on eight different steps: one A (channel 0), one B (channel 1) and six background events on the 18 other channels. The label says whether A came before B, and is wrong in 15 % of the recordings, at random.

- **Ceiling.** A rule that reads the order perfectly is right in 85 % of the recordings. No rule can do better on average, because the wrong labels cannot be predicted.
- **Only the order helps.** Every recording has one A and one B whatever its label, so counting events gives 50 %.

## Network

20 inputs, 64 leaky integrate-and-fire neurons, 2 leaky integrate-and-fire outputs, no recurrent connection. The class is the output that spikes most. Every number is in `hparams.toml`.

The network, the task and the training settings come from an unpublished feasibility test by the author. What differs here: the random generator, a validation set and a larger test set, ten seeds instead of three, and no dependency on snnTorch.

## Criterion

Fixed on 27 December 2026 and committed before the first training run of this directory. The original code reported 83.2 ± 1.3 % (three seeds, 800 test recordings each): that number was known when the criterion was written.

The network is accepted as a reference if, over the ten seeds:

1. the mean test accuracy is at least 82 %, three points under the ceiling;
2. no seed goes above 86.5 %, four standard errors over the ceiling (10,000 recordings): higher would mean that the label leaks into the input;
3. with the codes of each test recording shuffled among its event times, which destroys the order and nothing else, the mean accuracy is between 48 and 52 %.

The verdict is published whatever it is, and the criterion is not changed afterwards.

Accuracy as a function of the delay between A and B, and the share of hidden units that never spike, are described without a criterion.

## Result

Run on 27 December 2026 with the ten seeds. **Accepted: the three conditions hold** (`results/summary.json`).

| | Result | Limit set before |
|---|---|---|
| Mean test accuracy | 83.5 % (standard deviation 0.9 points, 95 % Student interval of the mean 82.9 to 84.2 %) | at least 82 % |
| Highest seed | 84.5 % | at most 86.5 % |
| Order destroyed, mean | 50.2 % | 48 to 52 % |

The network is 1.5 points under the ceiling. It finds the true order in 98.0 % of the test recordings on average (96.0 to 99.3 % depending on the seed).

Described without a criterion:

- **Close events are harder.** The true order is found in 94.3 % of the recordings when A and B are one or two steps apart, and in 97.9 to 99.1 % when they are further apart (means of the ten seeds).
- **Many hidden units stay silent.** After the last epoch, 24 % of the hidden units never spike on the validation recordings (14 to 41 % depending on the seed).
- **The network answers to the first event (seed 0).** In the 9,496 test recordings with an output spike, the first one always comes before the second of A and B. The task can be solved by noticing which of the two comes first, without comparing two memories. It is not evidence of a memory of the order. The same count on the ten seeds (`first_spikes.py`, `results/first_spikes.json`, 31 December 2026) finds 2 exceptions in 97,729 recordings, one in seed 3 and one in seed 7. Exploratory: decided after the video of seed 0 had been seen.

## Reproduce

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[video]" -c constraints/tested.txt
python references/order/train_order.py   # about ten minutes, processor
python references/order/make_videos.py   # does not need PyTorch
python references/order/first_spikes.py  # does not need PyTorch either
```

The weights (`results/seed_<n>.npz`) are committed, so the videos can be rendered from a clone without training. Two runs on the same machine gave the same accuracies and the same weights, bit for bit; another machine was not tried.

## Checks

- The trained network was compared once with the same network written with snnTorch 1.0.0, on 256 recordings and two scales of weights: same output spike counts, gradients equal within 6e-7.
- A second simulation, in NumPy, gives the same answer as PyTorch on the 10,000 test recordings of each seed.

## Videos

`make_videos.py` renders seed 0, chosen before any result was seen. It is also the lowest of the ten seeds.

- `seed_0_training`: the training, epoch by epoch (narrative R5).
- `seed_0_orders`: 200 recordings of each order side by side (narrative R2). The time of the still was moved after a first rendering; the reason is in the script.

One abstract step is drawn as 1 ms, so the rates in hertz only mean spikes per step: 10 Hz, the threshold of the dead neuron ratio, is one spike in 100 steps.
