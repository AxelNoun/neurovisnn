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
