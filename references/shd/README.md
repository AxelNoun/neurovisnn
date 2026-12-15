# Reference network 1: Spiking Heidelberg Digits

**Data.** Cramer B, Stradmann Y, Schemmel J, Zenke F (2022). The Heidelberg spiking data sets for the systematic evaluation of spiking neural networks. IEEE TNNLS 33(7): 2744-2757. [doi:10.1109/TNNLS.2020.3044364](https://doi.org/10.1109/TNNLS.2020.3044364). Licence of the data: CC BY 4.0.

Spoken digits, zero to nine, in English and German (20 classes), converted to spikes on 700 input channels by a model of the inner ear. 8,156 training recordings and 2,264 test recordings.

**Files.** Described at <https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/>. Each HDF5 file holds `spikes/times` (seconds), `spikes/units` (channel) and `labels`.

## Get the data

```bash
python references/shd/fetch_shd.py
```

Downloads `shd_train.h5.gz` and `shd_test.h5.gz` from `https://zenkelab.org/datasets/`, checks them against the published MD5 sums, and unpacks them into `references/shd/data/` (ignored by git). Standard library only.

Run once on 4 December 2026 (Windows): both files downloaded, MD5 sums matched, 8,156 and 2,264 recordings found. The unpacked files take about 350 MB.

> 297 recordings (275 training, 22 test) have spikes after 1 s, up to 1.37 s. `read_shd` drops those late spikes with its default `duration_ms=1000`: pass a longer window to keep them.

## Read the data

```python
from neurovisnn.io.shd import read_shd

spikes, labels = read_shd("references/shd/data/shd_test.h5", indices=range(32))
# spikes: (32, 1000, 700) array of 0 and 1, at 1 ms
```

## Train the reference network

`train_srnn.py` trains the recurrent baseline of the data paper: 700 inputs, one hidden layer of 128 recurrent LIF neurons, 20 leaky readout units, surrogate gradient, cross entropy on the maximum over time of the readout potentials. The paper reports a test accuracy of 71.4 ± 1.9 % for it (Table 1; standard deviation of 10 experiments).

Every hyperparameter is in `hparams.toml`, with its source. What the paper does not fix (steepness of the surrogate gradient, number of epochs, validation split, gradient through the reset) is under `[not_in_the_article]`; the reasons are in `docs/gouvernance/DECISIONS.md` (D027).

```bash
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install -e ".[video,nir]" -c constraints/tested.txt
python references/shd/train_srnn.py --seed 0
```

The script sets aside 10 % of the training file for validation, keeps the epoch with the best validation accuracy, and reads the test file once, at the end. It writes `results/seed_0.json` (accuracies, settings, one line per epoch) and `data/srnn_seed_0.pt` (weights; not committed). An interrupted run continues with the same command.

On the machine it was written on (laptop graphics card with 6 GB), an epoch takes 2 to 4 minutes and the run needs about 2 GB on the card. With the same seed, two runs gave identical logs there; this was not checked on another machine.

With `--probes` the script also runs the probes of `gradient_probe.py` after each epoch, on the first 256 validation recordings, and writes `results/seed_0_probes.npz`: one row per epoch for the norm `g(t)` of the gradient of the loss with respect to the hidden membrane potentials, for the sparsity of the hidden layer, and for the backward decay described below. The probes read the weights and change nothing: 2-epoch runs with the script before this option, with it off and with it on gave the same weights, bit for bit (`docs/gouvernance/DECISIONS.md`, D037). They add about 19 s to an epoch and 0.6 GB on the card. The ten published seeds were trained before this option existed, so their result files carry another sha256 of the script.

### Result (seed 0)

| | This repository, seed 0 | Cramer et al. (2022), Table 1 |
|---|---|---|
| Test accuracy | 69.0 % (1,563 of 2,264; Wilson 95 % interval 67.1 to 70.9 %) | 71.4 ± 1.9 % (mean and standard deviation of 10 experiments) |

One seed only: the result is 2.4 points below the mean of the paper, 1.26 of its standard deviations. The threshold fixed before training (D027) bears on the mean of 10 seeds: see the next section.

The weights are those of epoch 112 of 200, the best validation accuracy (86.4 % of 816 recordings; the training accuracy at the end is 99.5 %). The validation recordings come from the same speakers as the training ones, the test file adds speakers who are in neither. With the weights of the last epoch the test accuracy is 69.3 %; it is given for information and was not used for anything. Recomputed on the processor instead of the graphics card, the kept weights give the same 1,563 correct answers.

The run took 7.3 hours of computation (26,280 s), in several sittings: it was stopped several times by lack of memory on a machine in use for other things, and continued from the last finished epoch each time. Full numbers: `results/seed_0.json`.

### Aggregate the seeds

```bash
python references/shd/aggregate_seeds.py
```

Reads every `results/seed_<n>.json` and writes `results/summary.json`: per seed the test accuracy, the number of correct answers and the kept epoch; then the mean, the sample standard deviation (denominator n - 1), a 95 % Student interval of the mean, the difference with the 71.4 % of the article, and the verdict on the threshold of D027 (mean within 71.4 ± 3.8 %, bounds included). Standard library only. The analysis was fixed on 8 December 2026, with four seeds finished and six running (`docs/gouvernance/DECISIONS.md`, D030).

- **A verdict needs the ten seeds, 0 to 9.** With fewer, the summary is marked `provisional` and has no verdict.
- **The runs must be one procedure.** The script refuses to compute (status `refused`, exit code 1) when the result files do not carry the same sha256 of `train_srnn.py` and of `hparams.toml`, when a run does not have its 200 epochs, or when a file does not match its name.
- **The Student interval assumes roughly normal accuracies across seeds**, which ten values cannot confirm. A percentile bootstrap interval (100,000 resamples, fixed seed) is written next to it as a check; it assumes no distribution but is too narrow with so few values, and it decides nothing.
- **No test against the article.** It reports a mean and a standard deviation of 10 experiments, without the individual values.
- All seeds are tested on the same 2,264 recordings: the intervals are about the training procedure, not about another test set.

Run on 10 December 2026 with the ten seeds:

```
status: final
seed 0: 69.04 % (1563/2264), epoch 112
seed 1: 71.33 % (1615/2264), epoch 153
seed 2: 67.18 % (1521/2264), epoch 188
seed 3: 68.95 % (1561/2264), epoch 156
seed 4: 68.20 % (1544/2264), epoch 150
seed 5: 69.08 % (1564/2264), epoch 196
seed 6: 72.26 % (1636/2264), epoch 138
seed 7: 66.12 % (1497/2264), epoch 147
seed 8: 68.90 % (1560/2264), epoch 181
seed 9: 71.82 % (1626/2264), epoch 185
n = 10, mean 69.29 %
sample sd 1.98 points
95 % Student interval of the mean: 67.87 to 70.71 % (t = 2.2622, df = 9)
95 % percentile bootstrap interval: 68.14 to 70.46 % (100000 resamples)
mean minus the article (71.4 %): -2.11 points
D027: the mean is inside 67.6 to 75.2 %
```

What this says and what it does not:

- **The threshold fixed in advance is met**: the mean of the ten seeds is within 71.4 ± 3.8 %. The spread between seeds (1.98 points) is close to the 1.9 points of the article.
- **The mean is 2.1 points under the article, and 71.4 % is outside the 95 % interval of our mean.** The difference is therefore unlikely to be an effect of the choice of seeds alone. Its cause was not looked for. Candidates are what the article leaves open and `hparams.toml` lists under `[not_in_the_article]`: steepness of the surrogate gradient (40 in the text, 100 in the table), number of epochs, a validation split that removes 10 % of the training recordings, gradient through the reset.
- All ten runs come from the same `train_srnn.py` and `hparams.toml` (same sha256 in every result file). The ten runs took 65 hours of computation in total.
- Seeds 0, 4, 7 and 8 were interrupted (lack of memory, restarts of the machine) and continued from their last finished epoch; seeds 1, 2, 3, 5, 6 and 9 ran in one go. That a continued run gives the same result as an uninterrupted one was checked on two epochs only (T009).

### Probe the trained networks

```bash
python references/shd/probe_seeds.py --measure loss
python references/shd/probe_seeds.py --measure decay --device cpu
```

Both read the kept weights of every seed (`data/srnn_seed_<n>.pt`) and validation recordings only; the test file is never read. `gradient_probe.py` holds the probes themselves, tested in `tests/test_shd_gradient_probe.py`.

- `--measure loss` writes `results/probes_loss_gradient.json`: for each seed and each full batch of 256 validation recordings, where the norm `g(t)` of the gradient of the training loss with respect to the hidden membrane potentials peaks, where its cross-entropy part ends, from which step the penalties dominate it, and the sparsity of the hidden layer. On the ten seeds (30 batches) the cross-entropy part is exactly zero from two steps before the last maximum of a readout: the loss reads the maximum over time, so the late fall of `g(t)` comes from the loss, not from the backward pass. The slope of `log g(t)` is therefore not used as a sign of a vanishing gradient for this network (`docs/gouvernance/DECISIONS.md`, T022, T026). Exploratory.
- `--measure decay` writes `results/backward_decay.json`: a gradient of one is set on the hidden membrane potentials of one step and followed back over 200 steps, at the steps 500, 1000, 1500 and 2000. The protocol was fixed before any value was read (D036). It never reaches zero. Where the network is active (steps 500 and 1000) the gradient first falls faster than the leak of the membrane alone, for 22 to 44 steps depending on the seed, then much more slowly: after 200 steps 0.11 to 0.28 of it is left, against 0.0067 for the leak. At step 2000, where the network is almost silent, it follows the leak. The curve is not an exponential there, so its single slope (0.24 to 0.26 of the slope of the leak on average at steps 500 and 1000) summarises it poorly: read the curves in the file (T024, T027). Each curve comes with `membrane_path`, what the membrane alone would carry with the same spikes: the measured decay follows it over the first lags (within 10 % at lag 20), then leaves it, and after 200 steps is 28 to 54 times above it at the steps 500 and 1000. The fast start is the membrane path cut by the spikes; the slow tail is not carried by the membrane. This comparison was added after the curves were seen (T028).

The numbers of the two files were computed with torch 2.15.0, the first on a graphics card, the second on the processor; another device can change the last digits.

## Export and render

```bash
python references/shd/export_nir.py --seed 0
python references/shd/make_video.py --seed 0
```

`export_nir.py` writes the network as a NIR graph and, as NIRData, the spikes of the input and hidden populations on 20 test recordings: the first of each class in the order of the file. It reads the graph back and simulates it with a second implementation in NumPy; the script fails if the hidden spikes differ from those of the trained model in more than 0.1 % of the cells.

`make_video.py` reads the two NIR files and renders the video with the common pipeline. Only `video/seed_0/numbers.json` is committed: the rates shown, the audit, and the indicators of the `train` module on the same spikes (under `extra`).

Run on 5 December 2026 for seed 0: 14 of the 20 recordings are classified correctly; the NumPy simulation of the exported graph gives the same hidden spikes in all 5,120,000 cells (`results/export_seed_0.json`). The video has 300 frames (10 s, the first second of sound slowed down 10 times) and its audit passes. On these spikes the hidden units fire between 6 and 94 Hz (median 36 Hz); none is silent. The dead neuron ratio of the `train` module is 0.20, but its default threshold of 1 % of the time steps is 20 Hz at a step of 0.5 ms, so it counts slow units, not dead ones.

No third-party simulator could check the exported graph: Norse 1.1.0 loads it but has no `CubaLI` node and integrates with Euler steps; the importer of snnTorch 1.0.0 stops with `Unknown node type CubaLI`.

The video shows the mean response over the 20 recordings, after training.

## Render the training run

```bash
python references/shd/make_training_video.py --seed 0
```

Reads `results/seed_0.json` and renders the run epoch by epoch (narrative R5): training and validation accuracies, share of hidden units under the threshold of the dead neuron ratio, share of hidden units without a spike, mean rate of the hidden layer. Everything is measured on the 816 validation recordings, except the training accuracy, which is the running accuracy over the batches of an epoch. Only `video/seed_0_training/numbers.json` is committed.

When the run was made with `--probes` (result file with a `probes` entry, `--tag` for a suffixed name), a second row of three panels shows what the probes measured at the current epoch on the first 256 validation recordings: `g(t)` as a share of its maximum over the run, with the last step at which a readout unit reaches its maximum and the first step from which the penalties stay above the cross-entropy part; the share of hidden units that spike at each time step; what is left of a gradient set at step 500 after `d` steps back, next to the leak of the membrane alone. No regime is named and no threshold is drawn (D036, D038). These curves are drawn as recorded and are not recounted by the audit; the decay at steps 1000, 1500 and 2000 is in the `.npz` file and not on the picture. With traces, the label of the kept epoch is written under the axis of the two panels per epoch. The script needs `data/srnn_seed_<n>.nir` for the diagram, written by `export_nir.py` from the kept weights; that file is committed for seeds 0 and 8 only (`data/srnn_seed_0.nir`, `data/srnn_seed_8.nir`, 0.47 MB each, weights included), so these two videos can be rendered from a fresh clone without training; any other seed has to be trained first. In a fresh clone the videos of seed 0 and of seed 8 with probes have the frame hashes written in their committed `numbers.json`, under Python 3.13 as under 3.14 (15 December 2026). The first video (`make_video.py`) also needs `data/srnn_seed_0_test.nir`, which is not committed.

Run on 15 December 2026 for seed 8, retrained with `--probes --tag _probes` (`python references/shd/make_training_video.py --seed 8 --tag _probes`, after `export_nir.py --seed 8` for the diagram): 600 frames, the recount of the series passes. The log of the 200 epochs, the kept epoch (181) and the test accuracy (68.9 %, 1560 of 2264) are identical to `results/seed_8.json`. On the batch of the probes, the maximum of `g(t)` over the run is at epoch 189 and is three times the one of the kept epoch, so `g(t)` stays under a third of the panel at the kept epoch; at most 5.9 % of the hidden units spike at one time step; at the kept epoch 16 % of a gradient set at step 500 is left 200 steps back, where the leak alone leaves 0.7 %. One seed: nothing is said about the others.

Run on 8 December 2026 for seed 0: 600 frames (20 s, three frames per epoch), the recount of the series passes. All hidden units are under 20 Hz at epoch 1 and 37.5 % of them are silent; no unit is silent after epoch 6; the share under 20 Hz falls to 14.8 % at the kept epoch (112) and is 18.0 % at epoch 200. The mean rate of the hidden layer goes from 1.6 Hz to 39.6 Hz at the kept epoch.

Without `--probes`, layer sparsity per time step and the gradient probes are not shown: the run did not record them.

## Render two conditions side by side

```bash
python references/shd/make_conditions_video.py --seed 0
```

Reads the same files as `make_video.py` and renders the 20 exported test recordings as two conditions (narrative R2): the ten English digits (classes 0 to 9) next to the ten German ones (classes 10 to 19), on one clock and one scale. The split is the one of the data set and was written before any rendering was looked at. Each rate is followed by the 95 % Student interval of its mean over the ten digits of the language (9 degrees of freedom): it describes the spread between digits. The speakers are not balanced between the two languages and nothing is tested: the scene is an illustration and no difference between the panels is claimed. Only `video/seed_0_languages/numbers.json` is committed.

Run on 15 December 2026 for seed 0: 300 frames, the recount of the rates passes for each condition. Of these 20 recordings the network classifies 8 English and 6 German digits correctly.

## Cut the recurrence, then restore the mean rate

```bash
python references/shd/perturb_srnn.py --seed 0       # about 2 minutes on a processor; needs both data files
python references/shd/make_rescue_video.py --seed 0
```

Narrative R3 on the trained network. Reference: the network as trained. Perturbation: all recurrent weights set to 0. Rescue: recurrence still cut, input weights multiplied by one gain, the one that gives back the mean hidden rate of the reference (within 0.1 %) on the first validation recording of each class. The protocol was written before any of these simulations was run; no test recording and no accuracy enters the choice of the gain.

Run on 15 December 2026 for seed 0, gain 2.342:

| Whole test file (2,264 recordings) | Mean hidden rate | Accuracy (95 % Wilson interval) |
|---|---|---|
| intact | 40.9 Hz | 69.0 % (67.1 to 70.9) |
| recurrence cut | 14.4 Hz | 7.6 % (6.6 to 8.8) |
| cut, stronger input | 42.2 Hz | 6.6 % (5.6 to 7.7) |

The same protocol on the ten trained networks (`aggregate_rescue.py`; the summary was specified after seed 0 was read and before seeds 1 to 9 were run), gains from 1.92 to 2.34:

| Ten networks | Mean hidden rate (sd) | Mean accuracy (sd) | 95 % Student interval of the mean | Range |
|---|---|---|---|---|
| intact | 36.2 Hz (2.6) | 69.3 % (2.0) | 67.9 to 70.7 % | 66.1 to 72.3 % |
| recurrence cut | 13.5 Hz (1.3) | 9.4 % (2.3) | 7.7 to 11.0 % | 6.5 to 14.5 % |
| cut, stronger input | 35.9 Hz (3.2) | 9.4 % (1.8) | 8.1 to 10.7 % | 6.6 to 13.2 % |

Within a network, the stronger input changes the accuracy of the cut network by +0.0 points on average (95 % interval -0.7 to 0.8; ten networks, no test).

"Rescue" names the manipulation, not its success: the mean rate comes back, the classification does not (chance is 5 %). The rate on the calibration recordings is restored by construction. These networks were trained with their recurrence, and the readout was not retrained: it does not say that a network without recurrence could not learn the task. The picture is an illustration; its three panels show the same 20 recordings, and their intervals describe the spread between digits. The `Output` node of the NIR file, which holds no cells, is left out of the drawing. Only seed 0 is rendered. Committed: `results/rescue_seed_<n>.json`, `results/rescue_summary.json` and `video/seed_0_rescue/numbers.json`.
