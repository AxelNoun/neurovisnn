# Reference network 2: cortical microcircuit

**Model.** Potjans TC, Diesmann M (2014). The cell-type specific cortical microcircuit: relating structure and activity in a full-scale spiking network model. Cerebral Cortex 24(3): 785-806. [doi:10.1093/cercor/bhs358](https://doi.org/10.1093/cercor/bhs358).

About 77,000 neurons in eight populations (an excitatory and an inhibitory one in each of four cortical layers) and about 0.3 billion synapses, under one square millimetre of cortical surface. The model has become a common benchmark: Plesser et al. (2025), [doi:10.1093/cercor/bhaf295](https://doi.org/10.1093/cercor/bhaf295), discuss how widely it has been reused.

Two conditions make it a good test of the `circuit` module: spontaneous activity, and a brief thalamic stimulation.

## Licence: read this first

The reference implementation is published separately. Its PyNEST code is under **GPL-2.0-or-later** and the rest of that repository under **CC BY-NC-SA 4.0**. NEST itself is GPL-2.0-or-later.

Consequences:

- anything copied or adapted from that code lives **here**, keeps its licence and carries a `LICENSE` file of its own;
- nothing from it is imported by the `neurovisnn` package, which stays MIT;
- the simulation writes spikes to files; the package reads the files.

## Structure

```bash
python references/pd14/draw_structure.py
```

`connectivity.toml` holds the population sizes and the connection probabilities of Table 5 of the article, read in its PubMed Central version (PMC3920768) and not in the simulation code. The script draws them with the `motif` layout, one column per layer, and with the `anatomy` layout, one frame per layer, in `figures/` (not committed). A projection exists when its probability is not zero, however small: 55 between the eight populations and 4 from the thalamus. Drawn in full the picture is unreadable; with `projections_drawn = "within_loops"` 20 projections are drawn and the footer says that 39 are not. No activity is shown and every edge has the same width.

## Simulation

NEST does not run on Windows itself; on Windows, use WSL2. NEST has its own environment, apart from the one of `neurovisnn`:

```bash
# Linux or WSL2, Python 3.12
python3 -m venv .venv-nest
.venv-nest/bin/pip install -r references/pd14/requirements-nest.txt
.venv-nest/bin/python references/pd14/simulate.py spontaneous
.venv-nest/bin/python references/pd14/simulate.py thalamic
```

```bash
# The environment of neurovisnn, with the extras "formats" and "nir", any system
python references/pd14/to_nwb.py references/pd14/data/spontaneous_scale1_seed1.npz references/pd14/data/thalamic_scale1_seed1.npz
python references/pd14/compare.py references/pd14/data/spontaneous_scale1_seed1.nwb references/pd14/data/thalamic_scale1_seed1.nwb --output references/pd14/results/comparison_seed1.json
```

The scripts are written from the text of the article; nothing is copied or adapted from the published code, so they are under the MIT licence of this repository. `simulate.py` stops before the build when the free memory is too low: full scale needs about 10.5 GB, thanks to the compact synapse type of NEST (`static_synapse_hpc`, 28 bytes per synapse measured against 44 for `static_synapse`). The spikes go to `data/`, which is not committed.

`--scale 0.1` runs a reduced network to try the scripts. Its rates are **not comparable** with the article: the recurrent input is not restored, and they come out several times too high. No published value is printed next to them.

`simulation.toml` holds the parameters, each with its source. Those marked `CHOICE` are ours: the article does not give them. In the thalamic condition one network receives 20 pulses, where the article averages 100 networks.

### Criterion

The criterion below was written on 16 December 2026, before any simulation. It applies at full scale only, to the spontaneous condition, over 60 s and all the neurons of each population.

| Population | Mean rate in the article (Table 6, "Reference"), Hz |
|---|---|
| L2/3e | 0.86 |
| L4e | 4.45 |
| L5e | 7.59 |
| L6e | 1.09 |

1. Each of these four rates is within 20 % of the published value. The 20 % is a judgement: the article does not give the variability between instantiations of the reference network.
2. In every layer the inhibitory population fires more than the excitatory one, and L5e fires most among the excitatory populations. The article gives the inhibitory rates in Figure 6B only, without numbers, so they are reported but not compared.
3. The mean coefficient of variation of the interspike intervals is above 0.8.

A criterion that fails is reported as such; neither the parameters nor the threshold are changed to meet it. The thalamic condition is described, not tested: the article gives its responses in Figure 10 only.

### Result

Full scale, seed 1, NEST 3.10.0: 77,169 neurons, 299,681,554 recurrent synapses. Numbers in `results/comparison_seed1.json`, written by `compare.py`.

**The criterion is not met: L2/3e fires 22 % above the published rate, outside the 20 % tolerance.** Everything else in it holds.

| Population | Simulated, Hz | Article, Hz | Difference | Mean CV |
|---|---|---|---|---|
| L2/3e | 1.052 | 0.86 | **+22.3 %** | 0.941 |
| L2/3i | 3.146 | 2.89 (figure) | +8.9 % | 0.915 |
| L4e | 4.470 | 4.45 | +0.5 % | 0.891 |
| L4i | 5.946 | 5.80 (figure) | +2.6 % | 0.874 |
| L5e | 7.866 | 7.59 | +3.6 % | 0.837 |
| L5i | 8.790 | 8.61 (figure) | +2.1 % | 0.803 |
| L6e | 1.087 | 1.09 | -0.3 % | 0.932 |
| L6i | 7.876 | 7.73 (figure) | +1.9 % | 0.815 |

The article gives the inhibitory rates in Figure 6B only. `read_figure_6b.py` reads the stars that mark the means, which are vector drawings in the PDF; scaled on the four rates of Table 6, it finds these four again within 0.0012 Hz. The inhibitory rates were read after the simulation and are not part of the criterion.

The rate of L2/3e is steady over the 60 s, and the draw of the network does not explain the difference: two other seeds, 10 s each, give 1.065 and 1.063 Hz (`results/other_seeds_10s.json`).

**Most of the difference comes from the rounding of Table 5.** The article prints the connection probabilities with three decimals. Table 3 of [arXiv:2405.02019](https://arxiv.org/abs/2405.02019) gives them with four (`connectivity_4_decimals.toml`): L2/3e receives 0.0437 from L4e, not 0.044, and 0.0076 from L6e, not 0.008. The inhibitory delay was tested too: van Albada et al. (2018), [doi:10.3389/fnins.2018.00291](https://doi.org/10.3389/fnins.2018.00291), give 0.75 +/- 0.375 ms where Table 5 has 0.8 +/- 0.4 ms.

| 10 s at full scale, seeds 1 and 2 | L2/3e, Hz | L2/3i, Hz |
|---|---|---|
| Table 5 of the article | 1.054, 1.065 | 3.149, 3.146 |
| four decimals | 0.923, 0.930 | 3.002, 3.009 |
| delay of 0.75 ms | 1.035, 1.063 | 3.124, 3.143 |
| both | 0.910, 0.916 | 2.999, 2.994 |
| article | 0.86 | 2.89 |

With four decimals L2/3e is 7 to 8 % above the article, and the delay changes it by 2 % at most. These runs were decided after the result was seen: they explain it and do not replace it. The criterion is not applied to them (their CVs are not comparable with those of 60 s, since fewer neurons fire the 10 spikes required), and `connectivity.toml` keeps the values of the article. Numbers in `results/sensitivity_10s.json`, except the first one, counted on the first 10 s of the 60 s run. To repeat them:

```bash
python references/pd14/simulate.py spontaneous --duration-ms 10000 --seed 2 --output references/pd14/data/seeds --connectivity references/pd14/connectivity_4_decimals.toml
python references/pd14/simulate.py spontaneous --duration-ms 10000 --seed 2 --output references/pd14/data/seeds --inhibitory-delay-ms 0.75 0.375
```

**With the parameters of the authors' own implementation, we find the rates of the authors' own implementation.** The documentation of NEST 3.8 (pages ["PyNEST Microcircuit: Network Parameters"](https://nest-simulator.readthedocs.io/en/v3.8/auto_examples/Potjans_2014/network_params.html) and "PyNEST Microcircuit: Network") prints its parameters and the rates of one run of it, 0.903 Hz for L2/3e. `authors_parameters.toml` holds the values that differ from ours; only values were taken, no code. Numbers in `results/authors_comparison.json`.

| Four decimals and `authors_parameters.toml` | Ours, 60 s, seed 1, Hz | Authors' implementation, Hz | Article, Hz |
|---|---|---|---|
| L2/3e | 0.903 | 0.903 | 0.86 |
| L2/3i | 2.965 | 2.965 | 2.89 (figure) |
| L4e | 4.386 | 4.414 | 4.45 |
| L4i | 5.871 | 5.876 | 5.80 (figure) |
| L5e | 7.556 | 7.569 | 7.59 |
| L5i | 8.635 | 8.633 | 8.61 (figure) |
| L6e | 1.112 | 1.105 | 1.09 |
| L6i | 7.825 | 7.829 | 7.73 (figure) |

The largest difference to the authors' implementation is 0.6 % over 60 s. That L2/3e agrees to the third decimal is partly luck: seed 2, over 10 s, gives 0.881 Hz.

The 5 % left between this run and the article for L2/3e are what drawing 1000 neurons can give. The rates of the article are means over 1000 neurons per population; from the spread between our neurons, their standard error is 0.027 Hz for L2/3e. The article is 1.6 standard errors below the authors' implementation for L2/3e and at most 1.3 for the other populations. This is compatible with chance; it does not prove that nothing else differs.

Two choices of `simulation.toml` were checked against the same source:

- **Initial potential.** The authors' setting "original" is a normal law, -58 +/- 10 mV, where ours is uniform between reset and threshold. On top of the four decimals and the delay of 0.75 ms, it gives 0.908 and 0.928 Hz for L2/3e (seeds 1 and 2, 10 s) against 0.910 and 0.916: no effect larger than the change from one seed to another.
- **Background weights.** They are all equal in the authors' implementation, as in ours.

The article and its supplement, read in the preprint [arXiv:1106.5678](https://arxiv.org/abs/1106.5678), give neither value.

These runs too were decided after the result. The one of 60 s meets the three points of the criterion (`results/comparison_authors_parameters_seed1.json`), but it does not replace the main run, whose verdict stands. To repeat them:

```bash
python references/pd14/simulate.py spontaneous --output references/pd14/data/seeds --connectivity references/pd14/connectivity_4_decimals.toml --changes references/pd14/authors_parameters.toml
python references/pd14/simulate.py spontaneous --duration-ms 10000 --seed 2 --output references/pd14/data/seeds --connectivity references/pd14/connectivity_4_decimals.toml --changes references/pd14/initial_potential.toml --inhibitory-delay-ms 0.75 0.375
python references/pd14/compare_authors.py RUN_60_S.npz OTHER_RUN.npz --output references/pd14/results/authors_comparison.json
```

**Against the reference data of the authors' current implementation, four populations differ by far more than the spread between networks.** The authors publish ten realizations of 10 s of their current PyNEST implementation ([github.com/INM-6/microcircuit-PD14-model](https://github.com/INM-6/microcircuit-PD14-model)), simulated with NEST 3.8.0, with population-specific initial potentials (`V0_type = "optimized"`) and DC background: [doi:10.5281/zenodo.18957278](https://doi.org/10.5281/zenodo.18957278), archive `data_T10s.tgz`, CC BY 4.0. `compare_inm6_reference.py` recounts the rates from their spike files, over the window of their own analysis, and stops if the recount differs from their `rates.json`; it does not. Numbers in `results/inm6_reference_comparison.json`.

| | Ours, 60 s, Hz | Documented, Hz | Ten realizations, mean +/- sd, Hz | Ours - mean, in sd |
|---|---|---|---|---|
| L2/3e | 0.903 | 0.903 | 0.926 +/- 0.026 | -0.9 |
| L2/3i | 2.965 | 2.965 | 2.973 +/- 0.018 | -0.4 |
| L4e | 4.386 | 4.414 | 4.180 +/- 0.014 | +15.0 |
| L4i | 5.871 | 5.876 | 5.700 +/- 0.007 | +23.2 |
| L5e | 7.556 | 7.569 | 8.043 +/- 0.131 | -3.7 |
| L5i | 8.635 | 8.633 | 8.463 +/- 0.015 | +11.4 |
| L6e | 1.112 | 1.105 | 1.103 +/- 0.024 | +0.4 |
| L6i | 7.825 | 7.829 | 7.656 +/- 0.013 | +13.3 |

The rates documented for NEST 3.8 differ from these reference data by as much as ours do: the gap is between two outputs of the authors' own code before it is between theirs and ours.

**The cause is the background input.** The reference data replace the Poisson background of the article (one independent train per neuron, `[background]` of `simulation.toml`) by a constant current of the same mean (`bg_input_type = "dc"`, the default of the current implementation). Three runs of the authors' current implementation (commit `b0e24c99`, 21 December 2026) with NEST 3.10.0, seed 123450, 10 s, settings in `inm6/`, numbers in `results/inm6_runs.json`:

| Background, initial potential | L2/3e | L2/3i | L4e | L4i | L5e | L5i | L6e | L6i |
|---|---|---|---|---|---|---|---|---|
| DC, original | 0.944 | 2.983 | 4.182 | 5.700 | 8.011 | 8.482 | 1.089 | 7.657 |
| DC, optimized | 0.948 | 2.983 | 4.172 | 5.695 | 7.927 | 8.470 | 1.077 | 7.647 |
| Poisson, optimized | 0.906 | 2.974 | 4.389 | 5.868 | 7.586 | 8.640 | 1.099 | 7.833 |
| Ours, 60 s (Poisson) | 0.903 | 2.965 | 4.386 | 5.871 | 7.556 | 8.635 | 1.112 | 7.825 |

With DC background, their code under NEST 3.10 gives their reference data whatever the initial potential (L4e 4.18 Hz against 4.180 +/- 0.014); with Poisson background, it gives our rates and the documented ones (L4e 4.389 against 4.386 and 4.414). Neither the version of NEST nor the initial potential matters at this precision. One network per setting; the gaps it settles are 11 to 23 standard deviations between networks. These runs too were decided after the result: they are exploratory.

To repeat the comparison, after downloading and extracting the archive, and the three runs, in the environment of the authors' implementation (Linux or WSL2, 9.9 GB of memory measured and 13 to 29 minutes each on a 12-thread laptop):

```bash
python references/pd14/compare_inm6_reference.py references/pd14/data/inm6_reference_T10s/data_T10s --output references/pd14/results/inm6_reference_comparison.json
microcircuit --params references/pd14/inm6/dc_original.yaml run
microcircuit --params references/pd14/inm6/dc_optimized.yaml run
microcircuit --params references/pd14/inm6/poisson_optimized.yaml run
python references/pd14/inm6_run_rates.py references/pd14/data/inm6_runs/dc_original references/pd14/data/inm6_runs/dc_optimized references/pd14/data/inm6_runs/poisson_optimized --output references/pd14/results/inm6_runs.json
```

Thalamic condition at 15 Hz, the rate of Table 5, described only, in bins of 2 ms over 20 pulses: L4e rises from 4.5 to 7.0 Hz 4 to 6 ms after the onset of the pulse, then L2/3e from 1.0 to 2.7 Hz and L5e from 7.9 to 16.9 Hz between 6 and 8 ms. The rates of L4e, L2/3e and L5e then fall below their level before the pulse. L6e hardly responds (1.1 to 1.5 Hz).

**This response is far weaker than the one of Figure 10, and the rate of Table 5 is the likely reason.** The first public code of the authors (NEST 2.4.0, June 2014) uses 120 Hz for the thalamic neurons and says that this rate, not the one of the text, gives the results shown in the article. Two runs at 120 Hz were decided after this was seen: one with nothing else changed (`thalamic_120_hz.toml`), one with the four decimals and `authors_parameters.toml` as well. `compare_figure_10.py` reads the vector drawings of the figure and counts our spikes in the same way; numbers in `results/figure_10.json`. The rates of both runs, counted twice by `compare.py`, are in `results/comparison_thalamic_120_hz_seed1.json`.

| Extra spikes per 100 neurons in the 20 ms after the onset | Figure 10B | 15 Hz | 120 Hz | 120 Hz, authors' parameters |
|---|---|---|---|---|
| L2/3e | 5.5 | 0.2 +/- 0.8 | 22.7 +/- 8.8 | 12.8 +/- 4.7 |
| L4e | 5.8 | 0.7 +/- 1.7 | 5.8 +/- 1.0 | 6.1 +/- 1.2 |
| L5e | 41.0 | 1.8 +/- 2.9 | 56.8 +/- 11.0 | 59.4 +/- 12.1 |
| L6e | 2.1 | -0.1 +/- 0.4 | 2.7 +/- 0.7 | 2.2 +/- 0.5 |

The +/- is half of the 95 % interval (Student, 20 pulses of one network): it does not cover the spread between networks, over which the article averages (100).

- At 120 Hz, L4e and L6e agree with the figure. L5e is about 40 % above it.
- **L2/3e stays too strong: about four times the figure, more than twice with the authors' parameters. We do not know why.** The intervals of the two runs overlap, so the effect of these parameters is not established. The inhibitory populations are too strong too, 1.4 to 3.3 times the figure.
- **The draw of the network does not explain it.** Three other networks (seeds 2, 3 and 4, authors' parameters, 120 Hz) give 16.7, 15.3 and 16.2 for L2/3e: mean 16.1, 95 % Student interval between networks 14.2 to 17.9 (n = 3), about three times the 5.5 of the figure. The rule was written before these runs: seed 1 raised the question, so it is left out of the answer. Described only: L5e 67.5 [64.0, 71.1] is above the figure too, L4e 5.1 [4.7, 5.4] slightly below, L6e 1.9 [1.4, 2.4] agrees. Numbers in `results/figure_10_networks.json` and `results/thalamic_networks.json`.
- **Our script is not the origin of the excess.** The authors' current public implementation (commit `b0e24c99`), with the same parameters, the same pulses and the same version of NEST, gives 17.7, 15.2 and 11.6 for L2/3e (seeds 2, 3 and 4): mean 14.8, 95 % Student interval between networks 7.3 to 22.4 (n = 3), above the 5.5 of the figure. The rule was written before these runs. The same seed does not give the same network in the two scripts. Their implementation minus ours: -1.2 [-9.0, 6.5] (Welch), so no difference is shown, but a large one is not excluded. Described only: L5e 58.4 [40.4, 76.4] includes the 41.0 of the figure, so its excess is not confirmed by their implementation; L4e 5.5 [4.7, 6.3] and L6e 2.0 [1.4, 2.7] agree. Both sets of spikes are counted by `compare_figure_10.py`. The code that drew the figure is older and was not run. Numbers in `results/figure_10_inm6.json` and `results/inm6_thalamic.json`.
- **An undoubled weight from L4e to L2/3e does not explain it.** The article doubles this weight without saying so for each figure. On seed 1, without the doubling, L2/3e is silent before the pulse (0.0003 Hz) and does not respond (0.00 extra spikes per 100 neurons). The gap to the figure, a mean over the eight populations whose rule was written before the runs, goes from 0.458 to 1.648: the hypothesis is discarded. A pulse at 60 Hz, a sensitivity test, gives 0.824; L2/3e responds about twice as much as L4e at both rates, against 0.94 times in the figure. One network per variant.
- **The excess appears between L4e and L2/3e** (exploratory). With the figure moved 1 ms earlier, a shift deduced from L4e, six networks (three per script) give for L4e 6.46 extra spikes per 100 neurons up to 5 ms and 8.30 up to 10 ms, against 6.37 and 8.38 in the figure; for L2/3e 1.18 and 16.1, against 0.18 and 5.8. Numbers in `results/thalamic_cause.json`.
- **The spread of that weight in the first public code does not explain it.** That code draws the doubled weight with a standard deviation of 8.8 pA, where `authors_parameters.toml` has 17.6 pA. With 8.8 pA, seeds 2, 3 and 4 give 16.8, 13.1 and 12.2 for L2/3e: mean 14.0, 95 % Student interval between networks 8.0 to 20.0 (n = 3), above the 5.5 of the figure. The gap over the eight populations decreases for each seed (0.640, 0.513 and 0.456 against 0.657, 0.612 and 0.622), but the rule, written before the runs, asks for both: the setting is discarded. Minus the reference: -2.0 [-8.3, 4.2] (Welch), so an effect is neither shown nor excluded. The cause remains unknown. Numbers in `results/figure_10_sd_2014.json` and `results/thalamic_sd_2014.json`.
- The gain of the rate during the pulse (Figure 10F) is closer: 23.1 and 15.0 for L2/3e, 18.1 in the figure.
- Our excitatory responses peak 0.5 to 2.5 ms before those of the figure.

No parameter was tuned to come closer to the figure. `simulation.toml` keeps the 15 Hz of the article, and the section "Activity" draws the run at 15 Hz. To repeat the comparison (`pip install pypdfium2`, and the PDF of the article):

```bash
python references/pd14/simulate.py thalamic --changes references/pd14/thalamic_120_hz.toml
python references/pd14/simulate.py thalamic --connectivity references/pd14/connectivity_4_decimals.toml --changes references/pd14/authors_parameters.toml references/pd14/thalamic_120_hz.toml
python references/pd14/compare_figure_10.py ARTICLE.pdf THALAMIC.npz [OTHER.npz ...] --output references/pd14/results/figure_10.json
# The three other networks: the second line above with --seed 2, 3 and 4, then the four runs together
python references/pd14/compare_figure_10.py ARTICLE.pdf SEED_1.npz SEED_2.npz SEED_3.npz SEED_4.npz --output references/pd14/results/figure_10_networks.json
python references/pd14/thalamic_networks.py references/pd14/results/figure_10_networks.json --output references/pd14/results/thalamic_networks.json
# The authors' implementation, in its own environment, with --seed 2, 3 and 4; then the three runs together
python references/pd14/inm6_thalamic.py --seed 2
python references/pd14/compare_figure_10.py ARTICLE.pdf references/pd14/data/inm6_thalamic_120_hz_seed2.npz references/pd14/data/inm6_thalamic_120_hz_seed3.npz references/pd14/data/inm6_thalamic_120_hz_seed4.npz --output references/pd14/results/figure_10_inm6.json
python references/pd14/inm6_thalamic_compare.py references/pd14/results/figure_10_networks.json references/pd14/results/figure_10_inm6.json --output references/pd14/results/inm6_thalamic.json
# The two variants of seed 1, then all the runs at 120 Hz with the authors' parameters
python references/pd14/simulate.py thalamic --connectivity references/pd14/connectivity_4_decimals.toml --changes references/pd14/authors_parameters.toml references/pd14/thalamic_120_hz.toml references/pd14/l4e_to_l23e_not_doubled.toml
python references/pd14/simulate.py thalamic --connectivity references/pd14/connectivity_4_decimals.toml --changes references/pd14/authors_parameters.toml references/pd14/thalamic_60_hz.toml
python references/pd14/thalamic_cause.py ARTICLE.pdf SEED_1.npz --variants NOT_DOUBLED.npz 60_HZ.npz --networks SEED_2.npz SEED_3.npz SEED_4.npz references/pd14/data/inm6_thalamic_120_hz_seed2.npz references/pd14/data/inm6_thalamic_120_hz_seed3.npz references/pd14/data/inm6_thalamic_120_hz_seed4.npz --output references/pd14/results/thalamic_cause.json
# The spread of the first public code, with --seed 2, 3 and 4; then the three runs together
python references/pd14/simulate.py thalamic --seed 2 --connectivity references/pd14/connectivity_4_decimals.toml --changes references/pd14/authors_parameters.toml references/pd14/thalamic_120_hz.toml references/pd14/l4e_to_l23e_sd_2014.toml
python references/pd14/compare_figure_10.py ARTICLE.pdf SD_2014_SEED_2.npz SD_2014_SEED_3.npz SD_2014_SEED_4.npz --output references/pd14/results/figure_10_sd_2014.json
python references/pd14/thalamic_sd_2014.py references/pd14/results/figure_10_networks.json references/pd14/results/figure_10_sd_2014.json --output references/pd14/results/thalamic_sd_2014.json
```

On a 6-core laptop with other programs running, the spontaneous run took 84 minutes and the thalamic one 30.

## Activity

```bash
python references/pd14/draw_activity.py SPONTANEOUS.nwb THALAMIC.nwb
```

Draws the simulated spikes with the `anatomy` layout, in `figures/activity/` (not committed): the thalamic pulse over time (R1), the same clock beside the spontaneous run (R2), and the pulse again, one route at a time (R4). R1 draws the projections between layers as named entries (short lines with the name of their source): the 12 with a probability above 0.04, the threshold of Fig. 1 of the article, and the 4 of the thalamus; the 27 others are counted in the footer. R2 draws the loops of the layers only, and R4 the projections of its routes. The two files are the full-scale runs of the section above, written by `to_nwb.py`, about 180 MB together; they are not in the repository. Only full-scale runs are accepted. Window: 20 ms before the pulse to 60 ms after, bins of 2 ms, slowed 100 times; 20 pulses and 60 spontaneous windows.

- The weight of a projection is the mean absolute weight over all pairs of neurons, connected or not, and the synapses are those of the simulation (0.5 ms, delay 1.5 or 0.8 ms). The beads then show the mean synaptic current of one target neuron, recomputed from the spikes. Three approximations, measured on the spikes of the thalamic run in bins of 2 ms: the spikes are on steps of 1 ms, not 0.1 ms (largest change of a bin 3 % of the peak for the median projection, 5 % at worst; the mean current changes by 1 % at most); the mean delay stands for all delays; every source neuron counts for the same output. The last two were measured on the 302,777,793 synapses of the simulated network, each with its own weight and delay (`check_wiring.py`, `results/wiring_seed1.json`): together they change a bin by 4.6 % of the peak at most for the median projection and 9.7 % for the worst, and the mean current by 0.8 % at most. The delays make most of it: the equal outputs alone change a bin by 0.3 % (median) and 2.9 % (worst). No tie was found between the rate of a neuron in the window and the strength of its output (59 correlations, 0.048 at most in absolute value). One network was read.
- The 20 pulses fall on one network: the intervals of R2 describe the spread between pulses, not between networks.
- The three routes of R4 are our choice among the chains of projections of Table 5, written after R1 had been seen: an illustration. Nothing measures that the activity follows them. On the third route the label of L4e is written over the start of the two projections it shows.
- The spontaneous run has no thalamic neuron. Its thalamus is drawn at 0 Hz, its projections as cut, and the footer says so.
- In steps of 1 ms, 22 of the 2,762 thalamic spikes of the window share a step with another spike of the same neuron and are merged (0.8 %). No cortical spike is.

## To do (milestone 4)

- The connection probabilities as annotations of the edges, and the synaptic weights: the description of the network holds neither.
- Deposit of the simulated spikes: done on 31 December 2026, under CC BY 4.0, [doi:10.5281/zenodo.25827397](https://doi.org/10.5281/zenodo.25827397) (D056). It holds the two full-scale NWB files of seed 1, from which `draw_activity.py` draws Figure 4 of the article again, and the files of Figure 3.
