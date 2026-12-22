# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [Semantic Versioning](https://semver.org/). Before 1.0, anything may change between minor versions.

## [Unreleased]

### Added

- Narrative R4, one route of the circuit at a time: a scene names its routes (`routes`, chains of populations joined by projections) and `render_all` shows the same recording once per route, with the projections of that route only (`render_routes`, `route_networks` in `neurovisnn.core.pipeline`). Labels and curves are placed once, on the projections of all the routes together (`diagram_svg(only=...)`), so nothing jumps when the route changes. One still per route (`still_route_1.svg`, ...), and `numbers.json` says which frames belong to which route. The footer says that the routes are a choice of the author, and a scene marked as evidence needs `routes_fixed_before_results = true` (D057). `neurovisnn demo --narrative R4`; `references/pd14/draw_activity.py` draws three routes of the microcircuit.
- Synaptic input of a projection (`synaptic_input`, module `circuit`), for exponential synapses declared with the new `Projection.synapse`. It replaces the drive proxy on the pictures and in `numbers.json`, is recomputed by a second method before rendering, uses the new `Recording.spike_phase` (where a spike sits in its time step), and is compared with currents recorded by NEST in `references/synaptic_input` (D054). Networks without declared synapses are drawn as before.
- `references/pd14/draw_activity.py` draws the simulated activity of the cortical microcircuit with the `anatomy` layout, narratives R1 and R2, from the two spike files of the simulation (not committed). `references/pd14/check_wiring.py` compares the synaptic inputs it draws with those of the real wiring, synapse by synapse: 9.7 % of the peak at most in a bin of 2 ms.
- Layout `anatomy`: one frame per declared region, stacked in the order of declaration (`anatomy_layout`, `anatomy_frames` in `neurovisnn.core.layout`), with three suggestions. The frame of a region is a new extension of the notation, in the legend (D049). With two regions or more, the footer says that their order is the one declared, not a measured depth.
- A footer wider than the picture is written on several lines; it was cut at the right edge.
- Adapters for Neo blocks (`recording_from_neo`) and NWB 2 files (`recording_from_nwb`, `trials_column`), on a common function that puts lists of spike times on the time grid and counts what is lost (`recording_from_spike_times`). Experimental (D048).
- `references/recordings`: the Neo and NWB adapters tried on three published data sets, against a second reading that does not use them; no cell differs. Two changes to `recording_from_nwb` came out of it: the population can be read from the electrodes of a unit (`population="electrodes.<column>"`), and an event outside its own trial is refused (D050).
- `recording_from_nwb`: the table of trials can be chosen (`trials_table`), electrodes are read when the file has no `electrodes_index`, and spike times that are not numbers are refused. Windows that meet `/intervals/invalid_times` are refused. The new argument `observed` gives the times when the units were recorded. A file without `obs_intervals` always says which interruptions would not be noticed (`ObservationNotStated`), and `WindowMaybeUnobserved` counts the windows past its first or last spike or, from 10 units on, over a silence too long for its rate (D055).
- `recording_from_neo`: a block without the expected annotation gives one error for all its segments, which says how to add it.
- `references/published`: two more published recordings (DANDI 000207 and the unitary events data of Elephant) read with the adapters and compared with an independent reading; no cell differs.
- `train` module: dead neuron ratio, layer sparsity and temporal gradient signature, ported from neurovis3d as pure NumPy functions (`neurovisnn.modules.train.indicators`). Each has an oracle test; the port is also compared with the outputs of neurovis3d on seeded inputs (`tests/fixtures/train_reference/`). The module moves from `planned` to `experimental`.
- The NIR adapter reads nested graphs: a nested graph is inlined, its nodes are named `<graph>.<node>`, and its own `Input` and `Output` nodes are crossed like wires.
- Conformance tests on the graphs of the NIR article (Pedersen et al. 2024): a single LIF neuron, the spiking convolutional network and both variants of the spiking recurrent network. The four files are in `tests/fixtures/nir_paper/`, copied unmodified from the NIR repository (BSD-3-Clause).

- Reference network 1 (`references/shd`, outside the package): `train_srnn.py` trains the recurrent baseline of Cramer et al. (2022) on Spiking Heidelberg Digits with PyTorch, hyperparameters in `hparams.toml` with their sources; `export_nir.py` writes the network as a NIR graph and its spikes on 20 test recordings as NIRData, and checks the graph with a second simulation in NumPy; `make_video.py` renders the first video from real data. Committed results: `results/seed_0.json`, `results/export_seed_0.json`, `video/seed_0/numbers.json`.
- `render_all` takes `extra_numbers`: values written as given under `extra` in `numbers.json`.
- `train` module, narrative R5: `TrainingLog` holds what was measured at each epoch (`neurovisnn.modules.train.log`); `render_training` draws the run epoch by epoch, with the accuracies, the dead neuron ratio, the share of silent units and the mean rate of a population, after an independent recount (`neurovisnn.modules.train.narrative`). `series_panel` in `core/draw.py` draws curves over a shared axis; `diagram_svg` takes `extra` elements.
- `references/shd/make_training_video.py` renders the training run of a seed; `video/seed_0_training/numbers.json` is committed.
- Command `neurovisnn render-training LOG NETWORK.nir`: renders a training run epoch by epoch (narrative R5) from a log file and a NIR file, with `--accuracy`, `--mark LABEL=EPOCH`, `--still-at-epoch`, `--population`, `--scene` and `--no-video`. The log is a JSON file (`"format": "neurovisnn-training-log"`, version 1) that a training script can write without Neurovisnn; `save_training_log` and `load_training_log` write and read it, and a file that is not valid is refused with the list of what is wrong. On seed 0 of the reference network the command gives the same series as `make_training_video.py`.
- Narratives R2 and R3: `render_all` draws the conditions of a `Design` side by side when the scene says `narrative = "R2"` (two conditions) or `"R3"` (three, read as reference, perturbation, rescue). The scene has a new key, `conditions`, the names in the order of the panels; R3 requires it. All panels share one clock and one scale (`neurovisnn.core.conditions.shared_scale`), each condition is recounted from its own trials before anything is drawn, and `numbers.json` holds the rates, the trials and the number of trials of each condition, and how many trials were left out. `neurovisnn demo --narrative R2` or `R3` renders the toy network under made-up conditions (`demo.demo_conditions`).
- Spread between trials in R2 and R3: every rate on the picture is followed by the half-width of the 95 % Student interval of its mean over the trials of the condition (`neurovisnn.core.stats`, NumPy only). `numbers.json` holds, per condition, population and bin, the sample standard deviation, that half-width and a percentile bootstrap interval (2000 resamples of whole trials, seed 0), with the assumptions of each. A condition with a single trial has no interval and its panel says so.
- `references/shd/gradient_probe.py`: norm of the gradient of the training loss with respect to the hidden membrane potentials at each time step, for one batch, the input of the temporal gradient signature. Tested on a small network on the processor (same forward pass as training, value of the last time step computed by hand). Not called by `train_srnn.py` yet. Tried once on the trained network of seed 0, one batch of 256 validation recordings (T021).
- `sparsity_trace` in the same file: share of silent hidden units at each time step, mean over a batch, the input of the two sparsity indicators. Tested against a spike train worked out by hand and against `layer_sparsity`.
- `backward_decay` and `decay_slope` in the same file: a gradient of one set on the hidden membrane potentials of one time step, followed back in time, and the slope of its logarithm per step, to be read against the leak of the membrane. It does not go through the training loss. Tested against the leak alone, against the linear recursion of a silent recurrent network worked out by hand, and against the cut made by spikes when the reset is detached. Not run on a trained network yet (D036).
- `references/shd/probe_seeds.py` runs the probes on the kept weights of the ten seeds and writes `results/probes_loss_gradient.json` and `results/backward_decay.json`. Validation recordings only. The cross-entropy part of the gradient ends two steps before the last readout maximum on all 30 batches; a gradient set at one step never vanishes within 200 steps, falls faster than the leak of the membrane at first where the network is active, then much more slowly (T024, T026, T027).
- `membrane_path_decay` in `references/shd/gradient_probe.py`: what the backward decay would be along the membrane alone, with the same spikes and a detached reset. `backward_decay.json` now holds it next to each curve. On the ten seeds the measured decay follows it for the first lags, then stays 28 to 54 times above it after 200 steps at the steps 500 and 1000: the slow tail is not carried by the membrane (T028).
- `backward_decay(..., recurrent_gradient=False)`: the same backward pass with no gradient through the recurrent weights, the forward pass unchanged. It gives `membrane_path_decay`, by test on a small network and to 3e-6 on three trained networks (T029).
- `references/shd/train_srnn.py --probes`: after each epoch, on one fixed batch of validation recordings, records the norm of the gradient of the loss at each time step, the sparsity of the hidden layer at each time step, the two marks of D036 and the backward decay, and writes them to `results/seed_<n>_probes.npz`. Off by default. The weights, the optimiser state, the log and the test accuracy of a 2-epoch run are identical, bit for bit, with the script before the change, with the new script and with the new script and the probes; an interrupted run gives the same probes as an uninterrupted one. About 19 s per epoch on top of 115 s. Seed 8 was retrained with it and finished on 13 December 2026: the log of its 200 epochs, the kept epoch (181) and the test accuracy (1560 of 2264) are identical to the run without probes, which was the criterion set in advance (D037, T030). The file of the probes is 2.58 MB.
- `render_training(traces=...)`: a second row of at most three panels shows, for the current epoch, curves given by the caller along another axis (`EpochTrace`: time steps, lags). The curves are drawn as given, values outside `[0, y_max]` are refused and not clipped, and the file of numbers says that they were not recounted. `series_panel` can write the names of its curves without their last value (`show_values=False`) and the labels of its marks under the upper edge (`marks_at_top=True`); its percent ticks no longer round `0.5 %` to `0 %`. Without traces the picture is unchanged: the 600 frames of seed 0 have the same sha256 as before.
- `references/shd/make_training_video.py` draws the probes when the run recorded them: `g(t)` as a share of its maximum over the run with the two marks of D036, the share of hidden units that spike at each time step, and the backward decay at step 500 next to the leak alone. No regime, no threshold. Option `--tag`. Rendered on the 200 epochs of seed 8 on 15 December 2026 (600 frames) and looked at; one seed, nothing is concluded for the others (D038, T030).
- Layout `motif`: one column per local loop, each excitatory population above its inhibitory partners (`motif_groups`, `motif_columns`, `motif_layout` in `neurovisnn.core.layout`); `layout = "motif"` in a scene file. The pairing reads the structure only (D043). It comes with three suggestions, and `neurovisnn propose --apply motif` sets the layout of a scene. The `flow` layout is unchanged.
- A suggestion can be applied: `neurovisnn propose --scene FILE --apply VARIANT.NUMBER -o NEW_FILE` writes a new scene file with the keys of the suggestion set and says what changed (`apply_suggestion`, `find_suggestion` in `neurovisnn.core.propose`; `dump_scene`, `save_scene` in `neurovisnn.core.scene`). The file given is not modified and an existing file is never replaced (D042). `neurovisnn propose` now numbers the suggestions (`suggestion flow.1:` where it wrote `suggestion:`).
- `references/shd/make_conditions_video.py`: narrative R2 on the first reference network, English digits next to German digits, ten test recordings each, one per digit; the split is the one of the data set and was written before any rendering. An illustration: the intervals describe the spread between digits, the speakers are not balanced, nothing is tested (D041).
- `projections_drawn = "within_loops"` in a scene file: the projections between two local loops are not drawn. The footer says how many, `numbers.json` lists them, and the scale of the remaining edges is unchanged (D044). `neurovisnn propose` offers it as suggestion `motif.3`, in place of the return to `flow`, which `--apply flow` does.
- The five standard questions (`neurovisnn.core.questions`): `neurovisnn scene FILE` lists the ones the file leaves open and that change the meaning of the rendering (D045).
- `Design.weight_factors`: what a condition does to the weights of the network. See "Fixed".
- Narrative R3 on the first reference network: `references/shd/perturb_srnn.py` cuts the recurrence of the trained network, then looks for the gain of the input that restores the mean hidden rate on validation recordings; `make_rescue_video.py` renders the three conditions. Seed 0: the rate comes back (40.9, 14.4 and 42.2 Hz on the test file), the accuracy does not (69.0, 7.6 and 6.6 %, chance being 5 %). On the ten seeds the mean accuracies are 69.3, 9.4 and 9.4 % (`aggregate_rescue.py`). The video shows seed 0 only, an illustration (D047).
- `references/pd14`: populations and connection probabilities of the cortical microcircuit, from Table 5 of the article, and a script that draws them.
- `references/pd14`: simulation of the cortical microcircuit with NEST, in its own environment, for spontaneous activity and a brief thalamic stimulation; conversion to NWB, and comparison with the published rates by a criterion written before the first run. The criterion is not met: L2/3e fires 22 % above the published rate (D051). Most of it comes from the rounding of the published connection probabilities: 7 to 8 % with four decimals.
- The rate of a node and its interval are written on two lines when the values of two neighbouring nodes would run into each other. The choice depends on the positions only, so a label does not change shape during a video; the demo and the pictures of the documentation are unchanged.
- `references/shd/data/srnn_seed_0.nir` and `srnn_seed_8.nir` are committed (0.47 MB each): the training videos of these two seeds can be rendered from a fresh clone without training (D040).
- `docs/assets/demo.gif` regenerated: its bytes depend on the versions of the rendering tools, not on the drawing, which is unchanged since 4 December 2026 (T032). The two `numbers.json` of seed 0 regenerated with the `conditions` field of the scene; same frame hashes.
- `references/shd/make_training_video.py` names the missing result or network file and the command that writes it, instead of stopping on a traceback.
- `series_panel`: `marks_below=True` writes the labels of the marks together under the axis instead of inside the panel, and `mark_halo=True` writes them on a halo of the background colour, under the curves. `render_training` uses the first for its two panels per epoch when traces are drawn, because the label of the kept epoch crossed the curves in the smaller panels.
- `references/shd/aggregate_seeds.py` writes `results/summary.json` from the result files of the seeds: accuracy per seed, mean, sample standard deviation, Student and bootstrap 95 % intervals of the mean, difference with the article, and the verdict on the threshold fixed in advance once the ten seeds are there. It refuses result files that do not come from one complete, identical procedure. Standard library only.
- The NIR adapter reads event-based NIRData (`nir.EventData`): `recording_from_nir_data` takes `time_unit_ms` and `event_counts`, and `events_to_grid` puts events on the time grid. Events outside the window and events that share a time step are counted (`EventCount`) and reported by an `EventsNotOnGrid` warning. The data of a nested graph are read under the names `<graph>.<node>`.
- Edge annotations after Senk et al. (2022), Fig 8: `Projection` has `concept` (drawn above the edge) and `parameterization` (drawn below). `annotation_svg` in `core/draw.py` places them; the legend shows an annotated edge. A concept that starts with a symbol of the article must agree with the rule of the projection.

### Changed

- The legend states the colour code (blue excitatory, red inhibitory, grey for the rest); its raster hash printed by `neurovisnn doctor` changes. `docs/notation.md` has the four rules and their sources (D052).
- `render_all` refuses a scene whose narrative it does not draw (R4, R5) instead of rendering R1 under that name. A scene checks its `conditions`.
- `render_all` no longer raises `NotImplementedError` for the narrative R4. The scene written in the provenance of `numbers.json` has two more keys, `routes` and `routes_fixed_before_results`.

- `from_nir` no longer raises `NotImplementedError` on a nested graph. It raises `ValueError` when a nested graph has no `Input` or no `Output` node, or when two nodes get the same name once nested graphs are inlined.
- The legend uses the terms of Senk et al. (2022), Fig 8 (node type, node class, determinism, edge type), shows directionality and lists the annotation symbols. Its raster hash printed by `neurovisnn doctor` changes accordingly.
- `docs/notation.md` has the full table of annotations and the comparison with the article; the warning that the notation was unchecked is removed.
- `recording_from_nir_data` no longer raises `NotImplementedError` on event data; it still does on valued events. It raises `ValueError` when event data come without `time_unit_ms`.
- The legend has an annotated edge and one more line of text: its raster hash printed by `neurovisnn doctor` changes again. Diagrams without annotations are drawn as before (the hash of the demo frames is unchanged).
- `examples/01_build_a_network.py` annotates its random projections with *p* = 0.1.

### Fixed

- A frame showed a value interpolated between two bins, each placed at its start: a response appeared up to one bin before its stimulus, and the rate written on the picture was not in `numbers.json`. A frame now shows the bin that holds its time (D053). Every video and still of narratives R1, R2 and R3 changes; `numbers.json` keeps the same rates.
- Bar of the epochs: time that belongs to no epoch is left empty. A single epoch had the colour of the rest of the bar, so its duration could not be seen.
- The time written above that bar is rounded down: a frame just before a stimulus could name its onset.

- `events_to_grid` refuses event data whose `t_max` is infinite or not a number with a message that says what to set, instead of an error of the integer conversion.

### Verified

- Continuous integration passes on Linux, Windows and macOS (Python 3.11 and 3.13); the legend raster hash and the hash of the demo frames are identical on the three systems.
- The hash of the legend with the colour code is identical on the three systems (16 December 2026, Python 3.11 and 3.13).
- Windows 11, Python 3.11 to 3.14: `scripts\bootstrap.ps1`, the tests and the demo pass; the legend raster hash of `neurovisnn doctor` is the same as on Linux.
- `references/shd/fetch_shd.py` downloads both files and their MD5 sums match; `read_shd` reads recordings of the real test file.
- Reference network 1, seed 0, 200 epochs: test accuracy 69.0 % (1,563 of 2,264, Wilson 95 % interval 67.1 to 70.9 %), against 71.4 ± 1.9 % over 10 runs in the article. The same count is obtained on the processor and on the graphics card. The exported NIR graph, simulated in NumPy, gives the hidden spikes of the trained model in every cell.

- Reference network 1, ten seeds (0 to 9), 200 epochs each: mean test accuracy of the ten seeds 69.3 % (standard deviation 2.0 points, 95 % interval of the mean 67.9 to 70.7 %), against 71.4 ± 1.9 % over 10 runs in Cramer et al. (2022); individual values from 66.1 to 72.3 %. The mean is inside the range fixed before training, 71.4 ± 3.8 % (`results/summary.json`, `results/seed_<n>.json`).

### Fixed

- Narratives R2 and R3: every panel used the weights of the intact network, so a projection weakened or cut in one condition was drawn as if it were not. This concerned the demo (`--narrative R2` and `R3`): the rates were right, the width of the edges whose weight changed was not. Conditions now declare their changes in `Design.weight_factors` (D046). The R2 rendering on the reference network changes no weight and is not affected.

### Known limits

- Narratives R2 and R3: the intervals drawn next to the rates are computed bin by bin and panel by panel. They are not corrected for the number of bins and they are not a test of a difference between two conditions. The Student interval assumes roughly normal rates across trials, which is approximate for small spike counts; the bootstrap interval given as a check is too narrow with few trials. Three panels leave 640 pixels to each network: beyond a few populations the labels and the edges become cramped.
- Reference network 1: the mean of the ten seeds is 2.1 points under the article and the article's mean is outside the 95 % interval of our mean; the cause was not looked for, because the threshold fixed in advance is met. Four of the ten runs were interrupted and continued from their last finished epoch; that a continued run equals an uninterrupted one was checked on two epochs and on one machine only.
- Edge annotations are plain text: the bundled font has no overline and no strike-out, so a constant parameter and a prohibited constraint are not typeset as in Senk et al. (2022). The width of a text is estimated from its number of characters. The NIR adapter writes no annotation.
- Event-based NIRData were tested on data built in the tests and written by `nir` itself, not on a file exported by another tool.
- The NIR export of reference network 1 was not checked by a third-party simulator: Norse 1.1.0 and snnTorch 1.0.0 do not import `CubaLI`.
- The first video shows mean firing rates over 20 test recordings; the indicators of the `train` module are in its numbers file, not drawn.
- Narrative R5 computes the dead neuron ratio only. Layer sparsity per time step and the gradient probes are drawn when the caller passes them (`train_srnn.py --probes`, then `make_training_video.py`); they are not recounted by the audit, and this was rendered for one seed only (seed 8).
- The default threshold of the dead neuron ratio (1 % of the time steps) depends on the time step: 20 Hz at 0.5 ms.

- `train` module: the sliding-window dead neuron ratio and the alerts over several epochs of neurovis3d are not ported.
- `train` module: trials are never merged, whereas neurovis3d merges the samples of a batch with a logical OR; the two agree only with one sample per batch.
- The nested versions of the recurrent graphs published in `paper/03_rnn/extras/` of the NIR repository cannot be read by `nir` 1.0.8 (an inner edge names a node that does not exist); nested graphs are tested on a graph built from the flat file.
- 297 of the 10,420 Spiking Heidelberg Digits recordings have spikes after 1 s, which the default window of `read_shd` drops.

## [0.0.1] - 2026-12-03

First skeleton (milestone 0, foundations).

### Added

- Data model: `Network`, `Population`, `Projection`, `Recording`, `Design`, `Epoch`, with validation that lists every problem at once.
- Notation after Senk et al. (2022), with two extensions (modulatory projection, activity), and a generated legend.
- `flow` layout: longest-path layering, populations in a loop share a column.
- Diagram drawing as SVG: static, or with activity at one instant.
- Timeline and frame states from a virtual clock.
- Rendering chain without a browser: resvg for PNG frames, ffmpeg for H.264 video.
- Audit: firing rates recounted from spikes by an independent path; nothing is rendered when it fails.
- Scene file (TOML) and the rule separating illustration from evidence.
- Module contract and discovery through entry points; modules `circuit` (experimental) and `train` (planned).
- NIR adapter (flat graphs, time-gridded spikes) and a reader for Spiking Heidelberg Digits files, both experimental.
- Command line: `modules`, `legend`, `inspect`, `propose`, `scene`, `demo`, `doctor`.
- Synthetic demo, examples, tests, continuous integration for Linux and Windows.

### Known limits

- Not yet run on Windows or macOS.
- The `train` indicators are not ported; the drive of a projection is a proxy.
- Only one layout; no crossing reduction; no side-by-side conditions.
