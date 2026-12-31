# Roadmap

Work is organised in milestones. A milestone is finished when its exit criteria are met, not when its date has passed. The working version of this plan, in French, is in [gouvernance/PALIERS.md](gouvernance/PALIERS.md).

## 0. Foundations

Data model, notation, `flow` layout, drawing, video chain, audit, scene file, plug-in mechanism, command line, continuous integration.

Exit criteria:

- [x] a third-party module plugs in without changing the core (tested)
- [x] the demo renders a video whose rates pass the independent recount
- [x] two runs on one machine give identical frames and an identical video file
- [x] tests and demo pass on Windows and macOS in continuous integration (4 December 2026)
- [x] the raster hash printed by `neurovisnn doctor` is compared between Linux and Windows, and the result written down (identical, also on macOS, 4 December 2026)

## 1. NIR and notation

- the three example graphs of the NIR paper (a LIF neuron, a spiking CNN, a spiking RNN) as conformance tests of the adapter: done on 4 December 2026
- nested NIR graphs: done on 4 December 2026
- event-based NIRData: done on 8 December 2026 (events outside the window or sharing a time step are counted and reported; valued events are not read)
- every element of the notation checked against Fig 8 of Senk et al. (2022): done on 4 December 2026
- edge annotations (*p*, *K_in*, ...) drawn on the diagram: done on 8 December 2026 (plain text, concept above the edge and parameterization below)

## 2. First reference network: recurrent network on Spiking Heidelberg Digits

- training script kept outside the package, in `references/shd`: written and run with one seed on 5 December 2026 (test accuracy 69.0 %; the article reports 71.4 ± 1.9 % over 10 runs); the ten seeds were finished on 10 December 2026: mean 69.3 %, standard deviation 2.0 points, inside the range fixed in advance (67.6 to 75.2 %), 2.1 points under the article
- `train` module: the three indicators ported from neurovis3d, each with its oracle: done on 4 December 2026
- first video from real data, with its numbers file: done on 5 December 2026 (mean firing rates on 20 test recordings)
- narrative R5 (over the course of training): done on 8 December 2026 for the accuracies and the dead neuron ratio, with the command `neurovisnn render-training` since 10 December 2026; layer sparsity per time step and the gradient probes can be recorded during training since 11 December 2026 (`train_srnn.py --probes`); they are drawn by `references/shd/make_training_video.py` since 12 December 2026 (three panels per epoch), rendered on the 200 epochs of seed 8 on 15 December 2026; one seed only
- reproduction from a fresh clone, tried on 15 December 2026: installation and tests pass; the training videos of seeds 0 and 8 come out with the frame hashes of the repository, their exported networks being committed since that day; the first video still needs a file that is written after training (6 to 9 hours). Not tried by an outside person yet

## 3. Proposals and questions

- three variants for each rendering, each with what it shows and what it hides: done on 16 December 2026 (`flow`, `motif`, `anatomy`)
- three suggestions per variant, applied as patches to the scene file: applying is done (15 December 2026, `neurovisnn propose --scene ... --apply ... -o ...`, a new file each time); the three variants have three suggestions each
- the five standard questions, asked only when the answer changes the meaning: done on 15 December 2026 (`neurovisnn scene FILE`)
- several conditions side by side (narratives R2 and R3): done on 10 December 2026 on the synthetic demo, and tried with two conditions on the first reference network on 15 December 2026 (English and German digits, an illustration) and with three (recurrence cut, then mean rate restored), with the interval of each mean over trials; no test of a difference between conditions

## 4. Second reference network: cortical microcircuit

- the model of Potjans and Diesmann (2014), simulated outside the package (`references/pd14`): done on 16 December 2026 for both conditions at full scale; the rate of L2/3e is 22 % above the published one, mostly because the article rounds the connection probabilities
- `anatomy` layout: done on 16 December 2026, tried the same day on the simulated activity
- drive of a projection recomputed as a synaptic input: done on 16 December 2026 for exponential synapses that the network declares, checked against NEST (`references/synaptic_input`); the proxy stays for networks that declare none
- narrative R4, one route of the circuit at a time: done on 22 December 2026 for routes named in the scene; tried on the demo and on the simulated microcircuit
- Neo and NWB adapters: written on 15 December 2026, tested on files made with Neo and PyNWB, then on three published data sets on 16 December 2026 (`references/recordings`)

## 5. Public release

- documentation site and gallery: built on 27 December 2026 with Sphinx (`docs/conf.py`); the gallery shows the seven renderings compared across systems (`scripts/make_gallery.py`, [gallery.md](gallery.md)). Online since the repository is public: <https://axelnoun.github.io/neurovisnn/>
- PyPI release: prepared on 27 December 2026 (workflow `release.yml`; the description for PyPI is the README with absolute links); not published, it follows the opening of the repository
- interactive page (same drawing, with a timeline): done on 22 December 2026 for the five narratives (`--page`); one HTML file that holds the SVG frames of the video
- cross-platform reproducibility statement: written on 22 December 2026 ([reproducibility.md](reproducibility.md)); frames and numbers the same on the three systems for every narrative and every layout, compared at every push; the MP4 file is not

## 6. Third reference network and article

- a third reference network: done on 27 December 2026 (`references/order`), a small network of the author on made-up data whose best possible accuracy is known (mean of ten seeds 83.5 %, ceiling 85 %)
- article describing the method and the three use cases: first draft on 28 December 2026, second on 31 December 2026 (`paper/`), neither reviewed nor submitted. The simulated spikes behind its Figures 3 and 4 are public (doi:10.5281/zenodo.25827397)
- last step, once everything else is settled: find why L2/3e responds two to four times too strongly to the thalamic pulse of the cortical microcircuit (`references/pd14`), starting with other draws of the network. Three other networks, 28 December 2026: the excess stays (16.1 extra spikes per 100 neurons, 95 % interval 14.2 to 17.9, against 5.5), so the draw does not explain it. The authors' current public implementation, 29 December 2026: above the figure too (14.8, 7.3 to 22.4), so our script is not the origin. Without the doubled weight from L4e to L2/3e, same day: L2/3e is silent and does not respond, so this hypothesis is discarded; the excess appears between L4e, which follows the figure, and L2/3e. The smaller spread of this weight in the authors' first public code, same day, three networks: still above the figure (14.0, 8.0 to 20.0), discarded too. The cause is still unknown, and the older code that drew the figure was not run; it blocks nothing, and until then Figure 10 is not claimed to be reproduced

## Later

Modules for hardware cost and for comparing one network across platforms; live hooks during training; more simulators.
