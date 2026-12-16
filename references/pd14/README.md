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

## Activity

```bash
python references/pd14/draw_activity.py SPONTANEOUS.nwb THALAMIC.nwb
```

Draws the simulated spikes with the `anatomy` layout, in `figures/activity/` (not committed): the thalamic pulse over time (R1), then the same clock beside the spontaneous run (R2). The two files are the full-scale runs, about 180 MB together; they are not in the repository. Only full-scale runs are accepted. Window: 20 ms before the pulse to 60 ms after, bins of 2 ms, slowed 100 times; 20 pulses and 60 spontaneous windows.

- The weight of a projection is the mean absolute weight over all pairs of neurons, connected or not, and the synapses are those of the simulation (0.5 ms, delay 1.5 or 0.8 ms). The beads then show the mean synaptic current of one target neuron, recomputed from the spikes. Three approximations, measured on the spikes of the thalamic run in bins of 2 ms: the spikes are on steps of 1 ms, not 0.1 ms (largest change of a bin 3 % of the peak for the median projection, 5 % at worst; the mean current changes by 1 % at most); the mean delay stands for all delays (2 to 9 % of the peak, depending on the source); every source neuron counts for the same number of synapses (root mean square change of a bin 0.2 % for the median projection, 2.2 % at worst, over wirings drawn at random independently of the rates).
- The 20 pulses fall on one network: the intervals of R2 describe the spread between pulses, not between networks.
- The spontaneous run has no thalamic neuron. Its thalamus is drawn at 0 Hz, its projections as cut, and the footer says so.
- In steps of 1 ms, 22 of the 2,762 thalamic spikes of the window share a step with another spike of the same neuron and are merged (0.8 %). No cortical spike is.

## To do (milestone 4)

- A script that runs the model with NEST for the two conditions and saves spikes, with the versions and the seed.
- The connection probabilities as annotations of the edges, and the synaptic weights: the description of the network holds neither.
- Decide where the simulated spikes are published (a data repository with a DOI, not this repository).
