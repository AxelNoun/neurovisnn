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

## To do (milestone 4)

- A script that runs the model with NEST for the two conditions and saves spikes, with the versions and the seed.
- A description of the network as a `Network` (eight populations, the connection probabilities as annotations).
- The `anatomy` layout, for which this model is the test case.
- Decide where the simulated spikes are published (a data repository with a DOI, not this repository).
