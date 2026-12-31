# Reference networks

This directory holds what is needed to reproduce the reference networks of the project. **Nothing here is part of the installed package**, and some of it is under a different licence from the rest of the repository.

Data and simulation outputs are never committed (see `.gitignore`). Each subdirectory says how to obtain them.

| Directory | Network | Module it exercises | State |
|---|---|---|---|
| `shd/` | recurrent spiking network trained on Spiking Heidelberg Digits | `train` | trained with ten seeds (mean test accuracy 69.3 %, standard deviation 2.0 points, against 71.4 ± 1.9 % in the article; 10 December 2026), exported to NIR, two videos rendered for seed 0. See `shd/README.md` |
| `pd14/` | cortical microcircuit of Potjans and Diesmann (2014) | `circuit` | simulated at full scale in two conditions; three of the four published rates reproduced within 20 %, not L2/3e |
| `order/` | small spiking network of the author that tells which of two events came first, on made-up data | `train` | ten seeds: mean test accuracy 83.5 % for a ceiling of 85 %, criterion set before the training met |

`recordings/` is not a network: it tries the Neo and NWB adapters on three published data sets. See `recordings/README.md`.

`published/` is not a network either: two more published recordings, whose layout differs from those of `recordings/`. See `published/README.md`.

`comparison/` is not a network either: it counts the rates of Figure 4 of the article again with Elephant, and times that rendering. See `comparison/README.md`.

`synaptic_input/` is not a reference network either: it compares the synaptic input that Neurovisnn recomputes with the currents recorded by NEST. Its small file of synthetic currents (130 kB) is committed, because a test reads it.

## Rule

Only public data and public models. Anything received privately stays out of this repository, in any form.
