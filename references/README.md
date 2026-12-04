# Reference networks

This directory holds what is needed to reproduce the reference networks of the project. **Nothing here is part of the installed package**, and some of it is under a different licence from the rest of the repository.

Data and simulation outputs are never committed (see `.gitignore`). Each subdirectory says how to obtain them.

| Directory | Network | Module it exercises | State |
|---|---|---|---|
| `shd/` | recurrent spiking network trained on Spiking Heidelberg Digits | `train` | download script run once (4 December 2026); training script to write (milestone 2) |
| `pd14/` | cortical microcircuit of Potjans and Diesmann (2014) | `circuit` | notes only (milestone 4) |

A third reference network is planned for milestone 6.

## Rule

Only public data and public models. Anything received privately stays out of this repository, in any form.
