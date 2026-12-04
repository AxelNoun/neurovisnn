# Outputs of neurovis3d on seeded inputs

`reference.json` holds what the three indicators of the earlier neurovis3d
project return on inputs drawn with a fixed seed, together with the inputs
themselves. `tests/test_train_indicators.py` checks that the port in
`neurovisnn.modules.train.indicators` returns the same values.

This is a check of the port, not an oracle: it shows that the two codes agree,
not that the definitions are right. The oracles are the hand-built cases at the
top of the same test file.

## How it was built

`make_reference.py`, run on 4 December 2026 against neurovis3d at commit
`8a1048fd6fc2877182785a2de8cbba4ccc61290e` (MIT licence, same author), with
Python 3.13.5, torch 2.15.0 (CPU) and numpy 2.5.4. The versions and the commit
are also written in the file.

    python tests/fixtures/train_reference/make_reference.py <path to neurovis3d>

The data are synthetic: random spike trains and exponential traces with
log-normal noise. Nothing comes from a recording or a trained network.

## Content

- 6 spike trains of 300 steps and 30 units, one sample per frame, with the dead
  neuron ratio at two thresholds, the sparsity trace, its rolling mean and the
  saturation alert at two thresholds;
- 60 traces of gradient norms of 2, 3, 10, 40 and 51 steps, with every field
  neurovis3d returns for them. They cover the three regimes, the forced
  vanishing regime and the band where part of the window is under the floor.

Only one sample per frame is used: with more, neurovis3d merges the samples
with a logical OR and the port, which never merges trials, differs on purpose
(see D026 in `docs/gouvernance/DECISIONS.md`).
