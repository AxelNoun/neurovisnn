# Graphs of the NIR article

The NIR graphs evaluated in Pedersen et al. (2024), "Neuromorphic intermediate
representation: a unified instruction set for interoperable brain-inspired
computing", Nat Commun 15, 8122, doi:10.1038/s41467-024-52259-9.

They are used by `tests/test_nir_conformance.py` and are not part of the
installed package.

## Source

Repository `neuromorphs/NIR` on GitHub, directory `paper/`, copied unmodified on
4 December 2026 from commit `99b89dfe914bb773b9ca7ae695f1e28d7bf8539a`.

| File here | Path in the repository | Bytes | SHA-256 |
|---|---|---|---|
| `lif_norse.nir` | `paper/01_lif/lif_norse.nir` | 17584 | `0dd9143ef624892d4a6461f474d93653a337b3490a62e23ec9ec5d18fde9b7b6` |
| `cnn_sinabs.nir` | `paper/02_cnn/cnn_sinabs.nir` | 273552 | `e2fa55bda7aab5a772485e1b690358bcb825b303eca7dc426e3973937fcb5bcb` |
| `braille_noDelay_bias_zero.nir` | `paper/03_rnn/braille_noDelay_bias_zero.nir` | 34808 | `f1aab3ce74024e7feac508a03b04c58d483ee3a01e293dba4b53d0b519b8650e` |
| `braille_noDelay_noBias_subtract.nir` | `paper/03_rnn/braille_noDelay_noBias_subtract.nir` | 34616 | `14f59e0903d76437be3cb23d7e4be6b4e08ea476e482f7478dbb4592b29377d3` |

The article evaluates three networks; the recurrent one exists in two trained
variants (reset to zero with bias, reset by subtraction without bias), hence
four files.

## Licence

BSD 3-Clause, (c) 2023 NIR Team: see `LICENSE` in this directory, copied from
the root of the same repository. The `paper/` directory carries no separate
licence file.

## Not included

`paper/03_rnn/extras/` holds a nested ("subgraph") version of each recurrent
graph. With `nir` 1.0.8, `nir.read` refuses both: the inner graph has edges to a
node named `lif` while the node is stored as `lif1`. Nested graphs are therefore
tested on a graph built in the test from the flat fixture.
