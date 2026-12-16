# Two published recordings read with the Neo and NWB adapters

A check of `neurovisnn.io.nwb_adapter` and `neurovisnn.io.neo_adapter` on files that the project did not make. The data are downloaded, never committed and never modified.

It completes `../recordings/`, whose three data sets are laid out differently: here the trials are in tables with names of their own, the units point to one electrode each without an index, and the Neo file has no annotation.

| File | Content | Source | Licence | Size |
|---|---|---|---|---|
| `sub-11_ses-11_ecephys.nwb` | 14 units in the human medial temporal lobe, one session: 90 film clips, then two memory tests of 180 images | [DANDI 000207, version 0.230530.1822](https://doi.org/10.48324/dandi.000207/0.230530.1822) | CC BY 4.0 | 1,351,084 bytes |
| `dataset-1.nix` | 2 neurons in the primary motor cortex of a monkey, delayed-pointing task, 36 trials of 2.1 s | [NeuralEnsemble/elephant-data, v1.1.1](https://gin.g-node.org/NeuralEnsemble/elephant-data) | CC BY-SA 4.0: the file `LICENSE.md` of the source says so for the folder `data`, which holds the full text. The README next to it says CC BY 4.0, with a link to a file that does not exist | 1,764,414 bytes |

**To cite.** Zheng J, Schjetnan AGP, Yebra M, Gomes BA, Mosher CP, Kalia SK, Valiante TA, Mamelak AN, Kreiman G, Rutishauser U (2022). Neurons detect cognitive boundaries to structure episodic memories in humans. Nature Neuroscience 25(3): 358-368. [doi:10.1038/s41593-022-01020-w](https://doi.org/10.1038/s41593-022-01020-w). For the second file, the [documentation of Elephant](https://github.com/NeuralEnsemble/elephant/blob/master/elephant/datasets.py) gives Riehle A, Grün S, Diesmann M, Aertsen A (1997). Spike synchronization and rate modulation differentially involved in motor cortical function. Science 278(5345): 1950-1953. [doi:10.1126/science.278.5345.1950](https://doi.org/10.1126/science.278.5345.1950).

## Run

```bash
pip install -e ".[nir]" -c constraints/tested.txt
pip install -r references/published/requirements.txt
python references/published/fetch_published.py     # downloads and checks the sums
python references/published/compare_published.py   # returns 1 if anything differs
```

The files go to `~/.cache/neurovisnn/published`; `--data DIR` changes it for both scripts.

## Result of 16 December 2026 (Windows, Python 3.12, steps of 1 ms)

The second reading uses PyNWB or Neo directly and whole nanoseconds. Populations and windows come from the metadata of the files and from the analysis code of the authors; `compare_published.py` says which.

| Reading | Trials | Units | Spikes | Outside | Merged | Cells that differ |
|---|---|---|---|---|---|---|
| clips, first boundary, -500 to 1000 ms | 90 | 14 | 8,590 | 0 | 0 | 0 |
| clips, start, -500 to 1000 ms | 90 | 14 | 6,609 | 0 | 0 | 0 |
| recognition test, -500 to 3500 ms | 180 | 14 | 27,669 | 0 | 0 | 0 |
| time discrimination test, -500 to 5000 ms | 180 | 14 | 37,603 | 0 | 0 | 0 |
| Neo, whole segments | 36 | 2 | 3,003 | 1 | 0 | 0 |

The spike left out of the Neo file is at 2100 ms, the very end of its segment; the adapter reports it.

## What to know about these files

- The last window of the time discrimination test ends 1.8 s after the last spike of the file. The recording had probably stopped; the file does not say. The adapter warns.
- `stimCategory` holds 0, 1 and 2 (no, soft and hard boundary, as the names of the clips confirm), while its description announces 1, 2 and 3. `boundary_type`, in the two tests, does hold 1, 2 and 3.
- A missing second or third boundary is written NaN, while the description of the column says 0.
- The Neo file holds no name and no annotation: its two neurons are told apart by their place in the segment only.
