# Comparison with an established library

Two measures quoted in section 3.5 of the article. Neither is part of the installed package. The spike files are those of the deposit [doi:10.5281/zenodo.25827397](https://doi.org/10.5281/zenodo.25827397).

- `compare_elephant.py` counts the rates of Figure 4 again with [Elephant](https://python-elephant.org) (BSD-3-Clause), from the spike file read with h5py. It does not import Neurovisnn. The rule was written before the first run: every bin of the eight cortical populations within 0.6e-6 Hz, since `numbers.json` holds six decimals. **Met** on 31 December 2026: 320 bins, largest difference 5.0e-7 Hz (`results/elephant.json`). In the thalamus Elephant counts 22 spikes more, those that share a step of 1 ms with another spike of the same unit; the renderer merges them and warns. A first version of the script, with one train per neuron and trial, was too slow and was stopped before it gave a result; the trains are now pooled.
- `cost.py` times the same rendering and its audit (`results/cost.json`): one run on one laptop, a description. Almost all the time (312 s of 316) goes to reading the two spike files; the audit takes 1.4 s.

```bash
pip install -r references/comparison/requirements.txt
python references/pd14/draw_activity.py SPONTANEOUS.nwb THALAMIC.nwb --only R1 --no-video --output out/pd14
python references/comparison/compare_elephant.py THALAMIC.nwb out/pd14/R1/numbers.json --output out/elephant.json
python references/comparison/cost.py SPONTANEOUS.nwb THALAMIC.nwb --drawing out/cost --output out/cost.json
```

Elephant asks for its own version of some packages: install it in a separate environment. The two other scripts need Neurovisnn and `h5py`.
