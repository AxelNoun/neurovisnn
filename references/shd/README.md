# Reference network 1: Spiking Heidelberg Digits

**Data.** Cramer B, Stradmann Y, Schemmel J, Zenke F (2022). The Heidelberg spiking data sets for the systematic evaluation of spiking neural networks. IEEE TNNLS 33(7): 2744-2757. [doi:10.1109/TNNLS.2020.3044364](https://doi.org/10.1109/TNNLS.2020.3044364). Licence of the data: CC BY 4.0.

Spoken digits, zero to nine, in English and German (20 classes), converted to spikes on 700 input channels by a model of the inner ear. 8,156 training recordings and 2,264 test recordings.

**Files.** Described at <https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/>. Each HDF5 file holds `spikes/times` (seconds), `spikes/units` (channel) and `labels`.

## Get the data

```bash
python references/shd/fetch_shd.py
```

Downloads `shd_train.h5.gz` and `shd_test.h5.gz` from `https://zenkelab.org/datasets/`, checks them against the published MD5 sums, and unpacks them into `references/shd/data/` (ignored by git). Standard library only.

Run once on 4 December 2026 (Windows): both files downloaded, MD5 sums matched, 8,156 and 2,264 recordings found. The unpacked files take about 350 MB.

> 297 recordings (275 training, 22 test) have spikes after 1 s, up to 1.37 s. `read_shd` drops those late spikes with its default `duration_ms=1000`: pass a longer window to keep them.

## Read the data

```python
from neurovisnn.io.shd import read_shd

spikes, labels = read_shd("references/shd/data/shd_test.h5", indices=range(32))
# spikes: (32, 1000, 700) array of 0 and 1, at 1 ms
```

## To do (milestone 2)

- `train_srnn.py`: a recurrent network with one hidden layer of LIF neurons, trained with a surrogate gradient. Start from the baseline described in the data paper; record the architecture, the seed and the accuracy obtained.
- Export the trained network to NIR and its spikes on test recordings to NIRData.
- Port the three indicators of the `train` module from neurovis3d, each with its oracle test.
- Render the first video and commit its `numbers.json` (not the video).
