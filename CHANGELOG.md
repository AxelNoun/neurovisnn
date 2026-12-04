# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [Semantic Versioning](https://semver.org/). Before 1.0, anything may change between minor versions.

## [Unreleased]

### Added

- `train` module: dead neuron ratio, layer sparsity and temporal gradient signature, ported from neurovis3d as pure NumPy functions (`neurovisnn.modules.train.indicators`). Each has an oracle test; the port is also compared with the outputs of neurovis3d on seeded inputs (`tests/fixtures/train_reference/`). The module moves from `planned` to `experimental`.
- The NIR adapter reads nested graphs: a nested graph is inlined, its nodes are named `<graph>.<node>`, and its own `Input` and `Output` nodes are crossed like wires.
- Conformance tests on the graphs of the NIR article (Pedersen et al. 2024): a single LIF neuron, the spiking convolutional network and both variants of the spiking recurrent network. The four files are in `tests/fixtures/nir_paper/`, copied unmodified from the NIR repository (BSD-3-Clause).

### Changed

- `from_nir` no longer raises `NotImplementedError` on a nested graph. It raises `ValueError` when a nested graph has no `Input` or no `Output` node, or when two nodes get the same name once nested graphs are inlined.
- The legend uses the terms of Senk et al. (2022), Fig 8 (node type, node class, determinism, edge type), shows directionality and lists the annotation symbols. Its raster hash printed by `neurovisnn doctor` changes accordingly.
- `docs/notation.md` has the full table of annotations and the comparison with the article; the warning that the notation was unchecked is removed.

### Verified

- Continuous integration passes on Linux, Windows and macOS (Python 3.11 and 3.13); the legend raster hash and the hash of the demo frames are identical on the three systems.
- Windows 11, Python 3.11 to 3.14: `scripts\bootstrap.ps1`, the tests and the demo pass; the legend raster hash of `neurovisnn doctor` is the same as on Linux.
- `references/shd/fetch_shd.py` downloads both files and their MD5 sums match; `read_shd` reads recordings of the real test file.

### Known limits

- `train` module: the indicators are functions on arrays. Nothing reads a training run or draws them yet; the sliding-window dead neuron ratio and the alerts over several epochs of neurovis3d are not ported.
- `train` module: trials are never merged, whereas neurovis3d merges the samples of a batch with a logical OR; the two agree only with one sample per batch.
- The nested versions of the recurrent graphs published in `paper/03_rnn/extras/` of the NIR repository cannot be read by `nir` 1.0.8 (an inner edge names a node that does not exist); nested graphs are tested on a graph built from the flat file.
- 297 of the 10,420 Spiking Heidelberg Digits recordings have spikes after 1 s, which the default window of `read_shd` drops.

## [0.0.1] - 2026-12-03

First skeleton (milestone 0, foundations).

### Added

- Data model: `Network`, `Population`, `Projection`, `Recording`, `Design`, `Epoch`, with validation that lists every problem at once.
- Notation after Senk et al. (2022), with two extensions (modulatory projection, activity), and a generated legend.
- `flow` layout: longest-path layering, populations in a loop share a column.
- Diagram drawing as SVG: static, or with activity at one instant.
- Timeline and frame states from a virtual clock.
- Rendering chain without a browser: resvg for PNG frames, ffmpeg for H.264 video.
- Audit: firing rates recounted from spikes by an independent path; nothing is rendered when it fails.
- Scene file (TOML) and the rule separating illustration from evidence.
- Module contract and discovery through entry points; modules `circuit` (experimental) and `train` (planned).
- NIR adapter (flat graphs, time-gridded spikes) and a reader for Spiking Heidelberg Digits files, both experimental.
- Command line: `modules`, `legend`, `inspect`, `propose`, `scene`, `demo`, `doctor`.
- Synthetic demo, examples, tests, continuous integration for Linux and Windows.

### Known limits

- Not yet run on Windows or macOS.
- The `train` indicators are not ported; the drive of a projection is a proxy.
- Only one layout; no crossing reduction; no side-by-side conditions.
