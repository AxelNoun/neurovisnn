# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [Semantic Versioning](https://semver.org/). Before 1.0, anything may change between minor versions.

## [Unreleased]

### Changed

- The legend uses the terms of Senk et al. (2022), Fig 8 (node type, node class, determinism, edge type), shows directionality and lists the annotation symbols. Its raster hash printed by `neurovisnn doctor` changes accordingly.
- `docs/notation.md` has the full table of annotations and the comparison with the article; the warning that the notation was unchecked is removed.

### Verified

- Continuous integration passes on Linux, Windows and macOS (Python 3.11 and 3.13); the legend raster hash and the hash of the demo frames are identical on the three systems.
- Windows 11, Python 3.11 to 3.14: `scripts\bootstrap.ps1`, the tests and the demo pass; the legend raster hash of `neurovisnn doctor` is the same as on Linux.
- `references/shd/fetch_shd.py` downloads both files and their MD5 sums match; `read_shd` reads recordings of the real test file.

### Known limits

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
