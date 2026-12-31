# Reproducibility across systems

This page says what a rendering must give again on another machine, what it need not, and what was measured. The claims are those of the rendering chain: from a network, its spikes and a scene to the files of the output folder.

## The statement

For one scene, one network, one recording and one version of Neurovisnn:

1. **The same on every system**: the SVG files, the interactive page (`page.html`), the PNG stills, the PNG frames that go into the video (their hash is `frames_sha256` in `numbers.json`) and every number of `numbers.json`, except the keys that describe the machine (`python`, `platform`, `numpy`, `video_sha256`).
2. **The same on one system, not across systems**: the file `video.mp4`. It is written by the ffmpeg build that `imageio-ffmpeg` ships for each system, and these builds do not hold the same encoder.
3. **To cite a rendering**, give `frames_sha256`, not the hash of the video. A video is a lossy copy of the frames; the frames are what the tool vouches for.

Point 1 is an observation on the environments listed below, repeated by continuous integration at every push. It is not a proof. The coordinates are rounded to two decimals before they are written, so the last bits of a floating-point result may differ without changing a file; a system or a library that we did not try may still round a value the other way.

## What was measured

Measured on 22 December 2026, and later where the table says so, with `resvg_py` 0.5.0 and `imageio-ffmpeg` 0.8.2.

| Rendering | Environments | Result |
|---|---|---|
| Synthetic demo, narrative R1 (180 frames) | 8: Ubuntu x86_64 (Python 3.11, 3.13), Windows Server x86_64 (3.11, 3.13) and macOS arm64 (3.11, 3.13) in continuous integration at commit `1149264`; Windows 11 x86_64 (3.14.2); Ubuntu 24.04 under WSL2 (3.12.3). NumPy 2.4.6, 2.5.3 and 2.5.5 | 43 items the same, `frames_sha256` = `f24428c513d5efaa23fbd229920a6388a6ee73c15e6982c03a6ac01fbb345bd6` |
| Synthetic demo, narrative R3 (180 frames) | 8: Windows 11 (3.14.2) and Ubuntu 24.04 under WSL2 (3.12.3), then the six environments of continuous integration at commit `eba7733` | 46 items the same, `frames_sha256` = `1efe66acb0376305194a084bbe84cbeed05544d1b6d4d3b7f242cb28c59be820` |
| Synthetic demo, narrative R4 (360 frames) | the same 8 as R3 | 47 items the same, `frames_sha256` = `0edb3ee29483cd64efa37ac40abd95a15f8188f8f8fce2d6720952f028fb5aa3` |
| Synthetic demo, narrative R2 (180 frames) | 5: Windows 11 (3.14.2) and Ubuntu 24.04 under WSL2 (3.12.3), then Ubuntu, Windows Server and macOS arm64 (3.13) in continuous integration at commit `beaa20b` | 46 items the same, `frames_sha256` = `10485f47eefc1baadeb1453c7a8ca1142b3ef1b4ebf5250fb5e3ed979b058ff8` |
| Synthetic demo, layout `motif` (180 frames) | the same 5 as R2 | 43 items the same, `frames_sha256` = `320e34ea42d49955331367e5e76dd35d3689f1effa5eb3f253a448c462a7a4de` |
| Made-up network of two layers, layout `anatomy` (90 frames) | 5: Windows 11 (3.14.2) and Ubuntu 24.04 under WSL2 (3.12.3) on 27 December 2026, then Ubuntu, Windows Server and macOS arm64 (3.13) in continuous integration at commit `38be263`, on 30 December 2026. The picture changed on 27 December (the label of L1e moved off the line that leaves it); the earlier one, `frames_sha256` = `5fe30000a3834e8d5fa784dd188acf33ebb94c705e6c24029295bbd102426be0`, was the same on the 5 of R2 | 55 items the same, `frames_sha256` = `5a680ffff058d7b34deae7a9c929c39f9f1fb81d5b94678686a4ed69cc3821e1` |
| Training run of seed 8 of the first reference network, narrative R5 with its probes (600 frames) | the same 5 as R2 | 57 items the same, `frames_sha256` = `2ab5e1d2c802c3e1b13e0029699b8051a579dead4d27afa18a946df05d3fc45e`, the hash committed with the run on 15 December 2026 (`references/shd/video/seed_8_probes_training/numbers.json`) |
| Legend (`neurovisnn doctor`), as it was on the morning of 22 December 2026 | the 8 of the first line | raster hash `be83a62f9b5de0478a73eaae0da9c86b5cd29b85f7aab07c1621742712327b14` |
| Legend (`neurovisnn doctor`), since the named entries were added to it that evening (commit `d209080`) | 8: Windows 11 x86_64 (Python 3.14.2) and Ubuntu 24.04 under WSL2 (3.13.14), NumPy 2.5.5, from the built wheel installed in an empty environment, on 27 December 2026; then the six environments of continuous integration at commit `38be263`, on 30 December 2026 | raster hash `30f438e0b83e448c9355e0432431b418551522c7230de8c7e4dcc446e2c96b1f` |

An item is a file (SVG or PNG) or a leaf of `numbers.json`. The numbers of R3 include the Student and bootstrap intervals of the rates.

The interactive pages were added to the set afterwards, the same day: the seven `page.html` are the same, byte for byte, on Windows 11 (Python 3.14.2) and on Ubuntu 24.04 under WSL2 (Python 3.12.3), and the hashes of the frames above did not change. Each rendering then counts one item more than the table says.

The video of the R1 demo, on the six environments of continuous integration:

- three different files, one per system, as for the R3 and R4 demos; the two Python versions of a system give the same file, and so do our two machines and the continuous integration of the same system;
- the macOS build encodes with x264 core 164, the Linux and Windows builds with core 165 (read in the files);
- decoded, the Linux and Windows videos hold the same pictures, bit for bit, although the files differ; the macOS video does not. Between the decoded macOS and Linux videos: PSNR 57.5 dB on average over the three planes (55.9 dB for the worst frame), SSIM 0.99984, and at most 59 levels of 255 for one luma sample.

## How to check a rendering against another

```bash
neurovisnn doctor                       # prints the raster hash of the legend
neurovisnn demo -o out/demo             # prints the hash of the frames
python scripts/compare_renders.py out/mine out/theirs
python scripts/render_check_set.py out/check   # every narrative and every layout, about 7 minutes
```

`scripts/compare_renders.py` takes two or more output folders, compares everything point 1 lists, names each difference with the folders that hold it, and reports the hashes of the videos without requiring them to agree. It needs the standard library only. `scripts/render_check_set.py` renders the set that the table lists: the five narratives and the three layouts, each at least once. A test fails if a narrative or a layout is added to the package and not to the set. Continuous integration renders the set on the three systems and compares it at every push (job "Same frames on the three systems"): R1 in its six environments, the rest with one Python version per system, since the two versions of a system gave the same files for R1, R3 and R4.

## What this statement does not cover

- Other versions of `resvg_py`: the rasteriser makes the pixels, and a new version may change them. `constraints/tested.txt` pins the versions that were tried.
- The set tries each narrative and each layout once, not every combination of the two, and the narratives R2 to R4 on the synthetic demo only.
- The training of the reference networks (PyTorch) and the simulations (NEST) under `references/`: their own READMEs say what was reproduced.
- The readers of file formats (NIR, Neo, NWB) have not been compared across systems.
- The synthetic demo draws its spikes with NumPy's random generator: its numbers may change with a major version of NumPy.
