# Third-party notices

Neurovisnn itself is released under the MIT licence (see `LICENSE`).

## Bundled with the package

**DejaVu Sans and DejaVu Sans Bold, version 2.37** (`src/neurovisnn/fonts/`)
Fonts are (c) Bitstream; DejaVu changes are in the public domain; glyphs imported from Arev fonts are (c) Tavmjong Bah. Distributed under the Bitstream Vera and Arev licences, reproduced in full in `src/neurovisnn/fonts/LICENSE-DejaVu.txt`. The font files are unmodified.

They are bundled so that text is rendered with the same glyphs on every machine, which the reproducibility of the frames depends on.

## Installed as dependencies, not bundled

| Package | Licence | Required |
|---|---|---|
| numpy | BSD-3-Clause | yes |
| resvg_py (resvg) | permissive (resvg: Apache-2.0 or MIT) | extra `video` |
| imageio-ffmpeg | BSD-2-Clause | extra `video` |
| nir | BSD-3-Clause | extra `nir` |
| h5py | BSD-3-Clause | extra `nir` |
| torch | BSD-3-Clause | extra `train` |
| snntorch | MIT | extra `train` |

**About ffmpeg.** `imageio-ffmpeg` provides an ffmpeg executable. ffmpeg is a separate program under its own licence (LGPL or GPL depending on how it was built; builds that include the x264 encoder are GPL). Neurovisnn runs it as an external process, does not link against it and does not redistribute it.

## Notation

The graphical notation follows Senk et al. (2022), PLoS Comput Biol 18(9): e1010086, published under CC BY 4.0. No figure from the article is reproduced; the shapes are redrawn by this package.

## Test fixtures, not part of the package

`tests/fixtures/nir_paper/` holds four NIR graphs copied unmodified from the `paper/` directory of the [NIR repository](https://github.com/neuromorphs/NIR), (c) 2023 NIR Team, BSD-3-Clause. The licence text is in `tests/fixtures/nir_paper/LICENSE`; origin and hashes are in the README of that directory. They are in the source distribution and in the repository, not in the wheel.

## Reference material kept outside the package

`references/` holds scripts that download or run third-party data and models under their own licences (see `references/README.md`). Nothing in that directory is part of the installed package.
