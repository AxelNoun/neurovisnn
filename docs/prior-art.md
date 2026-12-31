# Prior art and reuse

The rule of the project: **write only what does not exist.** In order of preference: depend on a library; interoperate through a file format; study and cite; copy code only as a last resort and with its notice.

Licences and versions below were checked on 3 December 2026. Neurovisnn is MIT; a direct dependency must not restrict what users may do with it.

## Used

| Project | Version checked | Licence | Use |
|---|---|---|---|
| [NIR](https://github.com/neuromorphs/NIR) | 1.0.8 | BSD-3-Clause | first input format: graphs and NIRData recordings (optional dependency) |
| [h5py](https://www.h5py.org) | 3.16 | BSD-3-Clause | reading the Spiking Heidelberg Digits files directly (optional) |
| [resvg](https://github.com/linebender/resvg) through `resvg_py` | 0.5.0 | permissive (resvg: Apache-2.0 or MIT) | SVG to PNG (optional) |
| [imageio-ffmpeg](https://github.com/imageio/imageio-ffmpeg) | 0.6.0 tested | BSD-2-Clause | locates an ffmpeg executable, run as a separate program (optional) |
| [NumPy](https://numpy.org) | 2.5 tested | BSD-3-Clause | arrays (the only required dependency) |
| [DejaVu Sans](https://dejavu-fonts.github.io) | 2.37 | Bitstream Vera licence | bundled font, so that text renders identically everywhere |

## Interoperates with, through NIR

Any framework that exports NIR can feed Neurovisnn without a dedicated adapter: snnTorch (MIT), Norse (LGPL-3.0), Spikeforge (BSD-3-Clause), and the others listed by the NIR project. None of them is a dependency.

## Studied, not a dependency

| Project | Licence | Why not a dependency | What was learned |
|---|---|---|---|
| NEST Desktop 4.3 | MIT | its drawing code is TypeScript tied to a web application | it already draws networks in a notation inspired by Senk et al.; the convention of typing a population by the sign of its outgoing weights. No code was copied. |
| VIOLA | GPL-2.0 | licence; a web application | ideas on showing activity of layered models |
| tonic 1.7 | GPL-3.0-only | licence | replaced by reading the HDF5 files with h5py |
| Norse 1.1 | LGPL-3.0 | not needed directly | reached through NIR |
| grandalf, igraph | GPL | licence | the layered layout is written here, in a few dozen lines |
| NetworkX 3.7 | BSD-3-Clause | not needed for the current layout | candidate if graph algorithms grow |
| CairoSVG | LGPL-3.0 | resvg preferred | |
| Playwright | Apache-2.0 | would put a browser in the rendering path | |
| Neo 0.14, Elephant 1.2, Viziphant 0.4, PyNWB 4.2 | BSD | adapters for Neo blocks and NWB files (`neurovisnn.io`); Neo and PyNWB are used by the tests only | standard containers and analyses for recordings |
| snnTorch 1.0 | MIT | optional, for the `train` module | |
| Brian 2 | CeCILL-2.1 | simulator, out of scope | |
| NEST | GPL-2.0-or-later | simulator; used only in `references/pd14`, outside the package | |
| GeNN | LGPL-2.1 | simulator, out of scope | |
| Nengo | GPL-2.0 | simulator, out of scope | |

## Tools that show spiking networks

Searched on 28 December 2026. Europe PMC and OpenAlex: "spiking", "spiking neural network" or "neuronal network simulation" with "visualization tool", "visualization software", "interactive visualization", "animation" or "graphical user interface", in titles and abstracts. GitHub: "spiking neural network visualization", "spiking network animation", "snn visualizer". Read then: the abstracts, not the programs.

| Tool | What its abstract says |
|---|---|
| NEST Desktop, [doi:10.1523/ENEURO.0274-21.2021](https://doi.org/10.1523/ENEURO.0274-21.2021) | graphical interface in a browser to build, run and analyse NEST simulations, for teaching |
| VIOLA, [doi:10.3389/fninf.2018.00075](https://doi.org/10.3389/fninf.2018.00075) | interactive views of the activity of layered networks, in a browser |
| Open Source Brain 3D explorer, [doi:10.1186/1471-2202-16-S1-P82](https://doi.org/10.1186/1471-2202-16-S1-P82) | shows, edits and simulates NeuroML models in three dimensions |
| Nowke et al. (2015), [doi:10.3389/fninf.2015.00029](https://doi.org/10.3389/fninf.2015.00029) | how to combine visualization tools in the work of NEST users |
| VS2N, [doi:10.1109/CBMI50038.2021.9461916](https://doi.org/10.1109/CBMI50038.2021.9461916) | interactive analysis of recorded activity over time, in a browser, for any simulator; the closest to the `train` module |
| SNNtrainer3D, [doi:10.3390/app14135752](https://doi.org/10.3390/app14135752) | designs, trains and shows small networks in three dimensions |
| NeuroSpike viewer, [doi:10.1109/TLA.2018.8408450](https://doi.org/10.1109/TLA.2018.8408450) | real-time display of networks emulated on dedicated hardware |
| iRaster, [doi:10.1016/j.jneumeth.2010.09.009](https://doi.org/10.1016/j.jneumeth.2010.09.009) | interactive raster plot for many spike trains; no circuit |

Found by title only, no abstract could be read: SNN3DViewer ([doi:10.1007/978-3-642-02345-3_46](https://doi.org/10.1007/978-3-642-02345-3_46)) and RAVSim ([doi:10.1007/978-3-031-08223-8_4](https://doi.org/10.1007/978-3-031-08223-8_4)).

No abstract mentions a second count of what is shown, nor a mark that separates illustration from evidence. This does not show that no tool has them.

On 31 December 2026 the source code of four of them was searched, without running it: NEST Desktop 4.3.0 (`353f9ef`), VIOLA (`17ea7ca`, 2018), VS2N (`603416f`, January 2024, CeCILL-B) and SNNtrainer3D (`8423879`), and also Viziphant 0.5.0b1 (`7abbc2b`). The words searched were those of a video, an image export, an audit, a second count, a provenance record and a mark of evidence. No audit, second count or mark of evidence was found; NEST Desktop exports its plots as images and its events as JSON or CSV, and Viziphant writes one animation. Section 3.5 of the article compares them. [Alpaca](https://doi.org/10.1523/ENEURO.0476-23.2024) records the provenance of any analysis script in a standard format, in more detail than Neurovisnn; only its abstract was read.

`references/comparison` counts the rates of Figure 4 of the article again with Elephant 1.2.1: the eight cortical populations agree to the sixth decimal.

## Reference models and data

| | Licence | Where it lives |
|---|---|---|
| Spiking Heidelberg Digits (Cramer et al. 2022) | CC BY 4.0 | downloaded by `references/shd/fetch_shd.py`, never committed |
| Cortical microcircuit model (Potjans and Diesmann 2014), reference implementation | PyNEST code: GPL-2.0-or-later; rest of that repository: CC BY-NC-SA 4.0 | `references/pd14`, outside the package, under its own licence |

## Names

`neurovis` is taken on PyPI. `neurovisnn` was free on 3 December 2026.

## Not a systematic review

This list comes from a targeted search, not a systematic one. Tools are missing. If you know one that does part of this job, please open an issue: reusing it is preferred to rewriting it.
