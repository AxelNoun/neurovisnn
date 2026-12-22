# Architecture

## The chain

Every rendering goes through the same steps, whatever the module:

```
 files (NIR, HDF5, ...)                         io/        adapters
        |
        v
 Network + Recording + Design                   core/model.py     validated, all problems listed at once
        |
        v
 derived quantities on a time grid              modules/*/derive.py   pure functions, unit and oracle test each
        |
        v
 audit: recount from the raw data               core/audit.py     different code path; a failure stops everything
        |
        v
 Timeline -> one FrameState per frame           core/timeline.py  virtual clock, no real time
        |
        v
 SVG of each frame                              core/draw.py      the only place where geometry is written
        |
        +--> still.svg, network.svg
        v
 PNG frames (resvg, bundled font)               core/render.py    no browser, no system font
        |
        v
 video.mp4 (ffmpeg, H.264) + numbers.json       core/pipeline.py  provenance and hashes
```

`core/pipeline.py` strings the steps together. For the narratives R2 and R3 the same chain runs once per condition of the design (`core/conditions.py` splits the trials and gives all conditions one scale) and the panels are drawn side by side, each with the projections of its condition (`Design.weight_factors`). For the narrative R4 the chain runs once and the frames are drawn once per route of the scene, with the projections of that route only (`render_routes`). Each step is an ordinary function; a module may replace one without touching the others.

## Core and modules

The **core** knows no scientific question. It holds the data model, the notation, the drawing, the rendering, the audit, the scene file and the proposal mechanism.

A **module** answers one question. It declares, in a `ModuleSpec`:

- the question, in plain words, ending with a question mark;
- the inputs it needs (`network`, `recording`, `design`, `training_log`, `weights`);
- the quantities it computes, each with a unit, a reference and a `validated` flag;
- the narratives it supports.

Modules are found through the `neurovisnn.modules` entry-point group. Installing a package that declares one is enough; the core is never edited. See [modules.md](modules.md).

## The data model

Three objects (`neurovisnn/core/model.py`):

- `Network`: populations (id, size, kind) and projections (source, target, sign, nature, rule, mean absolute weight, and the two annotations drawn along the edge).
- `Recording`: for each population, an array of 0 and 1 of shape `(trials, time steps, units)`, on one time grid.
- `Design`: the epochs of a trial and the condition of each trial.

The model is a superset of NIR. NIR has no connection whose effect depends on another population, so a projection carries a `nature`: `additive`, `modulatory` or `plastic`. The NIR adapter only produces additive projections.

Validation returns every problem at once (`problems()`), so a file is fixed in one pass.

## The scene

A scene is a TOML file holding every choice behind a rendering: layout, speed, bins, scale, narrative, grouping, and whether the result is an illustration or evidence (`neurovisnn/core/scene.py`, [example](../examples/scene.example.toml)). With a complete scene a rendering is repeatable without any interaction.

## Rules the code enforces

| Rule | Where |
|---|---|
| A picture that disagrees with its data is not produced | `pipeline.render_all` runs the audit first and returns without writing |
| A quantity is "validated" only if a test checks it on a case with a known answer | `Quantity.validated`, shown by `neurovisnn modules` |
| Same input, same frames | virtual clock in `timeline.frame_states`; two-decimal coordinates in `draw`; bundled font in `render` |
| Dashes mean probabilistic, nothing else | `draw.diagram_svg`; tested |
| Groups chosen on the activity being shown cannot support evidence | `Scene.problems` |
| A broken third-party module never takes the tool down | `registry.discover` |

## What is deliberately not here

- **No simulator.** Neurovisnn reads what simulators and training frameworks produce.
- **No browser in the rendering path.** Frames are rasterised by resvg and encoded by ffmpeg. The interactive page (`core/page.py`) is written as text from the same SVG frames; a browser reads it, none makes it, and its script only shows the frame asked for.
- **No graph library.** The layout needs a few dozen lines; the strong candidates for more are under licences that would constrain users (see [prior-art.md](prior-art.md)).

## Reproducibility, precisely

- On one machine, two runs give identical SVG, identical PNG frames and an identical MP4. This is tested.
- Across systems, the SVG files, the PNG frames and the numbers are the same on Linux, Windows and macOS; the MP4 file is not, because each system has its own ffmpeg build. What was measured, and how to compare two renderings: [reproducibility.md](reproducibility.md).
- The synthetic demo depends on NumPy's random generator; its numbers may change with a major NumPy version.
