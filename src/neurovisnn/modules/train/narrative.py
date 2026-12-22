"""Narrative R5, "over the course of training": one picture per epoch.

    Network + TrainingLog + Scene
        -> series per epoch (dead neuron ratio, silent units, mean rate)
        -> audit (independent recount)
        -> SVG frames: the diagram, the population filled by its mean rate,
           and two panels of curves drawn up to the current epoch
        -> PNG frames -> MP4, plus a still and a JSON file of the numbers

Time in the video is the epoch: each epoch is held for a whole number of
frames. Nothing is interpolated between two epochs, because nothing was
measured there.

What it does not show by itself: layer sparsity and the temporal gradient
signature. A log of spike fractions per epoch does not hold what they need.
A caller that measured something along another axis at each epoch (a gradient
norm at each time step, for instance) can pass it as :class:`EpochTrace`: a
second row of panels then shows, for the current epoch, the curves it was
given. They are drawn as given and are not recounted by the audit.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from neurovisnn.core import audit, render
from neurovisnn.core.draw import Series, diagram_svg, series_panel
from neurovisnn.core.layout import LAYOUTS
from neurovisnn.core.model import Network
from neurovisnn.core.page import write_page
from neurovisnn.core.pipeline import SIZE, Outputs, region_frames, region_note
from neurovisnn.core.scene import Scene
from neurovisnn.core.timeline import FrameState
from neurovisnn.modules.train.indicators import DEFAULT_TAU_DEAD
from neurovisnn.modules.train.log import (
    TrainingLog,
    check_series_against_log,
    dead_neuron_ratio_by_epoch,
    mean_rate_hz_by_epoch,
    silent_unit_ratio_by_epoch,
)

__all__ = ["EpochTrace", "render_training"]

# The diagram keeps the upper part of the picture, the panels the lower part.
_DIAGRAM_BOTTOM = 480.0  # passed to the layout as the room left under the nodes
_PANEL_TOP = 690.0
_PANEL_HEIGHT = 250.0
_PANEL_LEFT = (150.0, 1060.0)
_PANEL_WIDTH = 710.0
# With traces: two rows of lower panels, and the diagram pushed up.
_TRACES_DIAGRAM_BOTTOM = 500.0  # the loop of a recurrent population stays under the subtitle
_TRACES_EPOCH_TOP = 586.0
_TRACES_EPOCH_HEIGHT = 90.0
_TRACES_TOP = 824.0
_TRACES_HEIGHT = 120.0
_TRACES_LEFT = (150.0, 760.0, 1370.0)
_TRACES_WIDTH = 400.0
MAX_TRACES = len(_TRACES_LEFT)
# Written to the file of numbers unless the caller says otherwise.
_NOT_SHOWN = (
    "layer sparsity (needs the spikes of every time step)",
    "temporal gradient signature (needs the gradient norms)",
)


@dataclass(frozen=True)
class EpochTrace:
    """One panel whose curves change with the epoch.

    ``x_values`` is the axis of the panel (time steps, lags): the same at every
    epoch. ``curves`` maps the name of a curve to an array of shape
    ``(n_epochs, len(x_values))``, with values in ``[0, y_max]``; the first one
    is emphasised. ``marks`` maps a label to one position on the x axis per
    epoch, drawn as a vertical line. ``note`` says in words what the curves
    are and how they were scaled; it is written to the file of numbers.
    """

    title: str
    x_values: Sequence[float]
    x_label: str
    curves: dict[str, np.ndarray]
    y_max: float = 1.0
    percent: bool = True
    marks: dict[str, np.ndarray] | None = None
    note: str = ""

    def problems(self, n_epochs: int) -> list[str]:
        out: list[str] = []
        n_x = len(self.x_values)
        if n_x < 2:
            out.append(f"trace '{self.title}' needs at least 2 positions on its axis")
        if not self.y_max > 0:
            out.append(f"trace '{self.title}': y_max must be > 0, got {self.y_max!r}")
        if not self.curves:
            out.append(f"trace '{self.title}' holds no curve")
        for name, values in self.curves.items():
            arr = np.asarray(values, dtype=float)
            if arr.shape != (n_epochs, n_x):
                out.append(
                    f"trace '{self.title}', curve '{name}' has shape {arr.shape}, "
                    f"expected ({n_epochs}, {n_x})"
                )
            elif not np.isfinite(arr).all() or (arr < 0).any() or (arr > self.y_max).any():
                # Refused, not clipped: a clipped curve would show a value that was not given.
                out.append(
                    f"trace '{self.title}', curve '{name}' must be finite and in "
                    f"[0, {self.y_max:g}]; scale it before passing it"
                )
        for label, positions in (self.marks or {}).items():
            arr = np.asarray(positions, dtype=float)
            if arr.shape != (n_epochs,) or not np.isfinite(arr).all():
                out.append(
                    f"trace '{self.title}', mark '{label}' needs one finite position per epoch"
                )
        return out


def render_training(
    network: Network,
    log: TrainingLog,
    scene: Scene,
    out_dir: str | Path,
    *,
    population: str,
    accuracies: tuple[str, ...] = (),
    marks: dict[str, int] | None = None,
    tau_dead: float = DEFAULT_TAU_DEAD,
    frames_per_epoch: int = 3,
    footer: str = "",
    video: bool = True,
    still_at_epoch: int | None = None,
    extra_numbers: dict[str, object] | None = None,
    traces: Sequence[EpochTrace] = (),
    not_shown: Sequence[str] = _NOT_SHOWN,
    page: bool = False,
) -> Outputs:
    """Render a training run epoch by epoch and write the files into ``out_dir``.

    ``population`` is the population whose spike fractions are in the log.
    ``accuracies`` names the scalars of the log drawn in the first panel, as
    shares in [0, 1]; the first one is emphasised. ``marks`` maps a label to an
    epoch number, drawn as a vertical line once that epoch is reached. The
    still shows the run up to ``still_at_epoch``, the last epoch by default.
    ``traces`` adds a second row of at most three panels, each showing the
    curves of the current epoch (see :class:`EpochTrace`). ``not_shown`` is
    written to the file of numbers: say there what the picture leaves out.

    The audit runs first. If it fails, nothing is rendered.
    """
    scene.validate()
    network.validate()
    log.validate()
    problems: list[str] = []
    if scene.narrative != "R5":
        problems.append(f"the scene has narrative '{scene.narrative}'; this rendering is 'R5'")
    if scene.projections_drawn != "all":
        problems.append("narrative 'R5' draws every projection: set projections_drawn = 'all'")
    if population not in network.populations:
        problems.append(f"population '{population}' is not in the network")
    if population not in log.spike_fraction:
        problems.append(f"the log holds no spike fraction for '{population}'")
    for name in accuracies:
        if name not in log.scalars:
            problems.append(f"the log holds no scalar '{name}'; it has {sorted(log.scalars)}")
        elif (np.asarray(log.scalars[name]) < 0).any() or (np.asarray(log.scalars[name]) > 1).any():
            problems.append(f"scalar '{name}' is drawn as a share and must be in [0, 1]")
    known = {int(e) for e in log.epochs}
    for label, epoch in (marks or {}).items():
        if epoch not in known:
            problems.append(f"mark '{label}' is at epoch {epoch}, which is not in the log")
    if still_at_epoch is not None and still_at_epoch not in known:
        problems.append(f"still_at_epoch = {still_at_epoch} is not an epoch of the log")
    if frames_per_epoch < 1:
        problems.append("frames_per_epoch must be at least 1")
    if len(traces) > MAX_TRACES:
        problems.append(f"at most {MAX_TRACES} traces fit on the picture, got {len(traces)}")
    for trace in traces:
        problems += trace.problems(log.n_epochs)
    if scene.layout not in LAYOUTS:
        raise NotImplementedError(
            f"layout '{scene.layout}' is not implemented yet; available: {sorted(LAYOUTS)}"
        )
    if problems:
        raise ValueError(
            "cannot render the training run:\n" + "\n".join(f"  - {p}" for p in problems)
        )
    # Before anything is written: a layout may refuse the network.
    diagram_bottom = _TRACES_DIAGRAM_BOTTOM if traces else _DIAGRAM_BOTTOM
    positions = LAYOUTS[scene.layout](network, *SIZE, bottom=diagram_bottom)
    frames = region_frames(network, scene, bottom=diagram_bottom)
    if video:
        render.require_video()
    out = Path(out_dir)
    result = Outputs()

    fractions = log.spike_fraction[population]
    dead = dead_neuron_ratio_by_epoch(fractions, tau_dead=tau_dead)
    silent = silent_unit_ratio_by_epoch(fractions)
    rate_hz = mean_rate_hz_by_epoch(fractions, log.dt_ms)
    result.audit_problems = check_series_against_log(
        log, population, dead=dead, silent=silent, rate_hz=rate_hz, tau_dead=tau_dead
    )
    if result.audit_problems:
        return result
    out.mkdir(parents=True, exist_ok=True)

    status = "ILLUSTRATION" if scene.status == "illustration" else "EVIDENCE"
    footer = " - ".join(part for part in (status, region_note(network, scene), footer) if part)
    tau_hz = tau_dead * 1000.0 / log.dt_ms
    subtitle = (
        f"One value per epoch, on {log.evaluated_on or 'the evaluation set'} - "
        f"fill: mean rate of the population, scaled to its maximum over the run"
    )
    epoch_top = _TRACES_EPOCH_TOP if traces else _PANEL_TOP
    epoch_height = _TRACES_EPOCH_HEIGHT if traces else _PANEL_HEIGHT
    epochs = [float(e) for e in log.epochs]
    top_rate = float(rate_hz.max()) or 1.0
    mark_list = [
        (float(epoch), f"{label}: epoch {epoch}") for label, epoch in (marks or {}).items()
    ]
    accuracy_series = [
        Series(name, [float(v) for v in log.scalars[name]], emphasis=i == 0)
        for i, name in enumerate(accuracies)
    ]
    unit_series = [
        Series(f"below {tau_hz:g} Hz", [float(v) for v in dead]),
        Series("silent", [float(v) for v in silent], emphasis=False),
    ]

    def frame(index: int, frame_number: int) -> str:
        panels: list[str] = []
        if accuracy_series:
            panels += series_panel(
                (_PANEL_LEFT[0], epoch_top, _PANEL_WIDTH, epoch_height),
                epochs,
                accuracy_series,
                upto=index,
                title="Accuracy",
                x_label="epoch",
                marks=mark_list,
                marks_below=bool(traces),
            )
        panels += series_panel(
            (_PANEL_LEFT[1], epoch_top, _PANEL_WIDTH, epoch_height),
            epochs,
            unit_series,
            upto=index,
            title=f"Share of the units of '{network.populations[population].name}'",
            x_label="epoch",
            marks=mark_list,
            marks_below=bool(traces),
        )
        for left, trace in zip(_TRACES_LEFT, traces, strict=False):
            panels += series_panel(
                (left, _TRACES_TOP, _TRACES_WIDTH, _TRACES_HEIGHT),
                [float(x) for x in trace.x_values],
                [
                    Series(name, [float(v) for v in np.asarray(values)[index]], emphasis=i == 0)
                    for i, (name, values) in enumerate(trace.curves.items())
                ],
                title=trace.title,
                x_label=trace.x_label,
                y_max=trace.y_max,
                percent=trace.percent,
                marks=[
                    (float(np.asarray(where)[index]), label)
                    for label, where in (trace.marks or {}).items()
                ],
                show_values=False,
                marks_at_top=True,
                mark_halo=True,
            )
        state = FrameState(
            index=frame_number,
            t_ms=0.0,
            levels={population: float(rate_hz[index]) / top_rate},
            values_hz={population: float(rate_hz[index])},
            drive_levels={},
            bead_phase={},
        )
        return diagram_svg(
            network,
            positions,
            state=state,
            title=f"{scene.title} - epoch {int(log.epochs[index])} of {int(log.epochs[-1])}",
            subtitle=subtitle,
            footer=footer,
            size=SIZE,
            extra=panels,
            frames=frames,
        )

    static = diagram_svg(
        network, positions, title=scene.title, footer=footer, size=SIZE, frames=frames
    )
    (out / "network.svg").write_text(static, encoding="utf-8")
    result.files["network"] = "network.svg"

    still_index = (
        log.n_epochs - 1
        if still_at_epoch is None
        else [int(e) for e in log.epochs].index(still_at_epoch)
    )
    still = frame(still_index, still_index * frames_per_epoch)
    (out / "still.svg").write_text(still, encoding="utf-8")
    result.files["still_svg"] = "still.svg"
    result.n_frames = log.n_epochs * frames_per_epoch
    if page:
        # Each epoch is held for several frames, as in the video; the page writes it once.
        write_page(
            out / "page.html",
            (
                frame(index, index * frames_per_epoch)
                for index in range(log.n_epochs)
                for _ in range(frames_per_epoch)
            ),
            title=scene.title,
            fps=scene.fps,
            start=still_index * frames_per_epoch,
        )
        result.files["page"] = "page.html"

    if video:
        (out / "still.png").write_bytes(render.rasterize(still))
        result.files["still_png"] = "still.png"
        hashes: list[bytes] = []

        def png_frames():
            for index in range(log.n_epochs):
                png = render.rasterize(frame(index, index * frames_per_epoch))
                digest = render.sha256_of([png]).encode()
                for _ in range(frames_per_epoch):
                    hashes.append(digest)
                    yield png

        render.encode_mp4(png_frames(), out / "video.mp4", fps=scene.fps)
        result.files["video"] = "video.mp4"
        result.frames_sha256 = render.sha256_of(hashes)

    numbers: dict[str, object] = {
        "provenance": audit.provenance(
            scene=asdict(scene),
            network=network.name,
            population=population,
            evaluated_on=log.evaluated_on,
            dt_ms=log.dt_ms,
            n_epochs=log.n_epochs,
            frames_per_epoch=frames_per_epoch,
            n_frames=result.n_frames,
            frames_sha256=result.frames_sha256,
            video_sha256=audit.sha256_file(out / "video.mp4") if video else None,
        ),
        "audit": {"series_recounted_from_spike_fractions": "pass"},
        "tau_dead": tau_dead,
        "tau_dead_in_hz_at_this_dt": tau_hz,
        "marks": dict(marks or {}),
        "still_at_epoch": int(log.epochs[still_index]),
        "not_shown": list(not_shown),
        "epochs": [int(e) for e in log.epochs],
        "dead_neuron_ratio": [round(float(v), 6) for v in dead],
        "silent_unit_ratio": [round(float(v), 6) for v in silent],
        "mean_rate_hz": [round(float(v), 6) for v in rate_hz],
        "fill_divisor_hz": round(top_rate, 6),
        "scalars": {name: [round(float(v), 6) for v in log.scalars[name]] for name in accuracies},
    }
    if traces:
        # What the second row shows at the epoch of the still, and what it is.
        numbers["traces"] = [
            {
                "title": trace.title,
                "x_label": trace.x_label,
                "note": trace.note,
                "audit": "drawn as given by the caller, not recounted",
                "curves": list(trace.curves),
                "marks_by_epoch": {
                    label: [float(v) for v in np.asarray(where)]
                    for label, where in (trace.marks or {}).items()
                },
            }
            for trace in traces
        ]
    if extra_numbers is not None:
        numbers["extra"] = extra_numbers
    (out / "numbers.json").write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    result.files["numbers"] = "numbers.json"
    return result
