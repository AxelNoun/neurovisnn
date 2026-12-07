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

What it does not show: layer sparsity and the temporal gradient signature. A
log of spike fractions per epoch does not hold what they need.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from neurovisnn.core import audit, render
from neurovisnn.core.draw import Series, diagram_svg, series_panel
from neurovisnn.core.layout import LAYOUTS
from neurovisnn.core.model import Network
from neurovisnn.core.pipeline import SIZE, Outputs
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

__all__ = ["render_training"]

# The diagram keeps the upper part of the picture, the panels the lower part.
_DIAGRAM_BOTTOM = 480.0  # passed to the layout as the room left under the nodes
_PANEL_TOP = 690.0
_PANEL_HEIGHT = 250.0
_PANEL_LEFT = (150.0, 1060.0)
_PANEL_WIDTH = 710.0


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
) -> Outputs:
    """Render a training run epoch by epoch and write the files into ``out_dir``.

    ``population`` is the population whose spike fractions are in the log.
    ``accuracies`` names the scalars of the log drawn in the first panel, as
    shares in [0, 1]; the first one is emphasised. ``marks`` maps a label to an
    epoch number, drawn as a vertical line once that epoch is reached. The
    still shows the run up to ``still_at_epoch``, the last epoch by default.

    The audit runs first. If it fails, nothing is rendered.
    """
    scene.validate()
    network.validate()
    log.validate()
    problems: list[str] = []
    if scene.narrative != "R5":
        problems.append(f"the scene has narrative '{scene.narrative}'; this rendering is 'R5'")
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
    if scene.layout not in LAYOUTS:
        raise NotImplementedError(
            f"layout '{scene.layout}' is not implemented yet; available: {sorted(LAYOUTS)}"
        )
    if problems:
        raise ValueError(
            "cannot render the training run:\n" + "\n".join(f"  - {p}" for p in problems)
        )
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
    footer = f"{status} - {footer}" if footer else status
    tau_hz = tau_dead * 1000.0 / log.dt_ms
    subtitle = (
        f"One value per epoch, on {log.evaluated_on or 'the evaluation set'} - "
        f"fill: mean rate of the population, scaled to its maximum over the run"
    )
    positions = LAYOUTS[scene.layout](network, *SIZE, bottom=_DIAGRAM_BOTTOM)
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
                (_PANEL_LEFT[0], _PANEL_TOP, _PANEL_WIDTH, _PANEL_HEIGHT),
                epochs,
                accuracy_series,
                upto=index,
                title="Accuracy",
                x_label="epoch",
                marks=mark_list,
            )
        panels += series_panel(
            (_PANEL_LEFT[1], _PANEL_TOP, _PANEL_WIDTH, _PANEL_HEIGHT),
            epochs,
            unit_series,
            upto=index,
            title=f"Share of the units of '{network.populations[population].name}'",
            x_label="epoch",
            marks=mark_list,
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
        )

    static = diagram_svg(network, positions, title=scene.title, footer=footer, size=SIZE)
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
        "not_shown": [
            "layer sparsity (needs the spikes of every time step)",
            "temporal gradient signature (needs the gradient norms)",
        ],
        "epochs": [int(e) for e in log.epochs],
        "dead_neuron_ratio": [round(float(v), 6) for v in dead],
        "silent_unit_ratio": [round(float(v), 6) for v in silent],
        "mean_rate_hz": [round(float(v), 6) for v in rate_hz],
        "fill_divisor_hz": round(top_rate, 6),
        "scalars": {name: [round(float(v), 6) for v in log.scalars[name]] for name in accuracies},
    }
    if extra_numbers is not None:
        numbers["extra"] = extra_numbers
    (out / "numbers.json").write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    result.files["numbers"] = "numbers.json"
    return result
