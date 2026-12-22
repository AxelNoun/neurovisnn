"""The chain that every module goes through, from data to files.

    Network + Recording + Design + Scene
        -> Timeline (derived quantities)
        -> audit (independent recount)
        -> SVG frames (one drawing function)
        -> PNG frames -> MP4, plus stills and a JSON file of the numbers

Each step is a plain function, so a module can replace one without touching
the others.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from itertools import pairwise
from pathlib import Path

import numpy as np

from neurovisnn.core import audit, conditions, render, stats
from neurovisnn.core.draw import conditions_svg, diagram_svg
from neurovisnn.core.layout import (
    FRAMES,
    LAYOUTS,
    LOWEST_FRAME,
    Positions,
    RegionFrame,
    between_loops,
)
from neurovisnn.core.model import Design, ModelError, Network, Projection, Recording
from neurovisnn.core.page import write_page
from neurovisnn.core.scene import CONDITIONS_SHOWN, Scene, SceneError
from neurovisnn.core.timeline import Timeline, frame_count, frame_states
from neurovisnn.modules.circuit.derive import drive_proxy, population_rate, synaptic_input

__all__ = [
    "Outputs",
    "build_timeline",
    "drawn_network",
    "frames_svg",
    "input_note",
    "left_out_note",
    "named_entries",
    "region_frames",
    "region_note",
    "render_all",
    "render_conditions",
    "render_routes",
    "route_networks",
    "subtitle_for",
]

SIZE = (1920, 1080)

# Panels of R2 and R3: room kept above the nodes for the heading of each panel,
# and the share of the width of a panel left empty on each side.
_PANEL_TOP = 270.0
_PANEL_MARGIN = 0.21
# With regions the margin is outside their frames, and the frames start under the
# last line of the heading: they would hide it.
_PANEL_FRAME_MARGIN = 0.04
_PANEL_FRAME_TOP = 300.0


def build_timeline(
    network: Network, recording: Recording, design: Design, bin_ms: float
) -> Timeline:
    """Rates of every recorded population and drives of their projections.

    The drive of a projection is its synaptic input when the network declares the
    synapses, else a proxy. ``Timeline.drive_quantity`` says which.
    """
    rates = {
        pid: population_rate(spikes, recording.dt_ms, bin_ms)
        for pid, spikes in recording.spikes.items()
    }
    drives = {}
    unit = None
    for proj in network.projections:
        if proj.nature == "modulatory" or proj.source not in rates:
            continue
        if proj.synapse is not None:
            unit = proj.synapse.unit
            drives[proj.key] = synaptic_input(
                recording.spikes[proj.source],
                recording.dt_ms,
                bin_ms,
                mean_abs_weight=proj.weight,
                tau_ms=proj.synapse.tau_ms,
                delay_ms=proj.synapse.delay_ms,
                spike_phase=recording.spike_phase,
            )
        else:
            size = network.populations[proj.source].size
            drives[proj.key] = drive_proxy(rates[proj.source], size, proj.weight or 1.0)
    return Timeline(
        step_ms=bin_ms,
        rates_hz=rates,
        drives=drives,
        epochs=list(design.epochs),
        drive_quantity="drive_proxy" if unit is None else "synaptic_input",
        drive_unit=unit,
    )


def input_note(timelines: list[Timeline], scene: Scene) -> str:
    """What the beads stand for when they are synaptic inputs; empty for the proxy."""
    inputs = [t for t in timelines if t.drive_quantity == "synaptic_input"]
    if not inputs:
        return ""
    if scene.normalisation != "global":
        return "beads: mean synaptic input per target cell, each edge on its own scale"
    top = max(float(np.max(d)) for t in inputs for d in t.drives.values())
    top = float(f"{top:.3g}")  # three figures, without an exponent for usual currents
    return f"beads: mean synaptic input per target cell, at most {top:g} {inputs[0].drive_unit}"


def _drive_numbers(timeline: Timeline, quantity: str, unit: str | None) -> dict[str, object]:
    """The drives for ``numbers.json``, under the name of what they are."""
    values = {"->".join(key): _rounded(d) for key, d in timeline.drives.items()}
    if quantity != "synaptic_input":
        return {"drive_proxy": values}
    return {"synaptic_input_unit": unit, "synaptic_input": values}


def _input_audit(timeline: Timeline) -> dict[str, str]:
    recomputed = timeline.drive_quantity == "synaptic_input"
    return {"synaptic_inputs_recomputed_from_spikes": "pass"} if recomputed else {}


def drawn_network(network: Network, scene: Scene) -> tuple[Network, list[Projection]]:
    """The network as the scene asks to draw it, and the projections left out.

    Only the drawing changes. The rates, the drives and the numbers they
    are divided by are computed on the whole network, so the same edge has the
    same width whether or not the others are drawn.
    """
    if scene.projections_drawn == "all":
        return network, []
    left_out = between_loops(network)
    if scene.projections_drawn == "named":
        # Not strict: a condition may have cut a projection that the scene names.
        chosen = named_entries(network, scene, strict=False)
        left_out = [proj for proj in left_out if proj.key not in chosen]
    hidden = {id(proj) for proj in left_out}
    kept = [proj for proj in network.projections if id(proj) not in hidden]
    return Network(network.populations, kept, network.name), left_out


def named_entries(network: Network, scene: Scene, *, strict: bool = True) -> set[tuple[str, str]]:
    """Keys of the projections drawn as named entries; empty unless the scene asks for them.

    Without ``scene.named``: the projections between two local loops
    (:func:`between_loops`) that enter a region from another one. ``scene.named``
    lists them instead, and may add a projection that enters a region from a
    population without one (an input). The choice reads the structure and the
    scene, never the activity. A projection listed that the network does not have
    is refused, unless ``strict`` is off: it is then passed over.
    """
    if scene.projections_drawn != "named":
        return set()
    region = {pid: pop.region for pid, pop in network.populations.items()}

    def enters(proj: Projection) -> bool:
        apart = region[proj.source] != region[proj.target]
        return proj.nature != "modulatory" and region[proj.target] is not None and apart

    if not scene.named:
        return {proj.key for proj in between_loops(network) if enters(proj)}
    eligible = {proj.key for proj in network.projections if enters(proj)}
    asked = [(source, target) for source, target in scene.named]
    problems = [
        f"named lists '{source}' -> '{target}', which is not a projection of the network "
        "that enters a region from outside it"
        for source, target in asked
        if (source, target) not in eligible
    ]
    if problems and strict:
        raise ModelError(f"Network '{network.name}' with projections_drawn = 'named'", problems)
    return set(asked) & eligible


def _named_or_none(network: Network, scene: Scene) -> set[tuple[str, str]] | None:
    """The named entries for the drawing functions; None when the scene does not ask for them."""
    if scene.projections_drawn != "named":
        return None
    return named_entries(network, scene)


def left_out_note(network: Network, left_out: list[Projection], named: int = 0) -> str:
    """What the picture must say about the projections between loops; empty when all are drawn."""
    total = len(network.projections)
    lines = f"{named} of {total} projections are short lines named after their source"
    if named and left_out:
        return f"{lines}, {len(left_out)} that join two loops are not drawn"
    if named:
        return lines
    if not left_out:
        return ""
    return f"{len(left_out)} of {total} projections join two loops and are not drawn"


def region_note(network: Network, scene: Scene) -> str:
    """What the picture must say when it stacks regions; empty otherwise.

    Frames named after cortical layers read as a depth, and nothing in the
    network can confirm the order in which they were declared.
    """
    if len(region_frames(network, scene)) < 2:
        return ""
    return "regions in the order declared, not a measured depth"


def subtitle_for(scene: Scene, recording: Recording) -> str:
    """The line under the title: what is shown and how it is scaled."""
    scale = (
        "one scale for all populations"
        if scene.normalisation == "global"
        else "each population on its own scale (levels are not comparable)"
    )
    return (
        f"Mean of {recording.n_trials} trials - {scene.bin_ms:g} ms bins - "
        f"slowed {scene.slowdown:g}x - {scale}"
    )


def region_frames(network: Network, scene: Scene, **room: float) -> list[RegionFrame]:
    """The frames of the regions on the whole canvas; none unless the layout has them."""
    build = FRAMES.get(scene.layout)
    return build(network, *SIZE, **room) if build else []


def frames_svg(
    network: Network,
    timeline: Timeline,
    scene: Scene,
    *,
    subtitle: str = "",
    footer: str = "",
) -> Iterator[str]:
    """One SVG per video frame."""
    positions = LAYOUTS[scene.layout](network, *SIZE)
    frames = region_frames(network, scene)
    drawn, _ = drawn_network(network, scene)
    named = _named_or_none(network, scene)
    for state in frame_states(
        timeline, fps=scene.fps, slowdown=scene.slowdown, normalisation=scene.normalisation
    ):
        yield diagram_svg(
            drawn,
            positions,
            named=named,
            state=state,
            epochs=timeline.epochs,
            duration_ms=timeline.duration_ms,
            title=scene.title,
            subtitle=subtitle,
            footer=footer,
            size=SIZE,
            frames=frames,
        )


@dataclass
class Outputs:
    """What a rendering wrote, and what it found."""

    files: dict[str, str] = field(default_factory=dict)
    audit_problems: list[str] = field(default_factory=list)
    n_frames: int = 0
    frames_sha256: str | None = None


def render_all(
    network: Network,
    recording: Recording,
    design: Design,
    scene: Scene,
    out_dir: str | Path,
    *,
    footer: str = "",
    video: bool = True,
    still_at_ms: float | None = None,
    extra_numbers: dict[str, object] | None = None,
    page: bool = False,
) -> Outputs:
    """Run the whole chain and write the files into ``out_dir``.

    The audit runs first. If it fails, nothing is rendered: a picture that
    disagrees with its data must not exist.

    ``extra_numbers`` is written as it is under the key ``"extra"`` of
    ``numbers.json``: figures a module or a script computed on the same data
    and that belong with the rendering, although the picture does not show
    them. It must hold JSON types only.

    With ``page``, the SVG frames are also written in one HTML file with a
    timeline, ``page.html`` (:mod:`neurovisnn.core.page`); it needs no extra.
    """
    scene.validate()
    if scene.narrative in CONDITIONS_SHOWN:
        return render_conditions(
            network,
            recording,
            design,
            scene,
            out_dir,
            footer=footer,
            video=video,
            still_at_ms=still_at_ms,
            extra_numbers=extra_numbers,
            page=page,
        )
    if scene.narrative == "R4":
        return render_routes(
            network,
            recording,
            design,
            scene,
            out_dir,
            footer=footer,
            video=video,
            still_at_ms=still_at_ms,
            extra_numbers=extra_numbers,
            page=page,
        )
    if scene.narrative != "R1":
        # Rendering R1 under another name would show something the scene did not ask for.
        raise NotImplementedError(
            f"render_all draws the narratives R1 to R4; for '{scene.narrative}', "
            "use neurovisnn.modules.train.narrative.render_training"
        )
    network.validate()
    recording.validate(network)
    design.validate(recording)
    if scene.layout not in LAYOUTS:
        raise NotImplementedError(
            f"layout '{scene.layout}' is not implemented yet; available: {sorted(LAYOUTS)}"
        )
    # Before anything is written: a layout may refuse the network.
    positions = LAYOUTS[scene.layout](network, *SIZE)
    frames = region_frames(network, scene)
    if video:
        render.require_video()
    out = Path(out_dir)
    result = Outputs()

    timeline = build_timeline(network, recording, design, scene.bin_ms)
    result.audit_problems = (
        timeline.problems()
        + audit.check_rates_against_counts(recording, timeline)
        + audit.check_inputs_against_spikes(network, recording, timeline)
    )
    if result.audit_problems:
        return result
    out.mkdir(parents=True, exist_ok=True)

    status = "ILLUSTRATION" if scene.status == "illustration" else "EVIDENCE"
    drawn, left_out = drawn_network(network, scene)
    named = _named_or_none(network, scene)
    notes = (
        status,
        left_out_note(network, left_out, len(named or ())),
        region_note(network, scene),
    )
    at_rest = " - ".join(part for part in (*notes, footer) if part)
    footer = " - ".join(part for part in (*notes, input_note([timeline], scene), footer) if part)
    subtitle = subtitle_for(scene, recording)

    static = diagram_svg(
        drawn, positions, title=scene.title, footer=at_rest, size=SIZE, frames=frames, named=named
    )
    (out / "network.svg").write_text(static, encoding="utf-8")
    result.files["network"] = "network.svg"

    states = list(
        frame_states(
            timeline, fps=scene.fps, slowdown=scene.slowdown, normalisation=scene.normalisation
        )
    )
    result.n_frames = len(states)
    assert result.n_frames == frame_count(timeline.duration_ms, scene.fps, scene.slowdown)
    target = timeline.duration_ms / 2 if still_at_ms is None else still_at_ms
    still_state = min(states, key=lambda s: abs(s.t_ms - target))
    still = diagram_svg(
        drawn,
        positions,
        named=named,
        state=still_state,
        epochs=timeline.epochs,
        duration_ms=timeline.duration_ms,
        title=scene.title,
        subtitle=subtitle,
        footer=footer,
        size=SIZE,
        frames=frames,
    )
    (out / "still.svg").write_text(still, encoding="utf-8")
    result.files["still_svg"] = "still.svg"
    if page:
        write_page(
            out / "page.html",
            frames_svg(network, timeline, scene, subtitle=subtitle, footer=footer),
            title=scene.title,
            fps=scene.fps,
            start=states.index(still_state),
        )
        result.files["page"] = "page.html"

    if video:
        (out / "still.png").write_bytes(render.rasterize(still))
        result.files["still_png"] = "still.png"
        hashes: list[bytes] = []

        def png_frames() -> Iterator[bytes]:
            for svg in frames_svg(network, timeline, scene, subtitle=subtitle, footer=footer):
                png = render.rasterize(svg)
                hashes.append(render.sha256_of([png]).encode())
                yield png

        render.encode_mp4(png_frames(), out / "video.mp4", fps=scene.fps)
        result.files["video"] = "video.mp4"
        result.frames_sha256 = render.sha256_of(hashes)

    _, _, norms = timeline.normalised(scene.normalisation)
    numbers = {
        "provenance": audit.provenance(
            scene=asdict(scene),
            network=network.name,
            n_trials=recording.n_trials,
            dt_ms=recording.dt_ms,
            n_frames=result.n_frames,
            frames_sha256=result.frames_sha256,
            video_sha256=audit.sha256_file(out / "video.mp4") if video else None,
        ),
        "audit": {"rates_recounted_from_spikes": "pass", **_input_audit(timeline)},
        "step_ms": timeline.step_ms,
        "epochs": [asdict(e) for e in timeline.epochs],
        "rates_hz": {pid: [round(float(v), 6) for v in r] for pid, r in timeline.rates_hz.items()},
        **_drive_numbers(timeline, timeline.drive_quantity, timeline.drive_unit),
        "normalisation_divisors": {k: round(v, 6) for k, v in norms.items()},
    }
    if left_out:
        numbers["projections_not_drawn"] = ["->".join(proj.key) for proj in left_out]
    if named:
        numbers["projections_named"] = [
            "->".join(proj.key) for proj in network.projections if proj.key in named
        ]
    if extra_numbers is not None:
        numbers["extra"] = extra_numbers
    (out / "numbers.json").write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    result.files["numbers"] = "numbers.json"
    return result


#: Longest line that names a route under the title, in characters: beyond it the
#: line would leave the picture.
_ROUTE_LINE = 150


def route_networks(network: Network, scene: Scene) -> list[Network]:
    """The network once per route of the scene, with the projections of that route only.

    Every population is kept: its rate is true whatever is drawn around it. All
    the problems of all the routes are given at once.
    """
    problems: list[str] = []
    out: list[Network] = []
    for number, route in enumerate(scene.routes, start=1):
        unknown = sorted({pid for pid in route if pid not in network.populations})
        if unknown:
            problems.append(
                f"route {number} names {unknown}; populations: {sorted(network.populations)}"
            )
            continue
        steps = set(pairwise(route))
        kept = [proj for proj in network.projections if proj.key in steps]
        missing = sorted(steps - {proj.key for proj in kept})
        problems += [
            f"route {number}: the network has no projection from '{source}' to '{target}'"
            for source, target in missing
        ]
        # A modulatory projection acts on another projection, not on its target
        # population: a route cannot go through it.
        problems += [
            f"route {number}: the projection from '{proj.source}' to '{proj.target}' is "
            "modulatory, it scales another projection and does not lead to a population"
            for proj in kept
            if proj.nature == "modulatory"
        ]
        out.append(Network(network.populations, kept, network.name))
    if problems:
        raise SceneError("the routes do not fit the network:\n" + "\n".join(problems))
    return out


def _route_line(network: Network, route: list[str], number: int, n_routes: int) -> str:
    names = " \u2192 ".join(network.populations[pid].name for pid in route)
    return f"Route {number} of {n_routes}: {names}"


def render_routes(
    network: Network,
    recording: Recording,
    design: Design,
    scene: Scene,
    out_dir: str | Path,
    *,
    footer: str = "",
    video: bool = True,
    still_at_ms: float | None = None,
    extra_numbers: dict[str, object] | None = None,
    page: bool = False,
) -> Outputs:
    """Narrative R4: the same recording once per route, the routes one after the other.

    A route is a chain of populations named in the scene. While it is shown, only
    its projections are drawn. Nothing else changes from one route to the next:
    the rates, the places of the nodes and the numbers every edge is divided by
    are those of the whole network, and the labels and the curves are placed once
    for all the routes, so the same edge has the same place and the same width in
    every route that holds it. The
    routes are a choice of the author; the picture does not show that the activity
    follows them, and its footer says so.
    """
    scene.validate()
    if scene.narrative != "R4":
        raise SceneError(f"render_routes draws narrative 'R4', the scene says '{scene.narrative}'")
    network.validate()
    recording.validate(network)
    design.validate(recording)
    if scene.layout not in LAYOUTS:
        raise NotImplementedError(
            f"layout '{scene.layout}' is not implemented yet; available: {sorted(LAYOUTS)}"
        )
    positions = LAYOUTS[scene.layout](network, *SIZE)
    frames = region_frames(network, scene)
    drawn = route_networks(network, scene)
    n_routes = len(drawn)
    lines = [
        _route_line(network, route, number, n_routes)
        for number, route in enumerate(scene.routes, start=1)
    ]
    shared = subtitle_for(scene, recording)
    too_long = [line for line in lines if len(f"{line} - {shared}") > _ROUTE_LINE]
    if too_long:
        raise SceneError(
            f"a route is too long to be named on the picture ({len(too_long[0])} characters): "
            "cut it in two routes, or give shorter labels to its populations"
        )
    if video:
        render.require_video()
    out = Path(out_dir)
    result = Outputs()

    timeline = build_timeline(network, recording, design, scene.bin_ms)
    result.audit_problems = (
        timeline.problems()
        + audit.check_rates_against_counts(recording, timeline)
        + audit.check_inputs_against_spikes(network, recording, timeline)
    )
    if result.audit_problems:
        return result
    out.mkdir(parents=True, exist_ok=True)

    status = "ILLUSTRATION" if scene.status == "illustration" else "EVIDENCE"
    at_rest = " - ".join(
        part
        for part in (
            status,
            f"{n_routes} routes shown in turn",
            region_note(network, scene),
            footer,
        )
        if part
    )
    static = diagram_svg(
        network, positions, title=scene.title, footer=at_rest, size=SIZE, frames=frames
    )
    (out / "network.svg").write_text(static, encoding="utf-8")
    result.files["network"] = "network.svg"

    def footer_of(route: Network) -> str:
        hidden = len(network.projections) - len(route.projections)
        notes = (
            status,
            f"{hidden} of {len(network.projections)} projections are not on this route "
            "and are not drawn",
            "routes chosen by the author, not found in the activity",
            region_note(network, scene),
            input_note([timeline], scene),
            footer,
        )
        return " - ".join(part for part in notes if part)

    states = list(
        frame_states(
            timeline, fps=scene.fps, slowdown=scene.slowdown, normalisation=scene.normalisation
        )
    )
    per_route = len(states)
    assert per_route == frame_count(timeline.duration_ms, scene.fps, scene.slowdown)
    result.n_frames = per_route * n_routes

    # Curves and labels are placed once, on the projections of all the routes
    # together: nothing jumps when the route changes. The projections of no route
    # are left out of it; on a dense network they would push the labels around
    # for edges that are never seen.
    on_a_route = {proj.key for route in drawn for proj in route.projections}
    shown = Network(
        network.populations,
        [proj for proj in network.projections if proj.key in on_a_route],
        network.name,
    )

    def picture(k: int, state: object) -> str:
        return diagram_svg(
            shown,
            positions,
            only={proj.key for proj in drawn[k].projections},
            state=state,
            epochs=timeline.epochs,
            duration_ms=timeline.duration_ms,
            title=scene.title,
            subtitle=f"{lines[k]} - {shared}",
            footer=footer_of(drawn[k]),
            size=SIZE,
            frames=frames,
        )

    target = timeline.duration_ms / 2 if still_at_ms is None else still_at_ms
    still_state = min(states, key=lambda s: abs(s.t_ms - target))
    stills = [picture(k, still_state) for k in range(n_routes)]
    for k, still in enumerate(stills, start=1):
        (out / f"still_route_{k}.svg").write_text(still, encoding="utf-8")
        result.files[f"still_route_{k}_svg"] = f"still_route_{k}.svg"

    if page:
        write_page(
            out / "page.html",
            (picture(k, state) for k in range(n_routes) for state in states),
            title=scene.title,
            fps=scene.fps,
            start=states.index(still_state),
        )
        result.files["page"] = "page.html"

    if video:
        for k, still in enumerate(stills, start=1):
            (out / f"still_route_{k}.png").write_bytes(render.rasterize(still))
            result.files[f"still_route_{k}_png"] = f"still_route_{k}.png"
        hashes: list[bytes] = []

        def png_frames() -> Iterator[bytes]:
            for k in range(n_routes):
                for state in states:
                    png = render.rasterize(picture(k, state))
                    hashes.append(render.sha256_of([png]).encode())
                    yield png

        render.encode_mp4(png_frames(), out / "video.mp4", fps=scene.fps)
        result.files["video"] = "video.mp4"
        result.frames_sha256 = render.sha256_of(hashes)

    _, _, norms = timeline.normalised(scene.normalisation)
    numbers = {
        "provenance": audit.provenance(
            scene=asdict(scene),
            network=network.name,
            n_trials=recording.n_trials,
            dt_ms=recording.dt_ms,
            n_frames=result.n_frames,
            frames_sha256=result.frames_sha256,
            video_sha256=audit.sha256_file(out / "video.mp4") if video else None,
        ),
        "audit": {"rates_recounted_from_spikes": "pass", **_input_audit(timeline)},
        "what_this_is": (
            "one recording shown once per route; a route is a chain of projections chosen by "
            "the author, and nothing here measures that the activity follows it"
        ),
        "step_ms": timeline.step_ms,
        "epochs": [asdict(e) for e in timeline.epochs],
        "routes": [
            {
                "populations": route,
                # In the order of the route; a step taken twice is written once.
                "projections_drawn": list(
                    dict.fromkeys("->".join(step) for step in pairwise(scene.routes[k]))
                ),
                "first_frame": k * per_route,
                "n_frames": per_route,
            }
            for k, route in enumerate(scene.routes)
        ],
        "rates_hz": {pid: _rounded(r) for pid, r in timeline.rates_hz.items()},
        **_drive_numbers(timeline, timeline.drive_quantity, timeline.drive_unit),
        "normalisation_divisors": {k: round(v, 6) for k, v in norms.items()},
    }
    if extra_numbers is not None:
        numbers["extra"] = extra_numbers
    (out / "numbers.json").write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    result.files["numbers"] = "numbers.json"
    return result


def _rounded(values: np.ndarray) -> list[float]:
    return [round(float(v), 6) for v in values]


def _first(found: dict[str, dict | None], key: str) -> float | int | None:
    """The value of ``key`` shared by the populations of a condition, ``None`` without interval."""
    return next((item[key] for item in found.values() if item), None)


def _panel_positions(
    network: Network, scene: Scene, n_panels: int
) -> tuple[list[Positions], list[list[RegionFrame]]]:
    """The layout of the network and its frames, once per panel, the panels side by side."""
    panel_w = SIZE[0] / n_panels
    build = FRAMES.get(scene.layout)
    margin = (_PANEL_FRAME_MARGIN if build else _PANEL_MARGIN) * panel_w
    top = _PANEL_FRAME_TOP if build else _PANEL_TOP
    base = LAYOUTS[scene.layout](network, panel_w, SIZE[1], margin=margin, top=top)
    regions = build(network, panel_w, SIZE[1], margin=margin, top=top) if build else []
    if regions and regions[0].height < LOWEST_FRAME:
        # Beside the nodes, rates and their intervals would be written over each other.
        raise SceneError(
            f"layout '{scene.layout}' has no room for {len(regions)} regions in the {n_panels} "
            f"panels of narrative '{scene.narrative}': the rates would overlap; use another "
            "layout, fewer regions, or narrative R1 for one condition at a time"
        )
    return (
        [{pid: (x + k * panel_w, y) for pid, (x, y) in base.items()} for k in range(n_panels)],
        [[frame.shifted(k * panel_w) for frame in regions] for k in range(n_panels)],
    )


def render_conditions(
    network: Network,
    recording: Recording,
    design: Design,
    scene: Scene,
    out_dir: str | Path,
    *,
    footer: str = "",
    video: bool = True,
    still_at_ms: float | None = None,
    extra_numbers: dict[str, object] | None = None,
    page: bool = False,
) -> Outputs:
    """Narratives R2 and R3: the conditions of the design side by side, on one clock.

    Each panel shows the mean over the trials of one condition. All panels are
    divided by the same numbers (:func:`neurovisnn.core.conditions.shared_scale`).
    The audit runs first, condition by condition; if it fails, nothing is
    rendered. Trials of a condition that the scene does not show are left out,
    and ``numbers.json`` says how many.
    """
    scene.validate()
    network.validate()
    recording.validate(network)
    design.validate(recording)
    if scene.layout not in LAYOUTS:
        raise NotImplementedError(
            f"layout '{scene.layout}' is not implemented yet; available: {sorted(LAYOUTS)}"
        )
    names = conditions.condition_order(scene, design)
    roles = conditions.roles(scene, design, names)
    positions, frames = _panel_positions(network, scene, len(names))
    if video:
        render.require_video()
    out = Path(out_dir)
    result = Outputs()

    parts = conditions.split_recording(recording, design, names)
    networks = {name: conditions.condition_network(network, design, name) for name in names}
    timelines = {
        name: build_timeline(networks[name], part, design, scene.bin_ms)
        for name, part in parts.items()
    }
    result.audit_problems = audit.check_conditions_against_design(recording, design, parts)
    for name in names:
        found = (
            timelines[name].problems()
            + audit.check_rates_against_counts(parts[name], timelines[name])
            + audit.check_inputs_against_spikes(networks[name], parts[name], timelines[name])
        )
        result.audit_problems += [f"condition '{name}': {problem}" for problem in found]
    # Spread between the trials of each condition. The mean of the rates of
    # the trials must be the rate that is drawn: a third path to the same number.
    by_trial = {
        name: {
            pid: conditions.trial_rates(spikes, recording.dt_ms, scene.bin_ms)
            for pid, spikes in parts[name].spikes.items()
        }
        for name in names
    }
    for name in names:
        for pid, rates in by_trial[name].items():
            if not np.allclose(rates.mean(axis=0), timelines[name].rates_hz[pid], atol=1e-9):
                result.audit_problems.append(
                    f"condition '{name}', population '{pid}': the mean of the rates of the "
                    "trials is not the rate of the timeline"
                )
    if result.audit_problems:
        return result
    out.mkdir(parents=True, exist_ok=True)

    status = "ILLUSTRATION" if scene.status == "illustration" else "EVIDENCE"
    drawn, left_out = drawn_network(network, scene)
    # A condition may cut every projection: take the name of the drives where there are some.
    with_drives = next((t for t in timelines.values() if t.drives), timelines[names[0]])
    notes = (
        status,
        left_out_note(network, left_out),
        region_note(network, scene),
    )
    at_rest = " - ".join(part for part in (*notes, footer) if part)
    footer = " - ".join(
        part for part in (*notes, input_note(list(timelines.values()), scene), footer) if part
    )
    scale = (
        "one scale for all populations and all conditions"
        if scene.normalisation == "global"
        else "each population on its own scale, the same in every condition"
    )
    student = {
        name: {pid: stats.mean_interval(rates) for pid, rates in by_trial[name].items()}
        for name in names
    }
    bootstrap = {
        name: {pid: stats.bootstrap_interval(rates) for pid, rates in by_trial[name].items()}
        for name in names
    }
    # A condition with one trial has no interval; its panel says so.
    has_interval = {name: parts[name].n_trials >= 2 for name in names}
    half_widths = {
        name: {pid: found["half_width"] for pid, found in student[name].items() if found}
        for name in names
    }
    shown = (
        f"Mean over trials \u00b1 {100 * stats.CONFIDENCE:g} % interval of the mean"
        if any(has_interval.values())
        else "Mean of the trials of each condition"
    )
    subtitle = f"{shown} - {scene.bin_ms:g} ms bins - slowed {scene.slowdown:g}x - {scale}"
    headings = [
        (
            name,
            " - ".join(
                part
                for part in (
                    role,
                    f"{parts[name].n_trials} trials",
                    None if has_interval[name] else "no interval",
                )
                if part
            ),
        )
        for name, role in zip(names, roles, strict=True)
    ]
    first = timelines[names[0]]

    def picture(states: tuple | None) -> str:
        panels = [
            (heading, subheading, positions[k], states[k] if states else None)
            for k, (heading, subheading) in enumerate(headings)
        ]
        return conditions_svg(
            drawn,
            panels,
            networks=[drawn_network(networks[name], scene)[0] for name in names],
            notes=[conditions.factor_lines(network, design, name) for name in names],
            epochs=first.epochs,
            duration_ms=first.duration_ms,
            title=scene.title,
            subtitle=subtitle if states else "",
            footer=footer if states else at_rest,
            size=SIZE,
            frames=frames,
        )

    (out / "network.svg").write_text(picture(None), encoding="utf-8")
    result.files["network"] = "network.svg"

    scaled, norms = conditions.shared_scale(timelines, scene.normalisation)

    def all_states() -> Iterator[tuple]:
        return zip(
            *(
                frame_states(
                    timelines[name],
                    fps=scene.fps,
                    slowdown=scene.slowdown,
                    scaled=scaled[name],
                    half_widths_hz=half_widths[name],
                )
                for name in names
            ),
            strict=True,
        )

    states = list(all_states())
    result.n_frames = len(states)
    assert result.n_frames == frame_count(first.duration_ms, scene.fps, scene.slowdown)
    target = first.duration_ms / 2 if still_at_ms is None else still_at_ms
    still_frame = min(states, key=lambda s: abs(s[0].t_ms - target))
    still = picture(still_frame)
    (out / "still.svg").write_text(still, encoding="utf-8")
    result.files["still_svg"] = "still.svg"
    if page:
        write_page(
            out / "page.html",
            (picture(frame) for frame in states),
            title=scene.title,
            fps=scene.fps,
            start=states.index(still_frame),
        )
        result.files["page"] = "page.html"

    if video:
        (out / "still.png").write_bytes(render.rasterize(still))
        result.files["still_png"] = "still.png"
        hashes: list[bytes] = []

        def png_frames() -> Iterator[bytes]:
            for frame in states:
                png = render.rasterize(picture(frame))
                hashes.append(render.sha256_of([png]).encode())
                yield png

        render.encode_mp4(png_frames(), out / "video.mp4", fps=scene.fps)
        result.files["video"] = "video.mp4"
        result.frames_sha256 = render.sha256_of(hashes)

    shown = sum(part.n_trials for part in parts.values())
    numbers = {
        "provenance": audit.provenance(
            scene=asdict(scene),
            network=network.name,
            n_trials=recording.n_trials,
            dt_ms=recording.dt_ms,
            n_frames=result.n_frames,
            frames_sha256=result.frames_sha256,
            video_sha256=audit.sha256_file(out / "video.mp4") if video else None,
        ),
        "audit": {
            "rates_recounted_from_spikes": "pass",
            "trials_of_each_condition_recounted": "pass",
            **_input_audit(with_drives),
        },
        "what_this_is": (
            "mean over the trials of each condition, side by side on one scale; "
            "a description, no statistical test"
        ),
        "step_ms": first.step_ms,
        "epochs": [asdict(e) for e in first.epochs],
        "trials_not_shown": recording.n_trials - shown,
        "conditions": [
            {
                "name": name,
                "role": role,
                "n_trials": parts[name].n_trials,
                "trials": conditions.trials_of(design, name),
                "weight_factors": {
                    "->".join(key): factor
                    for key, factor in design.weight_factors.get(name, {}).items()
                },
                "rates_hz": {
                    pid: [round(float(v), 6) for v in r]
                    for pid, r in timelines[name].rates_hz.items()
                },
                **_drive_numbers(
                    timelines[name], with_drives.drive_quantity, with_drives.drive_unit
                ),
                "between_trials": {
                    pid: {
                        "sd_hz": _rounded(found["sd"]),
                        "student_half_width_hz": _rounded(found["half_width"]),
                        "bootstrap_low_hz": _rounded(bootstrap[name][pid]["low"]),
                        "bootstrap_high_hz": _rounded(bootstrap[name][pid]["high"]),
                    }
                    for pid, found in student[name].items()
                    if found
                },
                "student_t": _first(student[name], "t"),
                "student_df": _first(student[name], "df"),
            }
            for name, role in zip(names, roles, strict=True)
        ],
        "intervals": {
            "confidence": stats.CONFIDENCE,
            "shown_on_the_picture": "mean +/- student_half_width_hz",
            "student": "mean +/- t * sd / sqrt(n_trials), sd with n - 1; assumes independent "
            "trials with roughly normal rates, which is approximate for small counts",
            "bootstrap": "percentile bootstrap of the mean, whole trials resampled; given as a "
            "check, too narrow with few trials",
            "bootstrap_resamples": stats.BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": stats.BOOTSTRAP_SEED,
            "scope": "one interval per bin, pointwise: not corrected for the number of bins, "
            "and not a test of a difference between conditions",
        },
        "normalisation_divisors": {k: round(v, 6) for k, v in norms.items()},
    }
    if left_out:
        numbers["projections_not_drawn"] = ["->".join(proj.key) for proj in left_out]
    if extra_numbers is not None:
        numbers["extra"] = extra_numbers
    (out / "numbers.json").write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    result.files["numbers"] = "numbers.json"
    return result
