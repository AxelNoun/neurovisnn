"""scripts/render_check_set.py: the set compared across systems leaves nothing out."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from neurovisnn.core import pipeline
from neurovisnn.core.draw import _WIDEST_VALUE, _bezier, conditions_svg, diagram_svg
from neurovisnn.core.layout import LAYOUTS, anatomy_frames, anatomy_layout
from neurovisnn.core.scene import NARRATIVES, Scene

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import render_check_set

    yield render_check_set
    sys.modules.pop("render_check_set", None)


def test_every_narrative_and_every_layout_is_in_the_set(script) -> None:
    # A narrative or a layout added later must be added to the set, or this fails.
    assert {narrative for narrative, _ in script.COVERS.values()} == set(NARRATIVES)
    assert {layout for _, layout in script.COVERS.values()} == set(LAYOUTS)


def test_continuous_integration_compares_the_whole_set(script) -> None:
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    # R1 is rendered by `neurovisnn demo`; the others by the script, then all are compared.
    others = " ".join(name for name in script.COVERS if name != "r1")
    assert f"render_check_set.py out/check --only {others}" in workflow
    assert f"for name in {others}; do" in workflow
    assert "compare_renders.py renders/*/demo\n" in workflow


def test_the_made_up_layers_are_a_valid_network_with_its_spikes(script) -> None:
    network, recording = script.layered_network(), script.layered_recording()
    network.validate()
    recording.validate(network)
    assert {pop.region for pop in network.populations.values()} == {None, "L1", "L2"}
    # Seeded: the same spikes at every call.
    again = script.layered_recording()
    assert all((recording.spikes[pid] == again.spikes[pid]).all() for pid in recording.spikes)


def test_the_training_inputs_are_committed(script) -> None:
    name = f"seed_{script.TRAINING_SEED}{script.TRAINING_TAG}"
    shd = ROOT / "references" / "shd"
    assert (shd / "results" / f"{name}.json").is_file()
    assert (shd / "data" / f"srnn_seed_{script.TRAINING_SEED}.nir").is_file()


def test_one_member_of_the_set_renders(script, tmp_path: Path) -> None:
    pytest.importorskip("resvg_py")
    pytest.importorskip("imageio_ffmpeg")
    assert script.render("anatomy", tmp_path / "anatomy") == []
    assert (tmp_path / "anatomy" / "video.mp4").stat().st_size > 0


def test_no_projection_of_the_made_up_layers_runs_through_a_label(script) -> None:
    """The line from L1e down to L2e left under L1e, through the rate written there."""
    network = script.layered_network()
    frames = anatomy_frames(network, 1920, 1080)
    svg = diagram_svg(network, anatomy_layout(network, 1920, 1080), frames=frames)
    paths = re.findall(r'<path d="M([^"]+)" fill="none" stroke="[^"]+" stroke-width="4.00"', svg)
    assert len(paths) == len(network.projections)
    curves = []
    for path in paths:
        numbers = [float(v) for v in re.findall(r"-?\d+\.\d+", path)]
        points = list(zip(numbers[::2], numbers[1::2], strict=True))
        curves.append([_bezier(points, k / 48) for k in range(49)])
    # The two lines of a label, name then rate: the rate is the wider, "000.0 Hz" at most.
    width, name_size, rate_size = 0.62 * 26.0 * 8, 28.0, 26.0
    for pop in network.populations.values():
        found = re.search(
            rf'<text x="([\d.]+)" y="([\d.]+)"[^>]*text-anchor="(\w+)"[^>]*>{pop.name}<', svg
        )
        assert found, pop.name
        x, baseline, anchor = float(found[1]), float(found[2]), found[3]
        left = x - {"start": 0.0, "middle": width / 2, "end": width}[anchor]
        top, bottom = baseline - 0.8 * name_size, baseline + 10.0 + rate_size
        inside = [
            (round(px), round(py))
            for curve in curves
            for px, py in curve
            if left <= px <= left + width and top <= py <= bottom
        ]
        assert not inside, (pop.name, inside)


@pytest.mark.parametrize("n_panels", [1, 2, 3])
def test_the_widest_rate_of_the_made_up_layers_stays_in_its_frame(script, n_panels: int) -> None:
    """Beside the axis of its node a rate runs to one side: at 640 px it left the frame."""
    network = script.layered_network()
    scene = Scene(layout="anatomy", narrative="R3", conditions=["a", "b", "c"][:n_panels])
    positions, frames = pipeline._panel_positions(network, scene, n_panels)
    panels = [(name, "", positions[k], None) for k, name in enumerate(scene.conditions)]
    svg = conditions_svg(network, panels, frames=frames)
    width = 0.62 * 26.0 * len(_WIDEST_VALUE)
    for k, regions in enumerate(frames):
        for frame in regions:
            for pid in frame.members:
                name = network.populations[pid].name
                found = re.findall(
                    rf'<text x="([\d.]+)" y="[\d.]+"[^>]*text-anchor="(\w+)"[^>]*>{name}<', svg
                )
                assert len(found) == n_panels, name
                x, anchor = float(found[k][0]), found[k][1]
                left = x - {"start": 0.0, "middle": width / 2, "end": width}[anchor]
                assert frame.left <= left and left + width <= frame.left + frame.width, (k, name)
