"""Narrative R4: one route of the circuit at a time."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neurovisnn import demo
from neurovisnn.cli import main
from neurovisnn.core.model import Design, Network, Population, Projection, Recording
from neurovisnn.core.pipeline import render_all, route_networks
from neurovisnn.core.scene import Scene, SceneError, dump_scene, load_scene


def _scene(**changes: object) -> Scene:
    base = replace(demo.demo_scene(), narrative="R4", routes=[list(r) for r in demo.ROUTES])
    return replace(base, **changes)


def _render(tmp_path: Path, scene: Scene, **options: object):
    return render_all(
        demo.demo_network(),
        demo.demo_recording(),
        demo.demo_design(),
        scene,
        tmp_path,
        video=False,
        **options,
    )


def _edges(svg: str) -> int:
    return len(re.findall(r"marker-end=", svg))


def test_each_route_draws_its_projections_and_no_other() -> None:
    network = demo.demo_network()
    first, second = route_networks(network, _scene())
    assert [p.key for p in first.projections] == [("input", "exc"), ("exc", "readout")]
    assert [p.key for p in second.projections] == [("exc", "inh"), ("inh", "exc")]
    # Every population stays: its rate does not depend on what is drawn around it.
    assert first.populations == second.populations == network.populations


def test_routes_that_do_not_fit_the_network_are_all_reported() -> None:
    scene = _scene(routes=[["input", "inh"], ["exc", "nowhere"], ["readout", "exc", "inh"]])
    with pytest.raises(SceneError) as error:
        route_networks(demo.demo_network(), scene)
    text = str(error.value)
    assert "route 1: the network has no projection from 'input' to 'inh'" in text
    assert "route 2 names ['nowhere']" in text
    assert "route 3: the network has no projection from 'readout' to 'exc'" in text
    assert "'exc' to 'inh'" not in text


def test_a_route_does_not_go_through_a_modulatory_projection() -> None:
    populations = [Population(n, 5, "excitatory") for n in "abm"]
    gate = Projection("m", "b", nature="modulatory", modulates=("a", "b"))
    network = Network.build(populations, [Projection("a", "b"), Projection("b", "m"), gate])
    scene = Scene(narrative="R4", routes=[["a", "b", "m"], ["b", "m", "b"]])
    with pytest.raises(SceneError) as error:
        route_networks(network, scene)
    assert "route 2: the projection from 'm' to 'b' is modulatory" in str(error.value)
    assert "route 1" not in str(error.value)


def test_the_rates_and_the_scale_are_those_of_the_whole_network(tmp_path: Path) -> None:
    whole = _render(tmp_path / "r1", demo.demo_scene(), still_at_ms=300.0)
    routes = _render(tmp_path / "r4", _scene(), still_at_ms=300.0)
    assert not whole.audit_problems and not routes.audit_problems
    one = json.loads((tmp_path / "r1" / "numbers.json").read_text(encoding="utf-8"))
    four = json.loads((tmp_path / "r4" / "numbers.json").read_text(encoding="utf-8"))
    for key in ("rates_hz", "drive_proxy", "normalisation_divisors", "step_ms", "epochs"):
        assert four[key] == one[key]
    assert four["provenance"]["n_frames"] == 2 * one["provenance"]["n_frames"]
    assert [r["first_frame"] for r in four["routes"]] == [0, one["provenance"]["n_frames"]]
    assert four["routes"][0]["projections_drawn"] == ["input->exc", "exc->readout"]
    assert four["routes"][1]["projections_drawn"] == ["exc->inh", "inh->exc"]

    # An edge keeps its width from R1 to the route that holds it.
    def widths(name: str) -> list[str]:
        svg = (tmp_path / name).read_text(encoding="utf-8")
        return re.findall(
            r'<path d="[^"]*" fill="none"[^>]*stroke-width="([^"]*)"[^>]*marker-end', svg
        )

    whole = widths("r1/still.svg")
    assert len(set(whole)) == 5
    for k in (1, 2):
        own = widths(f"r4/still_route_{k}.svg")
        assert len(own) == 2 and set(own) <= set(whole)
    # The diagram at rest shows the network the routes are taken from.
    assert len(widths("r4/network.svg")) == 5


def test_nothing_moves_from_one_route_to_the_next(tmp_path: Path) -> None:
    """With regions, a label or a curve placed on the drawn edges alone would jump."""
    names = ["L1e", "L1i", "L2e", "L2i", "L3e", "L3i"]
    sign = {"e": "excitatory", "i": "inhibitory"}
    populations = [Population(n, 20, sign[n[-1]], region=n[:2]) for n in names]
    network = Network.build(
        populations,
        [Projection(a, b, sign=sign[a[-1]]) for a in names for b in names if a != b],
    )
    rng = np.random.default_rng(0)
    recording = Recording(1.0, {n: (rng.random((2, 40, 20)) < 0.1).astype(np.uint8) for n in names})
    scene = Scene(
        narrative="R4", layout="anatomy", routes=[["L1e", "L2e", "L3e"], ["L3e", "L1e", "L2e"]]
    )
    render_all(network, recording, Design(), scene, tmp_path, video=False)

    def parts(name: str) -> tuple[set[str], set[str]]:
        svg = (tmp_path / name).read_text(encoding="utf-8")
        # The curves; the short straight strokes carry the tips of the arrows.
        edges = set(re.findall(r'<path d="([^"]*[CQ][^"]*)" fill="none"[^>]*marker-end', svg))
        labels = set(re.findall(r"<text [^>]*>L\d[ei]</text>", svg))
        return edges, labels

    first, labels = parts("still_route_1.svg")
    second, same_labels = parts("still_route_2.svg")
    # Each name is written twice: a halo, then the text.
    assert len(labels) == 12 and labels == same_labels
    # The two routes share the projection from L1e to L2e, and it does not move.
    assert len(first) == len(second) == 2 and len(first & second) == 1
    # No trace of the 27 projections of no route, not even the tips of their arrows.
    for name in ("still_route_1.svg", "still_route_2.svg"):
        assert (tmp_path / name).read_text(encoding="utf-8").count("marker-end") == 4


def test_the_picture_says_what_a_route_is(tmp_path: Path) -> None:
    _render(tmp_path, _scene())
    first = (tmp_path / "still_route_1.svg").read_text(encoding="utf-8")
    second = (tmp_path / "still_route_2.svg").read_text(encoding="utf-8")
    assert "Route 1 of 2: Input \u2192 Excitatory \u2192 Readout" in first
    assert "Route 2 of 2: Excitatory \u2192 Inhibitory \u2192 Excitatory" in second
    for svg in (first, second):
        assert "3 of 5 projections are not on this route" in svg
        assert "routes chosen by the author, not found in the activity" in svg
    assert not (tmp_path / "still.svg").exists()


def test_a_scene_checks_its_routes(tmp_path: Path) -> None:
    assert "name them in routes" in "".join(Scene(narrative="R4").problems())
    assert "only narrative 'R4'" in "".join(Scene(routes=[["a", "b"]]).problems())
    assert "at least two populations" in "".join(_scene(routes=[["exc"]]).problems())
    assert "at least two populations" in "".join(_scene(routes=["exc", "inh"]).problems())
    assert "twice" in "".join(_scene(routes=[["a", "b"], ["a", "b"]]).problems())
    assert "projections_drawn" in "".join(_scene(projections_drawn="within_loops").problems())
    # A route chosen after the results is already a result.
    assert "routes_fixed_before_results" in "".join(_scene(status="evidence").problems())
    assert _scene(status="evidence", routes_fixed_before_results=True).problems() == []
    path = tmp_path / "scene.toml"
    path.write_text(dump_scene(_scene()), encoding="utf-8")
    assert load_scene(path) == _scene()


def test_a_route_too_long_to_be_named_is_refused(tmp_path: Path) -> None:
    scene = _scene(routes=[["exc", "inh"] * 9])
    with pytest.raises(SceneError, match="too long to be named"):
        _render(tmp_path / "long", scene)
    assert not (tmp_path / "long").exists()


def test_demo_r4_from_the_command_line(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert main(["demo", "--narrative", "R4", "--no-video", "-o", str(tmp_path)]) == 0
    assert "still_route_2.svg" in capsys.readouterr().out
    numbers = json.loads((tmp_path / "numbers.json").read_text(encoding="utf-8"))
    assert [r["populations"] for r in numbers["routes"]] == demo.ROUTES


def test_the_video_holds_every_route_in_turn(tmp_path: Path) -> None:
    pytest.importorskip("resvg_py")
    pytest.importorskip("imageio_ffmpeg")
    scene = _scene(fps=5, slowdown=1.0)
    result = render_all(
        demo.demo_network(), demo.demo_recording(), demo.demo_design(), scene, tmp_path
    )
    assert result.n_frames == 2 * 3 and result.frames_sha256
    assert (tmp_path / "video.mp4").stat().st_size > 0
    assert (tmp_path / "still_route_2.png").read_bytes()[:4] == b"\x89PNG"
