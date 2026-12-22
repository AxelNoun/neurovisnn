"""scripts/render_check_set.py: the set compared across systems leaves nothing out."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from neurovisnn.core.layout import LAYOUTS
from neurovisnn.core.scene import NARRATIVES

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
