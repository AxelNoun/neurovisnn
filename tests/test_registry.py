"""Modules are plug-ins: one can be added without changing the core."""

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from neurovisnn.core import registry
from neurovisnn.core.registry import ModuleSpec, Quantity


def _install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, source: str) -> None:
    """Fake an installed distribution exposing one module, without pip."""
    package = f"nv_plugin_{name}"
    (tmp_path / f"{package}.py").write_text(textwrap.dedent(source), encoding="utf-8")
    info = tmp_path / f"{package}-0.0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {package}\nVersion: 0.0.0\n", encoding="utf-8"
    )
    (info / "entry_points.txt").write_text(
        f"[{registry.ENTRY_POINT_GROUP}]\n{name} = {package}:MODULE\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))


def test_builtin_modules_are_found() -> None:
    modules, problems = registry.discover()
    assert {"train", "circuit"} <= set(modules)
    assert problems == []
    assert modules["train"].question == "Is the network training properly?"


def test_a_third_party_module_plugs_in_without_touching_the_core(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(
        tmp_path,
        monkeypatch,
        "energy",
        """
        from neurovisnn.core.registry import ModuleSpec
        MODULE = ModuleSpec(
            name="energy",
            question="What does the network cost on a given chip?",
            requires=("network", "recording"),
        )
        """,
    )
    modules, problems = registry.discover()
    assert problems == []
    assert modules["energy"].status == "planned"
    assert {"train", "circuit"} <= set(modules)


def test_a_broken_module_is_reported_and_does_not_take_the_tool_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(tmp_path, monkeypatch, "broken", "raise RuntimeError('boom')\n")
    modules, problems = registry.discover()
    assert "broken" not in modules and "circuit" in modules
    assert any("broken" in p and "boom" in p for p in problems)


def test_a_module_that_is_not_a_spec_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(tmp_path, monkeypatch, "wrong", "MODULE = 42\n")
    modules, problems = registry.discover()
    assert "wrong" not in modules
    assert any("does not expose a ModuleSpec" in p for p in problems)


def test_spec_problems() -> None:
    spec = ModuleSpec(
        name="not a name",
        question="No question mark",
        requires=("network", "magic"),
        quantities=(Quantity("q", "Hz", "x"), Quantity("q", "Hz", "y")),
        status="validated",
    )
    text = "\n".join(spec.problems())
    assert "Python identifier" in text
    assert "ending with '?'" in text
    assert "unknown required input" in text
    assert "share a name" in text
    assert "requires every quantity to be validated" in text


def test_builtin_specs_are_honest_about_validation() -> None:
    modules, _ = registry.discover()
    # Each indicator of the train module has its oracle in tests/test_train_indicators.py.
    assert modules["train"].status == "experimental"
    assert {q.name for q in modules["train"].quantities if q.validated} == {
        "dead_neuron_ratio",
        "layer_sparsity",
        "temporal_gradient_signature",
    }
    assert all("to be set" not in q.unit for q in modules["train"].quantities)
    validated = {q.name for q in modules["circuit"].quantities if q.validated}
    assert validated == {"population_rate", "synaptic_input"}


def test_applicable() -> None:
    spec = ModuleSpec("m", "Why?", requires=("network", "recording"))
    assert registry.applicable(spec, {"network", "recording", "design"})
    assert not registry.applicable(spec, {"network"})
