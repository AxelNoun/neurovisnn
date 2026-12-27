"""The gallery of the site shows the set compared across systems, whole and nothing else."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "gallery.md"


@pytest.fixture
def scripts(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import make_gallery
    import render_check_set

    yield make_gallery, render_check_set
    sys.modules.pop("make_gallery", None)
    sys.modules.pop("render_check_set", None)


def test_the_gallery_shows_every_member_of_the_set_and_no_other(scripts) -> None:
    _, check_set = scripts
    page = PAGE.read_text(encoding="utf-8")
    # A rendering added to the set must be added to the page, or this fails.
    assert set(re.findall(r"renders/(\w+)/", page)) == set(check_set.COVERS)


def test_each_member_has_a_still_and_the_three_linked_files(scripts) -> None:
    make_gallery, check_set = scripts
    page = PAGE.read_text(encoding="utf-8")
    for name in check_set.COVERS:
        # The still is a Markdown picture: the build of the site stops if it is missing.
        assert re.search(rf"!\[[^\]]+\]\(_generated/renders/{name}/still\w*\.png\)", page), name
        for file in make_gallery.LINKED:
            assert f'href="renders/{name}/{file}"' in page, (name, file)


def test_a_rendering_without_its_files_is_reported(scripts, tmp_path: Path) -> None:
    make_gallery, _ = scripts
    assert make_gallery.missing(tmp_path) == [*make_gallery.LINKED, make_gallery.STILLS]
    for file in ("still_route_1.png", *make_gallery.LINKED):
        (tmp_path / file).write_bytes(b"")
    assert make_gallery.missing(tmp_path) == []
    assert make_gallery.shown(tmp_path) == ["still_route_1.png", *make_gallery.LINKED]


def test_the_gallery_is_not_written_when_a_member_is_missing(
    scripts, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    make_gallery, _ = scripts
    target = tmp_path / "site" / "renders"
    monkeypatch.setattr(make_gallery, "GALLERY", target)
    monkeypatch.setattr(sys, "argv", ["make_gallery.py", "--rendered", str(tmp_path / "empty")])
    assert make_gallery.main() == 1
    assert not target.exists()
    assert "The gallery was not written" in capsys.readouterr().out
