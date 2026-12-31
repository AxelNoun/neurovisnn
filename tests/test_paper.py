"""The article says what the result files say."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

from neurovisnn.core import notation

PAPER = Path(__file__).resolve().parents[1] / "paper"
if not PAPER.is_dir():
    pytest.skip("paper/ is not in this copy of the repository", allow_module_level=True)

spec = importlib.util.spec_from_file_location("paper_build", PAPER / "build.py")
paper_build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paper_build)


def test_the_article_is_up_to_date_with_the_result_files():
    assert paper_build.main(["--check"]) == 0


def test_a_changed_result_makes_the_article_out_of_date(monkeypatch):
    load = paper_build._load

    def changed(path):
        data = load(path)
        if path == "order/results/summary.json":
            data["accuracy"]["mean"] = 0.80
        return data

    monkeypatch.setattr(paper_build, "_load", changed)
    assert paper_build.main(["--check"]) == 1


def test_a_name_without_a_result_is_refused(monkeypatch, tmp_path):
    source = tmp_path / "article.src.md"
    source.write_text("{{no_such_result}}", encoding="utf-8")
    monkeypatch.setattr(paper_build, "SOURCE", source)
    with pytest.raises(SystemExit, match="no_such_result"):
        paper_build.build()


def test_every_reference_is_cited_and_every_citation_is_listed():
    body, references = paper_build.build().split("## References")
    listed = {
        (name, year)
        for name, year in re.findall(r"^- (\w[\w-]*), .*?\((\d{4})\)", references, re.MULTILINE)
    }
    # "Senk et al. (2022)", "(Senk et al., 2022)", "(Gewaltig & Diesmann, 2007)"
    cited = set(re.findall(r"(\w[\w-]*)(?: et al\.| (?:and|&) \w+),? \(?(\d{4})\)?", body))
    assert cited == listed


def test_a_typed_number_must_still_be_in_its_source(monkeypatch):
    monkeypatch.setitem(paper_build.TYPED, "83.2 ± 1.3 %", ("references/order/README.md", "83.3"))
    with pytest.raises(SystemExit, match=r"83\.2"):
        paper_build.build()


def test_every_figure_of_the_article_is_there_and_the_legend_is_the_current_one():
    named = re.findall(r"!\[Figure \d\]\((figures/figure_\d\.png)\)", paper_build.build())
    assert len(named) == 5
    for name in named:
        assert (PAPER / name).is_file() and (PAPER / name).with_suffix(".svg").is_file()
    assert (PAPER / "figures/figure_1.svg").read_text(encoding="utf-8") == notation.legend_svg()
