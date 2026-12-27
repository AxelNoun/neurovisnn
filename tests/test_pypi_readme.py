"""The description shown on PyPI: README.md with no relative link left, and a release workflow."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPOSITORY = "AxelNoun/neurovisnn"
#: The tag of a version, as the substitutions of pyproject.toml write it.
TAG = "v$HFPR_VERSION"


def _config() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as file:
        project = tomllib.load(file)
    return project["tool"]["hatch"]["metadata"]["hooks"]["fancy-pypi-readme"]


def _description() -> str:
    """README.md after the substitutions of pyproject.toml, applied as the build plug-in does."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for substitution in _config()["substitutions"]:
        text = re.sub(substitution["pattern"], substitution["replacement"], text)
    return text


def _targets(text: str) -> list[str]:
    return re.findall(r"\]\(([^)]+)\)", text)


def test_the_readme_is_the_only_source_of_the_description() -> None:
    config = _config()
    assert config["content-type"] == "text/markdown"
    assert config["fragments"] == [{"path": "README.md"}]


def test_no_relative_link_is_left_for_pypi() -> None:
    # PyPI shows the description outside the repository: a relative link or
    # picture added to the README later must still come out absolute.
    relative = [t for t in _targets(_description()) if not t.startswith(("https://", "http://"))]
    assert relative == []


def test_the_readme_has_relative_links_to_rewrite() -> None:
    # Guards the test above: it would pass on a README without any relative link.
    targets = _targets((ROOT / "README.md").read_text(encoding="utf-8"))
    assert "docs/assets/demo.gif" in targets
    assert "#what-works-today" in targets
    assert "LICENSE" in targets


def test_pictures_and_pages_point_at_the_tag_of_the_version() -> None:
    targets = _targets(_description())
    raw = f"https://raw.githubusercontent.com/{REPOSITORY}/{TAG}/"
    blob = f"https://github.com/{REPOSITORY}/blob/{TAG}/"
    assert f"{raw}docs/assets/demo.gif" in targets
    assert f"{blob}docs/notation.md" in targets
    assert f"{blob}LICENSE" in targets
    assert f"{blob}README.md#what-works-today" in targets
    # Nothing of the repository is linked at a moving branch.
    ours = [t for t in targets if f"/{REPOSITORY}/" in t]
    assert ours
    assert all(f"/{TAG}/" in t for t in ours), ours


def test_links_to_other_sites_are_left_alone() -> None:
    readme = _targets((ROOT / "README.md").read_text(encoding="utf-8"))
    after = _targets(_description())
    elsewhere = [t for t in readme if t.startswith("https://")]
    assert elsewhere
    assert all(t in after for t in elsewhere)


def test_the_release_workflow_publishes_the_checked_build_only() -> None:
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    # No token is stored: PyPI trusts the workflow itself (trusted publishing).
    assert "id-token: write" in workflow
    assert "password:" not in workflow
    assert "secrets." not in workflow
    assert "twine check --strict dist/*" in workflow
    # The real index only from a published release, the test index only by hand.
    assert "github.event_name == 'release'" in workflow
    assert "github.event_name == 'workflow_dispatch'" in workflow
    assert "repository-url: https://test.pypi.org/legacy/" in workflow
