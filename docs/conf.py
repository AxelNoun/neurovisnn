"""Sphinx configuration of the documentation site.

Consumes: the Markdown pages of this folder, ``README.md``, ``CHANGELOG.md`` and
``CONTRIBUTING.md`` at the root (included, not copied), and the renderings that
``scripts/make_gallery.py`` writes into ``docs/_generated/``.
Produces: the site, in the folder given to ``sphinx-build``.

Build from the root of the repository:

    pip install -e ".[video,nir]" -r docs/requirements.txt
    python scripts/make_gallery.py
    sphinx-build -W -b html docs out/site

``-W`` turns a warning into an error: a broken link or a missing picture stops
the build. The pages are the files that GitHub shows; nothing is written twice.
"""

from __future__ import annotations

from pathlib import Path

from docutils import nodes
from sphinx import addnodes

from neurovisnn import __version__

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
REPOSITORY = "https://github.com/AxelNoun/neurovisnn"
BRANCH = "main"
#: Files of the root that the site shows as a page of their own.
PAGES_OF_ROOT_FILES = {"CONTRIBUTING.md": "contributing", "CHANGELOG.md": "changelog"}
#: Folders of docs/ that are not pages of the site (see exclude_patterns).
NOT_ON_THE_SITE = ("gouvernance",)

project = "Neurovisnn"
author = "Axel Coiffard-Donaty"
project_copyright = "2026, Axel Coiffard-Donaty"
version = release = __version__

extensions = ["myst_parser"]
source_suffix = {".md": "markdown"}
root_doc = "index"
language = "en"

# docs/gouvernance is the working record of the project, in French: it stays in
# the repository and is not a page of the site. docs/_generated holds the files
# of the gallery, copied as they are (html_extra_path), not read as pages.
exclude_patterns = ["gouvernance", "_generated", "requirements.txt"]

# Anchors for the headings down to level 3, as GitHub makes them: the links of
# the README to its own sections ("#what-works-today") keep working.
myst_heading_anchors = 3

html_theme = "furo"
html_title = f"Neurovisnn {__version__}"
# The videos, the interactive pages and the numbers of the gallery: copied to
# the root of the site, so that they are served as rendered, byte for byte.
html_extra_path = ["_generated"]


def _file_linked(node: addnodes.pending_xref, docname: str) -> Path | None:
    """The file of the repository that a relative link of a page points to, if there is one."""
    target = str(node.get("reftarget", ""))
    if not target or "://" in target or target.startswith("#"):
        return None
    # A link is written relative to the file that holds it: for a page that
    # includes README.md, that file is at the root, not in docs/.
    written_in = Path(node.source).parent if node.source else (DOCS / docname).parent
    for base in (written_in, (DOCS / docname).parent):
        for name in (target, f"{target}.md"):  # MyST drops the suffix of a page
            path = (base / name).resolve()
            if path.exists() and path.is_relative_to(ROOT):
                return path
    return None


def link_to_the_repository(app, doctree) -> None:
    """Point the links that leave the site at the repository.

    The pages are written for GitHub, where ``[LICENSE](LICENSE)`` or
    ``[gouvernance/PALIERS.md](gouvernance/PALIERS.md)`` open a file of the
    repository. The site does not hold these files: without this, each such
    link is a warning and a dead link. Links to a file under docs/ that is not
    a page (an example to download) are left to MyST.
    """
    docname = app.env.docname
    for node in list(doctree.findall(addnodes.pending_xref)):
        if node.get("reftype") != "myst":
            continue
        path = _file_linked(node, docname)
        if path is None:
            continue
        relative = path.relative_to(ROOT)
        inside_docs = relative.parts[0] == DOCS.name
        if inside_docs and (len(relative.parts) < 2 or relative.parts[1] not in NOT_ON_THE_SITE):
            continue
        page = PAGES_OF_ROOT_FILES.get(relative.as_posix())
        if page is not None:
            uri = app.builder.get_relative_uri(docname, page)
            link = nodes.reference("", "", *node.children, refuri=uri, internal=True)
        else:
            kind = "tree" if path.is_dir() else "blob"
            uri = f"{REPOSITORY}/{kind}/{BRANCH}/{relative.as_posix()}"
            link = nodes.reference("", "", *node.children, refuri=uri)
        node.replace_self(link)


def setup(app) -> None:
    app.connect("doctree-read", link_to_the_repository)
