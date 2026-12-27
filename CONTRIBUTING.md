# Contributing

Thank you for looking. The project is young; the most useful contributions today are bug reports, pointers to existing tools that already do part of the job, and schematics that the notation cannot express.

## Setting up

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\Activate.ps1
pip install -e ".[dev,video,nir]"
neurovisnn doctor
```

Or run `scripts/bootstrap.sh` (Linux, macOS) or `scripts\bootstrap.ps1` (Windows).

## Before opening a pull request

```bash
ruff format .
ruff check .
pytest
```

All three must pass. If you changed anything that is drawn, also run `python scripts/make_assets.py` and look at the pictures.

If you changed the documentation, build the site and read the page you changed (Python 3.13 or later):

```bash
pip install -r docs/requirements.txt
python scripts/make_gallery.py    # the renderings of the gallery, 7 to 25 minutes, once
sphinx-build -W -b html docs out/site
```

## Rules

These are checked in review. Most are also checked by tests.

1. **No number on screen without an oracle.** A derived quantity comes with a test on a case whose answer is known by construction. Until then its `validated` flag is false.
2. **No rendering without an audit.** What is displayed is recomputed from the raw data by a second code path.
3. **Deterministic.** No wall-clock time, no unseeded randomness, no system font, no dependence on dictionary order from outside.
4. **One notation.** Do not give an existing sign a second meaning. An extension goes into the legend first.
5. **The core knows no scientific question.** If a change to `core/` mentions a specific analysis, it belongs in a module.
6. **Reuse first.** Before writing something, look for a library that does it. A new dependency must be under a permissive licence (MIT, BSD, Apache-2.0) and optional unless the core cannot work without it.
7. **Public or synthetic data only.** Nothing unpublished, nothing received in confidence: not in code, tests, examples, documentation or commit messages.
8. **Say what does not work.** The README table "What works today" is updated in the same pull request as the code.

## Style

- Code, comments and public documentation in English.
- Docstrings say what a function is for and what it does not do; comments explain why.
- Errors tell the user what to do next.
- Command-line output is plain ASCII.

## Adding a module

See [docs/modules.md](docs/modules.md).

## Decisions

Design decisions are recorded in `docs/gouvernance/DECISIONS.md` (in French, the working language of the maintainer). A change that reverses one says so and adds an entry.
