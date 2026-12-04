#!/usr/bin/env bash
# Set up a working copy: virtual environment, install, checks, tests, demo.
# Usage, from the repository root:  ./scripts/bootstrap.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON="${PYTHON:-python3}"
if ! "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
    echo "Python 3.11 or later is required. Found: $("$PYTHON" --version 2>&1)" >&2
    echo "Set PYTHON to another interpreter, for instance: PYTHON=python3.12 $0" >&2
    exit 1
fi

echo "== 1/5 virtual environment (.venv)"
[ -d .venv ] || "$PYTHON" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --quiet --upgrade pip

echo "== 2/5 install (core, video, NIR, development tools)"
python -m pip install --quiet -e ".[dev,video,nir]"

echo "== 3/5 check the installation"
neurovisnn doctor

echo "== 4/5 tests"
pytest -q

echo "== 5/5 demo"
neurovisnn demo -o out/demo

echo
echo "Done. Open out/demo/video.mp4"
echo "Next time, activate the environment with:  source .venv/bin/activate"
