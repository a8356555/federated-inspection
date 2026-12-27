#!/usr/bin/env bash
# Format, lint, types, tests. Uses only what is already installed in .venv.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYRIGHT_PYTHON_IGNORE_WARNINGS=1 # do not go online to look for a newer version
export PATH="$PWD/.venv/bin:$PATH"

ruff format --check .
ruff check .
pyright
python -m unittest discover -s tests -t . "$@"
