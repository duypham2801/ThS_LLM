#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# uv
if ! command -v uv &>/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source "$HOME/.local/bin/env"
fi

# venv
[ ! -d ".venv" ] && uv venv --python 3.10
source .venv/bin/activate

# build tools (cần cho --no-build-isolation)
uv pip install setuptools wheel

# dependencies từ pyproject.toml
uv sync

echo "Done. Activate: source .venv/bin/activate"
