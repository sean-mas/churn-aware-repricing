#!/bin/bash
# One-command setup and verification: installs uv if needed, syncs the locked
# environment, then runs the test suite as the environment check.
set -euo pipefail

if ! command -v uv &> /dev/null; then
    echo "uv not found. Installing..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    # shellcheck source=/dev/null
    source "$HOME/.local/bin/env"
else
    echo "uv $(uv --version | awk '{print $2}') found."
fi

echo "Syncing the locked environment..."
uv sync --all-groups

echo "Verifying the environment by running the test suite..."
uv run pytest -q

echo
echo "Ready. Reproduce the full experiment with:"
echo "  uv run run_simulation.py --oat-sweep"
echo "  uv run visualize_results.py"
