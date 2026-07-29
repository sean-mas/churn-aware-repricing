#!/bin/bash
set -e

echo "Starting environment setup..."

# Check if uv is installed
if ! command -v uv &> /dev/null; then
    echo "uv is not found. Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source $HOME/.local/bin/env
else
    echo "uv is already installed."
fi

# Sync dependencies
echo "Installing/Syncing dependencies..."
uv sync

# Run verification
echo "Running verification script..."
if [ -f "verify_env.py" ]; then
    uv run verify_env.py
else
    echo "verify_env.py not found, skipping verification."
fi

echo "Setup and verification complete! You can now run your simulations with 'uv run <script>'."
