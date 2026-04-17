#!/usr/bin/env bash
# Environment setup script for pyfetto testing
# Used by: Jenkinsfile, manual testing (the Dockerfile reimplements these steps inline)
set -euo pipefail

echo "Installing curl..."
if ! command -v curl &> /dev/null; then
    apt-get update && apt-get install -y curl
fi

echo "Installing uv..."
if ! command -v uv &> /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi

echo "Sourcing uv environment..."
if [ -f "$HOME/.local/bin/env" ]; then
    . "$HOME/.local/bin/env"
fi

echo "Installing Python dependencies..."
uv sync --frozen --group dev

echo "Downloading trace_processor..."
if [ ! -f "./trace_processor" ]; then
    curl -LO https://get.perfetto.dev/trace_processor
    chmod +x trace_processor
fi

export TRACE_PROCESSOR_SHELL="$PWD/trace_processor"
export PATH="$PWD:$PATH"

echo "Environment setup complete!"
