# Luxical Project Justfile
# Use `just <command>` to run commands

# Allow passing args starting with '-' without '--'
set positional-arguments

# The default command is `help`
default: help

# Show available commands
help:
    @just --list

# Set up local R&D Python environment for running examples
setup-dev:
    uv sync --dev --group misc

# Rebuild the native Rust extension in-place (release mode)
build-native:
    uv run maturin develop --release

# Run Rust and Python tests
test:
    @echo "Running Rust tests..."
    cargo test
    @echo "Running Python tests..."
    uv run pytest tests/ -v
    @echo "✅ All tests passed!"

# Clean build artifacts
clean:
    @echo "Cleaning build artifacts..."
    rm -rf dist/
    rm -rf target/
    rm -rf build/
    rm -rf src/luxical.egg-info/
    rm -f src/luxical/_native*.so src/luxical/_native*.pyd
    find . -name "*.pyc" -delete
    find . -name "__pycache__" -delete
    @echo "✅ Clean complete!"

# Lint, format, and type check (one command)
lint:
    # Rust format & clippy
    cargo fmt --check
    cargo clippy --all-targets -- -D warnings
    # Auto-format
    uv run ruff format .
    # Lint and auto-fix where safe
    uv run ruff check --fix .
    # Type check (root + embeval separately — merging eval_luxical into one pyright is very slow)
    uv run pyright
    uv run pyright -p projects/eval_luxical/pyproject.toml

## Native Wheel Compilation (abi3-py311: 4 wheels cover CPython 3.11+) ##

# macOS wheel targets
MACOS_TARGETS := "aarch64-apple-darwin x86_64-apple-darwin"

# Build abi3-py311 wheels for macOS locally
build-luxical-macos-local:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "Building abi3-py311 luxical wheels for macOS locally..."
    for TARGET in {{ MACOS_TARGETS }}; do
      echo "==> Building for $TARGET"
      uv run maturin build --release --target "$TARGET" --compatibility off -o dist
    done
    echo "✅ macOS wheels built in dist/!"

# Build abi3-py311 Linux wheels for x86_64 and aarch64 using Docker
build-luxical-linux-cross:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "Building abi3-py311 Linux wheels for x86_64 and aarch64 via ghcr.io/pyo3/maturin..."
    docker run --rm -v $(pwd):/io --platform linux/amd64 ghcr.io/pyo3/maturin build --release -i python3.11 --target x86_64-unknown-linux-gnu -o /io/dist
    docker run --rm -v $(pwd):/io --platform linux/arm64 ghcr.io/pyo3/maturin build --release -i python3.11 --target aarch64-unknown-linux-gnu -o /io/dist
    echo "✅ Linux wheels built in dist/!"

# Build the luxical wheel for the current platform
build-luxical:
    @echo "Building luxical locally..."
    uv build --wheel
    @echo "✅ Luxical local wheel built!"

# Build all luxical wheels (macOS + Linux)
build-all-wheels: build-luxical-macos-local build-luxical-linux-cross

# Publish luxical wheels to PyPI
publish-wheel-luxical:
    @echo "Publishing luxical wheels to PyPI..."
    uv run twine upload dist/*
    @echo "✅ luxical wheels published!"
