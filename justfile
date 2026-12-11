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

# Run tests
test:
    @echo "Running Python tests..."
    uv run pytest tests/ -v
    # @echo "Running Rust tests..."  # Currently no rust tests.
    # cd arrow_tokenize && cargo test
    @echo "✅ All tests passed!"

# Clean build artifacts
clean:
    @echo "Cleaning build artifacts..."
    rm -rf dist/
    rm -rf arrow_tokenize/dist/
    rm -rf arrow_tokenize/target/
    rm -rf build/
    rm -rf src/luxical.egg-info/
    find . -name "*.pyc" -delete
    find . -name "__pycache__" -delete
    @echo "✅ Clean complete!"

# Lint, format, and type check (one command)
lint:
    # Auto-format
    uv run ruff format .
    # Lint and auto-fix where safe
    uv run ruff check --fix .
    # Type check (root + embeval separately — merging eval_luxical into one pyright is very slow)
    uv run pyright
    uv run pyright -p projects/eval_luxical/pyproject.toml

## Arrow Tokenize Compilation (macos and Linux only for now) ##

# macOS wheel targets (x86_64 just in case)
MACOS_TARGETS := "aarch64-apple-darwin x86_64-apple-darwin"

# Build arrow_tokenize abi3 wheels for macOS locally (covers CPython 3.11+)
build-arrow-tokenize-macos-local:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "Building cp311-abi3 wheels for macOS locally (covers CPython 3.11–3.14)..."
    cd arrow_tokenize
    for TARGET in {{ MACOS_TARGETS }}; do
    echo "==> Building abi3 wheel on $TARGET"
    uv run \
      -p 3.11 \
      --group build \
      maturin build \
      --release \
      --target="$TARGET" \
      --compatibility off
    done
    echo "✅ MacOS abi3 wheels built in arrow_tokenize/target/wheels/!"

# Build Linux abi3 wheels for multiple architectures using Docker (covers CPython 3.11+)
build-arrow-tokenize-linux-cross:
    #!/usr/bin/env bash
    set -euo pipefail
    echo "🐧 Building Linux cp311-abi3 wheels for x86_64 and aarch64 via ghcr.io/pyo3/maturin docker image..."
    echo "==> Building abi3 wheel (x86_64)..."
    docker run --rm -v $(pwd)/arrow_tokenize:/io --platform linux/amd64 ghcr.io/pyo3/maturin build --release -i python3.11 --target x86_64-unknown-linux-gnu
    echo "==> Building abi3 wheel (aarch64)..."
    docker run --rm -v $(pwd)/arrow_tokenize:/io --platform linux/arm64 ghcr.io/pyo3/maturin build --release -i python3.11 --target aarch64-unknown-linux-gnu
    echo "✅ Linux cross-compilation complete! Wheels in arrow_tokenize/target/wheels/"

## Luxical/combined Compilation ##

# Build the luxical wheel
build-luxical:
    @echo "Building luxical locally..."
    uv build --wheel
    @echo "✅ Luxical local wheels built!"

# Build all arrow_tokenize wheels
build-arrow-tokenize: build-arrow-tokenize-macos-local build-arrow-tokenize-linux-cross

# Publish arrow tokenize wheels to PyPI
publish-wheel-arrow-tokenize:
    @echo "Publishing arrow_tokenize wheels to PyPI..."
    uv run twine upload arrow_tokenize/target/wheels/*
    @echo "✅ arrow_tokenize wheels published!"

# Publish luxical wheel to PyPI
publish-wheel-luxical:
    @echo "Publishing luxical wheel to PyPI..."
    uv run twine upload dist/*
    @echo "✅ luxical wheel published!"
