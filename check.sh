#!/bin/sh
# Lint, type check and test.
set -e
cd "$(dirname "$0")"
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest -q
