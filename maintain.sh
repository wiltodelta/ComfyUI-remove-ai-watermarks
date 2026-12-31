#!/usr/bin/env bash
# Deterministic two-tier quality gate for ComfyUI-remove-ai-watermarks.
# Modes:
#   ./maintain.sh            fast commit gate (lint + pytest)
#   ./maintain.sh --release  full release gate (or GATE_RELEASE=1): adds workflow JSON & manifest checks

set -euo pipefail
cd "$(dirname "$0")"

MODE="commit"
for arg in "$@"; do
  case "$arg" in
    --release) MODE="release" ;;
    *) echo "usage: $0 [--release]" >&2; exit 2 ;;
  esac
done
if [ "${GATE_RELEASE:-0}" = "1" ]; then
  MODE="release"
fi

if command -v uvx >/dev/null 2>&1; then
  uvx ruff check --select E,F,W --ignore E501 .
elif command -v ruff >/dev/null 2>&1; then
  ruff check --select E,F,W --ignore E501 .
else
  python3 -B -m py_compile __init__.py nodes.py operation_nodes.py
fi

if [ -x ".venv/bin/python" ]; then
  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B -m pytest --durations=10
elif command -v uv >/dev/null 2>&1; then
  PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python 3.13 --with-requirements requirements.txt --with pytest python -B -m pytest --durations=10
else
  PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest --durations=10
fi

if [ "$MODE" = "release" ]; then
  python3 -B - <<'PY'
import json
import tomllib
from pathlib import Path

meta = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
assert meta["project"]["version"], "pyproject.toml missing project.version"
assert meta["tool"]["comfy"]["PublisherId"], "pyproject.toml missing tool.comfy.PublisherId"
for wf in sorted(Path("example_workflows").glob("*.json")):
    json.loads(wf.read_text(encoding="utf-8"))
print("Release manifest and example workflows verified.")
PY
fi
