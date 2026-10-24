#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${NUCLEICBERT_ENV_DIR:-$ROOT/env}"
UPSTREAM_URL="https://github.com/KIT-MBS/NucleicBERT.git"
UPSTREAM_TAG="v1.0.0"
UPSTREAM_COMMIT="7beb6b38902ee963a2c514f39b69497fe9201ef9"
DRY_RUN=0
ENV_CREATED=0

if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
elif [[ $# -gt 0 ]]; then
  echo "Unknown option: $1" >&2
  exit 2
fi

run() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if [[ "$DRY_RUN" -eq 0 ]]; then
    "$@"
  fi
}

cd "$ROOT"
printf 'Upstream: %s %s (%s)\n' \
  "$UPSTREAM_URL" "$UPSTREAM_TAG" "$UPSTREAM_COMMIT"
if [[ "$DRY_RUN" -eq 0 ]]; then
  mkdir -p "$ROOT/outputs" "$ROOT/results"
fi

if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  if command -v mamba >/dev/null 2>&1; then
    run mamba create -p "$ENV_DIR" python=3.10 -y
    ENV_CREATED=1
  elif command -v conda >/dev/null 2>&1; then
    run conda create -p "$ENV_DIR" python=3.10 -y
    ENV_CREATED=1
  elif [[ "$DRY_RUN" -eq 1 ]]; then
    echo "+ python3 -m venv $ENV_DIR (fallback: .bootstrap virtualenv)"
  elif python3 -m venv "$ENV_DIR"; then
    ENV_CREATED=1
  else
    echo "python3-venv unavailable; installing virtualenv into .bootstrap" >&2
    run python3 -m pip install --target "$ROOT/.bootstrap" virtualenv
    run env PYTHONPATH="$ROOT/.bootstrap" python3 -m virtualenv "$ENV_DIR"
    ENV_CREATED=1
  fi
fi

ENV_PYTHON="$ENV_DIR/bin/python"
UPSTREAM_DIR="$ROOT/repo/NucleicBERT"
if [[ ! -d "$UPSTREAM_DIR/.git" ]]; then
  run git clone --depth 1 --branch "$UPSTREAM_TAG" "$UPSTREAM_URL" "$UPSTREAM_DIR"
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
  actual_commit="$(git -C "$UPSTREAM_DIR" rev-parse HEAD)"
  if [[ "$actual_commit" != "$UPSTREAM_COMMIT" ]]; then
    echo "NucleicBERT commit mismatch: $actual_commit" >&2
    exit 3
  fi
fi

if [[ "$ENV_CREATED" -eq 1 ]]; then
  run "$ENV_PYTHON" -m pip install --upgrade pip setuptools wheel
fi
run "$ENV_PYTHON" -m pip install -r "$ROOT/requirements.txt"
run "$ENV_PYTHON" -c "import torch, transformers, fastmcp, loguru; print('Dependencies OK')"

echo "NucleicBERT MCP setup complete."
echo "Run the server with: $ENV_PYTHON $ROOT/src/server.py"
