#!/usr/bin/env bash
set -euo pipefail

uv run python -m src.data.download_pp4av
uv run python -m src.data.prepare_splits --config configs/pp4av_split.yaml
uv run python -m src.data.eda --data-dir data/processed/pp4av_yolo

