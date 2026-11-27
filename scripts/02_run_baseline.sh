#!/usr/bin/env bash
set -euo pipefail

uv run python -m src.models.train_yolo --config configs/train_yolo.yaml

