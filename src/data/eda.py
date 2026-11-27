"""Exploratory data analysis: class balance, bbox scales, and subset counts."""

import argparse
from pathlib import Path


def run_eda(data_dir: str) -> None:
    """Summarize image counts, class distribution, and small-object statistics."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Processed dataset not found: {root}")
    # TODO: Compute per-split image counts, face/plate counts, and bbox area percentiles.
    print(f"EDA ready to run on {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run EDA on processed YOLO dataset.")
    parser.add_argument("--data-dir", default="data/processed/pp4av_yolo")
    args = parser.parse_args()
    run_eda(args.data_dir)

