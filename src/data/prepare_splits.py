"""Create leak-free city/domain-based YOLO splits from raw PP4AV data."""

import argparse
from pathlib import Path
import yaml


def prepare_splits(config_path: str) -> None:
    """Partition PP4AV into train/val/test/ood_fisheye and generate data.yaml."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path(cfg["raw_dir"])
    out_dir = Path(cfg["output_dir"])
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw dataset directory not found: {raw_dir}. Run download_pp4av.py first."
        )

    for split_name in cfg["splits"]:
        (out_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    # TODO: Inspect raw PP4AV folder/parquet layout after download, copy/symlink images,
    # validate normalized YOLO labels (0: face, 1: license_plate), and write data.yaml.
    print(f"Initialized split directories under {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare leak-free PP4AV splits.")
    parser.add_argument("--config", default="configs/pp4av_split.yaml")
    args = parser.parse_args()
    prepare_splits(args.config)

