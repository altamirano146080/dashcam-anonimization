"""Exploratory data analysis: class balance, bbox scales, and subset counts."""

import argparse
from pathlib import Path
import numpy as np


def _summarize_split(split_dir: Path, labels_dir: Path) -> dict:
    """Compute image count, class counts, and bbox area percentiles for one split."""
    images = list(split_dir.glob("*"))
    areas_by_cls: dict[int, list[float]] = {0: [], 1: []}

    for img_path in images:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        for line in lbl_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            if cls_id in areas_by_cls:
                w, h = float(parts[3]), float(parts[4])
                areas_by_cls[cls_id].append(w * h)

    return {
        "images": len(images),
        "faces": len(areas_by_cls[0]),
        "plates": len(areas_by_cls[1]),
        "face_areas": areas_by_cls[0],
        "plate_areas": areas_by_cls[1],
    }


def _format_area_stats(areas: list[float]) -> str:
    """Format median, p10, p90, and tiny-object (<0.001) percentage."""
    if not areas:
        return "n/a"
    arr = np.array(areas, dtype=float)
    p10, p50, p90 = np.percentile(arr, [10, 50, 90])
    tiny_pct = (arr < 0.001).mean() * 100.0
    return f"p10={p10:.5f} median={p50:.5f} p90={p90:.5f} tiny(<0.1% img)={tiny_pct:.1f}%"


def run_eda(data_dir: str) -> None:
    """Summarize image counts, class distribution, and small-object statistics."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Processed dataset not found: {root}")

    splits = [p.name for p in sorted((root / "images").iterdir()) if p.is_dir()]
    for split in splits:
        stats = _summarize_split(root / "images" / split, root / "labels" / split)
        print(
            f"[{split}] images={stats['images']} | faces={stats['faces']} | plates={stats['plates']}"
        )
        print(f"  face  area: {_format_area_stats(stats['face_areas'])}")
        print(f"  plate area: {_format_area_stats(stats['plate_areas'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run EDA on processed YOLO dataset.")
    parser.add_argument("--data-dir", default="data/processed/pp4av_yolo")
    args = parser.parse_args()
    run_eda(args.data_dir)
