"""Evaluate detector Recall, mAP@50, mAP@50:95, and subset breakdowns (night, fisheye)."""

import argparse
from ultralytics import YOLO


def evaluate(weights: str, data_yaml: str, split: str = "test", imgsz: int = 1280) -> None:
    """Run Ultralytics validation on a specified split."""
    model = YOLO(weights)
    metrics = model.val(data=data_yaml, split=split, imgsz=imgsz)
    print(f"[{split}] mAP50={metrics.box.map50:.4f} mAP50-95={metrics.box.map:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate detector on a split.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data-yaml", default="data/processed/pp4av_yolo/data.yaml")
    parser.add_argument("--split", default="test")
    parser.add_argument("--imgsz", type=int, default=1280)
    args = parser.parse_args()
    evaluate(args.weights, args.data_yaml, args.split, args.imgsz)

