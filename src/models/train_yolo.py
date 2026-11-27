"""Train a unified face + license_plate detector (YOLO / RT-DETR) using Ultralytics."""

import argparse
import yaml
from ultralytics import YOLO


def train(config_path: str) -> None:
    """Load training config and launch Ultralytics training."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model = YOLO(cfg["model"])
    model.train(
        data=cfg["data_yaml"],
        epochs=cfg["epochs"],
        imgsz=cfg["imgsz"],
        batch=cfg["batch"],
        patience=cfg["patience"],
        device=cfg["device"],
        workers=cfg["workers"],
        project=cfg["project"],
        name=cfg["name"],
        seed=cfg["seed"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train baseline detector.")
    parser.add_argument("--config", default="configs/train_yolo.yaml")
    args = parser.parse_args()
    train(args.config)

