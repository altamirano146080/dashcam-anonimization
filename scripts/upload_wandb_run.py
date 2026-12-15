"""Upload a completed Ultralytics YOLO training run to Weights & Biases."""

import argparse
import csv
from pathlib import Path

import cv2
import wandb
import yaml
from ultralytics import YOLO

from src.anonymization.anonymizer import anonymize_frame


def log_val_samples(best_pt: Path, val_dir: Path, num_samples: int, conf: float) -> None:
    """Run inference on validation frames and log blurred + bbox/conf versions to W&B."""
    img_paths = sorted(val_dir.glob("*.jpg")) + sorted(val_dir.glob("*.png"))
    img_paths = img_paths[:num_samples]
    if not img_paths:
        return

    model = YOLO(str(best_pt))
    for img_path in img_paths:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        res = model.predict(frame, conf=conf, verbose=False)[0]
        boxes = [tuple(map(int, b)) for b in res.boxes.xyxy.cpu().tolist()] if res.boxes is not None else []

        blurred_bgr = anonymize_frame(frame, boxes, method="gaussian")
        boxed_bgr = res.plot()  # includes class name + confidence

        wandb.log({
            f"val_blurred/{img_path.stem}": wandb.Image(cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2RGB)),
            f"val_boxes/{img_path.stem}": wandb.Image(cv2.cvtColor(boxed_bgr, cv2.COLOR_BGR2RGB)),
        })


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload a completed YOLO run to W&B.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Path to the YOLO run directory.")
    parser.add_argument("--entity", type=str, required=True, help="W&B entity (team or username).")
    parser.add_argument("--project", type=str, required=True, help="W&B project name.")
    parser.add_argument("--name", type=str, default=None, help="W&B run name (defaults to folder name).")
    parser.add_argument(
        "--val-images-dir",
        type=Path,
        default=Path("data/processed/pp4av_yolo/images/val"),
        help="Directory of validation images to log blurred + bbox/conf samples.",
    )
    parser.add_argument("--num-samples", type=int, default=12, help="Number of validation frames to log.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold for sample inference.")
    args = parser.parse_args()

    run_dir: Path = args.run_dir
    run_name = args.name or run_dir.name
    args_yaml = run_dir / "args.yaml"
    config = yaml.safe_load(args_yaml.read_text()) if args_yaml.exists() else {}

    run = wandb.init(entity=args.entity, project=args.project, name=run_name, config=config)

    results_csv = run_dir / "results.csv"
    if results_csv.exists():
        with open(results_csv, newline="") as f:
            for row in csv.DictReader(f):
                clean = {k.strip(): float(v) for k, v in row.items() if k.strip() != "epoch"}
                epoch = int(float(row["epoch"]))
                wandb.log(clean, step=epoch)

    images = {}
    for img_path in sorted(run_dir.glob("*.jpg")) + sorted(run_dir.glob("*.png")):
        images[img_path.stem] = wandb.Image(str(img_path))
    if images:
        wandb.log(images)

    best_pt = run_dir / "weights" / "best.pt"
    if best_pt.exists():
        artifact = wandb.Artifact(f"{run_name}_model", type="model")
        artifact.add_file(str(best_pt))
        run.log_artifact(artifact)
        if args.val_images_dir.exists():
            log_val_samples(best_pt, args.val_images_dir, args.num_samples, args.conf)

    run.finish()


if __name__ == "__main__":
    main()

