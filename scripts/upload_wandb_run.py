"""Upload a completed Ultralytics YOLO training run to Weights & Biases."""

import argparse
import csv
from pathlib import Path

import wandb
import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload a completed YOLO run to W&B.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Path to the YOLO run directory.")
    parser.add_argument("--entity", type=str, required=True, help="W&B entity (team or username).")
    parser.add_argument("--project", type=str, required=True, help="W&B project name.")
    parser.add_argument("--name", type=str, default=None, help="W&B run name (defaults to folder name).")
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

    run.finish()


if __name__ == "__main__":
    main()

