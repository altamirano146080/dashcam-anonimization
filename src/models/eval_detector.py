"""Evaluate detector Recall, mAP@50, mAP@50:95, and anonymization coverage."""

import argparse
from pathlib import Path
import tempfile
import yaml
from ultralytics import YOLO

from src.metrics.privacy_metrics import compute_anonymization_coverage


def _load_gt_boxes(label_path: Path) -> tuple[list[tuple[float, float, float, float]], dict[int, list]]:
    """Load normalized xyxy GT boxes from a YOLO label file."""
    all_boxes: list[tuple[float, float, float, float]] = []
    by_cls: dict[int, list] = {0: [], 1: []}
    if not label_path.exists():
        return all_boxes, by_cls

    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        xc, yc, w, h = map(float, parts[1:])
        box = (xc - w / 2.0, yc - h / 2.0, xc + w / 2.0, yc + h / 2.0)
        all_boxes.append(box)
        if cls_id in by_cls:
            by_cls[cls_id].append(box)
    return all_boxes, by_cls


def _evaluate_privacy_coverage(
    model: YOLO, images_dir: Path, labels_dir: Path, imgsz: int, conf: float = 0.25
) -> None:
    """Compute dataset-level anonymization coverage using privacy_metrics."""
    gt_all, gt_face, gt_plate = [], [], []
    pred_all, pred_face, pred_plate = [], [], []

    image_paths = sorted(images_dir.glob("*"))
    for img_path in image_paths:
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        g_all, g_cls = _load_gt_boxes(lbl_path)
        results = model.predict(str(img_path), conf=conf, imgsz=imgsz, verbose=False)

        p_all, p_face, p_plate = [], [], []
        for b in results[0].boxes:
            box = tuple(b.xyxyn[0].tolist())
            cls_id = int(b.cls[0].item())
            p_all.append(box)
            if cls_id == 0:
                p_face.append(box)
            elif cls_id == 1:
                p_plate.append(box)

        if g_all:
            gt_all.append(compute_anonymization_coverage(g_all, p_all))
        if g_cls[0]:
            gt_face.append(compute_anonymization_coverage(g_cls[0], p_face))
        if g_cls[1]:
            gt_plate.append(compute_anonymization_coverage(g_cls[1], p_plate))

    avg = lambda xs: sum(xs) / len(xs) if xs else 1.0
    cov_all, cov_face, cov_plate = avg(gt_all), avg(gt_face), avg(gt_plate)
    print(
        f"  Privacy Coverage (>=0.5): all={cov_all:.4f} | "
        f"face={cov_face:.4f} | license_plate={cov_plate:.4f}"
    )
    return cov_all, cov_face, cov_plate


def evaluate(
    weights: str,
    data_yaml: str,
    split: str = "test",
    imgsz: int = 1280,
    conf: float = 0.25,
    wandb_project: str | None = None,
    wandb_entity: str | None = None,
    wandb_name: str | None = None,
) -> None:
    """Run Ultralytics validation and privacy coverage on a specified split."""
    model = YOLO(weights)
    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if split not in cfg:
        raise ValueError(f"Split '{split}' not found in {data_yaml}")

    root = Path(cfg.get("path", Path(data_yaml).parent.resolve()))
    images_dir = root / cfg[split]
    labels_dir = root / "labels" / Path(cfg[split]).name

    if split in {"train", "val", "test"}:
        metrics = model.val(data=data_yaml, split=split, imgsz=imgsz)
    else:
        tmp_cfg = {
            "path": str(root),
            "train": cfg.get("train", "images/train"),
            "val": cfg.get("val", "images/val"),
            "test": cfg[split],
            "names": cfg["names"],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as tmp:
            yaml.safe_dump(tmp_cfg, tmp, sort_keys=False)
            tmp_path = tmp.name

        try:
            metrics = model.val(data=tmp_path, split="test", imgsz=imgsz)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    print(f"[{split}] mAP50={metrics.box.map50:.4f} mAP50-95={metrics.box.map:.4f}")
    cov_all, cov_face, cov_plate = _evaluate_privacy_coverage(model, images_dir, labels_dir, imgsz=imgsz, conf=conf)

    if wandb_project:
        import wandb

        run = wandb.init(
            entity=wandb_entity,
            project=wandb_project,
            name=wandb_name or f"eval_{split}_conf{conf}",
            id=wandb_name,
            resume="allow" if wandb_name else None,
            config={"weights": weights, "split": split, "imgsz": imgsz, "conf": conf},
        )
        run.log({
            f"{split}/mAP50": float(metrics.box.map50),
            f"{split}/mAP50-95": float(metrics.box.map),
            f"{split}/privacy_cov_all": cov_all,
            f"{split}/privacy_cov_face": cov_face,
            f"{split}/privacy_cov_plate": cov_plate,
        })
        run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate detector on a split.")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data-yaml", default="data/processed/pp4av_yolo/data.yaml")
    parser.add_argument("--split", default="test")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-name", default=None)
    args = parser.parse_args()
    evaluate(
        args.weights,
        args.data_yaml,
        args.split,
        args.imgsz,
        args.conf,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_name=args.wandb_name,
    )
