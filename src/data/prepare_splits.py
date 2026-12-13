"""Create leak-free city/domain-based YOLO splits from raw PP4AV data."""

import argparse
from pathlib import Path
import zipfile
import yaml

IMG_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def _build_domain_to_split(splits_cfg: dict) -> dict[str, str]:
    """Map each city/domain folder name to its target split name."""
    mapping: dict[str, str] = {}
    for split_name, domains in splits_cfg.items():
        for domain in domains:
            mapping[domain] = split_name
    return mapping


def _validate_yolo_label(raw_text: str, valid_classes: set[int]) -> str:
    """Keep only valid normalized YOLO lines (class_id x y w h)."""
    valid_lines: list[str] = []
    for line in raw_text.splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        if cls_id not in valid_classes:
            continue
        coords = [float(v) for v in parts[1:]]
        if all(0.0 <= c <= 1.0 for c in coords):
            valid_lines.append(f"{cls_id} " + " ".join(f"{c:.6f}" for c in coords))
    return "\n".join(valid_lines) + ("\n" if valid_lines else "")


def prepare_splits(config_path: str) -> None:
    """Partition PP4AV into train/val/test/ood_fisheye and generate data.yaml."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path(cfg["raw_dir"])
    out_dir = Path(cfg["output_dir"])
    images_zip = raw_dir / "data" / "images.zip"
    annots_zip = raw_dir / "data" / "annotations.zip"

    if not images_zip.exists() or not annots_zip.exists():
        raise FileNotFoundError(
            f"Expected images.zip and annotations.zip in {raw_dir / 'data'}. "
            "Run download_pp4av.py first."
        )

    domain_to_split = _build_domain_to_split(cfg["splits"])
    valid_classes = {int(k) for k in cfg["classes"].keys()}

    for split_name in cfg["splits"]:
        (out_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    counts = {split_name: 0 for split_name in cfg["splits"]}

    with zipfile.ZipFile(images_zip, "r") as z_img, zipfile.ZipFile(annots_zip, "r") as z_ann:
        ann_names = set(z_ann.namelist())

        for member in z_img.infolist():
            if member.is_dir():
                continue
            rel = Path(member.filename)
            if len(rel.parts) < 2 or rel.suffix.lower() not in IMG_EXTENSIONS:
                continue

            domain = rel.parts[0]
            split_name = domain_to_split.get(domain)
            if split_name is None:
                continue

            stem = f"{domain}_{rel.stem}"
            img_dest = out_dir / "images" / split_name / f"{stem}{rel.suffix.lower()}"
            lbl_dest = out_dir / "labels" / split_name / f"{stem}.txt"

            img_dest.write_bytes(z_img.read(member.filename))

            ann_member = f"{domain}/{rel.stem}.txt"
            if ann_member in ann_names:
                raw_lbl = z_ann.read(ann_member).decode("utf-8", errors="ignore")
                lbl_dest.write_text(_validate_yolo_label(raw_lbl, valid_classes), encoding="utf-8")
            else:
                lbl_dest.write_text("", encoding="utf-8")

            counts[split_name] += 1

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "ood_fisheye": "images/ood_fisheye",
        "names": {int(k): v for k, v in cfg["classes"].items()},
    }
    yaml_path = out_dir / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False)

    print(f"Prepared YOLO splits under {out_dir}: {counts}")
    print(f"Wrote {yaml_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare leak-free PP4AV splits.")
    parser.add_argument("--config", default="configs/pp4av_split.yaml")
    args = parser.parse_args()
    prepare_splits(args.config)
