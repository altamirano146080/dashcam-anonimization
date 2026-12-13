# Dashcam & Urban Anonymization (UPNA 2026/27)

Final Project for the University Master's Degree in Machine Learning (UPNA).  
**Team Members:** Odei Martinez de Morentin & Ruth Altamirano.

## Goal
Design, train, and evaluate an end-to-end computer vision pipeline to detect **faces (`0`)** and **license plates (`1`)** in urban images and video streams, apply privacy-preserving anonymization, and analyze the trade-off between **privacy protection (Recall / Anonymization Coverage)**, **visual quality**, and **real-time efficiency (FPS / latency)**.

## Project Structure

```text
dashcam-anonimization/
├── configs/                  # Dataset splits, training & anonymizer configs
├── data/
│   ├── raw/                  # Raw datasets (PP4AV, WIDER FACE, etc.)
│   ├── processed/            # Leak-free YOLO-format splits (train/val/test/ood)
│   └── videos/               # Self-recorded qualitative test clips (Pamplona)
├── notebooks/                # Exploratory analysis & failure mode visualization
├── runs/                     # Training logs, predictions, and evaluation outputs
├── scripts/                  # End-to-end shell pipelines
├── src/
│   ├── data/                 # Download, leak-free domain splitting, EDA
│   ├── models/               # YOLO/RT-DETR training, subset eval, baselines (EgoBlur)
│   ├── anonymization/        # Blur, pixelation, mosaic & video inference pipeline
│   └── metrics/              # Privacy coverage & small-object recall metrics
└── weights/                  # Saved checkpoints and exported ONNX/TensorRT models
```

---

## Quickstart (For New Contributors)

### 1. Environment Setup
```bash
uv sync
```

### 2. Data Download, Leak-Free Splits & EDA
PP4AV is partitioned by city/domain (`configs/pp4av_split.yaml`) to prevent frame-level data leakage:
- `train` (2,662 imgs): `paris`, `netherlands_day`, `netherlands_night`
- `val` (422 imgs): `switzerland`, `zurich`
- `test` (119 imgs): `stuttgart`, `strasbourg`
- `ood_fisheye` (244 imgs): `fisheye`

Run the full data setup:
```bash
bash scripts/01_setup_data.sh
```
Or step by step:
```bash
uv run python -m src.data.download_pp4av
uv run python -m src.data.prepare_splits --config configs/pp4av_split.yaml
uv run python -m src.data.eda --data-dir data/processed/pp4av_yolo
```

### 3. Train Baseline Detector
```bash
bash scripts/02_run_baseline.sh
```
This trains `YOLO11s` at `imgsz=1280` using `configs/train_yolo.yaml` and saves checkpoints under `runs/detect/.../weights/best.pt`.

### 4. Evaluate Detector & Privacy Coverage
Evaluate `mAP50`, `mAP50-95`, and `Anonymization Coverage (>=0.5)` on `test` or `ood_fisheye`:
```bash
uv run python -m src.models.eval_detector \
  --weights runs/detect/runs/detect/baseline_yolo11s_1280-2/weights/best.pt \
  --split test

uv run python -m src.models.eval_detector \
  --weights runs/detect/runs/detect/baseline_yolo11s_1280-2/weights/best.pt \
  --split ood_fisheye
```

### 5. Run Video Anonymization Pipeline
Anonymize faces and license plates in a video (`gaussian`, `pixelate`, or `mosaic`) and benchmark FPS:
```bash
uv run python -m src.anonymization.video_pipeline \
  --weights runs/detect/runs/detect/baseline_yolo11s_1280-2/weights/best.pt \
  --input data/videos/tu_video.mp4 \
  --output runs/test_anon_faces_plates.mp4 \
  --method gaussian
```

---

## Current Project Status & Baseline Results

### Implemented
- **Data pipeline:** `download_pp4av.py`, `prepare_splits.py` (leak-free YOLO splits + `data.yaml`), and `eda.py`.
- **Training & Evaluation:** `train_yolo.py`, `eval_detector.py` (supports custom splits like `ood_fisheye` and computes `privacy_metrics.py`).
- **Anonymization:** `anonymizer.py` (`gaussian`, `pixelate`, `mosaic` with bbox padding) and `video_pipeline.py` (frame-by-frame inference + FPS benchmarking).

### Baseline Metrics (`YOLO11s @ 1280`)
| Split | mAP50 | mAP50-95 | Recall (`face`) | Recall (`license_plate`) | Privacy Coverage (`>=0.5`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`test`** | 0.6181 | 0.3045 | 0.375 | 0.743 | 0.5604 (`face`: 0.3138, `plate`: 0.6888) |
| **`ood_fisheye`** | 0.3625 | 0.1598 | 0.284 | 0.444 | — |

**Key EDA finding:** Over 82–98% of faces and 76–93% of license plates occupy `< 0.1%` of the image area, which explains the low face recall and the domain-shift drop on `ood_fisheye`.

### Next Steps (Roadmap)
1. **Improve small-object & fisheye recall:** Experiment with larger/specialized detectors (RT-DETR, YOLO11m/l), tiling/SAHI, or auxiliary face datasets (e.g., WIDER FACE).
2. **External baselines:** Implement `src/models/baselines.py` (e.g., EgoBlur) for standardized comparison on `test` and `ood_fisheye`.
3. **Deployment & speed optimization:** Export models to ONNX/TensorRT and benchmark FPS vs. visual quality trade-offs.
