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

## Quickstart

```bash
# 1. Create environment and install dependencies with uv
uv sync

# 2. Download PP4AV and build leak-free domain splits
uv run python -m src.data.download_pp4av
uv run python -m src.data.prepare_splits --config configs/pp4av_split.yaml
```

