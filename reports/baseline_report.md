# Baseline Report — `YOLO11s @ 1280` (PP4AV)

**Fecha:** 2026-12-15  
**Pesos:** `runs/detect/runs/detect/baseline_yolo11s_1280-2/weights/best.pt`  
**Configuración:** `configs/train_yolo.yaml` (`yolo11s.pt`, `imgsz=1280`, `batch=16`, `epochs=100`, `patience=20`, `seed=42`)

---

## 1. Resumen del Dataset (PP4AV Leak-Free Splits)

| Split | Dominios | Imágenes | Caras (`0`) | Matrículas (`1`) | % Caras `<0.1%` área | % Matrículas `<0.1%` área |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`train`** | `paris`, `netherlands_day`, `netherlands_night` | 2,662 | 3,052 | 6,953 | 96.2% | 82.3% |
| **`val`** | `switzerland`, `zurich` | 422 | 206 | 567 | 92.2% | 93.3% |
| **`test`** | `stuttgart`, `strasbourg` | 119 | 339 | 267 | 82.3% | 76.8% |
| **`ood_fisheye`** | `fisheye` | 244 | 296 | 241 | 98.6% | 92.9% |

**Diagnóstico EDA:** La gran mayoría de las caras (82.3%–98.6%) ocupan menos del `0.1%` del área total de la imagen, lo que convierte la detección de **objetos diminutos** en el principal reto del proyecto.

---

## 2. Métricas Cuantitativas del Baseline

| Split | mAP50 | mAP50-95 | Recall (`face`) | Recall (`license_plate`) | Privacy Coverage (`>=0.5`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`test`** | **0.6181** | **0.3045** | 0.375 | 0.743 | 0.5604 (`face`: 0.3138, `plate`: 0.6888) |
| **`ood_fisheye`** | **0.3625** | **0.1598** | 0.284 | 0.444 | — |

---

## 3. Rendimiento en Vídeo (FPS Benchmarking)

Prueba sobre clip de 1 minuto (1,800 frames) en `src/app.py` / `src/anonymization/video_pipeline.py`:
- **Latencia media:** `30.89 – 31.49 ms/frame`
- **Velocidad:** **`31.8 – 32.4 FPS`** (cumple tiempo real `>= 30 FPS`).

---

## 4. Gráficas y Artefactos de Referencia

- Curvas de entrenamiento y matriz de confusión: `runs/detect/runs/detect/baseline_yolo11s_1280-2/` (`results.png`, `confusion_matrix.png`, `PR_curve.png`).
- Análisis exploratorio e inspección cualitativa: `notebooks/01_eda_and_baseline_eval.ipynb`.

---

## 5. Tabla Comparativa para Próximos Experimentos

| Experimento | Modelo / Cambio | `test` mAP50 | `test` Recall (`face`) | `ood_fisheye` mAP50 | Privacy Coverage | FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline (v1)** | `YOLO11s @ 1280` | 0.6181 | 0.375 | 0.3625 | 0.5604 | 32.4 |
| *Exp 2 (pendiente)* | `YOLO11m` / `RT-DETR-l` | — | — | — | — | — |
| *Exp 3 (pendiente)* | `+ WIDER FACE` / *Augmentations* | — | — | — | — | — |
| *Baseline externo* | `EgoBlur` | — | — | — | — | — |

