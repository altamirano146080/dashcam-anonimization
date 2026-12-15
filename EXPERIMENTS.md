# Registro de Experimentos — Dashcam & Urban Anonymization

Diario de hipótesis, cambios, métricas y conclusiones para el informe final.

## Resumen de Experimentos

| ID | Fecha | Autor | Cambio / Hipótesis | Config / Notas | `mAP50` (`test`) | `mAP50-95` (`test`) | `Recall` (`face`) | `Recall` (`plate`) | `Privacy Cov` (`>=0.5`) | `mAP50` (`ood_fisheye`) | FPS | Conclusión |
| :--- | :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `exp00` | — | Equipo | **Baseline:** `YOLO11s @ 1280` | `configs/train_yolo.yaml` | 0.6181 | 0.3045 | 0.375 | 0.743 | 0.5604 (`face`: 0.3138, `plate`: 0.6888) | 0.3625 | — | Buen punto de partida en matrículas; muy bajo en caras por objetos `< 0.1%` de área y caída en `ood_fisheye`. |

---

## Notas e Ideas por Probar

- [ ] **Ajuste de umbral (`conf`):** Evaluar `conf=0.10` / `0.15` en `eval_detector.py` para priorizar Recall sobre Precision.
- [ ] **Tiling / SAHI:** Probar inferencia por parches solapados para mejorar detección de caras y matrículas diminutas (`< 0.1%` área).
- [ ] **Tracking temporal en vídeo:** Integrar `ByteTrack` / `BoT-SORT` en `src/anonymization/video_pipeline.py` para evitar parpadeos y ganar FPS.
- [ ] **Modelos / Datos adicionales:** Probar `YOLO11m/l`, `RT-DETR`, o *fine-tuning* con **WIDER FACE**; comparar contra **EgoBlur** (`src/models/baselines.py`).
- [ ] **Optimización de despliegue:** Exportar a ONNX/TensorRT y medir *trade-off* FPS vs. cobertura de privacidad.

