# YOLO11n Masks v1 — Training Report

> Generated: 2026-07-17 00:20:09  
> Status: FAILED

---

## Dataset Statistics

| Item | Value |
|---|---|
| Dataset | `datasets_yolo_masks/` |
| data.yaml | `C:\PROJECTS\Industrial-AI-QC\datasets_yolo_masks\data.yaml` |
| Number of Categories | 15 |
| Number of Classes | 73 |
| Train Images | 15,242 |
| Validation Images | 3,922 |
| Total Images | 19,164 |

---

## Hyperparameters

| Hyperparameter | Value |
|---|---|
| Model | YOLO11n |
| Base Weights | `yolo11n.pt` (ImageNet pretrained) |
| Image Size | 640 px |
| Epochs | 100 |
| Batch Size | 8 |
| Optimizer | AdamW |
| Learning Rate (LR0) | 0.001 |
| Final LR Factor (LRF) | 0.01 |
| Cosine LR | True |
| Weight Decay | 0.0005 |
| Warmup Epochs | 3 |
| Patience (early stop) | 20 |
| Mixed Precision (AMP) | True |
| Cache | disk |
| Workers | 2 |
| Mosaic Augmentation | 1.0 |
| Horizontal Flip | 0.5 |
| Random Scale | 0.5 |
| Seed | 42 |
| Deterministic | True |

---

## Hardware

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 2050 |
| VRAM | 4.29 GB |
| CUDA | 12.1 |
| PyTorch | 2.5.1+cu121 |
| Ultralytics | 8.4.84 |

---

## Training Duration

| Item | Value |
|---|---|
| Started at | 2026-07-16T13:54:59.920095+00:00 |
| Finished at | None |
| Total Training Time | 0.0 s  (0.0 min / 0.00 h) |

---

## Final Metrics (Post-Training Validation on best.pt)

| Metric | Value |
|---|---|
| Precision (P) | N/A |
| Recall (R) | N/A |
| mAP@50 | N/A |
| mAP@50-95 | N/A |

---

## Output Locations

| Artifact | Path |
|---|---|
| Run directory | `None` |
| best.pt | `None` |
| last.pt | `None` |
| Canonical checkpoint | `N/A` |
| This report | `C:\PROJECTS\Industrial-AI-QC\reports\yolo_masks_v1_report.md` |

---

## Notes

- All 73 defect classes follow the `category__defect` naming convention.
- Good/background images are included with empty label files (YOLO negative samples).
- This model is intended to be combined with the trained PatchCore models
  for a hybrid YOLO + PatchCore industrial defect detection pipeline.
