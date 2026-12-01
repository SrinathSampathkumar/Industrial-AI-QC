# Phase 5.3 — YOLO11s V2 Baseline Reproducibility Audit

**Date:** 2026-11-25  
**Protected Baseline:** [best.pt](file:///c:/PROJECTS/Industrial-AI-QC/runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/weights/best.pt)  
**Status:** Verified read-only (checkpoint untouched).

---

## 1. Protected Baseline Identity & Fingerprint

| Attribute | Verified Value | Evidence Source |
|---|---|---|
| **Checkpoint Path** | `runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/weights/best.pt` | Phase 4 `model_manifest.json` |
| **SHA-256** | `e37a7cc9bab7af9cff69a6580cea65a52cdd7fc3d45df7487e7a59596e0dad46` | Phase 4 `model_manifest.json` |
| **File Size** | `19,283,475` bytes | Phase 4 `model_manifest.json` |
| **Duplicate SHA-256 Peers** | None (`[]`) | Phase 4 `model_manifest.json` |
| **Architecture / Base** | YOLO11s (`yolo11s.pt`, resumed via `v2-6/weights/last.pt`) | `train_yolo11s_v2.py`, `v2-6/args.yaml` |
| **Dataset Version** | `datasets_yolo/data.yaml` (`1,008` train / `250` val PNGs, seed=42, 80/20 split of MVTec anomalous `test` images) | `datasets_yolo/conversion_summary.json` |
| **Class Mapping** | **73 classes** (`0: bottle__broken_large` … `72: zipper__squeezed_teeth`) | `datasets_yolo/data.yaml` |
| **Image Resolution (`imgsz`)** | `800` (`800×800`, `multi_scale: true`) | `v2-6/args.yaml` |
| **Training Seed** | `42` (`deterministic: true`) | `v2-6/args.yaml` |
| **Training Schedule & Augmentations** | `epochs: 200`, `patience: 50`, `batch: 2` (in `v2-6` resume; `train_yolo11s_v2.py` started at `batch=8`), `amp: true`, `cos_lr: true`, `lr0: 0.01`, `lrf: 0.001`, `dropout: 0.1`, `degrees: 10.0`, `flipud: 0.3`, `fliplr: 0.5`, `scale: 0.6`, `mixup: 0.15`, `copy_paste: 0.3`, `close_mosaic: 30` | `v2-6/args.yaml`, `train_yolo11s_v2.py` |

---

## 2. Historical Metrics Verification & Validation Configuration Discrepancy

1. **Recorded `comparison_report.json` (`2026-08-13T22:02:48`, from `validate_v2.py`):**
   - `precision`: **0.7075** (`0.70754589`)
   - `recall`: **0.7372** (`0.73724421`)
   - `mAP50`: **0.7619** (`0.76188784`; `v3_comparison.json` `v2_normal` records `0.76203108`)
   - `mAP50-95`: **0.4517** (`0.45171082`; `v3_comparison.json` `v2_normal` records `0.45175380`)
   - `F1`: **0.7221** (`0.72208982`)
2. **Training Log (`v2-6/results.csv`, 200 epochs):**
   - Epoch 145 (`best` mAP50-95 row): `P=0.70933`, `R=0.73721`, `mAP50=0.76354`, `mAP50-95=0.45221`.
   - **Why `results.csv` differs slightly from `validate_v2.py` (`0.7619` vs `0.7635`):** `validate_v2.py` calls `model.val(data="datasets_yolo/data.yaml", split="val", plots=True, save_json=False)` without explicitly passing `imgsz`, `conf`, `iou`, or `rect` — Ultralytics standalone `val` defaults (`rect=True`, `iou=0.6`, `conf=0.001`) differ from training-loop validation (`rect=False`, `iou=0.7`, `batch=2`).
   - **TTA (`v3_comparison.json` `v2_tta`, `augment=True`):** `P=0.6656`, `R=0.7486`, `mAP50=0.7684`, `mAP50-95=0.4598`, `F1=0.7047` (higher recall/mAP, lower precision/F1).
3. **Per-Class Bottlenecks (`comparison_report.json`):**
   - **Zero-recall classes (2/73):** `screw__manipulated_front` (`mAP50=0.0814`, `P=1.0`, `R=0.0`), `cable__cable_swap` (`mAP50=0.2475`, `P=1.0`, `R=0.0`).
   - **Other weakest classes:** `zipper__combined` (`0.2361`), `cable__combined` (`0.2394`), `pill__combined` (`0.2560`), `metal_nut__scratch` (`0.3559`), `zipper__squeezed_teeth` (`0.3981`), `pill__contamination` (`0.4634`), `wood__hole` (`0.4742`).
   - **Best classes (`mAP50 = 0.9950`):** `tile__gray_stroke`, `tile__oil`, `tile__rough`, `transistor__cut_lead`, `wood__liquid`, `bottle__contamination`, `cable__cut_inner_insulation`, `carpet__cut`, `carpet__hole`, etc.

---

## 3. Fragmented Checkpoint Usage Across the Repository (Critical Reproducibility Gap)

The current repository **does NOT use `yolo11s_mvtec73_v2-6/weights/best.pt` in production or API entrypoints**:

| Entrypoint / Component | File Path | Active Checkpoint Loaded | SHA-256 (`[:16]`) | Classes / Dataset |
|---|---|---|---|---|
| **1. Main FastAPI App (`backend/app.py`)** | [app.py](file:///c:/PROJECTS/Industrial-AI-QC/backend/app.py) → `HybridInspectionPipeline()` | `models/checkpoints/best_masks_v1.pt` (falls back to `yolo11n.pt`) | `6ef2eb26db5a31eb` | `73` classes (`datasets_yolo_masks`, `640×640`, leaked train/val!) |
| **2. Hybrid Pipeline (`yolo_patchcore_pipeline.py`)** | [yolo_patchcore_pipeline.py](file:///c:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_patchcore_pipeline.py) | `models/checkpoints/best_masks_v1.pt` (`conf=0.20`) | `6ef2eb26db5a31eb` | Same as `yolo11n_masks_v1/weights/best.pt` (NOT V2!) |
| **3. Legacy App + YOLO-only Router** | [app_patchcore.py](file:///c:/PROJECTS/Industrial-AI-QC/backend/app_patchcore.py), [yolo_api.py](file:///c:/PROJECTS/Industrial-AI-QC/backend/yolo_api.py), [yolo_models.yaml](file:///c:/PROJECTS/Industrial-AI-QC/configs/yolo_models.yaml) | `yolo11n.pt` (default `"pretrained"`) OR `runs/detect/runs/msme_defect_detection-3/weights/best.pt` (`"finetuned"`) via `yolo_configs/*.yaml` | `1cb482bb05f3bdb6` (`msme-3`) | `10` Roboflow classes (`Color`..`Rough`) — **incompatible with `yolo_configs/*.yaml` 73-class `category__defect` filter!** |
| **4. Evaluation Scripts** | [validate_v2.py](file:///c:/PROJECTS/Industrial-AI-QC/validate_v2.py), [compare_yolo_models.py](file:///c:/PROJECTS/Industrial-AI-QC/scripts/testing/compare_yolo_models.py), [test_industrial_dataset.py](file:///c:/PROJECTS/Industrial-AI-QC/scripts/testing/test_industrial_dataset.py) | `validate_v2.py` → V2 (`best.pt`); `compare_yolo_models.py` → `msme-3` vs `yolo11n.pt`; `test_industrial_dataset.py` → `yolo11n_mvtec73/weights/best.pt` (`best_v1.pt`) | `e37a7cc9...` / `1cb482bb...` / `a5e834c7...` | Three completely different models, datasets, and class taxonomies |
| **5. Production Model Registry (`model_registry.py`)** | [model_registry.py](file:///c:/PROJECTS/Industrial-AI-QC/scripts/registry/model_registry.py) | **PatchCore only** (`models/patchcore/<cat>/...`) + `models/thresholds/thresholds.json` | N/A | Does **not** manage or version YOLO weights, scalers, or preprocessor transforms |

### Exact Reproduction Requirements for V2
To guarantee bit-identical evaluation reproducibility of V2 before Phase 6 comparisons, pin explicit validation arguments (`imgsz=800`, `conf=0.001`, `iou=0.6`, `augment=False`, `half=False/True` documented, `device`, `ultralytics==8.4.84`, `torch==2.5.1+cu121`) and assert SHA-256 == `e37a7cc9bab7af9cff69a6580cea65a52cdd7fc3d45df7487e7a59596e0dad46`.
