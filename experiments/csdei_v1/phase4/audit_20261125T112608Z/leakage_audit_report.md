# Phase 4 — Data Leakage & Integrity Audit Report

**Generated (UTC):** 2026-11-25T11:31:49+00:00  
**Mode:** read-only source audit; outputs written exclusively to `experiments/csdei_v1/phase4/audit_20261125T112608Z/`.  

## A. Exact duplicate detection (SHA-256 & decoded RGB pixel SHA-256)

- Exact `byte_identical` groups (`sha256`): **9651**
- Exact `pixel_identical` groups (`pixel_sha256`): **9651** (includes encoding-only duplicates such as PNG-vs-JPEG/BMP conversions)

| Leakage category | Byte-identical groups | Pixel-identical groups |
|---|---:|---:|
| `cross_dataset_eval_or_unassigned_overlap` | 982 | 982 |
| `cross_dataset_train_vs_test` | 1417 | 1417 |
| `cross_dataset_train_vs_unassigned` | 4015 | 4015 |
| `cross_dataset_train_vs_val` | 673 | 673 |
| `cross_dataset_val_vs_test` | 150 | 150 |
| `cross_dataset_version_train_overlap` | 2414 | 2414 |

### Interpretation of within-dataset vs cross-dataset overlaps

- Within-dataset `train` vs `validation`: **0** pixel-identical groups.
- Within-dataset `train` vs `test`: **0** pixel-identical groups.
- Within-dataset `validation` vs `test`: **0** pixel-identical groups.
- Within-dataset `train` duplicates (oversampling): **0** pixel-identical groups.
- Cross-dataset `train` vs `test` (e.g., `mvtec_ad_raw` `test` images converted into `yolo_*` `train`): **1417** pixel-identical groups.
- Cross-dataset `train` vs `validation`: **673** pixel-identical groups.
- Cross-dataset `validation` vs `test`: **150** pixel-identical groups.

## B. Filename, oversampling & format checks

- Explicit `*_copyN` files: **116** (`{'datasets_yolo_v4_targeted': 116}`)
- Explicit `*_aug_N` files: **195** (`{'datasets_yolo_balanced': 195}`)
- Roboflow `.rf.<hash>` augmented files: **120**
- Within-dataset cross-split repeated filenames: **217**
- Cross-dataset repeated filenames: **1642** (expected from MVTec `000.png`..`NNN.png` numbering across categories/splits)
- Image format vs file extension mismatches: **1203** (`{'yolo_v3_balanced': 1203}`). Notably, `tools/create_balanced_dataset.py` copied `.png` files onto `.jpg` filenames in `datasets_yolo_balanced/images/train/`, leaving PNG-encoded bytes with `.jpg` extensions.

## C. Near-duplicate perceptual hash checks

- Optional `imagehash` library installed in `venv`: **False**
- Fallback/built-in perceptual heuristic used: `64-bit DCT pHash (cv2.dct + numpy + PIL) LSH 4-band index, Hamming<=6`
- Inspection images hashed: **24604**
- Large uniform-hash buckets (>200 items) skipped to avoid quadratic blowup: **12**
- Candidate near-duplicate pairs (excluding pixel-identical pairs): **192075** (recorded in `leakage_findings.csv`: 500; truncated=True).
- **Important:** Perceptual matches are review candidates only and are NOT classified as identical images.

## D. Dataset split & mixed-source checks

- Ambiguous/unassigned inspection images: `{'industrial_test': 72, 'internal_test_images': 5341}`
- Mixed-source datasets: `['yolo_masks', 'internal_test_images']`

| Dataset | YAML path | `val` pointer | External `val` pointer? |
|---|---|---|---|
| `yolo_v2` | `datasets_yolo/data.yaml` | `images/val` | False |
| `yolo_masks` | `datasets_yolo_masks/data.yaml` | `images/val` | False |
| `yolo_v3_balanced` | `datasets_yolo_balanced/data_balanced.yaml` | `images/val` | False |
| `yolo_v4_targeted` | `datasets_yolo_v4_targeted/data_v4.yaml` | `C:/PROJECTS/Industrial-AI-QC/datasets_yolo/images/val` | True |
| `roboflow_dataset` | `roboflow_dataset/data.yaml` | `../valid/images` | False |

## E. PatchCore threshold & MinMaxScaler leakage audit

- `scripts/evaluation/benchmark_patchcore.py` present: **False** (actual benchmark script is `scripts/testing/benchmark_patchcore.py`: **True**).
- Total rows in `reports/raw_predictions.csv`: **1725**
- Categories where `raw_predictions.csv` row count == `datasets/<cat>/test` PNG count == `thresholds.json['validation_images']`: **15/15**
- Categories where `raw_predictions.csv` min/max scores exactly match `thresholds.json`: **15/15**
- Categories where recomputing the 200-step F1 grid search on `raw_predictions.csv` reproduces `thresholds.json['threshold']`: **15/15**
- MinMaxScaler `.pkl` files present under `models/scalers/`: **15/15** (created by `scripts/training/generate_scalers.py` reading `reports/raw_predictions.csv`).
- **Leakage confirmed:** **True**
- **Scientific implication:** Both `models/thresholds/thresholds.json` and `models/scalers/*_scaler.pkl` were fitted directly on MVTec **test-set** predictions (`reports/raw_predictions.csv`), and `reports/benchmark_results.csv` evaluates those same test predictions. Reported PatchCore F1/accuracy/threshold operating points are **test-tuned resubstitution metrics** and cannot be cited as unbiased generalisation metrics (only threshold-free AUROC is unaffected by threshold selection, though still measured on a single public test split). Note: no threshold or scaler was refitted during this audit.

## F. YOLO model consistency audit

Three distinct YOLO checkpoints exist across different entrypoints (verified by SHA-256 without loading weights):

- **1. Protected YOLO11s V2 baseline:** `runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/weights/best.pt` | SHA-256 `e37a7cc9bab7af9cff69a6580cea65a52cdd7fc3d45df7487e7a59596e0dad46` | 19,283,475 bytes | dataset `datasets_yolo/data.yaml` | classes `73` | peers `[]`
- **2. Hybrid pipeline checkpoint:** `models/checkpoints/best_masks_v1.pt` | SHA-256 `6ef2eb26db5a31eb0af3b2730f0037cc2c01c28914ad7281f38b9af7eba4d0fa` | 5,530,835 bytes | dataset `datasets_yolo_masks/data.yaml (expected via train_yolo_masks_v1.py)` | classes `73` | peers `['runs/detect/runs/masks/yolo11n_masks_v1/weights/best.pt']`
- **3. YOLO-only API checkpoint:** `runs/detect/runs/msme_defect_detection-3/weights/best.pt` | SHA-256 `1cb482bb05f3bdb60ae3905c13cb39e4382031bbd09c7d9db5ade50698e40f7c` | 5,472,787 bytes | dataset `roboflow_dataset/data.yaml` | classes `10` | peers `[]`
- All three checkpoints have distinct SHA-256 digests: **True**
- Hybrid `models/checkpoints/best_masks_v1.pt` SHA-256 matches `runs/detect/runs/masks/yolo11n_masks_v1/weights/best.pt`: **True**

### Finding severity summary (exact vs perceptual)

| Severity | Exact (`byte_identical` + `pixel_identical`) | Perceptual candidates (recorded) | Total |
|---|---:|---:|---:|
| CRITICAL | 0 | 0 | 0 |
| HIGH | 12510 | 0 | 12510 |
| MEDIUM | 0 | 24 | 24 |
| REVIEW | 0 | 476 | 476 |
| INFO | 6792 | 0 | 6792 |
