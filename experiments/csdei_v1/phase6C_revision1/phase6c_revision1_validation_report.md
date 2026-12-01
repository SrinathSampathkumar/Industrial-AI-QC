# Phase 6C Revision 1 — Validation Report

**Generated:** `2026-11-25`  
**Status:** Dry-run & safeguard validation **PASS** — **zero training, zero calibration, zero test gate openings executed.**

## Verification Results

1. **Locked Experiment Configurations (`final_approved_experiment_configs/`):**
   - `patchcore_a1_config.yaml` (`SHA: e6dd2cf4...`): `3,629 / 0 / 1,725`, `batch_size=16`, `num_workers=0`, sequential category execution, threshold-free ONLY.
   - `patchcore_a2_config.yaml` (`SHA: d2d8d3cb...`): `2,903 / 726 / 1,725`, `batch_size=8`, `num_workers=0`, raw scores only (`NO_MINMAX_OR_ROBUST_SCALER`), $\alpha=0.05$, $k=\lceil (n+1)(1-\alpha) \rceil$, strict `score > threshold`, `toothbrush` = `NOT_CALIBRATABLE_AT_TARGET_ALPHA`.
   - `yolo_protocol_b_config.yaml` (`SHA: e900269a...`): `3,656 / 1,214 / 484`, fresh generic COCO `yolo11s.pt` (`85a76fe8...`), fresh 73-class head, `imgsz=640`, `batch=4`, `nbs=64`, `workers=0`, `amp=true`, `cache=false`, `epochs=120`, `patience=30`, `close_mosaic=20`, primary `seed=42` (`123`/`456` gated behind validated seed-42 report), eval `conf=0.001, iou=0.6, rect=true, augment=false`.
2. **CLI Runner Dry-Run Outputs (`--dry-run`):**
   - `patchcore_training_runner.py --experiment A1 --dry-run` -> `DRY_RUN_VALIDATED`, `PREFLIGHT_PASS`, `training_executed=false`, `test_split_accessed=false`.
   - `patchcore_training_runner.py --experiment A2 --dry-run` -> `DRY_RUN_VALIDATED`, `PREFLIGHT_PASS`, `scaler_policy=NO_MINMAX_OR_ROBUST_SCALER`, `training_executed=false`, `test_split_accessed=false`.
   - `yolo_training_runner.py --seed 42 --dry-run` -> `DRY_RUN_VALIDATED`, `PREFLIGHT_PASS`, `independent_fresh_head_73=true`, `training_executed=false`, `test_split_accessed=false`.
   - `test_evaluation_runner.py --experiment YOLO_B --dry-run` -> `DRY_RUN_SEALED_GATE_VERIFIED`, `test_gate_opened=false`, `test_evaluation_executed=false`.
3. **Regression Suite (`test_phase6c_revision1.py`):**
   - `pytest experiments/csdei_v1/phase6C_revision1/test_phase6c_revision1.py -v`: **7 passed, 0 failed, 0 warnings** (`11.19s`).
