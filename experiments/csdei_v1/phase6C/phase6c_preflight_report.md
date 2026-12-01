# Phase 6C — Preflight Verification Report

**Generated:** `2026-11-25`  
**Audit Scope:** Read-only verification of environment, hardware, manifests, image/label disk presence, canonical registry governance, and overwrite guards prior to Phase 6C training approval.  
**Execution Status:** **PREFLIGHT ONLY — ZERO models trained, ZERO thresholds/scalers fitted.**

---

## 1. Environment & Dependency Readiness (`PASS`)

- **Python:** `3.12.0` (`venv\Scripts\python.exe`)
- **Deep Learning Stack:** `torch==2.5.1+cu121`, `ultralytics==8.4.84`, `anomalib==2.5.0`, `scikit-learn==1.9.0`, `scipy==1.18.0`, `pandas==3.0.3`, `numpy==2.4.6`, `opencv-python==4.13.0`, `PyYAML==6.0.3`, `Pillow==12.3.0`.
- **Sandbox Note:** On Windows restricted environments, `YOLO_CONFIG_DIR` must point to a writable workspace directory (e.g., `experiments/csdei_v1/phase6C_runs/_ultralytics_cfg/`) to avoid `AppData/Roaming/Ultralytics/settings.json` `PermissionError`.
- **Governance Baseline:** Phase 6B Revision 1 tests currently pass (`37/37` in `tests/test_patchcore_categories.py` + `tests/test_phase6b_governance.py`).

## 2. Authoritative Manifest & Data Integrity Verification (`PASS`)

| Artifact / Manifest | SHA-256 (`[:16]`) | Verified Rows / Counts | Missing Files |
|---|---|---|---|
| `protocol_a1_standard_mvtec.csv` | `61a6bc5591f58af3` | `5,354` (`3,629` train / `0` cal / `1,725` test) | **0** |
| `protocol_a2_normal_calibrated.csv` | `b458c002260a386c` | `5,354` (`2,903` train / `726` cal / `1,725` test) | **0** |
| `protocol_b_image_disjoint_custom.csv` | `ff082628810f3f3f` | `5,354` (`3,656` train / `1,214` cal_val / `484` test) | **0** |
| `yolo_label_semantics_audit.csv` | `18a090d964adbff9` | `1,258` non-empty + `3,786` empty + `310` background-absent = `5,354` ready | **0** |
| `canonical_model_registry.json` (Rev 1) | `9d9c94f50e03536a` | `81` verified checkpoints; `0` clean thresholds/scalers | **0** |
| `datasets_yolo/data.yaml` (73 classes) | `2232d2a76fd39259` | `73` classes verified | **0** |
| `yolo11s.pt` (generic COCO initializer) | `85a76fe86dd8afe3` | `19,313,732` B (`nc=80` generic init only) | **0** |

## 3. Data Eligibility & Protocol Enforcement Checks (`PASS`)

- **Protocol A2 per-category calibration sample counts (`726` total `cal_val`):** `bottle=42`, `cable=45`, `capsule=44`, `carpet=56`, `grid=53`, `hazelnut=78`, `leather=49`, `metal_nut=44`, `pill=53`, `screw=64`, `tile=46`, **`toothbrush=12` (`NOT_CALIBRATABLE_AT_TARGET_ALPHA`)**, `transistor=43`, `wood=49`, `zipper=48`.
- **Protocol B per-category `cal_val` (`good` / `anom`):** `toothbrush` has `18` good / `6` anom (`18 < 19`, so `toothbrush` is also `NOT_CALIBRATABLE_AT_TARGET_ALPHA` under normal-only $\alpha=0.05$ conformal quantile calibration if evaluated under B-Norm!).
- **Prohibited Legacy Initializers:** Confirmed via `CanonicalModelRegistry` that protected `yolo11s_mvtec73_v2-6`, V3, V4, `best_v1.pt`, `best_masks_v1.pt`, Roboflow 10-class, `models/thresholds/thresholds.json`, and `models/scalers/` are rejected under `CLEAN_RESEARCH`.

## 4. Hardware & Resource Preflight (`PASS WITH RAM CAUTION`)

- **GPU:** `NVIDIA GeForce RTX 2050` (`4,095.5 MB` VRAM, CUDA Compute `8.6`) — **GO** for sequential PatchCore & `YOLO11s @ 640px, batch=4, AMP=True`.
- **Host RAM:** `15.65 GB` total / **`2.90 GB` currently free** — **`cache=False` and `workers=2` are mandatory** (`cache='ram'` will OOM!).
- **Disk (`C:`):** **`167.57 GB` free** vs `~8.0 GB` worst-case Phase 6C budget — **GO**.

## 5. Protected Assets & Overwrite Guard Confirmation (`PASS`)

- Existing `experiments/csdei_v1/phase6C/` directory did not pre-exist; all Phase 6C plan/config files live exclusively under `experiments/csdei_v1/phase6C/`.
- Future execution runs are configured strictly into `experiments/csdei_v1/phase6C_runs/` with `exist_ok: false` / `overwrite: false`, leaving `models/`, `runs/`, `datasets/`, and Phases 4, 5, 6A, and 6B Revision 1 untouched.

## 6. Blocking Items Before Launching Training

Phase 6C **infrastructure and manifests are preflight-ready (`GO`)**, subject only to **explicit human approval** on:
1. Confirmation of the 5 calibration/design options in [calibration_decision_report.md](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C/calibration_decision_report.md) (especially whether Protocol B PatchCore calibration uses B-Norm, B-Sup, both, or defers to Phase 6D; A2 scaler Option 2A vs 2B; YOLO COCO `yolo11s.pt` primary initializer vs scratch ablation; single seed `42` vs 3 seeds `[42, 123, 456]`).
2. Writing dedicated Phase 6C clean training/materialization runner scripts (separate from legacy `train_patchcore.py` / `train_yolo11s_v2.py`, consuming Phase 6A Revision 1 manifests & registering resulting outputs in `CanonicalModelRegistry`).
