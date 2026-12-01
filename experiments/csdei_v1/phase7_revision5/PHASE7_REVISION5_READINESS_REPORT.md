# Phase 7 Revision 5 — Final Sealed Test Evaluation Readiness Report

- **Project:** Industrial AI Predictive Quality Control (`C:\PROJECTS\Industrial-AI-QC`)
- **Report Date (UTC):** 2026-11-30
- **Infrastructure Status:** **READY FOR HUMAN-AUTHORIZED EVALUATION (SUBJECT TO LIVE `>= 4.00 GB` RAM PREFLIGHT AT EXECUTION TIME)**
- **Final Sealed Test Gate Status:** **CLOSED** (`sealed_test_gate` directory absent; zero real test images, labels, or ground-truth pixel masks accessed)

---

## 1. Executive Summary

Phase 7 Revision 5 implements the complete, isolated sealed final-test evaluation infrastructure under [`experiments/csdei_v1/phase7_revision5/`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/), resolving all three structural gaps in [`test_evaluation_runner_v4.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision4/test_evaluation_runner_v4.py) without modifying any protected Revision 2–5.1 module, immutable baseline registry, frozen checkpoint, calibrated threshold, or Phase 7 freeze manifest:

1. **Gap 1 Resolved (YOLO Multi-Seed Independent Evaluation & Label/Config Staging):** Implemented in [`yolo_test_evaluator_v5.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/yolo_test_evaluator_v5.py) and [`hardened_test_staging_v5.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/hardened_test_staging_v5.py). Evaluates frozen `best.pt` checkpoints (Seeds `42`, `123`, `456`) strictly sequentially and independently (`ensemble_authorized=False`, `last.pt` forbidden), enforces locked settings (`imgsz=640`, `conf=0.001`, `iou=0.6`, `rect=True`, `augment=False`), verifies `nc=73` in both the model and staged `data.yaml`, resolves all `484` test labels (including copying `156` existing empty normal `.txt` files and synthesizing explicit 0-byte background `.txt` files for the `75` audited `LABEL_DOES_NOT_EXIST` normal images), and extracts precision, recall, `mAP50`, `mAP50-95`, per-class AP, full `[74, 74]` confusion matrix counts, and FP/FN summaries.
2. **Gap 2 Resolved (PatchCore Protocol A1 & A2 Evaluation with Mask Staging):** Implemented in [`patchcore_test_evaluator_v5.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/patchcore_test_evaluator_v5.py) and [`hardened_test_staging_v5.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/hardened_test_staging_v5.py). Restores offline frozen `model.pt` (`pre_trained=False`, `model_state_dict`, `memory_bank`) with zero network calls, applies the exact canonical preprocessing transform (`patchcore_mvtec_256_rgb_v1`), stages all `1,725` official test images alongside `1,258` binary MVTec ground-truth `_mask.png` files, computes threshold-free `image_auroc`, `image_auprc`, `pixel_auroc`, and `pixel_aupro_fpr030` (`fpr_limit=0.30`) across all 15 categories in both A1 and A2, enforces `THRESHOLD_FREE_ONLY` in A1, applies registered conformal `alpha=0.05` thresholds using strict `score > threshold` across the `14` calibrated A2 categories, and blocks operating-point evaluation for A2 `toothbrush` (`NOT_CALIBRATABLE_AT_TARGET_ALPHA`).
3. **Gap 3 Resolved (Multi-Model & Multi-Protocol Orchestration):** Implemented in [`frozen_manifest_loader.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/frozen_manifest_loader.py), [`hardened_test_staging_v5.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/hardened_test_staging_v5.py), and [`test_evaluation_runner_v5.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/test_evaluation_runner_v5.py). Replaces single-record-only gate assumptions with multi-record selection/staging/start re-verification under the tamper-evident HMAC ledger ([`hardened_test_ledger.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision3/hardened_test_ledger.py)) and `SingleGPULock`.

---

## 2. Protected Artifacts Preservation Verification (Before vs After SHA-256)

Every protected baseline, Phase 6C module, and Phase 7 freeze artifact remained byte-identical throughout Phase 7 Revision 5 development and testing:

| Protected Artifact | Before SHA-256 | After SHA-256 | Match |
|---|---|---|---|
| `experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json` | `9d9c94f50e03536a9a0b69308a00cf2ee1a67a5a9d8f9db0f268e0af5ccc920d` | `9d9c94f50e03536a9a0b69308a00cf2ee1a67a5a9d8f9db0f268e0af5ccc920d` | PASS |
| `experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/config_lock_manifest.json` | `08e496352101e237a8b9ed3830a5c87c8ff1c2ee83a3b1812ad2139a16fccb9b` | `08e496352101e237a8b9ed3830a5c87c8ff1c2ee83a3b1812ad2139a16fccb9b` | PASS |
| `experiments/csdei_v1/phase6C_revision3/hardened_test_gate.py` | `6fb7a43485c26bb35be13baf191b679bcaa89129a021550b20ae9e0e2859645b` | `6fb7a43485c26bb35be13baf191b679bcaa89129a021550b20ae9e0e2859645b` | PASS |
| `experiments/csdei_v1/phase6C_revision3/hardened_test_ledger.py` | `54d39ce03de46fbfc24595010808b28319287a08b149782089a19753469cde99` | `54d39ce03de46fbfc24595010808b28319287a08b149782089a19753469cde99` | PASS |
| `experiments/csdei_v1/phase6C_revision4/test_evaluation_runner_v4.py` | `f156be385a241b6ca0aa3c642c5a0def83eb8391329aad874805e5354ef1b2c0` | `f156be385a241b6ca0aa3c642c5a0def83eb8391329aad874805e5354ef1b2c0` | PASS |
| `experiments/csdei_v1/phase6C_revision5/yolo_protocol_b_runner_v5_1.py` | `927357048a884489ecb5bf6cba791cbe0f5f519988986676ea6cf78159e2d6c4` | `927357048a884489ecb5bf6cba791cbe0f5f519988986676ea6cf78159e2d6c4` | PASS |
| `experiments/csdei_v1/phase6C_revision5/resume_yolo_protocol_b_seed123_v5_1.py` | `563a55b13c2cf2e97861d2ed8b1900afdcfbeb9f81f871c9bf13403479e32553` | `563a55b13c2cf2e97861d2ed8b1900afdcfbeb9f81f871c9bf13403479e32553` | PASS |
| `experiments/csdei_v1/phase7_pre_evaluation_freeze/yolo_protocol_b_model_freeze_manifest.json` | `b84c6a50781c7a0f08f86a073369186bcd5c4042338b74b2c14625e5fbf63822` | `b84c6a50781c7a0f08f86a073369186bcd5c4042338b74b2c14625e5fbf63822` | PASS |
| `experiments/csdei_v1/phase7_pre_evaluation_freeze/patchcore_a1_a2_model_freeze_manifest.json` | `7d623b46ee28104189197e9731a231f9b29716359458afb594058190afaea1b7` | `7d623b46ee28104189197e9731a231f9b29716359458afb594058190afaea1b7` | PASS |
| `experiments/csdei_v1/phase7_pre_evaluation_freeze/phase7_pre_evaluation_plan.json` | `7d259c91766b3f347424377847ca38f08971a9884c48640f56104c03279005ae` | `7d259c91766b3f347424377847ca38f08971a9884c48640f56104c03279005ae` | PASS |
| `experiments/csdei_v1/phase7_pre_evaluation_freeze/freeze_manifests_sha256.json` | `13344be3a329e93bfdcdcf9a83a721f0d2f270408722f1a6ef868fa513c08777` | `13344be3a329e93bfdcdcf9a83a721f0d2f270408722f1a6ef868fa513c08777` | PASS |
| `experiments/csdei_v1/phase7_pre_evaluation_freeze/PHASE7_PRE_EVALUATION_AUDIT_REPORT.md` | `df3035cc7cc8b43396f576c81b3d9a6d4ae210d4a0c44394185c0fabcb2bb4b7` | `df3035cc7cc8b43396f576c81b3d9a6d4ae210d4a0c44394185c0fabcb2bb4b7` | PASS |

---

## 3. Revision 5 File & Manifest Inventory

All new deliverables reside under [`experiments/csdei_v1/phase7_revision5/`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/):

- [`__init__.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/__init__.py) — package initializer
- [`frozen_manifest_loader.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/frozen_manifest_loader.py) — freeze-manifest loader, weight/registry SHA-256 verification, protected Revision 4/baseline verification, config-manifest builder
- [`hardened_test_staging_v5.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/hardened_test_staging_v5.py) — `Revision5HardenedTestGate` (multi-record selection verification, YOLO image+label+background+YAML staging, PatchCore image+MVTec mask staging, path-traversal & symlink rejection, SHA-256 re-verification)
- [`yolo_test_evaluator_v5.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/yolo_test_evaluator_v5.py) — single-seed & multi-seed sequential independent YOLO11s evaluator
- [`patchcore_test_evaluator_v5.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/patchcore_test_evaluator_v5.py) — PatchCore A1 (threshold-free) & A2 (threshold-free + conformal operating point) evaluator
- [`test_evaluation_runner_v5.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/test_evaluation_runner_v5.py) — CLI & API entrypoint for `YOLO_PROTOCOL_B`, `PATCHCORE_A1`, `PATCHCORE_A2`, and `ALL` (dry-run default; gated `--execute`)
- [`synthetic_test_fixtures_v5.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/synthetic_test_fixtures_v5.py) — isolated `tmp_path` synthetic fixtures (PNGs, labels, `_mask.png`, offline YOLO11n `nc=73` and `PatchcoreModel` checkpoints, registries, ledgers)
- [`test_phase7_revision5_staging.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/test_phase7_revision5_staging.py) — staging, pairing, security, duplicate-invocation, failure-cleanup, and HMAC ledger regression suite (9 tests)
- [`test_phase7_revision5_evaluators.py`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/test_phase7_revision5_evaluators.py) — PatchCore A1/A2, `toothbrush` blocking, strict `score > threshold`, YOLO multi-seed independent evaluation, confusion-matrix orientation, freeze-manifest, and dry-run tests (6 tests)
- [`evaluation_config_manifest.json`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/evaluation_config_manifest.json) — locked evaluation parameters & disclosures exported read-only
- [`dry_run_report_v5.json`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/dry_run_report_v5.json) — read-only dry-run report across all 3 protocols
- [`revision5_sha256_manifest.json`](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/revision5_sha256_manifest.json) — SHA-256 inventory of Revision 5 deliverables and protected artifacts

---

## 4. Frozen Model & Staging Inventories (Verified via Read-Only Dry-Runs)

### YOLO Protocol B (`phase6c_yolo11s_protocol_b_clean_v1`)
- **Frozen Models:** `3` independent `best.pt` checkpoints (Seeds `42`, `123`, `456`), evaluated sequentially with zero cross-seed ensembling; `last.pt` evaluation strictly prohibited.
  - Seed 42 `best.pt` SHA-256: `a133166da78756dbacc4d8d770e4ac12903a856e1671a0530fe68dade8b38d46`
  - Seed 123 `best.pt` SHA-256: `c3065e4bf850e5f1c14ed723a6fba00fa2e8c72c720b17c0c564fbd8d4a35f38`
  - Seed 456 `best.pt` SHA-256: `932d5fcaf92431853910fbf8a00a7a3115a04fdecb7015c8222f0dee6e62890a`
- **Sealed Test Staging Requirements:** `484` test images (`images/test`), paired with `253` non-empty anomalous `.txt` labels and `231` empty background `.txt` labels (`156` copied `LABEL_EXISTS_EMPTY` + `75` synthesized 0-byte `LABEL_DOES_NOT_EXIST`), plus staged 73-class `data.yaml`.
- **Locked Eval Settings:** `eval_imgsz=640`, `eval_conf=0.001`, `eval_iou=0.6`, `eval_rect=true`, `eval_augment=false`, `evaluate_each_seed_independently=true`, `ensemble_authorized=false`, `use_last_pt_prohibited=true`.

### PatchCore Protocol A1 (`phase6c_patchcore_a1_mvtec_ref_v1`)
- **Frozen Models:** `15` category checkpoints (one per official MVTec AD category), `0` threshold artifacts.
- **Policy:** `THRESHOLD_FREE_ONLY`. Injecting any threshold triggers immediate evaluation failure.
- **Sealed Test Staging Requirements:** `1,725` test images (`467` normal `good`, `1,258` anomalous paired with MVTec binary `ground_truth/<defect>/<stem>_mask.png` masks).
- **Preprocessing:** `patchcore_mvtec_256_rgb_v1` (`256x256` RGB, `BILINEAR`, `antialias=true`, `[0.0, 1.0]`, ImageNet mean/std, no crop).

### PatchCore Protocol A2 (`phase6c_patchcore_a2_normal_cal_v1`)
- **Frozen Models:** `15` category checkpoints, `14` calibrated conformal `alpha=0.05` threshold JSON artifacts.
- **Toothbrush Policy:** `NOT_CALIBRATABLE_AT_TARGET_ALPHA` (`n_cal_normal=12 < 19`); evaluated on threshold-free metrics only, operating-point threshold evaluation strictly blocked.
- **Operating-Point Rule (`14` calibrated categories):** Strict inequality `score > threshold` reporting `normal_false_reject_rate`, `miss_rate_far`, `f1`, `precision`, `recall`, `accuracy`.
- **Threshold-Free Metrics (`15` categories, A1 & A2):** `image_auroc`, `image_auprc`, `pixel_auroc`, `pixel_aupro_fpr030` (`fpr_limit=0.30`).
- **Metric Separation Rule:** YOLO detection metrics (Protocol B) and PatchCore anomaly metrics (Protocols A1/A2) evaluate different task definitions and splits and are strictly non-interchangeable.

---

## 5. Verification Summary

- **Phase 7 Revision 5 Staging & Evaluator Suites (`test_phase7_revision5_staging.py`, `test_phase7_revision5_evaluators.py`):** **15 passed, 0 failed, 0 skipped**.
- **Phase 6C Regression Suites (`concurrency_and_recovery_tests.py`, `phase6c_revision4_integration_tests.py`, `test_phase6c_revision5_1_trainer_init.py`, `test_phase6c_revision5_locking.py`, `test_phase6c_revision5_materializer.py`):** **34 passed, 0 failed, 0 skipped**.
- **Read-Only CLI Dry-Runs (`--experiment ALL --export-manifests`, `YOLO_PROTOCOL_B`, `PATCHCORE_A1`, `PATCHCORE_A2`):** All exited with code `0`, confirming `real_test_assets_accessed=false`, `test_gate_dir_exists=false`, `test_gate_opened=false`, `test_evaluation_executed=false`.

---

## 6. Hardware Preflight Requirements & Remaining Blockers Before Live Execution

Live execution (`--execute`) enforces `PreflightV2Limits`:
- Total RAM `>= 14.0 GB` (current: `15.649 GB`)
- Available System RAM `>= 4.00 GB` (**CURRENT BLOCKER:** dry-runs measured `3.906 GB`–`3.969 GB` available RAM, just below `4.00 GB`)
- Free CUDA VRAM on `NVIDIA GeForce RTX 2050` `>= 2,500.0 MB` (current: `3,305.7 MB`)
- Free Disk Space `>= 20.0 GB` (current: `137.88 GB`)
- No active `gpu_training.lock` (current: absent)

**Required actions before calling `--execute`:**
1. Free additional system RAM (close background desktop apps) so available RAM stays safely above `>= 4.00 GB` after PyTorch/CUDA initialization.
2. Provide explicit human authorization naming the operator (`--human-authorized-by`) and authorization reason (`--authorization-reason`) for opening the single-use `sealed_test_gate`.

---

## 7. Preserved Research-Integrity Limitations

All seven previously audited research limitations remain explicitly preserved without omission or reinterpretation:
1. Protocol B is image-disjoint across Phase 6C splits only and is **not** confirmed physical-specimen-disjoint.
2. All `484` Protocol B test images have disclosed historical Phase 6A project exposure (`prior_train_overlap=355`, `prior_val_overlap=130`); although excluded from Phase 6C `train` and `cal_val`, they must not be reported as unseen external generalization data.
3. All `75` audited `LABEL_DOES_NOT_EXIST` normal test images require explicit 0-byte empty background `.txt` synthesis during staging so Ultralytics counts all `231` normal background test images accurately.
4. YOLO Seed 123 paused cleanly after Epoch 78 and resumed from Epoch 79 via `last.pt` without serialized Python/NumPy/PyTorch/CUDA RNG states or EarlyStopping patience history.
5. PatchCore Protocol A1 has zero threshold calibration (`THRESHOLD_FREE_ONLY`) and cannot produce operating-point classification rates.
6. PatchCore Protocol A2 `toothbrush` (`n_cal_normal=12 < 19`) is `NOT_CALIBRATABLE_AT_TARGET_ALPHA` (`alpha=0.05`) and remains blocked from threshold-dependent operating-point evaluation.
7. YOLO object-detection metrics (Protocol B) and PatchCore anomaly-detection metrics (Protocols A1/A2) evaluate separate splits and tasks and must not be directly compared as equivalent metrics.
