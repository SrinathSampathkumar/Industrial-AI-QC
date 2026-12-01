# Phase 7 Pre-Evaluation Audit & Model Freeze Report

**Project:** `C:\PROJECTS\Industrial-AI-QC`  
**Generated (UTC):** `2026-11-30T05:50:11+00:00`  
**Gate Status:** **SEALED / CLOSED** (`test_gate_opened = false`, zero test images/labels accessed, zero test metrics calculated)

---

## 1. Frozen Model Inventory

### A. YOLO11s Protocol B (`phase6c_yolo11s_protocol_b_clean_v1`, `CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY`)
Machine-readable manifest: `experiments/csdei_v1/phase7_pre_evaluation_freeze/yolo_protocol_b_model_freeze_manifest.json`  
(`sha256`: `b84c6a50781c7a0f08f86a073369186bcd5c4042338b74b2c14625e5fbf63822`)

| Seed | Frozen Checkpoint (`best.pt` ONLY) | Best Epoch | `best.pt` SHA-256 | `cal_val` mAP@50-95 | Selection Record ID & Internal SHA-256 |
|---:|---|---:|---|---:|---|
| **42** | `experiments/csdei_v1/phase6C_runs/yolo_protocol_b/yolo11s_proto_b_seed42/weights/best.pt` | 91 | `a133166da78756dbacc4d8d770e4ac12903a856e1671a0530fe68dade8b38d46` | 0.49600 | `sel_phase6c_yolo11s_protocol_b_clean_v1_e8e5260e8f` (`8a99e8b5...`) |
| **123** | `experiments/csdei_v1/phase6C_runs/yolo_protocol_b/yolo11s_proto_b_seed123/weights/best.pt` | 95 | `c3065e4bf850e5f1c14ed723a6fba00fa2e8c72c720b17c0c564fbd8d4a35f38` | 0.47744 | `sel_phase6c_yolo11s_protocol_b_clean_v1_37fecf2535` (`93fb762d...`) |
| **456** | `experiments/csdei_v1/phase6C_runs/yolo_protocol_b/yolo11s_proto_b_seed456/weights/best.pt` | 104 | `932d5fcaf92431853910fbf8a00a7a3115a04fdecb7015c8222f0dee6e62890a` | 0.48231 | `sel_phase6c_yolo11s_protocol_b_clean_v1_0e5c6a9df2` (`aae9e9eb...`) |

- All three checkpoints load cleanly via `YOLO(...)` with `nc = 73`, `model.yaml["nc"] = 73`, and `len(names) = 73`.
- Generic COCO initializer provenance verified (`yolo11s.pt`, SHA-256 `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`).
- `last.pt` is recorded only for provenance and is **prohibited** for final evaluation.
- Seed 123 includes the documented RNG-resume limitation (paused after Epoch 78, resumed at Epoch 79 without serialized Python/NumPy/PyTorch/CUDA RNG state or `EarlyStopping` patience history).

### B. PatchCore Protocols A1 & A2
Machine-readable manifest: `experiments/csdei_v1/phase7_pre_evaluation_freeze/patchcore_a1_a2_model_freeze_manifest.json`  
(`sha256`: `7d623b46ee28104189197e9731a231f9b29716359458afb594058190afaea1b7`)

- **Protocol A1 (`phase6c_patchcore_a1_mvtec_ref_v1`):** `15` per-category `model.pt` checkpoints verified (`sha_bad = 0`), `15` selection records verified, `0` thresholds (threshold-free only), registry SHA-256 `f2dea6a5cf3f9a371a9868d9558dc24b94664cec036e31d56437251636289864`.
- **Protocol A2 (`phase6c_patchcore_a2_normal_cal_v1`):** `15` per-category `model.pt` checkpoints verified (`sha_bad = 0`), `15` selection records and calibration records verified (`records = 45`), `14` valid conformal quantile thresholds (`alpha = 0.05`, raw anomaly scores, strict `score > threshold`), registry SHA-256 `cce820b44108af68f88c6c39ac915ee4da251a3f684a3a48ce2faefa7d702070`.
  - **`toothbrush` Calibration Status:** `NOT_CALIBRATABLE_AT_TARGET_ALPHA` (`n_cal_normal = 12 < 19`, `order_statistic_k = 13`, `threshold_value = null`). Operating-point evaluation is **BLOCKED**; threshold-free AUROC/AUPRC/AUPRO metrics remain valid.

---

## 2. Approved Test Datasets & Research Limitations

| Protocol | Manifest SHA-256 | Train | Cal_val | Sealed Test (Normal / Anomaly) | Unique Test `image_id`s | Train+Cal vs Test SHA Overlap |
|---|---|---:|---:|---|---:|---:|
| **YOLO Protocol B** | `ff082628810f3f3f57bc45febebd969ca544d5908e0e23b0b61b4d29a53b6d21` | 3,656 | 1,214 | **484** (231 / 253; 253 YOLO labels, 253 masks flagged) | 484 (0 dups) | 0 |
| **PatchCore A1** | `61a6bc5591f58af3357c42c33906466c0fa4321f8adcbb1267b5430bf814ffd1` | 3,629 | 0 | **1,725** (467 / 1,258 across 15 categories) | 1,725 (0 dups) | 0 |
| **PatchCore A2** | `b458c002260a386cec69d14d70fa5f63b401c3d1efebfe0bd440e5d008850e29` | 2,903 | 726 | **1,725** (467 / 1,258 across 15 categories) | 1,725 (0 dups) | 0 |

**Critical Protocol Disclosures:**
- Protocol B is **image-disjoint**, **not** confirmed physical-specimen-disjoint (`physical_specimen_identity_status = NOT_AVAILABLE`).
- All `484` Protocol B test images carry disclosed historical Phase 6A/prior project exposure (`exposed_test_images = 484`, `prior_train_overlap = 355`, `prior_val_overlap = 130`). Although strictly excluded from Phase 6C training and `cal_val`, they must **not** be reported as external/unseen generalization data.
- PatchCore A1/A2 and YOLO Protocol B evaluate on **separate splits and task formulations** and must never be mixed or directly compared as equivalent metrics.

---

## 3. Audit of `test_evaluation_runner_v4.py`

Inspected `experiments/csdei_v1/phase6C_revision4/test_evaluation_runner_v4.py` (`build_test_evaluation_dry_run_v4` passed for `YOLO_PROTOCOL_B`, `PATCHCORE_A1`, and `PATCHCORE_A2` with `test_gate_opened = false`).

**Verified Safeguards:**
- Rejects arbitrary manifest paths, `rows_override_for_test_only`, caller-supplied checkpoint hashes, and symlinks/junctions.
- Enforces `config_lock_manifest.json` (`08e496352101e237a8b9ed3830a5c87c8ff1c2ee83a3b1812ad2139a16fccb9b`), immutable baseline registry (`9d9c94f50e03536a9a0b69308a00cf2ee1a67a5a9d8f9db0f268e0af5ccc920d`), `verify_selection_record()`, and HMAC-chained `HardenedTestLedger`.

**Blocking Gaps Found (Do NOT open test gate until addressed via an approved Revision 5 evaluator):**
1. **CLI supports dry-run only:** `main()` calls `build_test_evaluation_dry_run_v4` only; no `--execute` path or concrete YOLO / PatchCore `eval_fn` exists in `test_evaluation_runner_v4.py`.
2. **Incomplete staging for YOLO labels/YAML and PatchCore pixel masks:** `SchemaAdaptedHardenedTestGate.stage_final_test()` stages only `images/{image_id}{ext}` and omits YOLO label `.txt` files (`253` non-empty / `231` background), `datasets_yolo/data.yaml`, and MVTec AD pixel ground-truth masks needed for `pixel_auroc` and `pixel_aupro_fpr030`.
3. **Single-model vs multi-seed / 15-category protocol mismatch:** `evaluate_final_test_v4()` accepts a single `selection_record_path` + `run_registry`, whereas PatchCore A1/A2 require `15` per-category models/selection records and YOLO requires a single frozen test pass evaluating Seeds `42`, `123`, and `456` independently (`single_frozen_test_pass_all_finalized_seeds: true`).

---

## 4. Machine-Readable Execution Plan & Protection Status

- **Execution Plan JSON:** `experiments/csdei_v1/phase7_pre_evaluation_freeze/phase7_pre_evaluation_plan.json`  
  (`sha256`: `7d259c91766b3f347424377847ca38f08971a9884c48640f56104c03279005ae`)
- **Checksum Index:** `experiments/csdei_v1/phase7_pre_evaluation_freeze/freeze_manifests_sha256.json`
- **Protection Checks:**
  - Immutable Phase 6B baseline SHA-256 unchanged: `9d9c94f50e03536a9a0b69308a00cf2ee1a67a5a9d8f9db0f268e0af5ccc920d`
  - Seed 42, Seed 123, Seed 456, PatchCore A1, PatchCore A2 checkpoints & registries unchanged
  - `sealed_test_gate` directory and `sealed_test_gate.json` absent (`False`)
  - `gpu_training.lock` absent (`False`)
  - `test_evaluation_runner_v4.py` unmodified

**Stopped awaiting user review and explicit authorization to implement the Revision 5 sealed test evaluation runner (resolving the 3 staging/CLI gaps above) and subsequently open the sealed test gate.**
