# Phase 6C Revision 3 — Data, Model & Calibration Integrity Report

## 1. Immutable Baseline Governance

- Phase 6B Revision 1 registry (`experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json`) remains unmodified at pinned SHA-256:
  `9d9c94f50e03536a9a0b69308a00cf2ee1a67a5a9d8f9db0f268e0af5ccc920d`
- `immutable_baseline_registry.py` enforces this exact hash on every load in `CLEAN_RESEARCH` mode (`ImmutableBaselineRegistryError` on any byte deviation).
- All Phase 6C artifacts use `AppendOnlyRunRegistry` (`phase6c_revision3.run_registry.v1`) in run-scoped storage, eliminating shared-file write contention against the baseline registry.

## 2. Full-Disk Workspace Integrity Verification

`workspace_integrity_verifier.py` (`verify_workspace_full`) and `hardened_materializer.py` eliminate flag-only trust:

- Every training workspace check reads `COMPLETION_MANIFEST.json` and `file_copy_ledger.csv`, verifies ledger SHA-256 against `completion_manifest.per_file_sha256_ledger_sha256`, checks exact train/cal/label/YOLO count parity with locked `ApprovedMaterializationSpec`, walks `workspace_dir.rglob("*")`, and recomputes the live SHA-256 of **every image and label file on disk**.
- Rejects extra unexpected files, missing files, post-materialization byte edits, incomplete `.staging_*` directories, `STAGING_STATUS.json` markers, exposed `"test"` paths, symlinks, hardlinks (`st_nlink != 1`), and NTFS reparse points.
- `hardened_materializer.py` accepts strictly allowlisted experiment keys (`PATCHCORE_A1`, `PATCHCORE_A2`, `YOLO_PROTOCOL_B`), with no arbitrary `manifest_path` or `rows_limit` parameters.

## 3. Provenance-Locked Calibration, Checkpoint Selection & Seed-42 Gate

- **PatchCore A2 (`patchcore_a2_calibration_evidence.py`)**:
  - Refuses calibration without a real `cal_val_scores.json` matching `model_id`, `PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE`, and `manifest_sha256`.
  - Rejects any test image ID contamination, missing cal_val IDs, source SHA-256 mismatch, or `NaN`/`Inf` scores.
  - Enforces strict `score > threshold` decision boundary at `alpha = 0.05`.
  - Classifies `"toothbrush"` (and any category with `< 20` cal_val normal samples) as `NOT_CALIBRATABLE_AT_TARGET_ALPHA`.
  - Writes schema-validated threshold JSON artifacts (`validate_calibration_artifact_entry`) and registers both thresholds and the calibration record atomically in `AppendOnlyRunRegistry`.

- **Checkpoint Selection (`checkpoint_selection_evidence.py`)**:
  - Rejects empty/`"TBD"`/`NaN`/`Inf` selection metrics and unverified checkpoints.
  - Verifies disk checkpoint SHA-256 against `AppendOnlyRunRegistry`, verifies `cal_val` result artifact SHA-256 and finiteness, and verifies PatchCore A2 `calibration_record_id` provenance.

- **Seed 42 Replication Gate (`seed_replication_gate.py`) & Preflight v3 (`hardened_training_preflight.py`)**:
  - Blocks seeds `123` and `456` unless all 12 seed-42 provenance items pass cryptographic verification AND a `HumanReplicationApproval` bound to exact `seed42_selection_record_sha256` is supplied.
  - Maintains mandatory `min_avail_ram_gb = 4.0` default gate (`RamOverrideAuthorization` required for explicit logged exceptions) alongside `verify_workspace_full()` and CUDA/VRAM/pinned package checks.
