# Phase 6C Revision 4 — Manifest Schema Compatibility Report

## 1. Schema Gap Identified in Revision 3

Revision 3 (`hardened_test_gate.py`, `patchcore_a2_calibration_evidence.py`) expected normalized columns `split`, `image_path`, `image_id`, and `defect_label`, whereas the approved Phase 6A Revision 1 CSV manifests define protocol-specific column names:

- **PatchCore A1 (`protocol_a1_standard_mvtec.csv`)** and **PatchCore A2 (`protocol_a2_normal_calibrated.csv`)**:
  - Use `partition_role` (`memory_bank_train`, `normal_only_cal_val`, `official_test_untouched`), `source_image_id`, `relative_path`, `defect_class`, `sha256`, `eligible_patchcore_normal_train`, `eligible_patchcore_cal_val`, `eligible_final_eval`, `provenance_status`.
- **YOLO Protocol B (`protocol_b_image_disjoint_custom.csv`)**:
  - Use `csdei_v1_split` (`train`, `cal_val`, `test`), `source_image_id`, `relative_path`, `defect_class`, `sha256`, `eligible_yolo_train`, `eligible_yolo_val`, `eligible_final_eval`, `provenance_status`.

## 2. Schema Adapter (`approved_manifest_schema_adapter.py`)

`approved_manifest_schema_adapter.py` reads **CSV headers and metadata only** (zero dataset or test images are opened) and verifies:
1. Exact manifest SHA-256 against `APPROVED_MATERIALIZATION_SPECS`.
2. Strictly unambiguous header structure (rejects any CSV containing both `partition_role` and `csdei_v1_split`, duplicate columns, or missing mandatory fields).
3. Exact row-level `protocol`, `provenance_status == "VERIFIED"`, valid 64-hex `sha256`, unique `source_image_id`, and mutually consistent `eligible_*` boolean flags (e.g., rejecting `normal_only_cal_val` rows inside `PATCHCORE_A1` or non-`good` labels inside A2 `normal_only_cal_val`).
4. Canonical field mapping preserving all original identifiers and relative paths:
   - `image_id` <- `source_image_id`
   - `image_path` <- `relative_path`
   - `defect_label` <- `defect_class`
   - `split` <- `"train" | "cal_val" | "test"`

## 3. Observed Live Real-Manifest Compatibility Results (CSV Metadata Only)

Executed in `phase6c_revision4_integration_tests.py::test_real_phase6a_revision1_manifests_adapt_cleanly_without_opening_images` and all four CLI dry-runs:

| Key | Source CSV | Source SHA-256 | Schema Variant | Train | Cal/Val | Test | Total | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `PATCHCORE_A1` | `experiments/csdei_v1/phase6A_revision1/protocol_a1_standard_mvtec.csv` | `61a6bc5591f58af3357c42c33906466c0fa4321f8adcbb1267b5430bf814ffd1` | `PATCHCORE_A1_PARTITION_ROLE_SCHEMA` | `3629` | `0` | `1725` | `5354` | PASS |
| `PATCHCORE_A2` | `experiments/csdei_v1/phase6A_revision1/protocol_a2_normal_calibrated.csv` | `b458c002260a386cec69d14d70fa5f63b401c3d1efebfe0bd440e5d008850e29` | `PATCHCORE_A2_PARTITION_ROLE_SCHEMA` | `2903` | `726` | `1725` | `5354` | PASS |
| `YOLO_PROTOCOL_B` | `experiments/csdei_v1/phase6A_revision1/protocol_b_image_disjoint_custom.csv` | `ff082628810f3f3f57bc45febebd969ca544d5908e0e23b0b61b4d29a53b6d21` | `YOLO_PROTOCOL_B_CSDEI_SPLIT_SCHEMA` | `3656` | `1214` | `484` | `5354` | PASS |

`SchemaAdaptedHardenedTestGate` in `test_evaluation_runner_v4.py` subclasses Revision 3 `HardenedTestGate`, keeping full Revision 3 provenance/ledger/hash verification against the real source manifest hash while staging test rows strictly via `adapt_approved_manifest()`.
