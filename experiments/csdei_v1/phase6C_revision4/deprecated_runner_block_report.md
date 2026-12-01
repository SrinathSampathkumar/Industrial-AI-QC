# Phase 6C Revision 4 — Deprecated Runner Block & Bypass Inventory Report

## 1. Revision 2 Production Execution Paths Disabled (`DEPRECATED_EXECUTION_PATH`)

All three Revision 2 runners preserve their historical code below fail-closed execution guards while continuing to permit strictly non-executing dry-run inspection:

| File | Guarded Symbol | Guard Behavior | Dry-Run Preservation |
| --- | --- | --- | --- |
| `experiments/csdei_v1/phase6C_revision2/patchcore_training_runner_v2.py` | `run_patchcore_v2(..., execute=True)` | Raises `DeprecatedExecutionPathError("DEPRECATED_EXECUTION_PATH: ...")` before GPU lock, materialization, or training | `execute=False` calls `build_patchcore_v2_dry_run()` (non-executing) |
| `experiments/csdei_v1/phase6C_revision2/yolo_training_runner_v2.py` | `run_yolo_v2(..., execute=True)` | Raises `DeprecatedExecutionPathError("DEPRECATED_EXECUTION_PATH: ...")` before GPU lock, materialization, or training | `execute=False` calls `build_yolo_v2_dry_run()` (non-executing) |
| `experiments/csdei_v1/phase6C_revision2/test_evaluation_runner_v2.py` | `execute_test_evaluation_v2(...)` | Raises `DeprecatedExecutionPathError("DEPRECATED_EXECUTION_PATH: ...")` immediately before ledger/gate initialization | `validate_test_eval_v2_dry_run()` remains dry-run only |

Verified via automated tests in `phase6c_revision4_integration_tests.py::test_rev2_execution_paths_blocked_and_rev4_excludes_rev2_bypasses` (PASS).

## 2. Repository-Wide Executable Entry Point Inventory

Under Revision 4 repository preservation rules (Section 1), historical Phase 6C Revision 1 and legacy pre-Phase-6C scripts outside Revision 2 were **not modified** and remain unintegrated historical/legacy entry points. They MUST NOT be invoked for clean Phase 6C research execution:

| Repository Path | Category | Status / Risk Classification |
| --- | --- | --- |
| `experiments/csdei_v1/phase6C_revision1/patchcore_training_runner.py` | Phase 6C Rev 1 runner | Preserved legacy Revision 1 path (unintegrated with Rev 3 hardened controls) |
| `experiments/csdei_v1/phase6C_revision1/yolo_training_runner.py` | Phase 6C Rev 1 runner | Preserved legacy Revision 1 path (unintegrated with Rev 3 hardened controls) |
| `experiments/csdei_v1/phase6C_revision1/test_evaluation_runner.py` | Phase 6C Rev 1 runner | Preserved legacy Revision 1 path (`SealedTestEvaluationGate` v1) |
| `scripts/training/train_patchcore.py` | Pre-Phase-6C script | Legacy training script (do not use for clean research) |
| `scripts/training/train_all_categories.py` | Pre-Phase-6C script | Legacy orchestrator |
| `scripts/training/retrain_toothbrush.py` | Pre-Phase-6C script | Legacy single-category script |
| `scripts/training/generate_scalers.py` | Pre-Phase-6C script | Legacy scaler fitting script (prohibited under A1/A2 clean rules) |
| `scripts/training/optimize_thresholds.py` | Pre-Phase-6C script | Legacy test-leaking threshold optimizer (quarantined) |
| `scripts/training/train_yolo_masks_v1.py`, `train_yolo_masks_v2.py` | Pre-Phase-6C scripts | Legacy contaminated/historical YOLO training scripts |
| `train_yolo11s_v2.py`, `validate_v2.py`, `resume_training.py`, `run_yolo.py`, `scratch_inference.py`, `preflight_check.py` | Root workspace scripts | Legacy pre-governance scripts (outside Revision 4 execution pipeline) |

## 3. Revision 4 Exclusion of Revision 2 Control Bypasses

Static text/AST inspection of `patchcore_a1_runner_v4.py`, `patchcore_a2_runner_v4.py`, `yolo_protocol_b_runner_v4.py`, and `test_evaluation_runner_v4.py` confirms zero references to `materialize_experiment_workspace`, `run_training_preflight_v2`, `SealedTestGateV2`, `atomic_register_artifacts`, or `tamper_evident_test_ledger`. All four Revision 4 runners exclusively invoke Revision 3 hardened modules plus `approved_manifest_schema_adapter.py`.
