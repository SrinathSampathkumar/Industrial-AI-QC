# Phase 6C Revision 1 — Sealed Final-Test Evaluation Gate Report

**Implementation:** [sealed_test_evaluation_gate.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision1/sealed_test_evaluation_gate.py) & [test_evaluation_runner.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision1/test_evaluation_runner.py)  
**Access Ledger Target:** `experiments/csdei_v1/phase6C_runs/evaluation_access_ledger.json` (**not opened; 0 invocations recorded**)

---

## 1. Enforced Isolation Between Training and Final Test
- Training workspaces contain **no `test` paths** and training `data.yaml` contains **no `test:` key** (`assert_no_test_paths_in_training_workspace` verifies both YAML structure and SHA-256 intersection against all manifest test hashes).
- Training and `cal_val` validation scripts (`patchcore_training_runner.py`, `yolo_training_runner.py`) never import or call `SealedTestEvaluationGate.open_gate()`.
- Checkpoint selection (`best.pt` for YOLO) and threshold calibration (A2 normal-only conformal quantile) execute exclusively prior to gate authorization (`selection_split == 'cal_val'`).

## 2. One-Shot Invocation Ledger Controls
Before reading any test image or staging test files, `open_gate(...)` enforces:
1. Explicit `operator_authorization == "EXPLICIT_AUTHORIZED_FINAL_TEST_EVALUATION"`.
2. Approved protocol (`PROTOCOL_A1_...`, `PROTOCOL_A2_...`, or `CUSTOM_CSDEI_V1_...`).
3. Verified locked config SHA-256 + dataset manifest SHA-256 + live finalized checkpoint SHA-256(s).
4. `selection_split in {'cal_val', 'train_only_a1'}` and `calibration_frozen=True`.
5. Pre-writes `"IN_PROGRESS"` record (`invocation_id`, `timestamp_utc`, hashes, `evaluator_version`) before reading test inputs.
6. **Non-repetition:** Once marked `"COMPLETED"`, subsequent calls for the same `(experiment_id, split_protocol)` fail with `TestGateError`.
7. **Failure review lock:** Any runtime exception marks `"FAILED_REQUIRES_REVIEW"` with `failure_reason`; retries are blocked until `record_review(invocation_id, reviewer, justification)` is recorded.
8. **Multi-seed rule:** YOLO seeds `[42, 123, 456]` are verified on `cal_val` first, then evaluated once together in a single authorized gate invocation.
