# Phase 6C Revision 4 — Runner Integration & Validation Report

## 1. Automated Integration & Regression Suite

Command executed after final edits:

```powershell
venv\Scripts\python.exe -m pytest experiments\csdei_v1\phase6C_revision4\phase6c_revision4_integration_tests.py -v
```

Observed result: **`7 passed in 19.13s`** (exit code `0`, 0 failed, 0 skipped):
1. `test_rev2_execution_paths_blocked_and_rev4_excludes_rev2_bypasses` — **PASS**
2. `test_real_phase6a_revision1_manifests_adapt_cleanly_without_opening_images` — **PASS**
3. `test_schema_adapter_synthetic_header_compat_and_rejections` — **PASS**
4. `test_rev4_dry_runs_verify_controls_and_enforce_4gb_ram_gate` — **PASS**
5. `test_a2_conformal_calibration_and_schema_adapted_test_eval_runner` — **PASS**
6. `test_bounded_spawn_multiprocess_authorization_only_one_wins` — **PASS**
7. `test_bounded_spawn_multiprocess_run_registry_concurrent_writes_and_isolation` — **PASS**

## 2. Live CLI Dry-Run Outputs & 4.0 GB RAM Gate Status

All four Revision 4 entry points ran cleanly without arguments (`--dry-run` default), verifying immutable Phase 6B registry, locked YAML hashes, `config_lock_manifest.json`, and Phase 6A Revision 1 CSV schemas without opening images or creating `phase6C_runs`:

- `patchcore_a1_runner_v4.py`: **PASS (Dry-Run)** — `train=3629`, `cal=0`, `test=1725`, `batch=16`, `workers=0`, `threshold_creation_permitted=false`; `ram_gate`: `required=4.0 GB`, `measured=2.7 GB`, `ram_override_permitted=false`, `status=BLOCKED_BELOW_4GB_RAM_THRESHOLD`.
- `patchcore_a2_runner_v4.py`: **PASS (Dry-Run)** — `train=2903`, `cal=726`, `test=1725`, `batch=8`, `workers=0`, `scaler_policy=NO_MINMAX_OR_ROBUST_SCALER`, `order_statistic_rule=k = ceil((n+1)*(1-alpha))`, `toothbrush_status=NOT_CALIBRATABLE_AT_TARGET_ALPHA`; `ram_gate`: `status=BLOCKED_BELOW_4GB_RAM_THRESHOLD`.
- `yolo_protocol_b_runner_v4.py`: **PASS (Dry-Run)** — `train=3656`, `cal_val=1214`, `test=484`, `expected_nc=73`, `imgsz=640`, `batch=4`, `nbs=64`, `workers=0`, `cache=false`, `amp=true`, `multi_scale=false`; `ram_gate`: `measured=2.6 GB`, `status=BLOCKED_BELOW_4GB_RAM_THRESHOLD`.
- `test_evaluation_runner_v4.py --experiment PATCHCORE_A2`: **PASS (Dry-Run)** — `test_gate_opened=false`, `test_evaluation_executed=false`, `test_count=1725`.

## 3. Compliance Summary Table (PASS / FAIL / WARNING / NOT VERIFIED)

| Check | Status | Notes |
| --- | --- | --- |
| Revision 2 execute paths blocked (`DEPRECATED_EXECUTION_PATH`) | **PASS** | All three `*_v2.py` execution paths verified failing closed; dry-runs intact. |
| Legacy Revision 1 & root/script training files preserved untouched | **PASS** | Inventoried in `deprecated_runner_block_report.md` (WARNING: unintegrated if run directly outside Rev 4). |
| Real Phase 6A Revision 1 CSV headers adapted (A1/A2/Protocol B) | **PASS** | Exact counts verified from CSV metadata without opening test images. |
| Production APIs clean of test overrides & caller hashes/IDs | **PASS** | Verified via `inspect.signature` and AST/text checks. |
| Conformal quantile `k=ceil((n+1)*(1-alpha))` & `toothbrush` block | **PASS** | Verified with synthetic finite A2 scores (`n=20` calibrated, `n=12` uncalibratable). |
| Bounded Windows `spawn` multiprocessing tests | **PASS** | Zero stalls/timeouts; deterministic 1-winner authorization and 0 lost run-registry writes. |
| Immutable Phase 6B baseline registry hash (`9d9c94f5...`) | **PASS** | Bit-identical after all checks. |
| Live workstation available RAM (`2.60–2.70 GB < 4.0 GB`) | **WARNING (BLOCKED)** | Correctly blocked from real training (`BLOCKED_BELOW_4GB_RAM_THRESHOLD`); no override added. |
| End-to-end real GPU training, real dataset materialization, & real test eval | **NOT VERIFIED (PROHIBITED BY TASK)** | Intentionally not executed per Phase 6C Revision 4 NO-TRAINING mandate. |
