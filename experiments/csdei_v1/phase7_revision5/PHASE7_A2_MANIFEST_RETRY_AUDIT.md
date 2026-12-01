# Phase 7 Revision 5 — PatchCore A2 Output-Manifest Failure & Retry Audit

**Audit Date (UTC):** 2026-11-30  
**Scope:** Independent, read-only audit of the failed first execution and successful retry of `Verify A2 counts and write A2 SHA-256 manifest`, independent Python `hashlib` SHA-256 verification of all PatchCore Protocol A2 outputs, category and prediction-record counts, and integrity of protected Phase 6B / Phase 6C / Phase 7 artifacts.  
**Audit Execution Policy:** Read-only across all existing files; no model inference, training, calibration, or sealed test evaluation executed.

---

## 1. Exact Cause of First Command's Failure

### Transcript & Execution Details
- **Transcript Source:** `C:\Users\srina\.gemini\antigravity\brain\9326f2cd-a2a9-46b5-b301-24571b0faa58\.system_generated\logs\transcript_full.jsonl` (model call `step_index: 2666` at `2026-11-30T10:56:24Z`; tool result `step_index: 2667` at `2026-11-30T10:56:40Z`, local run window `16:26:40+05:30` to `16:26:46+05:30`).
- **Tool Summary:** `Verify A2 counts and write A2 SHA-256 manifest`
- **Invocation Form:** PowerShell inline `.\venv\Scripts\python.exe -c "..."` containing nested double quotes (`\"`) inside Python f-strings on line 20 and line 28:
  - Line 20: `print(f'  {cat:12s} imgs={cr[\"test_images_total\"]:3d} norm={cr[\"test_normal_count\"]:2d} anom={cr[\"test_anomaly_count\"]:3d} tsha={tsha} counts={cnt}')`
  - Line 28: `f'experiments/csdei_v1/phase6C_runs/sealed_test_gate/staged_patchcore_a2_{a2_json[\"invocation_id\"]}/STAGING_MANIFEST.json',`
- **Exit Code:** `1`

### Exact Verbatim Error Output & Traceback
```text
  File "<string>", line 20
    print(f'  {cat:12s} imgs={cr[" test_images_total\]:3d}
                                 ^
SyntaxError: unterminated string literal (detected at line 20)
```

### Root Cause Analysis & Pre/Post File State
- PowerShell parsed the outer double-quoted `-c "..."` string and corrupted/stripped the escaped inner `\"` delimiters before Python received the source string (`cr[" test_images_total\]:3d}`).
- Failure occurred at **Python AST compilation time (`SyntaxError`)** before a single line of Python executed.
- **No partial, truncated, or incomplete manifest was created:** zero files were read or written by attempt 1 (`patchcore_a2_outputs_sha256_manifest.json` did not exist prior to the retry).
- The actual PatchCore A2 evaluation (`test_evaluation_runner_v5.py`) had already completed earlier (`10:55:33+00:00`) cleanly and independently of this command.

---

## 2. Why the Second Attempt Succeeded

- **Transcript Source:** `step_index: 2668` (`2026-11-30T10:56:47Z`) and result `step_index: 2669` (`2026-11-30T10:56:54Z` to `16:27:05+05:30`), **Exit Code: `0`**.
- **Fix Applied:** Eliminated nested double quotes inside f-strings by extracting dictionary fields into single-quoted local variables prior to string formatting (`tot_i = cr['test_images_total']`, `n_i = cr['test_normal_count']`, `a_i = cr['test_anomaly_count']`, `inv_id = a2_json['invocation_id']`).
- **Observed Result:** Python compiled without error, printed the per-category verification lines for all 15 categories (14 calibrated + `toothbrush` reported as `tsha=None counts=BLOCKED`, total `1,725` images), and wrote [patchcore_a2_outputs_sha256_manifest.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a2/patchcore_a2_outputs_sha256_manifest.json) (`1,931` bytes, `generated_at_utc: 2026-11-30T10:57:05+00:00`, SHA-256 `b577ec00df587ed17df52684576b8f7bee11f9c726e355e9283dd1bd1caabe96`).

---

## 3. Independent Python `hashlib` SHA-256 Verification Table

All hashes below were independently recomputed using Python `hashlib.sha256()` directly against on-disk files and cross-checked against [patchcore_a2_outputs_sha256_manifest.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a2/patchcore_a2_outputs_sha256_manifest.json) (`schema_version: phase7_revision5.patchcore_a2_outputs_sha256.v1`, `invocation_id: inv_phase6c_patchcore_a2_normal_cal_v1_c9cc42983a`).

| Artifact Path | Size (Bytes) | Independently Computed SHA-256 | Manifest Entry Status |
| :--- | ---: | :--- | :--- |
| [sealed_test_results_patchcore_a2.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a2/sealed_test_results_patchcore_a2.json) | 531,624 | `0d9d16aa9c4ef3d90a3d922fa5370f6ca1ae5a61965040448990eaf7c758d052` | Exact match |
| [metrics_a2_calibrated.csv](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a2/metrics_a2_calibrated.csv) | 3,948 | `e2372960d6e7a79b3b993dd990474c3d42461b90090df7dc296b5c672a8e0969` | Exact match |
| [raw_predictions_a2.csv](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a2/raw_predictions_a2.csv) | 138,750 | `02610932acaa19c824f1a526fa5f98e246a0d266b6443eb9e59c63219f4fa213` | Exact match |
| [training_summary_a2.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a2/training_summary_a2.json) | 21,618 | `f24ef37afb780d39d094970aaba93140c8aa3b2219d049a2aca5c65f496f324e` | Exact match |
| [training_summary_a2_progress.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a2/training_summary_a2_progress.json) | 19,593 | `91e63f6e603e10d8d9d32493a22c53abff354d6ba8111e64ed189a1a5e969973` | Exact match |
| [STAGING_MANIFEST.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/sealed_test_gate/staged_patchcore_a2_inv_phase6c_patchcore_a2_normal_cal_v1_c9cc42983a/STAGING_MANIFEST.json) | 1,054,183 | `32a9c6b1bb3c504a3407c3764a252e6465bae3115fa68e8ade32c5cee8f60663` | Exact match |
| [hardened_test_ledger.jsonl](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/sealed_test_gate/hardened_test_ledger.jsonl) | 38,289 | `176a39e75a0605963a91623d7891f734ee356246e327ba2e07a948f5df27fe37` | Exact match |
| [audit_anchor.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/sealed_test_gate/audit_anchor.json) | 372 | `45c1d7f24c345c7c17c8720ef480889ebd5d51454f518d2335fc3d246d78ce08` | Exact match |
| [patchcore_a2_outputs_sha256_manifest.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_runs/patchcore_a2/patchcore_a2_outputs_sha256_manifest.json) | 1,931 | `b577ec00df587ed17df52684576b8f7bee11f9c726e355e9283dd1bd1caabe96` | Self-manifest (exact match to retry output) |

---

## 4. Artifact Existence and Count Checks

- `experiments/csdei_v1/phase6C_runs/patchcore_a2/` contains **6 files** total (`metrics_a2_calibrated.csv`, `patchcore_a2_outputs_sha256_manifest.json`, `raw_predictions_a2.csv`, `sealed_test_results_patchcore_a2.json`, `training_summary_a2.json`, `training_summary_a2_progress.json`).
- `patchcore_a2_outputs_sha256_manifest.json` records **`8`** file entries (`FILE_COUNT: 8`), covering all 5 A2 data/training artifacts plus `STAGING_MANIFEST.json`, `hardened_test_ledger.jsonl`, and `audit_anchor.json`. All `8/8` entries exist on disk with exact size and SHA-256 matches.

---

## 5. Category and Prediction-Record Count Checks

- **Category Coverage in JSON & CSV:** `15` MVTec categories present in `sealed_test_results_patchcore_a2.json` (`json_cats = 15`) and `15` rows in `metrics_a2_calibrated.csv` (`csv_cats = 15`).
- **Calibrated vs. Blocked Categories:** `14` categories calibrated (`cal_cats = 14`); `toothbrush` explicitly documented as non-calibratable (`calibration_status = NOT_CALIBRATABLE_AT_TARGET_ALPHA`, `operating_point_eval_status = BLOCKED_NOT_CALIBRATABLE_AT_TARGET_ALPHA`, `threshold_value = ''`, `threshold_dependent_metrics = None`).
- **Prediction Records:** `raw_predictions_a2.csv` contains **`1,725`** prediction records (`1,725` unique `image_id` entries), matching the total official MVTec AD test image count across all 15 categories.

---

## 6. Protected Artifact Integrity Verification

All protected upstream artifacts and previously completed evaluation artifacts were checked intact and unmodified:

| Protected Group | Verified Scope & SHA-256 Evidence | Status |
| :--- | :--- | :--- |
| **Hardened Test Ledger** | `HardenedTestLedger.verify_integrity()` passed across **`26` HMAC ledger events** (`176a39e75a0605963a91623d7891f734ee356246e327ba2e07a948f5df27fe37`). | Verified |
| **PatchCore Checkpoints & Thresholds** | `30` PatchCore `.pth`/model artifacts (`15` A1 + `15` A2) and `14` A2 threshold artifacts verified intact. | Verified |
| **YOLO Freeze Manifests & Results** | `3` frozen YOLO manifests intact; `eval_results_protocol_b.json` SHA-256 `d912c5d549819b0b821fe3a8ca8439831e7ae7d062110de0f5af7d4ae86d1c39`. | Verified |
| **Canonical Phase 6B Baseline** | Canonical Phase 6B registry verified (`1` baseline, SHA-256 `9d9c94f50e03536a9a0b69308a00cf2ee1a67a5a9d8f9db0f268e0af5ccc920d`). | Verified |
| **Original PatchCore A1 Outputs** | `sealed_test_results_patchcore_a1.json` (`b7e93f402c44d16c4595788597c5251da4e261ccf127941ddfad20c1f7b6cfdc`), `metrics_a1_threshold_free.csv` (`8b9cdb3f4c02af7a0cfedae08cf4b3c3b86299f5811f8da7a90007d08f53add1`), `raw_predictions_a1.csv` (`8dac4d963d9f4a88e13b4063af4970606e46ea16e32d65411f7c0a7d5d8652db`). | Verified |
| **PatchCore A1 Addendum Outputs** | `sealed_test_results_patchcore_a1_pixel_auroc_addendum.json` (`82dc0e9e09634c6a95110dbec71ec3529cb19766c2bed0a0f5cdc31d044ce840`), `metrics_a1_threshold_free_corrected_addendum.csv` (`bfacbd27bbc2afb9a4b2086a6717bf5fe516ba91ab2e90a416665f0501e5faa0`), `addendum_sha256_manifest.json` (`695d918785b7d3bbccc7f3128ac8de47ad580479aa54e5e80faec627d7ed1853`). | Verified |

---

## 7. Failure Classification

**Classification: Purely Operational (Shell-Quoting Syntax Error).**  
The exit code `1` event was caused solely by PowerShell escaping corruption inside an ad-hoc `-c "..."` diagnostic invocation and failed during Python parsing prior to execution. It does not represent an environment malfunction, CUDA/memory issue, data-staging anomaly, or model-evaluation integrity defect.

---

## 8. Observations & Scope Notes

1. `patchcore_a2_outputs_sha256_manifest.json` was authored post-evaluation as a dedicated SHA-256 verification manifest rather than emitted inline by `test_evaluation_runner_v5.py`; it covers the 8 target output/governance files and intentionally does not self-hash itself.
2. `training_summary_a2.json` and `training_summary_a2_progress.json` are preserved Phase 6C training artifacts co-located in `experiments/csdei_v1/phase6C_runs/patchcore_a2/` alongside the Phase 7 evaluation outputs.
3. For `toothbrush`, threshold-dependent operating-point evaluation remains intentionally blocked (`BLOCKED_NOT_CALIBRATABLE_AT_TARGET_ALPHA`) due to the frozen Phase 6C A2 calibration boundary (`14` valid thresholds across `15` categories). No unverified metrics were extrapolated.

---

## 9. Final Audit Result

**FINAL AUDIT RESULT: `PASS`**  
All 8 A2 manifest hashes, all 4 expected reference hashes, all 15 category outputs (`14` calibrated + `1` blocked `toothbrush`), all `1,725` raw prediction records, all `26` HMAC ledger events, and all protected upstream/evaluation artifacts pass independent verification with zero discrepancies.
