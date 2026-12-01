# Final Phase 6C Revision 4 Audit & NVIDIA RTX 2050 GPU Preflight Report

**Overall Decision:** **`APPROVED WITH DOCUMENTED LIMITATIONS`**  
*(Training has NOT been executed. Waiting for explicit human authorization before launching Seed-42 / A1 / A2 execution.)*

---

## 1. Component Readiness Decisions

| Pipeline Component | Readiness Decision | Blocking Issues for Training? |
| --- | --- | --- |
| **PatchCore A1** (`patchcore_a1_runner_v4.py`) | **READY WITH DOCUMENTED LIMITATIONS** | None (all Revision 3 controls, A1 split `3,629 / 0 / 1,725`, `batch=16`, `workers=0`, `accelerator="gpu"`, `devices=1`, threshold-free policy verified). |
| **PatchCore A2** (`patchcore_a2_runner_v4.py`) | **READY WITH DOCUMENTED LIMITATIONS** | None for training & `cal_val` calibration (`2,903 / 726 / 1,725`, `batch=8`, `workers=0`, raw scores, no scaler, `alpha=0.05`, `k = ceil((n+1)*(1-alpha))`, `score > threshold`, `toothbrush` `NOT_CALIBRATABLE_AT_TARGET_ALPHA`). |
| **YOLO Protocol B** (`yolo_protocol_b_runner_v4.py`) | **READY (SEED 42) WITH DOCUMENTED LIMITATIONS** | None for training (`3,656 / 1,214 / 484`, generic COCO `yolo11s.pt`, fresh `73`-class head, `device=0`, `imgsz=640`, `batch=4`, `nbs=64`, `workers=0`, `cache=False`, `amp=True`, `multi_scale=False`, `epochs=120`, `patience=30`, `close_mosaic=20`; seeds `123`/`456` gated on seed-42 evidence + human approval). |
| **Final Test Evaluation** (`test_evaluation_runner_v4.py`) | **GATED WITH PRE-TEST LIMITATIONS** | Sealed test evaluation MUST remain closed until training completes; two multi-category/label-staging gaps documented below should be resolved before opening final test gates. |

---

## 2. Verified Hardware, Drivers & Software Stack

Measured live on workstation immediately prior to report finalization:

- **System RAM:** `5.944 GB` available (`5.74–5.76 GB` during dry-runs) / `15.649 GB` total (`>= 4.0 GB` mandatory floor **PASS**, `ram_override_permitted = false`).
- **Free Disk Space:** `166.55 GB` (`>= 20.0 GB` floor **PASS**).
- **GPU & CUDA:** `NVIDIA GeForce RTX 2050` (device index `0`, WDDM), `torch.cuda.is_available() == True`, CUDA runtime `12.1` (`2.5.1+cu121`), NVIDIA driver `610.91` (`CUDA UMD Version 13.3`).
- **VRAM & Utilization:** `4096 MiB` (`4095.5 MB`) total dedicated VRAM, `3303.7 MB` free VRAM (`>= 2500.0 MB` preflight floor **PASS**), `0%` GPU utilization, `No running processes found`.
- **Isolated Synthetic CUDA Tensor Allocation:** Allocated `(1, 3, 256, 256)` float32 tensor on `cuda:0` (`786,432` allocated bytes, `786,432` peak bytes), verified peak memory tracking and `torch.cuda.empty_cache()` cleanup with zero model training.
- **Versions:** `Python 3.12.0`, `PyTorch 2.5.1+cu121`, `Ultralytics 8.4.84`, `Anomalib 2.5.0`.

---

## 3. Execution-Path, Configuration & Integrity Verification

1. **Revision 3 Controls Integrated in `execute=True` Branches:**
   - Verified directly in `run_patchcore_a1_v4`, `run_patchcore_a2_v4`, `run_yolo_protocol_b_v4`, and `_execute_eval_with_bound_spec` / `evaluate_final_test_v4`: immutable Phase 6B baseline registry hash (`9d9c94f50e03536a9a0b69308a00cf2ee1a67a5a9d8f9db0f268e0af5ccc920d`), `config_lock_manifest.json` (`08e49635...`), per-config YAML SHA-256s, `approved_manifest_schema_adapter` mapping of Phase 6A Revision 1 headers (`partition_role` / `csdei_v1_split`), `materialize_hardened_dataset`, `verify_workspace_full`, `SingleGPULock`, `AppendOnlyRunRegistry`, `run_hardened_training_preflight`, `create_and_register_selection_record`, A2 conformal calibration (`cal_val_scores.json` provenance), and `SchemaAdaptedHardenedTestGate`.
2. **CUDA & Device Enforcement:**
   - Preflight enforces `resolve_runtime_device("cuda")` and `torch.cuda.is_available()` (no silent CPU fallback).
   - PatchCore A1/A2 pass `Engine(accelerator="gpu", devices=1, ...)`; A2 also explicitly places `model.to("cuda").eval()` and input batch `.to("cuda")` for `cal_val` scoring.
   - YOLO explicitly passes `"device": 0` alongside all locked hyperparameters (`exist_ok=False`, `rect=False`, etc.).
3. **Manifest & Hash Preservation:**
   - `protocol_a1_standard_mvtec.csv`: `61a6bc5591f58af3357c42c33906466c0fa4321f8adcbb1267b5430bf814ffd1` (`3629 / 0 / 1725`)
   - `protocol_a2_normal_calibrated.csv`: `b458c002260a386cec69d14d70fa5f63b401c3d1efebfe0bd440e5d008850e29` (`2903 / 726 / 1725`)
   - `protocol_b_image_disjoint_custom.csv`: `ff082628810f3f3f57bc45febebd969ca544d5908e0e23b0b61b4d29a53b6d21` (`3656 / 1214 / 484`)
   - `datasets_yolo/data.yaml`: `2232d2a76fd392598dc9b6dff7e73085565e817fd6cbfa4b3459dedd2db2fc87` (73 class names; `non_destructive_materializer_v2` writes `nc: 73`)
   - `yolo11s.pt`: `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5`
   - `experiments/csdei_v1/phase6C_runs` does **not** exist.
4. **Deprecated Runners & Bypasses:**
   - Revision 2 execute paths (`run_patchcore_v2(..., execute=True)`, `run_yolo_v2(..., execute=True)`, `execute_test_evaluation_v2`) all raise `DeprecatedExecutionPathError("DEPRECATED_EXECUTION_PATH: ...")`.

---

## 4. Reproduced Integration & Windows Multiprocessing Tests

Executed fresh during this audit (`.\venv\Scripts\python.exe -m pytest experiments\csdei_v1\phase6C_revision4\phase6c_revision4_integration_tests.py -v`):

- **Result:** **`7 passed in 16.72s`** (0 failed, 0 skipped, 0 timeouts).
- **Multiprocessing verification:**
  - `test_bounded_spawn_multiprocess_authorization_only_one_wins`: **PASS** (4 `spawn` workers raced on `HardenedTestLedger`; strictly `1` won authorization, `3` raised `HardenedLedgerError`; explicit `join(timeout=15.0)` & cleanup).
  - `test_bounded_spawn_multiprocess_run_registry_concurrent_writes_and_isolation`: **PASS** (4 `spawn` workers committed `4/4` concurrent updates to A1 `AppendOnlyRunRegistry`; A2 isolated; baseline hash unchanged).

---

## 5. Documented Limitations (Must Be Acknowledged)

1. **Materialization-before-preflight order on cold workspaces (`execute=True`):** PatchCore A1/A2 and YOLO runners invoke `materialize_hardened_dataset` (`E`), `verify_workspace_full` (`F`), and `SingleGPULock` (`G`) before `run_hardened_training_preflight` (`D`). If `execute=True` were called when free RAM falls below `4.0 GB` and no workspace exists yet, dataset files would copy before `D` blocks training. *(Training itself remains strictly blocked.)*
2. **No per-run peak CUDA VRAM logging in runner metadata:** Runners verify `free_vram_mb >= 2500.0` at preflight and call `torch.cuda.empty_cache()`, but do not record `torch.cuda.max_memory_allocated()` inside registry provenance. *(Note: PyTorch CUDA allocation & peak tracking work properly on this RTX 2050, verified above.)*
3. **Final Test Evaluation (`test_evaluation_runner_v4.py`) pre-test gaps (do not affect training):**
   - **PatchCore 15-category mismatch:** A1/A2 create 15 per-category selection records sharing one `(experiment_id, split_protocol)`, while `evaluate_final_test_v4` verifies one `selection_record_path` and permanently closes `(experiment_id, split_protocol)` on first completion.
   - **YOLO label staging:** `SchemaAdaptedHardenedTestGate.stage_final_test` copies test `images/` (`484` files) without staging `labels/test/*.txt` or test `data.yaml`.
4. **Legacy scripts untouched per preservation rules:** Phase 6C Revision 1 runners (`experiments/csdei_v1/phase6C_revision1/*_runner.py`), `scripts/training/*`, and root scripts (`train_yolo11s_v2.py`, `resume_training.py`, `run_yolo.py`, `validate_v2.py`) remain runnable if invoked manually outside Revision 4.
5. **Windows single-user security boundary & Protocol B dataset exposure:** Interactive OS account `srinath-hp-vict\srina` owns local ledger & HMAC key ACLs (`NOT PROTECTED` against full same-user deletion/Admin key forgery); YOLO Protocol B physical specimen independence is `NOT AVAILABLE` and `484/484` test images have historical project exposure.
