# Phase 6C Revision 4 — Windows Multiprocessing Investigation & Test Report

## 1. Root Cause Investigation of Stalled Concurrent Tests

During Codex's independent verification of Revision 3 (and reproduced initially in Revision 4 test run `task-925`), two concurrent Windows `spawn` tests timed out / stalled:

1. **Windows `spawn` Re-Imports the Entire Test Module in Every Child Process**:
   - Under Windows `multiprocessing`, every spawned child process executes top-level imports of the module containing the target function before running the worker body.
   - When test modules imported ML runners at top level (`patchcore_*`, `yolo_*`, `test_evaluation_*`, `canonical_registry`), each spawned worker loaded `torch` (+ CUDA runtime DLLs), `numpy`, and `joblib` simultaneously. On a workstation with `< 4 GB` available RAM (measured `2.60–2.70 GB` free during this session), launching 4–6 concurrent Python processes importing `torch` caused heavy paging/import contention past 15s (`timed_out: [0, 1, 2, 3]` on authorization and `[0, 1]` on run registry).
2. **`ProcessPoolExecutor.__exit__` Lacked Bounded Per-Process Join & Forced Cleanup**:
   - Using `ProcessPoolExecutor` context exit (`pool.map`) waited indefinitely without explicit per-process `join(timeout=...)`, `terminate()`, or `kill()`, masking child slowdowns as indefinite hangs.

## 2. Revision 4 Remediation

In `phase6c_revision4_integration_tests.py`:
- **Lightweight module top-level**: Heavy ML imports (`torch`, `yaml`, runners, registry modules) were moved inside the non-multiprocessing test functions so spawned children start without heavyweight DLL mapping overhead.
- **Direct `multiprocessing.get_context("spawn").Process` lifecycle**:
  - Top-level picklable worker functions (`_spawn_worker_authorize_ledger`, `_spawn_worker_append_run_registry`).
  - Synchronized `ctx.Event()` start barrier (`start_evt.wait(timeout=...)`) so workers contend cleanly.
  - Bounded `p.join(timeout=15.0)` (authorization) / `p.join(timeout=25.0)` (run registry) per process.
  - Guaranteed `finally:` cleanup calling `p.terminate()` and `p.kill()` if any child remains alive, plus explicit failure (`assert not timed_out`) so a stalled worker can NEVER pass.
  - Structured per-process JSON diagnostics (`worker_idx`, `pid`, `acquired`/`committed`, `elapsed_ms`, `error`) written by every worker.

## 3. Observed Execution Results

Executed after fixes (`venv\Scripts\python.exe -m pytest experiments\csdei_v1\phase6C_revision4\phase6c_revision4_integration_tests.py -v`):

- `test_bounded_spawn_multiprocess_authorization_only_one_wins`: **PASSED** (4 simultaneous `spawn` workers raced on `HardenedTestLedger`; 0 timed out; strictly 1 worker reached `AUTHORIZED` and 3 workers failed with `HardenedLedgerError`).
- `test_bounded_spawn_multiprocess_run_registry_concurrent_writes_and_isolation`: **PASSED** (4 simultaneous `spawn` workers appended distinct provenance records to `AppendOnlyRunRegistry`; 0 timed out; 4/4 committed with intact hash chain; isolated `a2_run_registry.json` untouched; Phase 6B baseline registry hash unchanged).
- Full 7-test suite completed cleanly in **`19.13s`** (`7 passed in 19.13s`).
