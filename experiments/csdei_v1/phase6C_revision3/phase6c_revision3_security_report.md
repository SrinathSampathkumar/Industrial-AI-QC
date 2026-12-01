# Phase 6C Revision 3 — Security & Ledger Hardening Report

## 1. Purpose & Resolved Audit Blockers

Phase 6C Revision 3 (`experiments/csdei_v1/phase6C_revision3/`) closes the remaining MLOps, concurrency, provenance, and tamper-detection gaps identified during the Revision 2 audit without training models, fitting thresholds, or touching real dataset/test files.

Key security controls implemented:

1. **Removed `rows_override_for_test_only` from all production surfaces**:
   - `HardenedTestGate.stage_final_test`, `materialize_hardened_dataset`, `verify_hardened_workspace`, and `run_hardened_training_preflight` have zero test-only override arguments.
   - AST verification in `concurrency_and_recovery_tests.py` verifies `rows_override_for_test_only` is absent from every production `.py` module in `experiments/csdei_v1/phase6C_revision3/`.
   - Empty test manifests (`expected_test_excluded <= 0` or zero staged rows) are unconditionally refused (`HardenedTestGateError`).

2. **Immutable Phase 6B Baseline + Concurrent Append-Only Run Registry**:
   - `immutable_baseline_registry.py` pins `experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json` to SHA-256 `9d9c94f50e03536a9a0b69308a00cf2ee1a67a5a9d8f9db0f268e0af5ccc920d` in strict read-only `CLEAN_RESEARCH` mode.
   - `append_run_registry.py` (`AppendOnlyRunRegistry`) isolates Phase 6C checkpoints, calibration artifacts, thresholds, selection records, and approvals in a separate per-experiment JSON linked by `parent_baseline_registry_hash` and `experiment_config_hash`.
   - Interprocess synchronization via `msvcrt.locking` on `*.lock` plus unique per-PID/UUID temporary files (`.{name}.tmp_{pid}_{hex8}`), `os.fsync()`, pre-replace SHA-256 validation, hash chaining, and explicit `recover_incomplete_updates()`.

3. **`TERMINAL_SECURITY_INCIDENT` on Ledger/Anchor/Key Deletion or Tampering**:
   - `hardened_test_ledger.py` persists ledger events (`ledger.jsonl`), latest head anchor (`audit_anchor.json`), and HMAC key (`ledger_hmac.key`).
   - Once any initialization artifact exists (`ledger_hmac.key`, `audit_anchor.json`, or `ledger.jsonl`), missing companion artifacts, broken hash chains, or invalid HMAC signatures trigger `SECURITY_INCIDENT.json` (`TERMINAL_SECURITY_INCIDENT`) and raise `TerminalSecurityIncidentError` rather than silently recreating an empty replacement ledger.
   - Clearing an incident requires explicit `human_reviewed_recovery(reviewer, reason, verified_independent_anchor_sha256)` after restoring a verified external anchor.

4. **Exclusive Per-Experiment Interprocess Test Authorization & Re-Verification**:
   - `HardenedTestLedger.append_event` holds both `_experiment_lock(experiment_id, split_protocol)` and `_ledger_lock()` and scans verified ledger state across ALL processes on every transition, permitting strictly one `ACTIVE_STATES`, `COMPLETED`, or `FAILED_REQUIRES_REVIEW` invocation per `(experiment_id, split_protocol)`.
   - `HardenedTestGate` re-verifies all registry, config, manifest, checkpoint, calibration, and selection hashes immediately prior to `stage_final_test()` AND again immediately prior to `start_evaluation()` alongside every staged test file's disk SHA-256.

---

## 2. Explicit Windows Threat-Model Boundaries

> [!WARNING]
> Live Windows environment identity observed during implementation: interactive OS account `srinath-hp-vict\srina` (unprivileged `net user` returns `System error 5`). No dedicated restricted OS service account or ACL-isolated evaluation principal exists on this workstation.

| Threat / Attack Vector | Security Classification | Mechanism & Limitation |
| --- | --- | --- |
| Accidental/concurrent dual test evaluation across Python processes | **PROTECTED (Workflow + OS File Lock)** | Enforced by `msvcrt.locking` (`_experiment_lock` + `_ledger_lock`) and ledger `ACTIVE_STATES` check on every state transition. |
| Interrupted atomic registry write or parallel update race | **PROTECTED (Workflow + Atomic Lock)** | Enforced by `AppendOnlyRunRegistry._locked()`, unique `.tmp_{pid}_{hex8}`, `os.fsync()`, pre-commit SHA-256 check, and fail-closed `detect_incomplete_updates()`. |
| Partial file deletion (`ledger.jsonl` or `audit_anchor.json` removed) or single-artifact byte edit | **PROTECTED (Tamper-Evident Terminal Halt)** | Detected on next read/append; writes `SECURITY_INCIDENT.json` and raises `TerminalSecurityIncidentError`. |
| Same-user interactive filesystem rollback (deleting ALL of `ledger.jsonl`, `audit_anchor.json`, `ledger_hmac.key`, `SECURITY_INCIDENT.json`, and run-registry directory simultaneously as `srinath-hp-vict\srina`) | **NOT PROTECTED** | Without a separate privileged/service Windows user owning ACL-restricted ledger storage, the same OS user owns filesystem delete permissions on all local files. |
| Local Administrator / System compromise (reading `ledger_hmac.key` and forging ledger + anchor simultaneously) | **NOT PROTECTED** | `ledger_hmac.key` is stored locally; Administrator/same-user possession of the key allows full HMAC re-signing unless anchored externally (e.g., off-host CI/Git tag/remote witness). |

Therefore, Phase 6C Revision 3 security guarantees are **workflow-enforced interprocess integrity and local cryptographic tamper-evidence**, NOT OS-level mandatory access control or hardware immutability against an unrestrained local owner/Administrator.
