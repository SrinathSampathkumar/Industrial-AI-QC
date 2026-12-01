# Phase 6C Revision 3 — Validation & Checksum Evidence Report

## 1. Execution Command & Result

Command run after final code edits:

```powershell
venv\Scripts\python.exe -m pytest experiments\csdei_v1\phase6C_revision3\concurrency_and_recovery_tests.py -v
```

Observed result: **`15 passed in 28.12s`** (exit code `0`, 0 skipped, 0 failed).

> [!NOTE]
> All tests executed exclusively against isolated temporary synthetic fixtures under `pytest`'s `tmp_path`. In RAM-gate unit tests, `hardened_training_preflight.get_system_ram_gb` was mocked to test both `< 4.0 GB` rejection (`3.2 GB`) and `>= 4.0 GB` pass (`5.5 GB`) because live workstation available RAM was below `4.0 GB`. Zero real datasets were materialized, zero real test images were staged, and zero training occurred.

## 2. Passed Test Cases (15 / 15)

1. `test_no_rows_override_for_test_only_in_production` — PASSED
2. `test_immutable_baseline_registry_intact_and_tamper_rejected` — PASSED
3. `test_multiprocess_simultaneous_test_authorization_only_one_wins` — PASSED (`spawn` `ProcessPoolExecutor`, 4 simultaneous workers: 1 win, 3 blocked by `HardenedLedgerError`)
4. `test_multiprocess_concurrent_run_registry_updates_zero_lost_updates` — PASSED (`spawn` `ProcessPoolExecutor`, 6 concurrent appends, 0 lost updates, intact hash chain)
5. `test_run_registry_simulated_crash_before_replace_and_recovery` — PASSED (`simulate_crash_before_replace=True` leaves prior registry intact, `.tmp_*` detected, `recover_incomplete_updates()` archives cleanly)
6. `test_deleted_or_tampered_ledger_triggers_terminal_security_incident` — PASSED (deleted ledger raises `TerminalSecurityIncidentError` + writes `SECURITY_INCIDENT.json`)
7. `test_tampered_anchor_and_human_reviewed_recovery` — PASSED
8. `test_hardened_test_gate_rejects_empty_test_manifest` — PASSED
9. `test_hardened_test_gate_full_flow_and_tamper_reverification` — PASSED
10. `test_workspace_integrity_verifier_catches_extra_missing_modified_files` — PASSED
11. `test_patchcore_a2_calibration_and_selection_rejects_contamination_and_nan` — PASSED
12. `test_seed42_replication_gate_and_preflight_ram_gate` — PASSED
13. `test_deleted_anchor_triggers_terminal_security_incident` — PASSED
14. `test_hardened_test_gate_pre_eval_staged_image_tamper_rejected` — PASSED
15. `test_patchcore_a2_missing_scores_and_preflight_blocks_tampered_workspace` — PASSED

## 3. Verified Python Deliverable SHA-256 Checksums

| File | SHA-256 |
| --- | --- |
| `append_run_registry.py` | `a7d5bd2fa4f2bb924673da8bf0cddd94e0856ca96380d5a425c468af53099fd5` |
| `checkpoint_selection_evidence.py` | `561eb5efdeee979ed6f2d1a544fd4019976107bdc244530bbdb48ba9e9f672b9` |
| `concurrency_and_recovery_tests.py` | `89a27a299eff9bbb5e519700ee5db16be9145c6bee188c7db4b35bfb816551c2` |
| `hardened_materializer.py` | `3cca5361559202a9e10da32d77f87632b53b4cdfb55fb79b13dbc771802e8a34` |
| `hardened_test_gate.py` | `6fb7a43485c26bb35be13baf191b679bcaa89129a021550b20ae9e0e2859645b` |
| `hardened_test_ledger.py` | `54d39ce03de46fbfc24595010808b28319287a08b149782089a19753469cde99` |
| `hardened_training_preflight.py` | `b7f4c3f82f59eb40c96b5696cfa4422694ed8b364304e2bb1ef02f0a0ca5255c` |
| `immutable_baseline_registry.py` | `b418a550461a56080c186f672c7c9aa1beb181f72765931be078dc6301b221dd` |
| `patchcore_a2_calibration_evidence.py` | `91442e654bc398081625f543bf5ff4ce1705250ed3494015d4abf69329b71257` |
| `seed_replication_gate.py` | `fd2681a1229c9d3348c8b0580064d22226e55534afacf882f53caf3778acadd6` |
| `workspace_integrity_verifier.py` | `3f0486681bd56cc411c9e476a5c4e5f4c91368edd968b2e5194eee6afdf24c40` |

Pinned upstream artifacts verified untouched:
- `experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json`: `9d9c94f50e03536a9a0b69308a00cf2ee1a67a5a9d8f9db0f268e0af5ccc920d`
