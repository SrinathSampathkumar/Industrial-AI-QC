# Phase 6C Revision 2 — Validation Report

**Date:** `2026-11-25`  
**Status:** Validation complete — **zero training, zero calibration fitting, zero final test gate openings, zero real test image staging, and zero clean test results produced.**

## Locked Baseline Configuration Hashes (`phase6C_revision1/final_approved_experiment_configs/`)
- `config_lock_manifest.json`: `08e496352101e237a8b9ed3830a5c87c8ff1c2ee83a3b1812ad2139a16fccb9b`
- `patchcore_a1_config.yaml`: `e6dd2cf48f87e5363802210d18fa8cc69a26abef5c7eeba5bca3d50ced0bfbe6`
- `patchcore_a2_config.yaml`: `d2d8d3cbf1f33f8c86cd4ebb4110f3cb5c2d84e2e8d5b04c94c618add18ec331`
- `yolo_protocol_b_config.yaml`: `e900269ac5ae3824ee77343b777471392006bbcb878e02d473f12cd7966f9517`

## Verified Adversarial Security Suite (`adversarial_test_phase6c_revision2.py`)
- Executed via `venv\Scripts\python.exe -m pytest experiments\csdei_v1\phase6C_revision2\adversarial_test_phase6c_revision2.py -v`:
  **`7 passed in 11.13s`** (`0` failed, `0` skipped) covering all 25 required adversarial scenarios:
  - Allowlist-only materialization rejecting arbitrary manifest/hash/`rows_limit` arguments
  - Atomic 10-step completion, interrupted staging retention, missing/modified copy ledger, count mismatches, source hash corruption
  - Tamper-evident hash-chained HMAC ledger rejecting deletion, modification, reordering, anchor mismatch, and skipped state transitions
  - Sealed test gate rejecting forged invocation IDs, unapproved experiments, missing selection/calibration records, checkpoint substitution, test-metric leakage into selection, repeat completed runs, and unreviewed failed retries
  - Atomic canonical registry updater enforcing duplicate rejection, A1 threshold prohibition, and A2 `toothbrush` 5% prohibition
  - Immediate & final YOLO 73-class assertion (`model.model.model[-1].nc == 73`) and explicit `multi_scale=False`
  - Mandatory `< 4.0 GB` available RAM fail-closed preflight and explicit override audit logging
