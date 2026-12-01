# Phase 6C Revision 1 — Executive Summary

**Date:** `2026-11-25`  
**Status:** Execution safeguards & runners prepared and dry-run verified — **awaiting independent Codex review and explicit human approval before launching any GPU training.**

- **Immutable Configs Locked:** PatchCore A1 (`batch=16, workers=0`), PatchCore A2 (`batch=8, workers=0`, raw scores / no scaler, $\alpha=0.05$, `toothbrush` `NOT_CALIBRATABLE_AT_TARGET_ALPHA`), and YOLO Protocol B (`imgsz=640, batch=4, nbs=64, workers=0, amp=True, cache=False, epochs=120, patience=30, close_mosaic=20`, fresh `yolo11s.pt` 73-class init, seed `42` primary + gated `123`/`456`) locked in `final_approved_experiment_configs/` with `config_lock_manifest.json`.
- **Non-Destructive Materializer:** Copies manifests via real byte-verified files (`st_nlink==1`, zero hardlinks/symlinks/junctions), verifies pre/post SHA-256, preserves empty & missing normal YOLO labels, omits `test` from training `data.yaml`, and blocks overwrite of existing workspaces.
- **Sealed Test Gate:** Programmatic append-only `evaluation_access_ledger.json` blocks unauthorized, unreviewed-failure, cal_val-violating, or repeated final-test invocations.
- **No Training / No Gate Opened:** Zero training, zero calibration fitting, zero test runs executed; `experiments/csdei_v1/phase6C/` and all protected assets remain untouched.
