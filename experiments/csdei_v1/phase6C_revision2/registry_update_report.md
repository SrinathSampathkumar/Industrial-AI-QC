# Phase 6C Revision 2 — Atomic Registry Update & Provenance Report

**Implementation:** [atomic_registry_updater.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision2/atomic_registry_updater.py)

- Updates `canonical_model_registry.json` atomically (`write .tmp_reg` -> validate schema -> re-verify every newly added checkpoint and threshold SHA-256 on disk -> `os.fsync()` -> `os.replace()`).
- Enforces protocol invariants:
  - Duplicate `model_id` and duplicate `artifact_id` fail closed.
  - Protocol A1 entries **cannot** receive threshold calibration artifacts (`Threshold-free protocol ... cannot register threshold`).
  - Protocol A2 `toothbrush` (`n=12`) **cannot** receive an $\alpha=0.05$ threshold (`NOT_CALIBRATABLE_AT_TARGET_ALPHA`).
  - Protocol B YOLO runs register independent per-seed checkpoints (`seed=42`, `123`, `456`) with `cal_val`-selected `checkpoint_selection_record.json`.
- **Phase 6C Revision 2 execution state:** Live `phase6B_revision1/canonical_model_registry.json` was **not mutated** (tested cleanly against isolated temporary registry copies and synthetic artifacts in `adversarial_test_phase6c_revision2.py`).
