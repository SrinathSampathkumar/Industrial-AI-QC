# Phase 5.3 — Canonical Model Registry Proposal

**Date:** 2026-11-25  
**Current Registry Inspected:** [model_registry.py](file:///c:/PROJECTS/Industrial-AI-QC/scripts/registry/model_registry.py), [yolo_models.yaml](file:///c:/PROJECTS/Industrial-AI-QC/configs/yolo_models.yaml)  
**Status:** Design proposal only — **existing `scripts/registry/model_registry.py` and weights remain untouched.**

---

## 1. Current Registry Deficiencies

1. **PatchCore-Only Scope:** `ModelRegistry` discovers `models/patchcore/<cat>` directories (including non-functional `toothbrush_backup_k5` unless filtered by `is_trained()`) and reads `models/thresholds/thresholds.json`, but **does not register YOLO weights, ONNX exports, MinMaxScalers, or preprocessing transforms**.
2. **Checkpoint Fragmentation:** Three incompatible YOLO checkpoints are silently wired into different paths (`yolo11s_mvtec73_v2-6/weights/best.pt`, `models/checkpoints/best_masks_v1.pt`, `runs/msme_defect_detection-3/weights/best.pt`), with no SHA-256 verification at load time.
3. **Silent Calibration Drift:** `models/patchcore/toothbrush` (`k=9`, `AUROC=0.9167`) is loaded alongside `thresholds.json` + `toothbrush_scaler.pkl` computed from the superseded `k=5` snapshot (`AUROC=0.9194`).
4. **Hardcoded Preprocessing:** `inference_patchcore.py` sets `model.pre_processor = None` and applies a hardcoded `256×256` ImageNet transform disconnected from the registry.
5. **Unsafe Deserialization Surface:** `Patchcore.load_from_checkpoint(..., weights_only=False)` unpickles checkpoints without verifying cryptographic identity first.

---

## 2. Proposed Canonical Registry Schema (`configs/canonical_model_registry.yaml` — Future Phase)

Every deployable or benchmarkable artifact must be registered as an **immutable bundle** keyed by `(experiment_id, version)` with mandatory SHA-256 verification before loading:

```yaml
schema_version: "csdei.registry.v1"
bundles:
  yolo11s_mvtec73_v2_baseline:
    role: "PROTECTED_SUPERVISED_BASELINE"
    framework: "ultralytics/pytorch"
    artifact_path: "runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/weights/best.pt"
    sha256: "e37a7cc9bab7af9cff69a6580cea65a52cdd7fc3d45df7487e7a59596e0dad46"
    bytes: 19283475
    taxonomy_id: "mvtec_73"
    num_classes: 73
    input_size: [800, 800]
    dataset_manifest_digest: "<phase4_or_csdei_v1_manifest_sha256>"
    eval_defaults: {conf: 0.001, iou: 0.6, rect: true}
    status: "FROZEN_HISTORICAL_BASELINE"

  yolo11n_masks_v1_legacy:
    role: "LEGACY_HYBRID_DETECTOR_CONTAMINATED"
    artifact_path: "models/checkpoints/best_masks_v1.pt"
    sha256: "6ef2eb26db5a31eb0af3b2730f0037cc2c01c28914ad7281f38b9af7eba4d0fa"
    taxonomy_id: "mvtec_73"
    dataset_manifest_digest: "datasets_yolo_masks (70.2% val near-dup leakage)"
    status: "DEPRECATED_LEAKED_SPLIT"

  patchcore_mvtec15_legacy:
    role: "LEGACY_TEST_TUNED_PATCHCORE"
    calibration_policy: "LEGACY_TEST_TUNED_RESULTS"
    thresholds_path: "models/thresholds/thresholds.json"
    scalers_dir: "models/scalers"
    transform_spec: {resize: [256, 256], mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225]}
    categories:
      bottle:
        ckpt_path: "models/patchcore/bottle/Patchcore/MVTecAD/bottle/v0/weights/lightning/model.ckpt"
        ckpt_sha256: "ee8867a80a1697dc01252fab890d2e35a17bac5c06bf6336ef7f69e8d8a3d9cd"
      # ... pinned per category with exact ckpt_sha256 + scaler_sha256
    status: "LEGACY_DO_NOT_CITE_OPERATING_POINTS"
```

---

## 3. Mandatory Runtime & Audit Contracts (For Future Implementation)

1. **Fail-Fast SHA-256 Gate:** At startup or benchmark launch, compute SHA-256 of the checkpoint, threshold JSON, and scaler `.pkl`; abort if any digest mismatches the registered bundle.
2. **Taxonomy Compatibility Check:** Reject loading a 10-class Roboflow checkpoint (`msme_defect_detection-3`) against 73-class `yolo_configs/*.yaml` (`bottle__broken_large`, etc.).
3. **Explicit Calibration Provenance Tagging:** Every bundle must carry `calibration_dataset_id` and `calibration_split_id` (`val` only — never `test`), and runtime inference responses must emit `(bundle_id, model_sha256[:12], calibration_id)` for full traceability.
4. **Backup Isolation:** Exclude `*_backup_*` directories (e.g., `toothbrush_backup_k5`) from automatic category discovery (`list_available()`).
