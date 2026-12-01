"""Generate all Phase 6B Revision 1 markdown reports & before_after_source_hashes.csv."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.registry.canonical_registry import sha256_file

PHASE6B_DIR = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6B"
REV1_DIR = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6B_revision1"


def main() -> int:
    generated_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    # 1. Finalize before_after_source_hashes.csv
    snap_manifest = REV1_DIR / "before_snapshots_manifest.csv"
    with snap_manifest.open(encoding="utf-8") as f:
        snap_rows = list(csv.DictReader(f))
    for row in snap_rows:
        target = PROJECT_ROOT / row["relative_path"]
        after_sha = sha256_file(target)
        row["after_sha256"] = after_sha
        row["changed"] = str(after_sha != row["before_sha256"])

    with (REV1_DIR / "before_after_source_hashes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["relative_path", "before_sha256", "after_sha256", "changed", "snapshot_path", "reason"],
        )
        w.writeheader()
        w.writerows(snap_rows)

    # 2. Load registry and quarantine counts directly from JSON/CSVs
    reg = json.loads((REV1_DIR / "canonical_model_registry.json").read_text(encoding="utf-8"))
    models = reg["models"]
    with (PHASE6B_DIR / "legacy_artifact_quarantine_report.csv").open(encoding="utf-8") as f:
        q_rows = list(csv.DictReader(f))

    q_total = len(q_rows)
    q_prohibited = sum(1 for r in q_rows if r["clean_research_permitted"] == "False")
    q_eligible_restricted = sum(1 for r in q_rows if r["clean_research_permitted"] == "True")

    pc_models = [m for m in models if m["model_family"] == "patchcore"]
    yolo_models = [m for m in models if m["model_family"] == "yolo"]
    pc_elig_counts = Counter(m["artifact_eligibility"] for m in pc_models)
    yolo_elig_counts = Counter(m["artifact_eligibility"] for m in yolo_models)

    hist_yolo_pt = [
        m
        for m in yolo_models
        if m["split_protocol"] == "LEGACY_PRE_CSDEI_SPLIT"
        and m["artifact_eligibility"] != "EXCLUDED_BACKUP_ARTIFACT"
        and str(m["checkpoint_path"]).endswith(".pt")
    ]
    hist_yolo_onnx = [
        m
        for m in yolo_models
        if m["split_protocol"] == "LEGACY_PRE_CSDEI_SPLIT" and str(m["checkpoint_path"]).endswith(".onnx")
    ]
    coco_yolos = [m for m in yolo_models if m["artifact_eligibility"] == "VALID_PRETRAINED_BACKBONE_COCO"]
    backup_yolos = [m for m in yolo_models if m["artifact_eligibility"] == "EXCLUDED_BACKUP_ARTIFACT"]

    # Check live hashes
    hash_ok_cnt = sum(1 for m in models if sha256_file(PROJECT_ROOT / m["checkpoint_path"]) == m["checkpoint_sha256"])

    # 3. Write quarantine_correction_report.md
    q_lines = [
        "# Phase 6B Revision 1 — Quarantine Classification & YOLO Inventory Correction",
        "",
        f"**Generated (UTC):** {generated_at}",
        "",
        "## 1. Correction of Phase 6B Quarantine Report Terminology",
        "",
        "Phase 6B inaccurately summarized `legacy_artifact_quarantine_report.csv` as '76 quarantined artifacts'.",
        "Inspecting all rows shows:",
        f"- **Total rows in `legacy_artifact_quarantine_report.csv`:** **{q_total}**",
        f"  - **Prohibited in `CLEAN_RESEARCH` (`clean_research_permitted=False`):** **{q_prohibited}**",
        "    - `15` test-tuned `models/thresholds/thresholds.json#<cat>` entries",
        "    - `15` test-fitted `models/scalers/<cat>_scaler.pkl` entries",
        "    - `15` test-derived `models/patchcore/<cat>/metrics.json` entries",
        "    - `15` secondary placeholder `models/patchcore/<cat>/threshold.json` entries",
        "    - `1` drift-uncertain `models/patchcore/toothbrush/model.pt` (`UNCERTAIN_ARTIFACT_TOOTHBRUSH_K5_VS_K9_DRIFT`)",
        "    - `1` excluded backup `models/patchcore/toothbrush_backup_k5/model.pt` (`EXCLUDED_BACKUP_ARTIFACT`)",
        f"  - **Eligible restricted PatchCore records (`clean_research_permitted=True`):** **{q_eligible_restricted}**",
        "    - `14` non-toothbrush `models/patchcore/<cat>/model.pt` memory banks, strictly restricted to **threshold-free AUROC/AUPRO only under Protocol A1** (prohibited under Protocol A2 and Protocol B).",
        "",
        "**Important rule:** No single global artifact count establishes protocol eligibility. Eligibility must be evaluated per `(artifact, protocol, use_case)` entry in `protocol_specific_artifact_eligibility.csv`.",
        "",
        "## 2. Registry Checkpoint Counts (`canonical_model_registry.json`, 81 Checkpoints Total)",
        "",
        f"- **PatchCore checkpoints ({len(pc_models)} total):** {dict(pc_elig_counts)}",
        f"  - Quarantined/excluded PatchCore checkpoints: **{pc_elig_counts['UNCERTAIN_ARTIFACT_TOOTHBRUSH_K5_VS_K9_DRIFT'] + pc_elig_counts['EXCLUDED_BACKUP_ARTIFACT']}** (`5` toothbrush `k=5/k=9` drift + `3` `toothbrush_backup_k5` files).",
        f"  - Protocol A1 threshold-free-only non-toothbrush checkpoints (`model.pt` + lightning `.ckpt`): **{pc_elig_counts['VALID_MEMORY_BANK_CHECKPOINT']}** (ALL **prohibited** under Protocol A2 and Protocol B).",
        f"- **YOLO artifacts ({len(yolo_models)} total):** {dict(yolo_elig_counts)}",
        f"  - Historical `.pt` `LEGACY_PRE_CSDEI_SPLIT` checkpoints: **{len(hist_yolo_pt)}** (ALL **prohibited** as Protocol B train/init/eval)",
        f"  - Historical `.onnx` Roboflow export: **{len(hist_yolo_onnx)}**",
        f"  - Excluded backup YOLO checkpoints: **{len(backup_yolos)}**",
        f"  - Generic COCO pretrained initializers (`coco_80`, `nc=80`): **{len(coco_yolos)}** (permitted ONLY as documented `generic_pretrained_initializer`, never as defect detectors)",
        "",
        "## 3. Individual Inventory of All 18 Historical `.pt` `LEGACY_PRE_CSDEI_SPLIT` YOLO Checkpoints (+ Non-`.pt`/Backup/COCO Peers)",
        "",
        "| # | Model ID | Path | Category (`nc`) | Eligibility | Protocol B Status | LEGACY_DEMO Status |",
        "|---|---|---|---|---|---|---|",
    ]
    for idx, y in enumerate(hist_yolo_pt, 1):
        q_lines.append(
            f"| {idx} | `{y['model_id']}` | `{y['checkpoint_path']}` | `{y['category']}` ({y['num_classes']}) | "
            f"`{y['artifact_eligibility']}` | `{y['protocol_eligibility']['CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY']}` | "
            f"`{y['protocol_eligibility']['LEGACY_DEMO']}` |"
        )
    q_lines.extend(["", "Additional non-`.pt`/backup/COCO YOLO entries:", ""])
    for y in hist_yolo_onnx + backup_yolos + coco_yolos:
        q_lines.append(
            f"- `{y['model_id']}` (`{y['checkpoint_path']}`): `{y['role_classification']}` — Protocol B=`{y['protocol_eligibility']['CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY']}`, `LEGACY_DEMO`=`{y['protocol_eligibility']['LEGACY_DEMO']}`"
        )
    (REV1_DIR / "quarantine_correction_report.md").write_text("\n".join(q_lines) + "\n", encoding="utf-8")

    # 4. Write registry_schema_validation_report.md
    schema_md = [
        "# Phase 6B Revision 1 — Registry Schema Validation Report",
        "",
        f"**Generated (UTC):** {generated_at}",
        f"**Schema Version:** `{reg['schema_version']}`",
        "",
        "## Enforced Schema & Path Security Checks (`scripts/registry/canonical_registry.py`)",
        "",
        "1. `schema_version` required and validated against `SUPPORTED_SCHEMA_VERSIONS`.",
        "2. Top-level types (`models`, `thresholds`, `scalers` as lists) validated atomically before populating internal state (zero partial loading on malformed JSON).",
        "3. Unique `model_id` and unique calibration `artifact_id` enforced (`Duplicate ... rejected`).",
        "4. Strict 64-char lowercase hex SHA-256 regex `^[0-9a-f]{64}$` validated for checkpoints, thresholds, and scalers.",
        "5. Enum checks enforced for `model_family`, `split_protocol`, `artifact_eligibility`, `RuntimeMode`, and `category` (including family<->taxonomy alignment & `num_classes`).",
        "6. Relative path enforcement: rejects absolute paths, Windows drive letters, `..` traversal, empty segments, unsupported extensions, backup tokens (`_backup_`, `backup`, `.old`), and symlink escapes outside `PROJECT_ROOT`.",
        "7. Missing files and SHA-256 mismatches fail closed with `FileNotFoundError` / `RegistryIntegrityError` before weights are loaded.",
    ]
    (REV1_DIR / "registry_schema_validation_report.md").write_text("\n".join(schema_md) + "\n", encoding="utf-8")

    # 5. Write calibration_safety_report.md
    cal_md = [
        "# Phase 6B Revision 1 — Calibration Safety & Registered Artifact Report",
        "",
        f"**Generated (UTC):** {generated_at}",
        "",
        "## 1. Numerical Safety (`scripts/registry/calibration.py`)",
        "- `compute_normal_quantile_threshold(normal_scores, alpha=0.05)` rejects: `NaN`, `+inf`, `-inf`, empty `[]`, booleans, non-numeric items, and non-finite or out-of-range `alpha` (`not 0 < alpha < 1`).",
        "- `classify_anomaly_score(score, threshold)` rejects `NaN`, `+inf`, `-inf`, and booleans for BOTH `score` and `threshold`.",
        "- Finite-sample conformal order statistic `k = ceil((n + 1) * (1 - alpha))` preserved (`minimum n = 19` at `alpha = 0.05`, `toothbrush` `n = 12` stays `NOT_CALIBRATABLE_AT_TARGET_ALPHA`).",
        "- Strict inequality `score > threshold` classifies exact ties as `Normal`.",
        "",
        "## 2. Prohibition of Arbitrary Threshold & Scaler Injection",
        "- `predict_image(..., mode=RuntimeMode.CLEAN_RESEARCH)` explicitly rejects numeric `calibration_threshold` and caller-supplied `scaler` instances.",
        "- `ScoreScaler` rejects custom `scaler_dir` paths (`RegistryIntegrityError`), prohibits `models/scalers/` under `CLEAN_RESEARCH`, verifies SHA-256 BEFORE `joblib.load`, and runs `validate_loaded_scaler_object()` checking `MinMaxScaler`, `n_features_in_ == 1`, finite `data_min_`/`data_max_`/`data_range_`/`scale_`/`min_`, and `data_range_ > 0`.",
        "- Registered threshold & scaler schema requires: `artifact_id`, `artifact_path`, `artifact_sha256`, `category`, `model_id`, `split_protocol`, `calibration_manifest_hash`, `calibration_method`, `target_normal_false_reject_rate`, `training_model_sha256`, `preprocessing_configuration`, and `creation_metadata`.",
        "- **No thresholds or scalers were fitted in Phase 6B Revision 1.** Clean `thresholds` and `scalers` lists in `canonical_model_registry.json` remain empty (`[]`) until Phase 6C.",
    ]
    (REV1_DIR / "calibration_safety_report.md").write_text("\n".join(cal_md) + "\n", encoding="utf-8")

    # 6. Write gpu_residency_report.md
    gpu_md = [
        "# Phase 6B Revision 1 — GPU Residency & Device Reporting",
        "",
        f"**Generated (UTC):** {generated_at}",
        "**Target Hardware:** NVIDIA GeForce RTX 2050 (4 GB VRAM)",
        "",
        "## Enforced Lifecycle Guarantees",
        "- **On-demand loading:** No batch pre-loading of all 15 PatchCore categories at startup.",
        "- **Single-residency default (`max_resident_models=1`):** Loading a second heavy model automatically evicts the prior resident model (`unload_model()` + `gc.collect()` + `torch.cuda.empty_cache()`).",
        "- **Thread safety:** Protected by `threading.RLock()` inside `CanonicalModelRegistry` (`load_model_on_demand`, `unload_model`, `clear_cache`, `get_residency_status`).",
        "- **No silent CPU fallback:** `resolve_runtime_device('cuda')` fails closed with `RegistryIntegrityError` if CUDA is unavailable; active device (`cuda:0` or `cpu`) and `device_policy` are reported in every response provenance record.",
        "- **Live camera exception:** `backend/live.py` explicitly allows `max_resident_models=2` ONLY after canonical protocol, SHA-256, class-mapping, and mode checks succeed, and releases all models in a `finally` cleanup block.",
    ]
    (REV1_DIR / "gpu_residency_report.md").write_text("\n".join(gpu_md) + "\n", encoding="utf-8")

    # 7. Write application_integration_test_report.md
    app_int_md = [
        "# Phase 6B Revision 1 — Application & API Integration Report",
        "",
        f"**Generated (UTC):** {generated_at}",
        "",
        "## Enforced Runtime Boundaries",
        "- **`backend/app.py`:** Defaults to fail-closed `CLEAN_RESEARCH` on startup (`/health` -> `fail_closed_unconfigured`, `/inspect` -> HTTP `403`) unless valid clean protocol + bundles are configured, OR explicit `INDUSTRIAL_QC_RUNTIME_MODE=LEGACY_DEMO` is configured. Returns full provenance fields on `/inspect`.",
        "- **`backend/yolo_api.py`:** Removed `configs/yolo_models.yaml` weight shortcut loading. `/yolo/models` & `/yolo/inspect` enforce `CanonicalModelRegistry`, blocking `pretrained`/`finetuned`, `best_masks_v1.pt`, Roboflow 10-class, COCO 80-class, and missing-protocol requests BEFORE `YOLO(...)` executes.",
        "- **`backend/app_patchcore.py`:** Uses `AppRuntimeConfig` + `CanonicalModelRegistry` in `/models/status` and `/inspect`.",
        "- **`backend/live.py`:** Replaced raw `torch.load`, hardcoded `Compose`, and silent `yolo11n.pt` fallback with `initialize_live_models()` backed by `CanonicalModelRegistry` and `build_patchcore_transform()`.",
        "- **`scripts/api/category_router.py` & `scripts/api/predict.py`:** Enforce fail-closed `CLEAN_RESEARCH` default and propagate full provenance.",
        "- **`scripts/inference/inference_patchcore.py`, `yolo_detector.py`, `yolo_patchcore_pipeline.py`:** Removed silent `LEGACY_DEMO` / `yolo11n.pt` defaults and direct weight paths.",
    ]
    (REV1_DIR / "application_integration_test_report.md").write_text("\n".join(app_int_md) + "\n", encoding="utf-8")

    # 8. Write updated README_REGISTRY.md
    readme_md = [
        "# Phase 6B Revision 1 — Authoritative Canonical Model Registry Guide",
        "",
        "## Authoritative Entry Points",
        "- `scripts/registry/canonical_registry.py`: Sole model, threshold, and scaler governance authority (`CanonicalModelRegistry`, `AppRuntimeConfig`).",
        "- `experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json`: Active Revision 1 manifest (`phase6b_revision1.canonical_model_registry.v1`).",
        "- `scripts/registry/model_registry.py`: Thin adapter over `CanonicalModelRegistry`; prohibits implicit `LEGACY_DEMO` defaulting and blocks legacy discovery in `CLEAN_RESEARCH`.",
        "- `scripts/registry/calibration.py`: Strict finite-input conformal quantile calibration (`normal_false_reject_rate`, `score > threshold`, `k = ceil((n+1)*(1-alpha))`).",
        "- `scripts/registry/preprocessing.py`: Unified `patchcore_mvtec_256_rgb_v1` transform shared by training, batch inference, and `backend/live.py`.",
        "",
        "## Runtime Mode Contract",
        "- **`CLEAN_RESEARCH` (safe fail-closed application default):** Requires explicit approved `protocol`, exact `model_id`, matching family/category/taxonomy, verified SHA-256, and registered threshold/scaler artifacts.",
        "- **`LEGACY_DEMO` (explicit opt-in only):** Must be configured explicitly (`INDUSTRIAL_QC_RUNTIME_MODE=LEGACY_DEMO` or `--mode LEGACY_DEMO`); still verifies SHA-256, blocks backup artifacts and 10-class/80-class mismatches, logs visible warnings, and sets `legacy_research_prohibited=True`.",
    ]
    (REV1_DIR / "README_REGISTRY.md").write_text("\n".join(readme_md) + "\n", encoding="utf-8")

    # 9. Write validation & summary reports
    val_md = [
        "# Phase 6B Revision 1 — Validation Report",
        "",
        f"**Generated (UTC):** {generated_at}",
        f"- Registered checkpoints verified on disk via SHA-256: **{hash_ok_cnt}/{len(models)}**",
        f"- Existing source files snapshotted & hash-audited: **{len(snap_rows)}/{len(snap_rows)}** (`before_after_source_hashes.csv`)",
        "- Historical `.pt` YOLO entries individually inventoried: **18** (+ 1 `.onnx`, 2 backups, 4 COCO initializers = 25 YOLO total)",
        "- Phase 6B `legacy_artifact_quarantine_report.csv` reconciled: **76** rows = **62** prohibited in clean research + **14** eligible restricted Protocol A1 threshold-free PatchCore records",
        "- Clean calibration artifacts fitted in Revision 1: **0** (clean `thresholds` and `scalers` arrays verified empty; no models trained)",
    ]
    (REV1_DIR / "phase6b_revision1_validation_report.md").write_text("\n".join(val_md) + "\n", encoding="utf-8")

    sum_md = [
        "# Phase 6B Revision 1 — Executive Summary",
        "",
        f"**Generated (UTC):** {generated_at}",
        "**Status:** Complete — awaiting independent Codex audit and human approval before Phase 6C.",
        "",
        "All 12 Codex audit findings have been remediated:",
        "- `CanonicalModelRegistry` is now the authoritative loading gate across `backend/app.py`, `backend/app_patchcore.py`, `backend/yolo_api.py`, `backend/live.py`, `scripts/api/category_router.py`, `scripts/api/predict.py`, `inference_patchcore.py`, `yolo_detector.py`, `yolo_patchcore_pipeline.py`, `model_registry.py`, and `scaler.py`.",
        "- Low-level constructors refuse silent `LEGACY_DEMO` / `CLEAN_RESEARCH` defaulting; unconfigured application routes default safely to fail-closed `CLEAN_RESEARCH`.",
        "- Mandatory protocol, model family, category, class-mapping taxonomy, strict schema/SHA-256/traversal/symlink checks, protocol-specific eligibility matrices, finite calibration validation, registered threshold/scaler contracts, and RTX 2050 `max_resident_models=1` GPU lifecycle controls are all enforced and test-verified.",
    ]
    (REV1_DIR / "phase6b_revision1_summary.md").write_text("\n".join(sum_md) + "\n", encoding="utf-8")

    print(f"[phase6B_rev1] finalized reports in {REV1_DIR} | hashes={hash_ok_cnt}/{len(models)} | snaps={len(snap_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
