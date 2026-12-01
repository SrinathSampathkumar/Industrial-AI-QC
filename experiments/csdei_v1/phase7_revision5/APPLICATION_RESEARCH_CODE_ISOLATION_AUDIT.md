# Application vs. Research Code Isolation Audit

- **Project:** `C:\PROJECTS\Industrial-AI-QC`
- **Audit Scope:** Strictly **READ-ONLY** source-code and artifact isolation audit verifying that the post-QA application bugfixes (`APPLICATION_DEMO` runtime mode, `configs/application_model_registry.json`, backend runtime hardening, and React UI fixes) cannot alter existing Phase 6A, Phase 6B, Phase 6C, and Phase 7 research training, conformal calibration, or evaluation pipelines.
- **Git Baseline / HEAD:** Branch `frontend-srinath`, HEAD commit `2a5637a`
- **Pre-Bugfix Baseline Snapshot:** Captured prior to bugfix edits (`15:09:09`, `pre_bugfix_protected_baseline.json`)
- **Audit Deliverable:** [APPLICATION_RESEARCH_CODE_ISOLATION_AUDIT.md](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/APPLICATION_RESEARCH_CODE_ISOLATION_AUDIT.md)
- **Final Classification:** **`PASS_WITH_LIMITATIONS`** (Zero impact on any Phase 6A, Phase 6B, Phase 6C, or Phase 7 research runner, conformal calibration math, frozen checkpoint/threshold loading, or protected artifact SHA-256 hashes; two low-risk shared-module behavioral deltas exist outside existing research call sites and are documented in Section 8.)

---

## 1. Initial vs. Final Git Status Comparison

All repository modifications were separated into **pre-existing uncommitted workspace state** (captured before application bug fixing at `15:09:09`) versus **application bugfix changes** (observed at `15:53:56`). No files were modified, restored, or generated during this read-only audit other than this report.

### 1.1 Pre-Bugfix Git Baseline (`15:09:09`, before application edits)

| Git Status | Paths |
| :--- | :--- |
| Modified (`M`) | `backend/app.py`, `backend/app_patchcore.py`, `backend/live.py`, `backend/yolo_api.py`, `scripts/api/category_router.py`, `scripts/api/predict.py`, `scripts/inference/inference_patchcore.py`, `scripts/inference/yolo_detector.py`, `scripts/inference/yolo_patchcore_pipeline.py`, `scripts/registry/model_registry.py`, `scripts/training/train_patchcore.py`, `scripts/utils/scaler.py`, `tests/test_patchcore_categories.py` |
| Deleted (`D`) | `G - Shortcut.lnk` |
| Untracked (`??`) | `check_pt.py`, `datasets_v5_phase1/`, `datasets_yolo_balanced/`, `datasets_yolo_v4_targeted/`, `experiments/`, `external_datasets/`, `preflight_check.py`, `reports/research/`, `resume_training.py`, `scripts/audit/`, `scripts/dataset_tools/phase1_candidate_audit.py`, `scripts/dataset_tools/phase1_intake_validator.py`, `scripts/dataset_tools/phase_a5_cable_swap_inspect.py`, `scripts/registry/calibration.py`, `scripts/registry/canonical_registry.py`, `scripts/registry/preprocessing.py`, `tests/test_phase6b_governance.py`, `tools/`, `train_yolo11s_v2.py`, `validate_v2.py` |

### 1.2 Post-Bugfix Delta (`15:53:56`, newly modified or added for application bugfixes)

| Category | Exact Paths Modified or Added During Bugfix | Untouched Pre-Existing Files Worth Noting |
| :--- | :--- | :--- |
| Tracked Backend (`M`) | `backend/app.py` (pre-existing `M` + app edits), `backend/yolo_api.py` (pre-existing `M` + app edits) | `backend/app_patchcore.py`, `backend/live.py` |
| Tracked Frontend (`M`, 15 files) | `frontend/src/components/layout/ProductLineSwitcher.tsx`, `Sidebar.tsx`, `TopNav.tsx`, `ui/button.tsx`, `command-palette.tsx`, `hooks/use-analytics.ts`, `use-history.ts`, `use-reports.ts`, `use-system.ts`, `index.css`, `lib/schemas/api.ts`, `pages/analytics/AnalyticsPage.tsx`, `dashboard/DashboardPage.tsx`, `history/HistoryPage.tsx`, `inspect/InspectPage.tsx`, `login/LoginPage.tsx`, `reports/ReportsPage.tsx`, `settings/SettingsPage.tsx`, `styles/tokens.css` | — |
| Shared Inference Modules (`M`, 3 files) | [inference_patchcore.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py), [yolo_detector.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_detector.py), [yolo_patchcore_pipeline.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_patchcore_pipeline.py) (all three were already `M` pre-bugfix from Phase 6B work and received targeted bugfix edits) | `scripts/api/category_router.py`, `scripts/api/predict.py`, `scripts/registry/model_registry.py`, `scripts/training/train_patchcore.py`, `scripts/utils/scaler.py`, `tests/test_patchcore_categories.py` |
| Shared Registry Modules (Untracked pre-existing, edited during bugfix) | [calibration.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/calibration.py), [canonical_registry.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py) | `scripts/registry/preprocessing.py`, `tests/test_phase6b_governance.py`, all `experiments/csdei_v1/phase6*` and `experiments/csdei_v1/phase7*` research scripts |
| New Application / Audit Files (`??`) | `backend/app_data/`, `backend/app_runtime.py`, `backend/demo_app.py`, [application_model_registry.json](file:///C:/PROJECTS/Industrial-AI-QC/configs/application_model_registry.json), [build_application_registry.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/build_application_registry.py), `frontend/src/components/inspect/BoundingBoxOverlay.tsx`, `frontend/src/lib/schemas/zod-resolver.ts`, `frontend/src/lib/status-helpers.ts`, `frontend/src/lib/upload-validation.ts`, `frontend/tests/`, `tests/test_application_api.py`, `experiments/csdei_v1/phase7_revision5/APPLICATION_BUGFIX_REPORT.md`, `experiments/csdei_v1/phase7_revision5/application_bugfix_manifest.json`, `experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots_after/` | — |

---

## 2. Modified Shared Modules & SHA-256 Fingerprints

The five shared modules requested for inspection carry the following SHA-256 checksums at audit time:

| Shared Module | Current SHA-256 | Shared by Research Pipelines? | Bugfix Scope |
| :--- | :--- | :--- | :--- |
| [calibration.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/calibration.py) | `447f3b5ca882fd92d995f5dc515f2c6323bff24391688f457e4d51b844777ee1` | **Yes** (Phase 6B, Phase 6C, Phase 7) | Added `RuntimeMode.APPLICATION_DEMO` enum value only |
| [canonical_registry.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py) | `c062f1d13851ae129621c829f673292bbca77f45c9b13353c984384b62f95314` | **Yes** (Phase 6B, Phase 6C, Phase 7) | Added `APPLICATION_DEMO` registry path/schema support, `threshold_value` fallback, `YOLO_CONFIG_DIR` `setdefault`, YOLO class-count consistency assertion, and `"auto"` CUDA-to-CPU OOM fallback |
| [inference_patchcore.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py) | `98aec9237a92143c1e7965d1d4f9806de895a47493be40e613f42a5a0f3848b1` | **No** (Phase 6A/6B/6C/7 research runners do not import it) | Enabled `APPLICATION_DEMO`, added `calibration_status` propagation & `NOT_CALIBRATABLE_AT_TARGET_ALPHA` allowance |
| [yolo_detector.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_detector.py) | `75989073720b2a3adc0187a6b4faea45b99f8bd4b29574183d7c16a263861e0a` | **No** (Phase 6A/6B/6C/7 research runners do not import it) | Enabled `APPLICATION_DEMO`, added `resolve_canonical_class_names` for `"0".."72"`, added `class_id`/`defect`/`training_seed`, changed `"image"` key to `"image_name"` |
| [yolo_patchcore_pipeline.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_patchcore_pipeline.py) | `6cf0e6387abcac52fb22dbc12ccd80a5dfa89f14f452b2ef8c784fac8e43a57a` | **No** (Phase 6A/6B/6C/7 research runners do not import it) | Translated numeric `"0".."72"` class names before `startswith(f"{cat}__")` prefix filtering |

---

## 3. Per-Module Diff & Behavior Analysis

### 3.1 `scripts/registry/calibration.py`
- **Inspected range:** [calibration.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/calibration.py#L1-L160) (complete file).
- **Exact bugfix change:** Added `APPLICATION_DEMO = "application_demo"` to `RuntimeMode` ([L17-L41](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/calibration.py#L17-L41)).
- **Unchanged verification:** `validate_finite_number`, `CalibrationPolicy`, `DEFAULT_NORMAL_CALIBRATION_POLICY`, `CalibrationDecision`, `compute_normal_quantile_threshold` ([L100-L154](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/calibration.py#L100-L154)), and `classify_anomaly_score` ([L157-L161](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/calibration.py#L157-L161)) are **100% untouched**. Conformal calibration math, `1 - alpha` quantile logic, finiteness validation, and decision rules are identical.

### 3.2 `scripts/registry/canonical_registry.py`
- **Inspected range:** [canonical_registry.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L1-L1175) (complete file).
- **Exact bugfix deltas and impact assessment:**
  1. **Application registry constant & schema ([L36](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L36), [L41-L47](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L41-L47)):** Added `APPLICATION_REGISTRY_PATH = PROJECT_ROOT / "configs" / "application_model_registry.json"` and appended `"application.model_registry.v1"` to `SUPPORTED_SCHEMA_VERSIONS`. `DEFAULT_CANONICAL_REGISTRY_PATH` remains unchanged at `experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json`.
  2. **Mode-scoped default registry path ([L502-L509](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L502-L509)):** Explicit `registry_path` still takes top precedence; `RuntimeMode.APPLICATION_DEMO` resolves to `configs/application_model_registry.json`; all other modes (`CLEAN_RESEARCH` and legacy fallback) continue resolving to `DEFAULT_CANONICAL_REGISTRY_PATH.resolve()`.
  3. **Clean constraint gates ([L787](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L787), [L851](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L851), [L909](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L909)):** `resolve_checkpoint`, `resolve_threshold_artifact`, and `resolve_and_load_scaler_artifact` extend strict validation from `{RuntimeMode.CLEAN_RESEARCH}` to `{RuntimeMode.CLEAN_RESEARCH, RuntimeMode.APPLICATION_DEMO}`. Behavior for `CLEAN_RESEARCH` and `LEGACY_DEMO` is unchanged.
  4. **Threshold key compatibility ([L893-L895](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L893-L895)):** `resolve_threshold_artifact` reads `raw_thresh = payload["threshold"] if "threshold" in payload else payload.get("threshold_value")`, and still raises `RegistryIntegrityError` / `ValueError` if missing, non-finite, or `NOT_CALIBRATABLE_AT_TARGET_ALPHA`. All Phase 6B threshold artifacts already contain `"threshold"` (so `"threshold"` branch executes first), whereas frozen Phase 6C A2 thresholds store `"threshold_value"`.
  5. **`YOLO_CONFIG_DIR` default ([L1080-L1082](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L1080-L1082)):** Inside `load_model_on_demand` when `family == "yolo"`, calls `os.environ.setdefault("YOLO_CONFIG_DIR", str(self.project_root / "backend" / "app_data" / "_ultralytics_cfg"))`. Using `setdefault` preserves any pre-configured research `YOLO_CONFIG_DIR` (such as `phase6C_runs/yolo_protocol_b/_ultralytics_cfg`).
  6. **YOLO class-count integrity assertion:** Inside `load_model_on_demand`, checks Ultralytics `nc` / `len(names)` against `entry.get("num_classes")`, adding stricter validation.
  7. **CUDA `"auto"` OOM/RuntimeError fallback ([L1054-L1123](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L1054-L1123)):** Wraps `_load_for_device(target_device)` in `try/except (RuntimeError, torch.cuda.OutOfMemoryError)`: when `eff_policy.strip().lower() == "auto"` and `target_device.startswith("cuda")`, clears CUDA cache and retries `"cpu"`. Crucially, explicit `eff_policy == "cuda"` still fails closed with `RegistryIntegrityError` without CPU fallback (verified by existing governance test `test_gpu_residency_unload_concurrency_and_no_cpu_fallback`).

### 3.3 `scripts/inference/inference_patchcore.py`
- **Inspected range:** [inference_patchcore.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py#L85-L165) and [L181-L296](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py#L181-L296).
- **Exact bugfix deltas:**
  - Accepts `effective_mode in {RuntimeMode.CLEAN_RESEARCH, RuntimeMode.APPLICATION_DEMO}` cleanly.
  - Line 165 instantiates `ScoreScaler(mode=RuntimeMode.CLEAN_RESEARCH, registry=creg)` when `scaler_artifact_id is not None`, passing the already-bound registry `creg`.
  - Resolves `calibration_status_out` from entry/protocol metadata and includes `"calibration_status": calibration_status_out` in the returned dictionary.
  - [L128-L132](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py#L128-L132): Allows `allow_threshold_free=True` for entries whose `calibration_status` / `threshold_reference.eligibility` is `"NOT_CALIBRATABLE_AT_TARGET_ALPHA"` (specifically supporting Toothbrush under A2 in `APPLICATION_DEMO` / `CLEAN_RESEARCH`), while calibrated entries still reject `allow_threshold_free=True` under A2.

### 3.4 `scripts/inference/yolo_detector.py`
- **Inspected range:** [yolo_detector.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_detector.py#L1-L185).
- **Exact bugfix deltas:**
  - Added `resolve_canonical_class_names` ([L31-L55](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_detector.py#L31-L55)) to translate numeric `"0".."72"` Ultralytics class names to `mvtec_73` canonical defect names.
  - Extended strict mode check `self.mode in {RuntimeMode.CLEAN_RESEARCH, RuntimeMode.APPLICATION_DEMO}` requiring `protocol`, and stored `self._canonical_class_names` and `self.entry`.
  - In `detect()`, translates numeric class strings, adds `"class_id"` and `"defect"` fields to detections, adds `"training_seed"` ([L182](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_detector.py#L182)), and renames top-level return key `"image"` to `"image_name": Path(image_path).name` ([L173](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_detector.py#L173)).

### 3.5 `scripts/inference/yolo_patchcore_pipeline.py`
- **Inspected range:** [yolo_patchcore_pipeline.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_patchcore_pipeline.py#L1-L245).
- **Exact bugfix deltas:**
  - `__init__` ([L92-L96](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_patchcore_pipeline.py#L92-L96)): Loads `self._canonical_class_names = resolve_canonical_class_names(...)` when configured for `mvtec_73`.
  - `inspect` ([L184-L188](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_patchcore_pipeline.py#L184-L188)): Translates numeric `"0".."72"` class labels prior to `startswith(f"{cat}__")` category matching.
  - Explicit `mode`, `protocol`, and `yolo_model_id` remain mandatory in non-legacy modes.

---

## 4. Research Pipeline Call-Site Trace (`Phase 6A`, `6B`, `6C`, `7`)

Static search across all `experiments/csdei_v1/` scripts (`phase6A*`, `phase6B*`, `phase6C*`, `phase7*`) and non-research callers yields the following exact import graph:

| Workflow Phase | Symbols Imported from the 5 Shared Modules | Imports `inference_patchcore`, `yolo_detector`, or `yolo_patchcore_pipeline`? | References `APPLICATION_DEMO` or `application_model_registry.json`? |
| :--- | :--- | :--- | :--- |
| **Phase 6A** (`experiments/csdei_v1/phase6A*/*.py`) | None (`0` imports from `scripts.registry` or `scripts.inference`) | **No** | **No** |
| **Phase 6B / 6B_rev1** (`experiments/csdei_v1/phase6B*/`) | `calibration.py`: `DEFAULT_NORMAL_CALIBRATION_POLICY`, `RuntimeMode`<br>`canonical_registry.py`: `CanonicalModelRegistry(..., mode=RuntimeMode.CLEAN_RESEARCH)`, `sha256_file` | **No** | **No** |
| **Phase 6C (`rev1`–`rev5`)** (`patchcore_training_runner*.py`, `patchcore_a2_runner_v4.py`, YOLO runners, `atomic_registry_updater.py`, `registered_calibration_manager.py`) | `calibration.py`: `compute_normal_quantile_threshold`, `validate_finite_number`<br>`canonical_registry.py`: `CanonicalModelRegistry(..., mode=RuntimeMode.CLEAN_RESEARCH)`, `resolve_threshold_artifact`, `resolve_runtime_device`, `sha256_file` | **No** (`0` imports) | **No** |
| **Phase 7 (`phase7_revision5/`)** (`patchcore_test_evaluator_v5.py`, `yolo_test_evaluator_v5.py`, `test_evaluation_runner_v5.py`, `hardened_test_staging_v5.py`, `patchcore_a1_supplemental_addendum_v5.py`, `frozen_manifest_loader.py`) | `calibration.py`: `validate_finite_number`<br>`canonical_registry.py`: `sha256_file`, `RegistryIntegrityError`<br>*(Uses self-contained frozen artifact loaders; never calls `CanonicalModelRegistry` or `load_model_on_demand`)* | **No** (`0` imports) | **No** |

### Non-Research Legacy Callers Outside `experiments/` Checked
- [category_router.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/api/category_router.py#L23-L60): Defaults `AppRuntimeConfig.from_env(default_mode=RuntimeMode.CLEAN_RESEARCH)`, routes `LEGACY_DEMO` via `ModelRegistry`, and enforces `CLEAN_RESEARCH` protocol/model checks (not touched during bugfix; no `APPLICATION_DEMO` branch).
- [test_yolo_configs.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/testing/test_yolo_configs.py) and [validate_phase1.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/testing/validate_phase1.py#L248-L268): Legacy Phase 1 smoke scripts calling `YOLODetector()` / `HybridInspectionPipeline()` with zero arguments (already gated by Phase 6B's fail-closed mandatory arguments; never invoked by Phase 6A–7 research pipelines).

---

## 5. `CLEAN_RESEARCH` Isolation Verification

1. **Registry Separation:** Calling `CanonicalModelRegistry(mode=RuntimeMode.CLEAN_RESEARCH)` without `registry_path` resolves unconditionally to `DEFAULT_CANONICAL_REGISTRY_PATH.resolve()` ([canonical_registry.py#L502-L509](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L502-L509)), pointing exclusively to `experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json`.
2. **Conformal Calibration Unchanged:** `compute_normal_quantile_threshold` and `classify_anomaly_score` in [calibration.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/calibration.py#L100-L161) received zero edits. Normal-only conformal calibration at `alpha = 0.05` and finite-sample quantile computation are mathematically identical.
3. **Frozen Model Loading & Device Enforcement:**
   - Phase 7 evaluators use [frozen_manifest_loader.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/frozen_manifest_loader.py) and never invoke `load_model_on_demand` or `inference_patchcore.py` / `yolo_detector.py`.
   - In `CanonicalModelRegistry`, `device_policy="cuda"` continues to fail closed without CPU fallback, and all existing governance/PatchCore tests pass alongside the new application API tests (`41 passed, 0 failed` across `tests/test_patchcore_categories.py`, `tests/test_phase6b_governance.py`, and `tests/test_application_api.py` in the pre-audit test run).

---

## 6. `APPLICATION_DEMO` Isolation Verification

- **Dedicated Read-Only Registry:** Application runtime uses [application_model_registry.json](file:///C:/PROJECTS/Industrial-AI-QC/configs/application_model_registry.json) (`schema_version: "application.model_registry.v1"`), built by [build_application_registry.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/build_application_registry.py) purely by reading frozen checkpoints, thresholds, and manifests without writing to any Phase 6A, 6B, 6C, or Phase 7 directory.
- **Zero Cross-Contamination:** Zero files inside `experiments/csdei_v1/` import `RuntimeMode.APPLICATION_DEMO`, reference `configs/application_model_registry.json`, or load `backend/app_runtime.py` / `backend/demo_app.py`.
- **Isolated Runtime Storage:** Application persistence, uploaded images, and Ultralytics config caching (`YOLO_CONFIG_DIR`) write only inside `backend/app_data/`.

---

## 7. Protected Research Artifact SHA-256 Verification

Verification against the pre-bugfix protected artifact baseline (`pre_bugfix_protected_baseline.json`) across all `28` protected Phase 6A, Phase 6B, Phase 6C, and Phase 7 files (canonical Phase 6B registry, frozen YOLO and PatchCore A1/A2 manifests, frozen thresholds, experiment configs, Phase 7 sealed evaluation outputs, hardened evaluation ledger, and prior audit anchors):

- **Total Protected Artifacts Checked:** `28`
- **Hash Mismatches:** `0` (`PROTECTED_TOTAL: 28 MISMATCHES: []`)
- **Result:** All `28/28` protected research artifacts are byte-for-byte identical before and after application bug fixing.

---

## 8. Remaining Subtle Behavioral Deltas & Risks

Although **no existing research workflow is affected**, a strict isolation audit notes these subtle shared-module behavioral changes in case future research scripts reuse inference/registry helpers directly:

1. **Low — `load_model_on_demand` CUDA `"auto"` Fallback ([canonical_registry.py#L1107-L1123](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L1107-L1123)):** Under `device_policy="auto"` (the default if omitted), a `RuntimeError` or `torch.cuda.OutOfMemoryError` when moving a model to `cuda*` now falls back silently to `"cpu"` rather than raising. Strict `device_policy="cuda"` still raises `RegistryIntegrityError` without CPU fallback, and existing Phase 6C/7 runners do not call `load_model_on_demand`.
2. **Low — `YOLODetector.detect()` Return Schema Change ([yolo_detector.py#L173](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_detector.py#L173), [L182](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_detector.py#L182)):** Top-level key `"image"` (previously holding full `image_path`) was replaced with `"image_name": Path(image_path).name`, plus `"training_seed"`, and detections include `"class_id"` and `"defect"`. Zero Phase 6A–7 research scripts invoke `YOLODetector`.
3. **Informational — `allow_threshold_free` Eligibility Exception ([inference_patchcore.py#L128-L132](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py#L128-L132)):** `predict_image(..., allow_threshold_free=True)` now succeeds for registry entries explicitly marked `"NOT_CALIBRATABLE_AT_TARGET_ALPHA"` (e.g., A2 Toothbrush) in `{CLEAN_RESEARCH, APPLICATION_DEMO}` while remaining blocked for calibrated A2 categories.
4. **Informational — `resolve_threshold_artifact` Key Fallback ([canonical_registry.py#L893-L895](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L893-L895)):** Falls back to `"threshold_value"` only when `"threshold"` is absent; `"threshold"` continues to take precedence for all Phase 6B artifacts.
5. **Informational — `YOLO_CONFIG_DIR` Default ([canonical_registry.py#L1080-L1082](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L1080-L1082)):** `os.environ.setdefault(...)` takes effect only if `YOLO_CONFIG_DIR` is unset in the caller's environment.

---

## 9. Final Audit Classification

**Classification: `PASS_WITH_LIMITATIONS`**

- **Isolation Guarantee Confirmed:**
  - `28/28` protected research registries, manifests, frozen thresholds, configs, evaluation results, and audit ledgers are **100% unchanged**.
  - Conformal calibration (`compute_normal_quantile_threshold`, `classify_anomaly_score`) is **100% untouched**.
  - `CLEAN_RESEARCH` still resolves strictly to `phase6B_revision1/canonical_model_registry.json`, and zero Phase 6A, Phase 6B, Phase 6C, or Phase 7 scripts import `APPLICATION_DEMO`, `configs/application_model_registry.json`, `inference_patchcore.py`, `yolo_detector.py`, or `yolo_patchcore_pipeline.py`.
- **Reason for `PASS_WITH_LIMITATIONS` rather than unconditional `PASS`:**
  - Shared module `canonical_registry.py` (`load_model_on_demand`) introduces a silent CUDA-to-CPU fallback when `device_policy="auto"` hits `RuntimeError`/`OutOfMemoryError`, and shared wrapper `yolo_detector.py` changed `"image"` to `"image_name"` in its return payload. While no Phase 6A–7 research workflow invokes either code path, both live in shared `scripts/` modules rather than strictly app-only wrappers.
