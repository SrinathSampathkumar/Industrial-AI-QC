# Shared Module Compatibility Audit (`canonical_registry.py`, `yolo_detector.py`, `inference_patchcore.py`)

- **Project:** `C:\PROJECTS\Industrial-AI-QC`
- **Audit Scope:** Strictly **READ-ONLY** source and test compatibility audit of the three shared Python modules modified during application bug fixing:
  1. [canonical_registry.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py)
  2. [yolo_detector.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_detector.py)
  3. [inference_patchcore.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py)
- **Deliverable:** [SHARED_MODULE_COMPATIBILITY_AUDIT.md](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/SHARED_MODULE_COMPATIBILITY_AUDIT.md)
- **Classification:** **`PASS_WITH_LIMITATIONS`**

> **Summary Verdict:** Zero Phase 6A, Phase 6B, Phase 6C, or Phase 7 research pipelines call `load_model_on_demand`, `YOLODetector.detect()`, or `predict_image()`, strict CUDA enforcement (`device_policy="cuda"`) continues to fail closed, and uncalibratable-category handling cannot inject or synthesize an operating threshold. Two external/default contract changes exist in shared code (`device_policy="auto"` CUDA-to-CPU fallback in `load_model_on_demand`, and `POST /yolo/inspect` emitting `"image_name"` instead of `"image"` via `**result` unpacking) and are documented below without modifying any code or contracts.

---

## 1. `canonical_registry.py` — `load_model_on_demand` & `device_policy` Audit

### 1.1 Exact Mechanism in `scripts/registry/canonical_registry.py`
- **`resolve_runtime_device(device_policy: str = "auto")`** ([L470-L485](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L470-L485)):
  - Accepts `"auto"`, `"cuda"`, or `"cpu"` (case-insensitive).
  - If `policy == "cuda"` and `torch.cuda.is_available()` is `False`, raises `RegistryIntegrityError` (`"silent CPU fallback is prohibited"`).
  - If `policy == "auto"`, returns `"cuda:0"` if CUDA is available else `"cpu"`.
- **`load_model_on_demand(self, model_id: str, *, device_policy: str | None = None, **resolve_kwargs)`** ([L1017-L1123](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L1017-L1123)):
  - Resolves `eff_policy = device_policy or self.device_policy` ([L1026](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L1026)), then `target_device = resolve_runtime_device(eff_policy)` ([L1027](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L1027)).
  - Wraps `_load_for_device(target_device)` in `try/except (RuntimeError, torch.cuda.OutOfMemoryError)` ([L1107-L1123](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L1107-L1123)):
    - **If `eff_policy.strip().lower() == "auto"` and `target_device.startswith("cuda")`:** logs a warning, calls `gc.collect()` and `torch.cuda.empty_cache()`, and retries `_load_for_device("cpu")` ([L1110-L1119](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L1110-L1119)).
    - **Otherwise (`eff_policy == "cuda"`, or `"cpu"`):** re-raises `RegistryIntegrityError(f"Failed to load model '{model_id}' on device '{target_device}': {exc}")` ([L1120-L1123](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L1120-L1123)).

### 1.2 Complete Repository Callers of `load_model_on_demand`

| Scope | Caller Location | `device_policy` Passed / Default | Can Enter New `"auto"` CPU Fallback? |
| :--- | :--- | :--- | :--- |
| **Research (`experiments/csdei_v1/phase6A*`, `6B*`, `6C*`, `7*`)** | **None (`0` call sites across all of `experiments/`)** | Research preflight & training scripts only call `resolve_runtime_device(cfg["resources"]["device_policy"])`; approved configs ([phase6C](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C/patchcore_a2_config.yaml#L85), [phase6C_revision1](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/patchcore_a2_config.yaml#L84)) set `device_policy: "cuda"` | **No** (`load_model_on_demand` is never called by any research script) |
| Inference Wrapper | [inference_patchcore.py#L134-L142](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py#L134-L142) | Forwards `device_policy=device_policy` (parameter default `"auto"`) | Yes, if caller passes `"auto"` (or omits) and CUDA load raises `RuntimeError`/`OutOfMemoryError`; **No** if `"cuda"` |
| Inference Wrapper | [yolo_detector.py#L105-L113](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_detector.py#L105-L113) | Forwards `device_policy=device_policy` (`__init__` default `"auto"`) | Yes, if caller uses `"auto"`; **No** if `"cuda"` |
| Inference Pipeline | [yolo_patchcore_pipeline.py#L161-L169](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_patchcore_pipeline.py#L161-L169) | Forwards `device_policy=self.device_policy` (`__init__` default `"auto"`) | Yes, if caller uses `"auto"`; **No** if `"cuda"` |
| Legacy Adapter | [model_registry.py#L135-L143](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/model_registry.py#L135-L143) (`load_canonical`) & [L157-L162](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/model_registry.py#L157-L162) (`load`) | Forwards `device_policy=self.device_policy` (`__init__` default `"auto"`) | Yes, if caller uses `"auto"`; **No** if `"cuda"` |
| Live Camera Backend | [live.py#L93-L110](file:///C:/PROJECTS/Industrial-AI-QC/backend/live.py#L93-L110) & [L124-L137](file:///C:/PROJECTS/Industrial-AI-QC/backend/live.py#L124-L137) | Forwards `device_policy=device_policy` (default `"auto"`, CLI `--device`) | Yes, if caller uses `"auto"`; **No** if `"cuda"` |
| Governance Unit Test | [test_phase6b_governance.py#L621-L637](file:///C:/PROJECTS/Industrial-AI-QC/tests/test_phase6b_governance.py#L621-L637) | Constructs `CanonicalModelRegistry` with default `device_policy="auto"` using in-memory `_LitePC` stub | Uses mock CPU stub; separately tests `resolve_runtime_device("cuda")` fail-closed at [L595-L598](file:///C:/PROJECTS/Industrial-AI-QC/tests/test_phase6b_governance.py#L595-L598) |

### 1.3 Upstream API Environment Binding & Strict CUDA Verification
- [AppRuntimeConfig.from_env](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L232) reads `INDUSTRIAL_QC_DEVICE` (default `"auto"`), which is forwarded cleanly by [backend/app.py](file:///C:/PROJECTS/Industrial-AI-QC/backend/app.py#L117), [backend/yolo_api.py](file:///C:/PROJECTS/Industrial-AI-QC/backend/yolo_api.py#L72), [backend/app_runtime.py](file:///C:/PROJECTS/Industrial-AI-QC/backend/app_runtime.py#L739), and [category_router.py](file:///C:/PROJECTS/Industrial-AI-QC/scripts/api/category_router.py#L72).
- **Strict CUDA guarantee:** When `device_policy="cuda"` (as set in all approved Phase 6C experiment YAML configs or via `INDUSTRIAL_QC_DEVICE=cuda`), both `resolve_runtime_device("cuda")` (when CUDA is unavailable) and `load_model_on_demand` (when CUDA loading throws `RuntimeError`/`OutOfMemoryError`) fail closed with `RegistryIntegrityError` without any CPU fallback.

---

## 2. `yolo_detector.py` — `YOLODetector.detect()` Response Contract Audit

### 2.1 Changes to `YOLODetector.detect()` Output Dictionary
In [yolo_detector.py#L160-L187](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_detector.py#L160-L187):
- **Renamed top-level field:** `"image": image_path` (full local filesystem path) -> **`"image_name": Path(image_path).name`** ([L173](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_detector.py#L173)).
- **Added top-level field:** **`"training_seed": self.entry.get("training_seed")`** ([L182](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_detector.py#L182)).
- **Added per-detection fields ([L161-L168](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_detector.py#L161-L168)):** `"class_id": cls_id` and `"defect": class_name.split("__", 1)[-1]`, alongside `"class"` (now resolved via `resolve_canonical_class_names` when Ultralytics returns numeric `"0".."72"` labels).

### 2.2 Complete Repository Consumers of `YOLODetector.detect()` & `"image"` Checks

| Consumer Location | Arguments Passed | Fields Read from `detect()` Result | Expects Former `"image"` Field? | Compatibility Status |
| :--- | :--- | :--- | :--- | :--- |
| [app_runtime.py#L842-L868](file:///C:/PROJECTS/Industrial-AI-QC/backend/app_runtime.py#L842-L868) (`run_application_demo_inspection`) | `mode=APPLICATION_DEMO`, `protocol=PROTOCOL_B`, `model_id`, `expected_category="mvtec_73"`, `registry=creg`, `device_policy` | `detections`, `training_seed`, `device`, `model_id`, `checkpoint_sha256`, `protocol`, `detection_count`, `processing_time`; `top.get("defect") or top.get("class")`, `top["confidence"]` | **No** (uses caller's `original_filename` for `/inspect` response field `"filename"`) | **Compatible** (`POST /inspect` unaffected) |
| [yolo_api.py#L153-L206](file:///C:/PROJECTS/Industrial-AI-QC/backend/yolo_api.py#L153-L206) (`POST /yolo/inspect`) | `mode=cfg.mode`, `protocol=eff_protocol`, `model_id=resolved_id`, `expected_category="mvtec_73"`, `registry=creg`, `device_policy=cfg.device_policy` | Directly accesses `detections`, `runtime_mode`, `protocol`, `model_id`, `training_seed`, `defect`/`class`, `confidence`, `processing_time`, `device`; **unpacks `**result` into `JSONResponse`** ([L204](file:///C:/PROJECTS/Industrial-AI-QC/backend/yolo_api.py#L204)) | **Internal handler: No**<br>**External HTTP contract: Changed (`"image"` -> `"image_name"`)** | **Internal handler & [test_application_api.py#L215-L225](file:///C:/PROJECTS/Industrial-AI-QC/tests/test_application_api.py#L215-L225) compatible; external `/yolo/inspect` JSON callers expecting `"image"` are affected** |
| [test_yolo_configs.py#L22-L40](file:///C:/PROJECTS/Industrial-AI-QC/scripts/testing/test_yolo_configs.py#L22-L40) | Zero-arg `YOLODetector()` (legacy Phase 1 smoke script, already blocked by Phase 6B mandatory `model_id`) | `processing_time`, `detection_count`, `detections`, `d["confidence"]` | **No** | N/A (legacy script gated by Phase 6B; does not read `"image"`) |
| `frontend/src/**` | — | **0** callers of `/yolo/inspect` or `"image_name"` (React app exclusively calls `POST /inspect`) | **No** | **Compatible** |
| `experiments/**` (Phase 6A, 6B, 6C, 7) | — | **0** callers of `YOLODetector` | **No** | **Compatible** |

- **Repository-wide search for `["image"]`, `.get("image")`, and `"image_name"`:** Confirmed **zero** Python/TypeScript consumers read `"image"` from `YOLODetector.detect()` or `/yolo/inspect` (the only `['image']` match in the codebase is an unrelated CSV column read in [retrain_toothbrush.py#L99](file:///C:/PROJECTS/Industrial-AI-QC/scripts/training/retrain_toothbrush.py#L99)).
- **Contract Assessment:** Replacing `"image": str(staged_path)` with `"image_name": Path(image_path).name` prevents internal temporary path disclosure (`backend/uploads/...`) on `/yolo/inspect` while matching application sanitization conventions. However, because [yolo_api.py#L204](file:///C:/PROJECTS/Industrial-AI-QC/backend/yolo_api.py#L204) spreads `**result` verbatim, any external client written before the bugfix that parses `response["image"]` from `POST /yolo/inspect` experiences a breaking key rename (`"image"` -> `"image_name"`). Per audit constraints, no source files were altered.

---

## 3. `inference_patchcore.py` — Callers & Uncalibratable-Category Handling Audit

### 3.1 Trace of All `predict_image()` Callers

| Scope | Caller Location | Mode / `allow_threshold_free` Passed | Threshold / Registry Handling |
| :--- | :--- | :--- | :--- |
| **Research (`experiments/csdei_v1/phase6A*`, `6B*`, `6C*`, `7*`)** | **None (`0` call sites across all of `experiments/`)** | Research training, calibration (`patchcore_a2_runner_v4.py`), calibration verification (`registered_calibration_manager.py`), and Phase 7 evaluation (`patchcore_test_evaluator_v5.py`) do **not** call `inference_patchcore.py` | Independent frozen loaders ([frozen_manifest_loader.py#L191-L192](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/frozen_manifest_loader.py#L191-L192), [patchcore_test_evaluator_v5.py#L206](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/patchcore_test_evaluator_v5.py#L206)) fail immediately if `toothbrush` ever has a threshold artifact |
| Application Runtime | [app_runtime.py#L789-L803](file:///C:/PROJECTS/Industrial-AI-QC/backend/app_runtime.py#L789-L803) (`run_application_demo_inspection`) | `mode=APPLICATION_DEMO`; `allow_threshold_free = (pc_proto == PROTOCOL_A1) or (t_elig == "NOT_CALIBRATABLE_AT_TARGET_ALPHA")`; passes `threshold_artifact_id=None if allow_tf else str(t_art_id)` | Forces `status="UNTHRESHOLDED"` and `threshold=None` for A1 & A2 Toothbrush |
| Hybrid Pipeline | [yolo_patchcore_pipeline.py#L120-L138](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_patchcore_pipeline.py#L120-L138) (`HybridInspectionPipeline.inspect`) | `mode=self.mode`; omits `allow_threshold_free` (always `False`); in `CLEAN_RESEARCH` rejects missing `pc_thresh_id` at [L121-L125](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/yolo_patchcore_pipeline.py#L121-L125) | Strictly threshold-dependent |
| Category Router | [category_router.py#L45-L50](file:///C:/PROJECTS/Industrial-AI-QC/scripts/api/category_router.py#L45-L50) (`LEGACY_DEMO`) & [L73-L84](file:///C:/PROJECTS/Industrial-AI-QC/scripts/api/category_router.py#L73-L84) (`CLEAN_RESEARCH`) | `mode=CLEAN_RESEARCH`; `allow_threshold_free=cfg.allow_threshold_free` (`INDUSTRIAL_QC_ALLOW_THRESHOLD_FREE`) | Passes explicit `threshold_artifact_id=thresh_id` |
| Unit / Governance Tests | [test_patchcore_categories.py#L115](file:///C:/PROJECTS/Industrial-AI-QC/tests/test_patchcore_categories.py#L115), [test_phase6b_governance.py#L302, L420, L469](file:///C:/PROJECTS/Industrial-AI-QC/tests/test_phase6b_governance.py#L420) | Tests `LEGACY_DEMO` routing and `CLEAN_RESEARCH` artifact enforcement / injection rejection | Verified unaffected |

### 3.2 Proof That Uncalibratable-Category Handling Cannot Introduce an Operating Threshold
Inspecting [inference_patchcore.py#L97-L177](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py#L97-L177) and [L245-L255](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py#L245-L255):
1. **No arbitrary numeric thresholds:** `calibration_threshold is not None or scaler is not None` raises `RegistryIntegrityError` in both `CLEAN_RESEARCH` and `APPLICATION_DEMO` ([L98-L102](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py#L98-L102)).
2. **Threshold resolution blocked on uncalibratable entries:**
   - When `allow_threshold_free=False`, `load_model_on_demand(..., require_threshold_calibration=True)` ([L140](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py#L140)) calls `_validate_clean_constraints`, which rejects `threshold_reference.eligibility == "NOT_CALIBRATABLE_AT_TARGET_ALPHA"` ([canonical_registry.py#L737-L740](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L737-L740)). Additionally, `resolve_threshold_artifact` itself rejects any threshold JSON with `status == "NOT_CALIBRATABLE_AT_TARGET_ALPHA"` ([canonical_registry.py#L894-L897](file:///C:/PROJECTS/Industrial-AI-QC/scripts/registry/canonical_registry.py#L894-L897)).
   - When `allow_threshold_free=True`, the new guard ([L128-L132](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py#L128-L132)) permits execution **only** for threshold-free protocols (`PROTOCOL_A1`) or entries whose resolved `calibration_status_out == "NOT_CALIBRATABLE_AT_TARGET_ALPHA"` (e.g., A2 Toothbrush). Even then:
     - `if not allow_threshold_free:` ([L148](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py#L148)) is **skipped**, so no threshold JSON is loaded.
     - `threshold` remains `None` ([L93](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py#L93)) and `calibration_artifact_id` remains `None` ([L91](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py#L91)).
     - Classification ([L245-L246](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py#L245-L246)) short-circuits to `prediction = "UNTHRESHOLDED_SCORE_ONLY"` without comparing `raw_score` to any operating threshold.
3. **Registered A1/A2 evaluation behavior unchanged:** Research A1/A2 evaluators do not call `predict_image()`. Within `predict_image()` itself, calibrated A2 entries retain `calibration_status_out != "NOT_CALIBRATABLE_AT_TARGET_ALPHA"` (`"CALIBRATED_NORMAL_ONLY"` or `"ELIGIBLE_WHEN_SCORES_COMPUTED"`), so passing `allow_threshold_free=True` for a calibrated A2 category still raises `RegistryIntegrityError` ([L129-L132](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py#L129-L132)). Note one minor detail: line [165](file:///C:/PROJECTS/Industrial-AI-QC/scripts/inference/inference_patchcore.py#L165) instantiates `ScoreScaler(mode=RuntimeMode.CLEAN_RESEARCH, registry=creg)` when `scaler_artifact_id is not None`; this reuses `creg` safely without changing `CLEAN_RESEARCH` or `APPLICATION_DEMO` behavior.

---

## 4. Remaining Risks & Final Classification

### Remaining Risks
1. **External HTTP Contract Delta on `POST /yolo/inspect` (Medium for external clients / None internally):** `YOLODetector.detect()` emits `"image_name"` instead of `"image"` (while adding `"training_seed"`, `"class_id"`, and `"defect"`), and `yolo_api.py:204` forwards `**result` directly in the HTTP JSON payload. Any external client built before the bugfix expecting `response["image"]` will not find that key. (Re-adding `"image": Path(image_path).name` vs keeping `"image_name"` only is left unedited per read-only audit rules.)
2. **Default `"auto"` OOM-to-CPU Fallback in `load_model_on_demand` (Low):** Any caller passing `device_policy="auto"` (or relying on the default) now falls back silently to `"cpu"` if CUDA weight loading raises `RuntimeError` or `torch.cuda.OutOfMemoryError`, instead of failing fast. Callers requiring strict GPU execution must pass `device_policy="cuda"`.
3. **Relaxed `allow_threshold_free=True` Gate for `NOT_CALIBRATABLE_AT_TARGET_ALPHA` in `CLEAN_RESEARCH` (Low):** Calling `predict_image(..., mode=RuntimeMode.CLEAN_RESEARCH, protocol=PROTOCOL_A2, allow_threshold_free=True)` on a `NOT_CALIBRATABLE_AT_TARGET_ALPHA` entry (e.g., if `INDUSTRIAL_QC_ALLOW_THRESHOLD_FREE=true` in [category_router.py#L81](file:///C:/PROJECTS/Industrial-AI-QC/scripts/api/category_router.py#L81)) now succeeds as `UNTHRESHOLDED_SCORE_ONLY` instead of raising `RegistryIntegrityError`. No research pipeline invokes `predict_image()` or `category_router.py`.

### Final Classification
**`PASS_WITH_LIMITATIONS`** — All existing Phase 6A, Phase 6B, Phase 6C, and Phase 7 research pipelines, strict CUDA configurations, conformal calibration thresholds, and A1/A2 evaluation behaviors remain completely unaffected, and all internal repository callers are compatible; classified `PASS_WITH_LIMITATIONS` due to the `"image"` -> `"image_name"` external JSON contract change propagated through `POST /yolo/inspect` and the `"auto"`-policy CUDA OOM-to-CPU fallback in shared `load_model_on_demand`.
