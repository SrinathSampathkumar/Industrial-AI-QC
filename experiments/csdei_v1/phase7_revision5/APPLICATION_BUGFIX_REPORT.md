# Application Bugfix & Readiness Report — Industrial AI QC

- **Date:** 2026-12-01
- **Git Branch:** `frontend-srinath`
- **Repository:** [C:/PROJECTS/Industrial-AI-QC](file:///C:/PROJECTS/Industrial-AI-QC)
- **Bugfix Manifest:** [application_bugfix_manifest.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/application_bugfix_manifest.json)
- **Baseline QA Report (Unmodified):** [MANUAL_WEBSITE_QA_REPORT.md](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/MANUAL_WEBSITE_QA_REPORT.md)
- **Post-Fix Screenshots:** [manual_website_qa_screenshots_after/](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots_after)

---

## 15. Final Demonstration-Readiness Classification: **`DEMO_READY_WITH_LIMITATIONS`**

All P0, P1, and P2 blockers from [MANUAL_WEBSITE_QA_REPORT.md](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/MANUAL_WEBSITE_QA_REPORT.md) are resolved and verified across automated backend tests (`41 passed, 0 failed`), automated frontend tests (`5 passed, 0 failed`), lint/TypeScript/Vite production build (`0 errors`), and live Chrome CDP browser regression (`0` console errors, `0` uncaught exceptions, `16` verified post-fix screenshots), while **28/28 protected research artifacts remain bit-for-bit unchanged (`ALL_PROTECTED_UNCHANGED: True`)**.

The classification is `DEMO_READY_WITH_LIMITATIONS` (rather than unconditional production readiness) because:
1. To preserve the fail-closed `CLEAN_RESEARCH` default (`uvicorn backend.app:app` stays fail-closed), live demonstration requires starting the explicit demo ASGI entrypoint `.\venv\Scripts\python.exe -m uvicorn backend.demo_app:app --host 127.0.0.1 --port 8000` (or setting `INDUSTRIAL_QC_RUNTIME_MODE=APPLICATION_DEMO`).
2. User authentication remains client-side `localStorage` dev authentication (`VITE_AUTH_MODE=dev`) explicitly disclosed as local demo auth only.
3. Unscoped Phase 5 sidebar placeholders (`/alerts`, `/product-lines`, `/cameras`, `/users`) and disabled notifications icon remain placeholders.

---

## 1. Original Bug Inventory & 2. Root Causes

| ID | Severity | Original Defect | Root Cause & Resolution |
|---|---|---|---|
| BUG-01 | **Critical** | Dark-theme primary buttons unreadable (white text on `#ffffff`) | `.dark` defined `--accent-industrial: #ffffff` while `button.tsx` hardcoded `text-white`. Fixed by introducing `--accent-industrial-foreground` (`#09090b` in `.dark`, `#ffffff` in `:root`) and mapping `button.tsx` `default` variant to `text-accent-industrial-foreground`. |
| BUG-02 | **Critical** | `/categories` ZodError left dropdowns empty and `Run Inspection` disabled | Backend returned `{ clean_configured, model_id }` while `api.ts` expected `{ trained, threshold }`. Unified backend & frontend around a canonical schema returning `available`, `trained`, `calibration_status`, `threshold`, `model_id`, `protocol`, `protocols_available`, and `available_count`. |
| BUG-03 | **Critical** | Default backend failed closed without working app runtime profile; Settings falsely showed `Healthy` | Default startup stayed fail-closed `CLEAN_RESEARCH`; added explicit `APPLICATION_DEMO` runtime mode + [demo_app.py](file:///C:/PROJECTS/Industrial-AI-QC/backend/demo_app.py) and truthful 7-field readiness reporting in `/health` and UI helpers (`deriveSystemStatus`). |
| BUG-04 | **Critical** | Clean Phase 6C YOLO checkpoints unavailable to web API | `yolo_api.py` read only the protected `phase6B_revision1` registry. Built separate [application_model_registry.json](file:///C:/PROJECTS/Industrial-AI-QC/configs/application_model_registry.json) referencing all 3 frozen YOLO11s seeds (`42`, `123`, `456`) and fixed numeric class ID translation (`"0".."72"` -> `datasets_yolo/data.yaml` canonical class names) without modifying checkpoints. |
| BUG-05 | **High** | Empty login submit threw uncaught `ZodError` with no inline errors | `@hookform/resolvers ^3.10.0` crashed on `zod ^4.4.3` issue shape. Added typed `zodV4Resolver` ([zod-resolver.ts](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/lib/schemas/zod-resolver.ts)) using `safeParseAsync`. |
| BUG-06 | **High** | Dashboard/History/Reports/Analytics used mock data and fake `Live`/`GPU Online` pills | Removed `MOCK_*` hooks and fake JSX indicators; implemented SQLite persistence ([app_runtime.py](file:///C:/PROJECTS/Industrial-AI-QC/backend/app_runtime.py)) in `backend/app_data/` and real `/history`, `/reports`, `/reports/{id}/markdown`, and `/analytics` routes with honest empty/offline states. |
| BUG-07 | **High** | `/inspect` never displayed `yolo_detections` bounding boxes | Added [BoundingBoxOverlay.tsx](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/components/inspect/BoundingBoxOverlay.tsx), detection table, seed/model provenance card, and `PatchCore` A1/A2/Toothbrush handling. |
| BUG-08 | **High** | Dev auth misrepresented / undocumented security model | Clearly labeled `localStorage` dev authentication on Login (`Local Demo Authentication Only`) and Settings (`Dev LocalStorage`), and reported `auth_mode: "dev_localstorage_only"` in `/health`. |
| BUG-09 | **Medium** | Settings `Theme` dropdown did not apply Light/Dark theme | Synced `SettingsPage.tsx`, `TopNav.tsx`, `CommandPalette.tsx`, `useSettingsStore`, and `useThemeStore` + `applyThemeClass` with reload persistence. |
| BUG-10 | **Medium** | Corrupt, empty, `.txt`, and 36.8 MB files accepted | Implemented `validate_and_stage_upload` (10 MiB streaming cap, PNG/JPEG magic bytes, full Pillow decode + Ultralytics `pi_heif` fallback guard, UUID4 temp files, guaranteed cleanup) and matching client pre-validation ([upload-validation.ts](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/lib/upload-validation.ts)). |
| BUG-11 | **Medium** | History/Reports table & mobile search input clipped; mobile drawer stayed open | Fixed grid `min-w-0` wrapping, responsive stacked filter controls, concise table columns, and `onMobileClose?.()` on sidebar `NavLink`. |
| BUG-12 | **Medium** | Missing upload size cap on `/yolo/inspect` | Shared `validate_and_stage_upload` now enforces `MAX_UPLOAD_BYTES` (`10 MiB` default) on both `/inspect` and `/yolo/inspect`. |
| BUG-13 | **Medium** | Permissive CORS (`allow_origins=["*"]`, `allow_credentials=True`) | Replaced with explicit allowlist (`http://127.0.0.1:5173`, `http://localhost:5173`) and `allow_credentials=False`. |
| BUG-14 | **Medium** | Host Windows paths leaked in `/yolo/inspect` errors | Added `sanitize_error_message` stripping Windows/POSIX filesystem paths from HTTP error responses. |
| BUG-15 | **Low** | PostCSS `@import` warning in Vite | Moved Google Fonts `@import` to line 1 of [index.css](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/index.css) above `@import 'tailwindcss';`. |

---

## 3. Files Modified & Created (`36` Tracked Application & Test Files)

Full SHA-256 inventory is recorded in [application_bugfix_manifest.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/application_bugfix_manifest.json):
- **Application Registry & Config Builder:** `configs/application_model_registry.json`, `scripts/registry/build_application_registry.py`, `scripts/registry/calibration.py`, `scripts/registry/canonical_registry.py`
- **Inference & Class Mapping Adapters:** `scripts/inference/inference_patchcore.py`, `scripts/inference/yolo_detector.py`, `scripts/inference/yolo_patchcore_pipeline.py`
- **Backend API & SQLite Store (`backend/app_data/`):** `backend/app_runtime.py`, `backend/app.py`, `backend/yolo_api.py`, `backend/demo_app.py`
- **Frontend UI, Schemas & Hooks:** `frontend/src/index.css`, `frontend/src/styles/tokens.css`, `frontend/src/components/ui/button.tsx`, `frontend/src/components/ui/command-palette.tsx`, `frontend/src/components/layout/Sidebar.tsx`, `frontend/src/components/layout/TopNav.tsx`, `frontend/src/components/layout/ProductLineSwitcher.tsx`, `frontend/src/components/inspect/BoundingBoxOverlay.tsx`, `frontend/src/lib/schemas/api.ts`, `frontend/src/lib/schemas/zod-resolver.ts`, `frontend/src/lib/upload-validation.ts`, `frontend/src/lib/status-helpers.ts`, `frontend/src/hooks/use-system.ts`, `frontend/src/hooks/use-history.ts`, `frontend/src/hooks/use-reports.ts`, `frontend/src/hooks/use-analytics.ts`, `frontend/src/pages/login/LoginPage.tsx`, `frontend/src/pages/dashboard/DashboardPage.tsx`, `frontend/src/pages/inspect/InspectPage.tsx`, `frontend/src/pages/history/HistoryPage.tsx`, `frontend/src/pages/reports/ReportsPage.tsx`, `frontend/src/pages/analytics/AnalyticsPage.tsx`, `frontend/src/pages/settings/SettingsPage.tsx`
- **Automated Regression Tests:** `tests/test_application_api.py`, `frontend/tests/frontend_unit.test.ts`

---

## 4. New Application Registry Design

- **File:** [configs/application_model_registry.json](file:///C:/PROJECTS/Industrial-AI-QC/configs/application_model_registry.json) (`schema_version: "application.model_registry.v1"`)
- **Governance Separation:** Generated strictly read-only from the frozen Phase 7 manifests (`yolo_protocol_b_model_freeze_manifest.json`, `patchcore_a1_a2_model_freeze_manifest.json`). Protected `phase6B_revision1/canonical_model_registry.json` was untouched.
- **Registered Artifacts:** **33 models** (3 YOLO11s seeds + 15 PatchCore A1 + 15 PatchCore A2) and **14 A2 threshold artifacts** (`toothbrush` threshold omitted and marked `NOT_CALIBRATABLE_AT_TARGET_ALPHA`).
- **Lazy Single-Residency & CPU Fallback:** Enforces `max_resident_models=1` with `gc.collect()` + `torch.cuda.empty_cache()` eviction for the RTX 2050 4 GB GPU, verifies SHA-256 hashes before loading, and falls back safely to CPU if CUDA `.to("cuda:0")` raises OOM/runtime failure under `device_policy="auto"`.

---

## 5. YOLO Integration Verification

- Registered ONLY frozen `best.pt` weights for Seeds `42`, `123`, and `456` (`last.pt` excluded) under `CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY` with `nc=73` and SHA-verified class mapping (`datasets_yolo/data.yaml`, SHA-256 `2232d2a76fd392598dc9b6dff7e73085565e817fd6cbfa4b3459dedd2db2fc87`).
- Fixed runtime class translation in `YOLODetector` & `HybridInspectionPipeline` so numeric labels `"0".."72"` stored in Phase 6C `best.pt` resolve to `bottle__broken_large` .. `zipper__squeezed_teeth`.
- Verified **no silent winner selection**: UI and `/inspect` require explicit YOLO seed selection (`None` or Seed `42` / `123` / `456`) and return seed provenance in responses.
- Live execution of `phase6c_rev1__yolo11s_proto_b__seed42__v1` verified on `cuda:0` in both `pytest` (`/yolo/inspect`) and live browser (`/inspect` Bottle A2 + YOLO Seed 42).

---

## 6. PatchCore Integration Verification

- **Protocol A2 (Calibrated):** Enforces strict `raw_score > threshold_value` using registered threshold JSONs (`bottle`: `89.0245 > 31.5597 -> FAIL`) with NO sigmoid or custom score rescaling.
- **Protocol A1 (Threshold-Free):** Returns raw score (`88.3087`), `threshold: None`, `calibration_status: "THRESHOLD_FREE_ONLY"`, and `status: "UNTHRESHOLDED"`.
- **Toothbrush A2 Safeguard:** Allows threshold-free raw scoring (`90.4545` on synthetic image) and heatmap generation while setting `calibration_status: "NOT_CALIBRATABLE_AT_TARGET_ALPHA"`, `threshold: None`, and `status: "UNTHRESHOLDED"` — never inventing a PASS/FAIL threshold.

---

## 7. Security Improvements

- Strict CORS allowlist (`http://127.0.0.1:5173`, `http://localhost:5173`) with `allow_credentials=False`; untrusted origins receive zero CORS headers.
- Authoritative upload validation (`10 MiB` cap, 0-byte rejection `400`, PNG/JPEG magic-byte signature `415`, Pillow decode validation `422`, path traversal prevention via UUID4 staging, temp file cleanup).
- Error sanitizer strips Windows/POSIX host filesystem paths from HTTP error bodies.
- App SQLite database isolated in `backend/app_data/qc_app.db`; `/health` defaults fail-closed (`CLEAN_RESEARCH`) unless explicitly opted into `APPLICATION_DEMO`.

---

## 8–10. Automated Tests & Build Results

- **Backend Pytest (`task-3392`, post-final edit):** `.\venv\Scripts\pytest.exe -q tests\test_patchcore_categories.py tests\test_phase6b_governance.py tests\test_application_api.py` -> **`41 passed, 0 failed` (`52.18s`)**.
- **Frontend Tests (`task-3391`, post-final edit):** `node --test frontend\tests\frontend_unit.test.ts` -> **`5 passed, 0 failed` (`472ms`)**.
- **ESLint/Oxlint:** `npm --prefix frontend run lint` -> **`0 errors`**, `1` pre-existing Fast Refresh export warning on `button.tsx` (`65ms`).
- **TypeScript + Vite Production Build:** `npm --prefix frontend run build` (`tsc -b && vite build`) -> **`✓ built in 1.56s`**, `0` errors.

---

## 11. Browser Regression & 12. Screenshots

Connected to dedicated QA Chrome via `http://127.0.0.1:9223` (`tab 87BC28606B73A057DB3FDBBA7E0F8825`) against `backend.demo_app:app` (`8000`) + Vite (`5173`) using synthetic fixtures only, recording **`0` console errors**, **`0` exceptions**, and **`0` unexpected API errors** online:

| Screenshot | Verified Scenario |
|---|---|
| [01_login_validation_dark_1366x768.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots_after/01_login_validation_dark_1366x768.png) | Dark-mode `Sign in` high contrast (`rgb(9,9,11)` on `#ffffff`), inline Zod validation messages, local demo auth disclaimer |
| [02_dashboard_demo_1366x768.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots_after/02_dashboard_demo_1366x768.png) | Truthful `Demo Ready`, `Benchmark Demonstration Mode Active`, `NVIDIA GeForce RTX 2050`, empty SQLite state (no fake KPIs) |
| [03_inspect_corrupt_rejected.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots_after/03_inspect_corrupt_rejected.png) | Corrupt PNG rejected cleanly before submission with no broken `<img>` icon |
| [04_inspect_bottle_a2_yolo_seed42.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots_after/04_inspect_bottle_a2_yolo_seed42.png) | Frozen PatchCore A2 Bottle (`FAIL`, `89.0245 > 31.5597`) + frozen YOLO11s Seed 42 on `cuda:0` with `BoundingBoxOverlay` |
| [05_inspect_bottle_a1_threshold_free.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots_after/05_inspect_bottle_a1_threshold_free.png) | Frozen PatchCore A1 JPEG upload (`UNTHRESHOLDED`, `88.3087`, `THRESHOLD_FREE_ONLY`) |
| [06_inspect_toothbrush_a2_uncalibratable.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots_after/06_inspect_toothbrush_a2_uncalibratable.png) | Toothbrush A2 `NOT_CALIBRATABLE_AT_TARGET_ALPHA` (`UNTHRESHOLDED`, raw score `90.4545`, `threshold: None`) |
| [06b_inspect_toothbrush_heatmap.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots_after/06b_inspect_toothbrush_heatmap.png) | Interactive `HeatmapViewer` with image-level anomaly map disclosure + Toothbrush A2 warning note |
| [07_history_real_sqlite_1366x768.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots_after/07_history_real_sqlite_1366x768.png) | Real SQLite History table (`3` records) & detail panel |
| [08_reports_real_sqlite_1366x768.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots_after/08_reports_real_sqlite_1366x768.png) | Real SQLite Reports table (zero column clipping), heatmap preview, Markdown/JSON/CSV exports |
| [09_analytics_real_sqlite_1366x768.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots_after/09_analytics_real_sqlite_1366x768.png) | Real SQLite Analytics aggregations computed from `3` recorded inspections |
| [10_settings_light_theme_working.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots_after/10_settings_light_theme_working.png) | Settings Light Theme switcher applied live and persisted across page reload |
| [11_history_laptop_1280x720.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots_after/11_history_laptop_1280x720.png) | `1280×720` laptop layout (`horizontalOverflow: false`) |
| [12_history_mobile_390x844.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots_after/12_history_mobile_390x844.png) | `390×844` mobile layout — search input fits card cleanly (`right: 349.6px <= 390px`) |
| [13_mobile_drawer_390x844.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots_after/13_mobile_drawer_390x844.png) | Mobile slide-over drawer at `left: 0` |
| [14_inspect_mobile_390x844.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots_after/14_inspect_mobile_390x844.png) | Mobile `/inspect` after auto-closing navigation drawer (`drawer_left: -256px`) |
| [15_backend_outage_dashboard.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots_after/15_backend_outage_dashboard.png) | Backend stopped: shows red `Offline`, `Telemetry unavailable`, and `Unavailable (Backend offline)` |

---

## 13. Remaining Defects & Known Limitations

1. **Client-Side Dev Authentication Only:** Suitable for local/demo use; backend endpoints remain unauthenticated until Phase 5 JWT auth is built.
2. **Explicit Demo Launch Requirement:** Operators must run `uvicorn backend.demo_app:app --host 127.0.0.1 --port 8000` (or set `INDUSTRIAL_QC_RUNTIME_MODE=APPLICATION_DEMO`) so the default `uvicorn backend.app:app` stays fail-closed in `CLEAN_RESEARCH`.
3. **Synthetic Images Do Not Exercise Non-Empty YOLO Defect Boxes Visually:** Geometric synthetic PNGs produced `0` defect boxes in live browser testing (non-empty `yolo_detections` schema & SVG box rendering were verified via unit tests).
4. **Phase 5 Unimplemented Views:** `/alerts`, `/product-lines`, `/cameras`, `/users`, and the TopNav notifications bell remain Phase 5 placeholders.

---

## 14. Protected Artifact Integrity Verification

All **28** protected research registries, freeze manifests, frozen YOLO/PatchCore checkpoints & config hashes, calibrated thresholds, evaluation JSON/CSVs, hardened ledger, and audit reports matched their pre-fix SHA-256 digests (`ALL_PROTECTED_UNCHANGED: True`). Both temporary dev-server ports (`5173`, `8000`) are stopped cleanly with zero active listeners.
