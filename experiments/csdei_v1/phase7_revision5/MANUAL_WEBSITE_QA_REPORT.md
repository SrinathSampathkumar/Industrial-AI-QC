# Manual Website QA Report — Industrial AI Predictive Quality Control

- **Date:** 2026-12-01
- **Repository:** [C:/PROJECTS/Industrial-AI-QC](file:///C:/PROJECTS/Industrial-AI-QC)
- **Report Location:** [MANUAL_WEBSITE_QA_REPORT.md](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/MANUAL_WEBSITE_QA_REPORT.md)
- **Screenshots Directory:** [manual_website_qa_screenshots/](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots)
- **Scope & Constraints:** Live browser QA via Chrome DevTools Protocol (`http://127.0.0.1:9223`), REST API & security probing (`http://127.0.0.1:8000` and Vite proxy `http://127.0.0.1:5173/api`), responsive viewport testing (`1366x768`, `1280x720`, `390x844`), synthetic images only, read-only toward all application source code and protected research artifacts.

---

## Final QA Verdict: **FAIL** (Out-of-the-Box End-to-End Demo Readiness)

While the React + Vite frontend shell, client-side routing, dev-mode RBAC gating, sidebar/command palette navigation, mock History/Reports/Analytics views, and backend security safeguards (fail-closed `CLEAN_RESEARCH` governance, UUID4 filename sanitization, upload cleanup) work as coded, the application **fails out-of-the-box user acceptance and live AI demo readiness** due to **three Critical blockers** and **multiple High/Medium defects**:

1. **Critical (`frontend`):** Primary buttons (`bg-accent-industrial text-white`) render **white text on a `#ffffff` background** in dark mode, making primary CTAs (`Sign in`, `Run Inspection`, `Save Settings`, `Back to dashboard`) unreadable solid white rectangles.
2. **Critical (`configuration` / `integration`):** Default backend startup runs in `CLEAN_RESEARCH` mode with no configured protocol/bundles and fails closed (`status: "fail_closed_unconfigured"`), **while `GET /categories` returns a `{ clean_configured, model_id, ... }` payload that mismatches the frontend Zod schema `{ trained, threshold }`** — silently triggering a `ZodError` in `use-system.ts`, leaving all category selectors empty (`No categories` / `Select Category`), keeping `Run Inspection` permanently `disabled`, and returning `HTTP 403` on `POST /inspect`.
3. **Critical (`integration` / `configuration`):** Clean Phase 6C YOLO models (e.g., `phase6c_rev1__yolo11s_proto_b__seed42__v1`) are **absent from the default registry** read by `backend/yolo_api.py` ([canonical_model_registry.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json)), which contains 23 legacy/COCO models (`clean_research_eligible: false`), causing `POST /yolo/inspect` to fail with `HTTP 403` or `HTTP 404` and leaking the host registry filesystem path.

---

## 1. Environment & Startup Summary

| Component | Configuration / Value | Observed Status |
|---|---|---|
| Operating System | Windows 11 | Verified |
| Python Environment | `.\venv\Scripts\python.exe` | Verified |
| Browser Automation | Dedicated QA Chrome attached via CDP `http://127.0.0.1:9223`, existing tab `87BC28606B73A057DB3FDBBA7E0F8825` | Connected without launching another browser |
| Frontend URL | `http://127.0.0.1:5173` (`Vite v8.1.5`, React `^19.2.7`) | Running (`task-2956`) |
| Backend URL | `http://127.0.0.1:8000` (`uvicorn backend.app:app`, FastAPI `v2.2.0`) | Running (`task-3028`), also intentionally stopped & restarted for outage test |
| Frontend Env | [frontend/.env](file:///C:/PROJECTS/Industrial-AI-QC/frontend/.env) (`VITE_API_BASE_URL=/api`, `VITE_AUTH_MODE=dev`) | Verified |
| Proxy Config | [frontend/vite.config.ts](file:///C:/PROJECTS/Industrial-AI-QC/frontend/vite.config.ts) (`/api` -> `http://127.0.0.1:8000`, rewrites `/api` prefix away) | Verified |
| Synthetic Test Fixtures | `%TEMP%\industrial_ai_qc_manual_test\` (`synth_valid.png` 2,536 B, `synth_valid.jpg` 14,225 B, `synth_multi_2.png` 2,352 B, `synth_unsupported.txt` 12 B, `synth_corrupt.png` 29 B, `synth_empty.png` 0 B, `synth_large_ok.png` 9,735,654 B, `synth_oversized.png` 36,797,233 B) | Synthetic only; 0 official MVTec or YOLO benchmark images touched |
| Protected Artifacts | `phase6B_revision1/canonical_model_registry.json`, `phase6B/canonical_model_registry.json`, `patchcore_a1_a2_model_freeze_manifest.json`, `hardened_test_ledger.jsonl`, `audit_anchor.json`, YOLO/PatchCore results, scientific audit | All SHA-256 checksums verified unchanged |

---

## 2. Frontend Startup & Build Configuration

- **Command:** `npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173`
- **Dependencies inspected in [frontend/package.json](file:///C:/PROJECTS/Industrial-AI-QC/frontend/package.json):** `react ^19.2.7`, `vite ^8.1.1` (running `v8.1.5`), `@tanstack/react-query ^5.101.4`, `axios ^1.18.1`, `react-hook-form ^7.83.0`, `@hookform/resolvers ^3.10.0`, `zod ^4.4.3`, `zustand ^5.0.14`.
- **Startup Timing:** `VITE v8.1.5 ready in 582 ms`.
- **Console / Vite Warning:** PostCSS emitted `[vite:css][postcss] @import must precede all other statements (besides @charset or empty @layer)` for `@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&displ...` when serving CSS.
- **Routing & Auth Gate ([routes.tsx](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/app/routes.tsx), [AuthGate.tsx](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/components/auth/AuthGate.tsx), [dev-auth.ts](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/lib/dev-auth.ts)):** Unauthenticated requests to `/dashboard` redirect cleanly to `/login`. Authentication operates completely client-side (`VITE_AUTH_MODE=dev`) via base64-encoded session JSON stored in `localStorage`.

---

## 3. Backend Startup & Model Governance State

- **Command:** `.\venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000`
- **Startup Behavior ([backend/app.py](file:///C:/PROJECTS/Industrial-AI-QC/backend/app.py#L64-L108)):**
  - Logs: `Industrial AI QC API — Starting up with CanonicalModelRegistry governance`
  - Logs: `CLEAN_RESEARCH mode active without configured approved protocol and clean bundle IDs; failing closed (legacy artifacts rejected).`
  - Binds cleanly on `http://127.0.0.1:8000`, sets `pipeline = None` and returns `HTTP 200` on `/health` with `status: "fail_closed_unconfigured"` and `pipeline_ready: false`.
- **YOLO Registry Initialization ([backend/yolo_api.py](file:///C:/PROJECTS/Industrial-AI-QC/backend/yolo_api.py#L50-L59)):**
  - Reads [experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json).
  - Exposes 23 legacy/historical/COCO models via `GET /yolo/models`, **zero** of which have `clean_research_eligible: true`.
  - Does not index the Phase 6C run registries under `experiments/csdei_v1/phase6C_runs/run_registries/`.

---

## 4. Pages, Routes & Auth/RBAC Tested

| Route | Role Tested | HTTP / Navigation Result | Observed Behavior |
|---|---|---|---|
| `/login` | Unauthenticated | Loaded (`0` H1, `<title>Industrial AI QC</title>`) | Empty submit threw `Uncaught (in promise) ZodError` with 0 inline error messages; wrong credentials showed `"Incorrect email or password"`; Forgot Password alert showed `"Password reset is not configured yet. Contact your plant administrator."`; valid admin sign-in redirected to `/dashboard`; `Sign in` button text invisible in dark mode. |
| `/dashboard` | Admin (`Jordan Lee`) | `h1: Operations Center` | Renders mock KPIs (`96.5%`, `1,245`), 5 mock defect items, `Backend API: fail_closed_unconfigured`, `Active Models: 0`, and hardcoded `GPU Inference: Online` + `Live` badge. |
| `/inspect` | Admin | `h1: Manual Inspection` | File upload dropzone renders valid PNG/JPG previews (`512x512`, `1800x1800`), silently accepts corrupt/empty/`.txt` files with broken `<img>` icon (`naturalWidth: 0`), `Product Category` shows only `Select Category`, `Run Inspection` remains `disabled`. |
| `/history` | Admin | `h1: Inspection History` | Displays mock rows after timeout (`800ms` delay observed on initial navigation before hydration); search for `"Cut"` filtered to `1` row; non-existent query showed empty state; clearing restored `5` rows; selecting row 2 displayed detail panel (`ORIGINAL` mock note). Rightmost `CONFIDENCE` column clipped inside table container at `1366px`/`1280px`. |
| `/reports` | Admin | `h1: Reports` | Displays 5 mock reports (`rep-001`..`rep-005`) and detail pane; `Download Markdown Report`, `JSON`, and `CSV` export buttons trigger client-side downloads (`rep-001` tested); `PROC. TIME` column clipped at `1366px`. |
| `/reports` | Operator (`Samir Patel`) | Blocked by [RoleRoute.tsx](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/components/auth/RoleRoute.tsx) | Sidebar hides restricted links (`Reports`, `Alerts`, `Product Lines`, `Cameras / Stations`, `Users`), leaving 5 links (`/dashboard`, `/inspect`, `/history`, `/analytics`, `/settings`). Direct URL access displays `"Access restricted — Your role does not include access to Reports."` with invisible white `"Back to dashboard"` button text. |
| `/analytics` | Admin | `h1: Analytics` | Initial load (`08`) shows loading skeleton; after mock delay (`08b`) displays hardcoded KPIs (`12,450`, `96.5%`, `3.5%`, `94.0%`, `1.12s`, `15`), `Inspection Volume Trend`, `Top Defect Types`, `Inspection by Category`, `Performance Trends`, and `Top Defective Categories`. |
| `/alerts` | Admin | `h1: Alerts` | Renders [ShellPlaceholderPage.tsx](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/pages/ShellPlaceholderPage.tsx): `"Coming in Phase 5"`. |
| `/product-lines` | Admin | `h1: Product Lines` | Renders placeholder: `"Coming in Phase 5"`. |
| `/cameras` | Admin | `h1: Cameras / Stations` | Renders placeholder: `"Coming in Phase 5"`. |
| `/users` | Admin | `h1: Users` | Renders placeholder: `"Coming in Phase 5"`. |
| `/settings` | Admin | `h1: Settings` | Shows User Profile (`Jordan Lee`, `admin@plant.local`, `ADMIN`), System Info (`API Status: Healthy` even when `fail_closed_unconfigured`, `Backend Version: 2.2.0`, `Loaded Models: 0 Trained`, `Build Version: v1.0.0-beta.4`), and theme selector bug (saving `Light Theme` shows `"Saved!"` while UI stays dark). |
| Command Palette (`Ctrl+K`) | Admin | Modal Overlay | Opens via search bar / `Ctrl+K`; `Toggle Theme` works properly via theme store, whereas Settings form does not. |

---

## 5. Browser Screenshots (22 Captured)

| # | Screenshot | Viewport | Summary of Visual Evidence |
|---|---|---|---|
| 01 | [01_login_desktop_1366x768.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/01_login_desktop_1366x768.png) | `1366x768` | Solid white `Sign in` button (white text on `#ffffff` background); `Incorrect email or password` alert visible. |
| 02 | [02_dashboard_desktop_1366x768.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/02_dashboard_desktop_1366x768.png) | `1366x768` | Header shows `Product line: No categories` & amber `API checking`; `Backend API: fail_closed_unconfigured`, `Active Models: 0`, hardcoded `GPU Inference: Online`, mock `96.5%` / `1,245` / 5 defects. |
| 03 | [03_inspect_initial_desktop_1366x768.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/03_inspect_initial_desktop_1366x768.png) | `1366x768` | Empty `Select Category` dropdown, solid white disabled `Run Inspection` button, `Awaiting Image`. |
| 04 | [04_inspect_valid_png_uploaded_desktop.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/04_inspect_valid_png_uploaded_desktop.png) | `1366x768` | Synthetic `synth_valid.png` (`512x512`) preview renders cleanly with filename & `Clear`, `Run Inspection` still blocked. |
| 05 | [05_inspect_corrupt_png_desktop.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/05_inspect_corrupt_png_desktop.png) | `1366x768` | `synth_corrupt.png` accepted with broken image icon (`naturalWidth: 0`) and zero client-side validation error. |
| 06 | [06_history_desktop_1366x768.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/06_history_desktop_1366x768.png) | `1366x768` | Mock history table + detail card; rightmost `CONFIDENCE` column clipped in table container. |
| 07 | [07_reports_desktop_1366x768.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/07_reports_desktop_1366x768.png) | `1366x768` | Mock reports table + export panel; `PROC. TIME` column clipped horizontally at `1366px`. |
| 08 | [08_analytics_desktop_1366x768.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/08_analytics_desktop_1366x768.png) | `1366x768` | Analytics initial skeleton/loading frame captured prior to `600ms` mock delay resolution. |
| 08b | [08b_analytics_loaded_desktop_1366x768.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/08b_analytics_loaded_desktop_1366x768.png) | `1366x768` | Loaded mock Analytics charts, cards (`12,450`, `96.5%`), and top defective categories table. |
| 09 | [09_alerts_placeholder_desktop.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/09_alerts_placeholder_desktop.png) | `1366x768` | `/alerts` placeholder page displaying `"Coming in Phase 5"`. |
| 10 | [10_settings_light_saved_desktop.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/10_settings_light_saved_desktop.png) | `1366x768` | Dropdown shows `Light Theme` and button shows `Saved!` (white-on-white unreadable), while dark UI theme never switched; `API Status` misleadingly says `Healthy`. |
| 11 | [11_command_palette_desktop.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/11_command_palette_desktop.png) | `1366x768` | `Ctrl+K` Command Palette open with navigation and `Toggle Theme` quick actions. |
| 12 | [12_operator_restricted_reports.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/12_operator_restricted_reports.png) | `1366x768` | Operator RBAC restriction page on `/reports` (`Access restricted`), invisible `Back to dashboard` button label. |
| 13 | [13_dashboard_laptop_1280x720.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/13_dashboard_laptop_1280x720.png) | `1280x720` | Dashboard cards adapt cleanly at `1280x720` (`horizontalOverflow: false`). |
| 14 | [14_inspect_laptop_1280x720.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/14_inspect_laptop_1280x720.png) | `1280x720` | Inspect page clean 2-column layout; dropzone and `Awaiting Image` visible. |
| 15 | [15_history_laptop_1280x720.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/15_history_laptop_1280x720.png) | `1280x720` | History table card at `1280x720` clips right table columns inside scroll box. |
| 16 | [16_dashboard_mobile_390x844.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/16_dashboard_mobile_390x844.png) | `390x844` | Mobile dashboard stacks cleanly (`horizontalOverflow: false`); `ProductLineSwitcher` hidden (`hidden sm:flex`). |
| 17 | [17_mobile_drawer_390x844.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/17_mobile_drawer_390x844.png) | `390x844` | Mobile hamburger menu opens slide-over navigation drawer cleanly at `left: 0`. |
| 18 | [18_inspect_mobile_390x844.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/18_inspect_mobile_390x844.png) | `390x844` | Mobile Inspect stacks vertically; `Run Inspection` white button text invisible. |
| 19 | [19_history_mobile_390x844.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/19_history_mobile_390x844.png) | `390x844` | `Search by defect...` `<Input>` and right table columns clip off right edge of filter card; only `ID \| TIMESTAMP \| CATEGOR...` visible without internal horizontal scroll. |
| 20 | [20_backend_unavailable_dashboard.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/20_backend_unavailable_dashboard.png) | `1366x768` | With FastAPI stopped: header badge updates to red `Offline` and `Backend API` shows `Offline`, while `GPU Inference` still falsely displays `Online` and green `Live` pill remains active. |
| 21 | [21_backend_unavailable_settings.png](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/21_backend_unavailable_settings.png) | `1366x768` | With FastAPI stopped: Settings System Information accurately updates `API Status` to `Offline`. |

---

## 6. Dashboard Testing

- **Source Inspected:** [DashboardPage.tsx](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/pages/dashboard/DashboardPage.tsx#L13-L36)
- **Live Data Observed:** Only `Backend API` (`health?.status` -> `fail_closed_unconfigured` / `Offline`) and `Active Models` (`0` via `categories?.total || 0` fallback when `useCategories()` fails Zod validation) reflect backend responses.
- **Hardcoded / Mocked Elements:**
  - Top-right `Live` indicator is permanently green even when the backend is stopped (`20_backend_unavailable_dashboard.png`).
  - `TODAY'S YIELD RATE` (`96.5%`, `+1.2% from yesterday`) and `Inspection Volume` (`Processed today: 1,245`) are hardcoded constants.
  - `GPU Inference` (`Online`) is hardcoded in JSX (`DashboardPage.tsx#L95`) rather than reading `health.residency.cuda_available`; it stayed `"Online"` while the FastAPI server was completely down.
  - `Recent Defects` (`Broken Large`, `Cut`, `Bent Wire`, `Scratch`, `Missing Bristle`) is a static 5-item array.

---

## 7. Upload & Inspection Workflow Testing (`/inspect`)

- **Source Inspected:** [InspectPage.tsx](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/pages/inspect/InspectPage.tsx#L58-L62), [HeatmapViewer.tsx](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/components/inspect/HeatmapViewer.tsx)
- **Observed Upload Control Properties:** `accept="image/jpeg,image/png,image/bmp,image/webp,image/tiff"`, `multiple={false}` (single-file upload only).
- **Synthetic File Behavior in Browser:**
  - `synth_valid.png` (`2,536` B, `512x512`): Rendered preview cleanly; filename and `Clear` shown.
  - `synth_valid.jpg` (`14,225` B, `512x512`): Rendered preview cleanly.
  - `synth_large_ok.png` (`9,735,654` B, `1800x1800`): Rendered preview cleanly without browser freeze.
  - `synth_corrupt.png` (`29` B): Accepted without validation alert; `<img>` displayed broken icon (`naturalWidth: 0`, `naturalHeight: 0`).
  - `synth_empty.png` (`0` B): Accepted without validation alert; `<img>` displayed broken icon (`naturalWidth: 0`).
  - `synth_unsupported.txt` (`12` B, injected past OS extension dialog): Accepted by `onChange`/`onDrop` without client-side extension check; `<img>` displayed broken icon (`naturalWidth: 0`).
- **Missing Functionality / Subtle UI Bugs:**
  - Category dropdown remained stuck on `Select Category` (`0` categories loaded due to Zod schema mismatch), keeping `Run Inspection` permanently `disabled`.
  - No UI controls exist to select `model_id`, `protocol`, or `runtime_mode`.
  - [InspectPage.tsx#L230](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/pages/inspect/InspectPage.tsx#L230) formats confidence with `confidence ? ... : 'N/A'`, treating `0` as `'N/A'`.
  - `yolo_detections` returned by the backend schema are never rendered anywhere in [InspectPage.tsx](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/pages/inspect/InspectPage.tsx) or [HeatmapViewer.tsx](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/components/inspect/HeatmapViewer.tsx).

---

## 8. YOLO Integration

- **API Behavior (`GET /yolo/models`):** HTTP `200` (`0.0334s`). Returned **23 legacy/historical/COCO models**, all flagged `clean_research_eligible: false`.
- **Clean Phase 6C Gap:** Querying `POST /yolo/inspect?category=bottle&model_id=phase6c_rev1__yolo11s_proto_b__seed42__v1&protocol=CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY` returned `HTTP 404`:
  - `"Model ID 'phase6c_rev1__yolo11s_proto_b__seed42__v1' not registered in C:\PROJECTS\Industrial-AI-QC\experiments\csdei_v1\phase6B_revision1\canonical_model_registry.json"`
- **Legacy Enforcement:** Legacy selector (`model=v2_baseline`) was properly rejected with `HTTP 403` (`"Legacy YOLO selector model='v2_baseline' is prohibited in CLEAN_RESEARCH mode..."`). Unconfigured call without `model_id` failed closed with `HTTP 403`.
- **Frontend Integration Gap:** Frontend neither calls `/yolo/models` nor passes `model_id` / `protocol` to `/inspect`, nor renders bounding boxes from `yolo_detections`.
- **What Could Not Be Tested:** End-to-end YOLO inference latency and real detection overlays could not be exercised on the live web stack because no `clean_research_eligible: true` YOLO checkpoint is registered in the default `phase6B_revision1` registry.

---

## 9. PatchCore Integration

- **Backend Default Startup (`POST /inspect?category=bottle`):** Returned `HTTP 403` (`0.0344s`):
  - `"CLEAN_RESEARCH mode active without configured approved protocol and clean bundle IDs; failing closed (legacy artifacts rejected)."`
- **`GET /categories` Schema Mismatch:**
  - Backend ([app.py#L166-L175](file:///C:/PROJECTS/Industrial-AI-QC/backend/app.py#L166-L175)) returns per-category objects `{ clean_configured, model_id, threshold_artifact_id, protocol }`.
  - Frontend ([schemas/api.ts#L40-L49](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/lib/schemas/api.ts#L40-L49)) requires `{ trained: boolean, threshold: number | null }`.
  - [use-system.ts#L25](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/hooks/use-system.ts#L25) throws a `ZodError` on parse, causing `categories` to remain `undefined` in React state and breaking category population across `TopNav` (`No categories`), `DashboardPage` (`Active Models: 0`), `InspectPage` (`Select Category`), and `SettingsPage` (`0 Trained`).
- **What Could Not Be Tested:** Live PatchCore inference, anomaly score threshold evaluation, and heatmap visualization in the browser could not be tested out-of-the-box without bypassing default configuration or modifying backend startup env / frontend schema code (prohibited in read-only QA).

---

## 10. API Endpoint Testing

All API requests were probed directly against `http://127.0.0.1:8000` and via Vite proxy `http://127.0.0.1:5173/api` using synthetic fixtures. Verified `backend/uploads/` (`['000.png', '003.png', '9e7831ee58a54fc8b892bd4d3981ab75.png', 'Leather_1.png', 'Leather_2.png']`) and `backend/results/` produced **zero new leftover files** (`uploads_new: []`, `results_new: []`).

| Test Name | Method & Endpoint | Status | Elapsed | Observed Result |
|---|---|---:|---:|---|
| Health check | `GET /health` | `200` | `0.0310s` | `status: "fail_closed_unconfigured"`, `pipeline_ready: false`, `runtime_mode: "CLEAN_RESEARCH"`, `cuda_available: true`, `version: "2.2.0"` |
| Proxied health | `GET /api/health` | `200` | `0.0390s` | Same JSON via Vite proxy |
| OpenAPI docs | `GET /docs`, `GET /redoc`, `GET /openapi.json` | `200` | `0.0031s–0.0276s` | Exposes `/yolo/models`, `/yolo/inspect`, `/health`, `/categories`, `/inspect` |
| Categories | `GET /categories` & `GET /api/categories` | `200` | `0.0038s / 0.0053s` | `total: 15`, all categories `clean_configured: false` |
| YOLO models | `GET /yolo/models` | `200` | `0.0334s` | `23` models returned, all `clean_research_eligible: false` |
| Unimplemented routes | `GET /history`, `/reports`, `/analytics`, `/models/status` | `404` | `0.0155s–0.0267s` | `{"detail": "Not Found"}` (pages rely on frontend mock hooks) |
| CORS trusted origin | `OPTIONS /inspect` (`Origin: http://127.0.0.1:5173`) | `200` | `0.0024s` | `access-control-allow-origin: http://127.0.0.1:5173`, `allow-credentials: true` |
| CORS untrusted origin | `OPTIONS /inspect` (`Origin: https://untrusted.example.com`) | `200` | `0.0124s` | **Reflected untrusted origin** with `access-control-allow-credentials: true` |
| Inspect default (valid PNG) | `POST /inspect?category=bottle` | `403` | `0.0344s` | Fail closed (`CLEAN_RESEARCH` unconfigured) |
| Inspect missing category | `POST /inspect` | `403` | `0.0284s` | Fail closed before validation |
| Inspect missing file | `POST /inspect?category=bottle` (no file) | `422` | `0.0183s` | FastAPI validation: `Field required` (`body.file`) |
| Inspect unsupported `.txt` | `POST /inspect?category=bottle` (`synth_unsupported.txt`) | `403` | `0.0289s` | Fail closed (`403` precedes file check) |
| YOLO unconfigured | `POST /yolo/inspect?category=bottle` | `403` | `0.0081s` | `No verified registered YOLO model_id provided or configured (fail closed).` |
| YOLO legacy selector | `POST /yolo/inspect?category=bottle&model=v2_baseline` | `403` | `0.0282s` | `Legacy YOLO selector model='v2_baseline' is prohibited in CLEAN_RESEARCH mode...` |
| YOLO invalid category | `POST /yolo/inspect?category=bad_category` | `422` | `0.0301s` | `Unknown category 'bad_category'.` |
| YOLO unsupported `.txt` | `POST /yolo/inspect?category=bottle` (`synth_unsupported.txt`) | `415` | `0.0059s` | `Unsupported file extension '.txt'.` |
| YOLO missing file | `POST /yolo/inspect?category=bottle` (no file) | `422` | `0.0024s` | FastAPI validation: `Field required` |
| YOLO Phase 6C clean PNG/JPG/corrupt/empty | `POST /yolo/inspect?category=bottle&model_id=phase6c_rev1__yolo11s_proto_b__seed42__v1&protocol=CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY` | `404` | `0.0228s–0.0312s` | `Model ID ... not registered` + **leaks full Windows registry file path** |
| YOLO large `9.7 MB` / oversized `36.8 MB` | `POST /yolo/inspect` (`synth_large_ok.png` / `synth_oversized.png`) | `404` | `0.0920s / 0.2513s` | **Accepted and streamed full `36.8 MB` payload to temp file** (missing `MAX_UPLOAD_BYTES` check in [yolo_api.py](file:///C:/PROJECTS/Industrial-AI-QC/backend/yolo_api.py#L130-L133)) |
| YOLO path traversal filename | `POST /yolo/inspect` (`filename="../../etc/evil_test.png"`) | `404` | `0.0077s` | UUID4 upload naming blocked traversal; `uploads_new: []` confirmed cleanup |
| Outage behavior (backend down) | `GET http://127.0.0.1:8000/health` & `GET http://127.0.0.1:5173/api/health` | `ConnRefused` / `502` | — | Direct API connection refused; Vite proxy returned `502` (`ECONNREFUSED`) |

---

## 11. Responsive Testing (`1366x768`, `1280x720`, `390x844`)

| Viewport | Pages Verified | Page Overflow (`scrollWidth > innerWidth`) | Findings |
|---|---|---|---|
| Desktop `1366x768` | All 11 routes | `false` (`scrollWidth <= 1366`) | Sidebar collapse tested (`256px` -> `72px`). History (`/history`) clips rightmost `CONFIDENCE` column inside `overflow-x-auto` card; Reports (`/reports`) clips `PROC. TIME`. |
| Laptop `1280x720` | `/dashboard`, `/inspect`, `/history` | `false` (`1265 <= 1280`) | Dashboard & Inspect fit cleanly (`13`, `14`); `/history` clips right table columns inside scroll container (`15`). |
| Mobile `390x844` | `/dashboard`, drawer, `/inspect`, `/history` | `false` (`scrollWidth === 390`) | Hamburger drawer opens cleanly (`left: 0`, `17`); `ProductLineSwitcher` hidden (`hidden sm:flex`). **Defect on `/history` (`19`):** `Search by defect...` `<Input>` and right table columns clip at the right border of the card (`ID \| TIMESTAMP \| CATEGOR...` visible). |

---

## 12. Security & Reliability Audit

1. **Missing Backend Authentication & Authorization (`backend`, High):** All FastAPI routes (`/health`, `/categories`, `/inspect`, `/yolo/models`, `/yolo/inspect`, `/docs`) accept unauthenticated requests. Frontend authentication (`VITE_AUTH_MODE=dev` in [dev-auth.ts](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/lib/dev-auth.ts)) is strictly client-side (`localStorage` key `industrial-ai-qc-session` with base64 JSON), so RBAC (`Admin` vs `Operator` `/reports` block) is bypassed trivially via direct API calls or devtools storage edits.
2. **Permissive CORS + Credentials (`backend`, Medium):** [backend/app.py#L132-L138](file:///C:/PROJECTS/Industrial-AI-QC/backend/app.py#L132-L138) sets `allow_origins=["*"]` combined with `allow_credentials=True`. Probing with `Origin: https://untrusted.example.com` returned `access-control-allow-origin: https://untrusted.example.com` and `access-control-allow-credentials: true`.
3. **Host Filesystem Path Disclosure (`backend`, Medium):** `POST /yolo/inspect` error message discloses `C:\PROJECTS\Industrial-AI-QC\experiments\csdei_v1\phase6B_revision1\canonical_model_registry.json`.
4. **Unbounded File Upload on `/yolo/inspect` (`backend`, Medium):** Unlike `/inspect` ([app.py#L233](file:///C:/PROJECTS/Industrial-AI-QC/backend/app.py#L233), which enforces `MAX_UPLOAD_BYTES` = 32 MB), [yolo_api.py#L130-L133](file:///C:/PROJECTS/Industrial-AI-QC/backend/yolo_api.py#L130-L133) streams the entire `36.8 MB` `synth_oversized.png` to disk before checking model registration.
5. **Upload Path Traversal & Cleanup (`backend`, Pass):** `POST /yolo/inspect` with `filename="../../etc/evil_test.png"` saved via UUID4 naming and removed temporary files in `finally`, leaving `uploads_new: []` and `results_new: []`.
6. **Backend-Down Resilience (`frontend` + `integration`, Mixed):** Stopping uvicorn produced clean Vite `502` responses and updated TopNav (`Offline`), Dashboard (`Backend API: Offline`), and Settings (`API Status: Offline`) after React Query retries — **however**, Dashboard kept showing green `Live` and `GPU Inference: Online`.

---

## 13. Browser Console Errors & Network Failures

- **Uncaught Exception on `/login` Empty Submit:**
  - Trigger: Clicking `Sign in` with empty Email and Password fields.
  - Console/PageError: `Uncaught (in promise) ZodError: [{"origin":"string","code":"invalid_format","format":"email",...,"path":["email"],"message":"Enter a valid work email"},{"origin":"string","code":"too_small","minimum":1,...,"path":["password"],"message":"Password is required"}]` inside `@hookform/resolvers/zod` (`^3.10.0`) with `zod ^4.4.3`.
  - Impact: Zero field validation errors rendered in the DOM (`empty_submit_errors: []`).
- **Silent `ZodError` on `/api/categories`:**
  - `useCategories()` ([use-system.ts#L25](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/hooks/use-system.ts#L25)) throws a `ZodError` when parsing `GET /api/categories` (status `200`, XHR), caught internally by React Query after retries (`use-system` never renders categories).
- **Vite CSS PostCSS Warning:** `@import must precede all other statements` logged in frontend dev console (`task-2956`).
- **Backend-Down Proxy Errors (Expected During Outage Test):** `[vite] http proxy error: /health` and `/categories` (`connect ECONNREFUSED 127.0.0.1:8000`).

---

## 14. Feature Readiness Classification

| Status | Feature / Area |
|---|---|
| **Works** | Vite dev server & `/api` proxy; client-side dev login/logout/session persistence; React Router redirects; Admin vs Operator role navigation + `/reports` RBAC guard; Command Palette (`Ctrl+K`) + palette `Toggle Theme`; mock History search/row selection; mock Reports JSON/CSV/Markdown exports; mock Analytics charts; mobile drawer (`390x844`); fail-closed `CLEAN_RESEARCH` enforcement; legacy YOLO blocking; UUID4 upload naming & temp cleanup; `/health` outage detection. |
| **Partially Works** | Dashboard (`Backend API` status works, KPIs/volume/defects/`GPU Inference`/`Live` pill are hardcoded mocks); `/inspect` upload dropzone (renders valid PNG/JPG/1800px previews, lacks client-side corrupt/type checks & multi-file support); Settings (saves preferences, breaks Light/Dark theme switch, shows `Healthy` when API is `fail_closed_unconfigured`); Responsive layouts (zero page-level horizontal overflow, but `/history` and `/reports` clip table columns / mobile search input). |
| **Does Not Work** | Dark-mode primary button text readability (white-on-white); empty login form validation (`ZodError` crash, no inline errors); `/categories` ingestion & UI category dropdowns (`ZodError` schema mismatch); out-of-the-box `/inspect` and `/yolo/inspect` requests; Settings `Theme` switcher; `/yolo/inspect` clean Phase 6C lookup; `/yolo/inspect` upload size cap; restrictive CORS origins. |
| **Not Implemented** | `/alerts`, `/product-lines`, `/cameras`, `/users` (`ShellPlaceholderPage` `"Coming in Phase 5"`); TopNav Notifications bell button (disabled); backend `/history`, `/reports`, `/analytics`, `/models/status` (`404`); backend authentication / JWT endpoints; UI YOLO bounding-box overlay for `yolo_detections`; frontend model/protocol selector. |
| **Could Not Be Tested** | Live end-to-end PatchCore inference, calibrated threshold pass/fail verdicts, GradCAM/anomaly heatmap slider in UI, and live YOLO11s defect detection in UI — all blocked by default `fail_closed_unconfigured` startup, `/categories` Zod mismatch, and missing Phase 6C entries in `phase6B_revision1/canonical_model_registry.json`. |

---

## 15. Consolidated Bugs & Severity Matrix

| ID | Severity | Category | Title & Location | Repro Summary & Expected vs Actual | Evidence |
|---|---|---|---|---|---|
| BUG-01 | **Critical** | `frontend` | Primary button text invisible in dark theme ([tokens.css#L34](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/styles/tokens.css#L34), [button.tsx#L11-L12](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/components/ui/button.tsx#L11-L12)) | `.dark` sets `--accent-industrial: #ffffff`, while `Button` default variant uses `bg-accent-industrial text-white`. **Expected:** high-contrast readable label. **Actual:** solid white rectangle (`Sign in`, `Run Inspection`, `Save Settings`, `Back to dashboard`). | [01](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/01_login_desktop_1366x768.png), [10](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/10_settings_light_saved_desktop.png), [12](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/12_operator_restricted_reports.png) |
| BUG-02 | **Critical** | `integration` | `/categories` Zod schema mismatch breaks all category selection ([schemas/api.ts#L40-L49](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/lib/schemas/api.ts#L40-L49), [use-system.ts#L25](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/hooks/use-system.ts#L25), [app.py#L166-L175](file:///C:/PROJECTS/Industrial-AI-QC/backend/app.py#L166-L175)) | Backend returns `{ clean_configured, model_id, ... }`; frontend expects `{ trained, threshold }`. **Expected:** populated product lines and enabled category select. **Actual:** `ZodError` thrown, `No categories`, `Active Models: 0`, `Run Inspection` stuck `disabled`. | [02](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/02_dashboard_desktop_1366x768.png), [03](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/03_inspect_initial_desktop_1366x768.png) |
| BUG-03 | **Critical** | `configuration` | Default backend startup fails closed with unconfigured clean bundles ([app.py#L64-L108](file:///C:/PROJECTS/Industrial-AI-QC/backend/app.py#L64-L108)) | Starting `uvicorn backend.app:app` without `INDUSTRIAL_QC_*` env vars leaves `pipeline = None`. **Expected:** documented/configured clean startup script or clear operator setup error. **Actual:** `HTTP 200` `fail_closed_unconfigured` on `/health` and `HTTP 403` on `/inspect`, while Settings displays `API Status: Healthy`. | [10](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/10_settings_light_saved_desktop.png) |
| BUG-04 | **Critical** | `integration` / `configuration` | Registered Phase 6C YOLO models missing from default registry ([yolo_api.py#L50-L59](file:///C:/PROJECTS/Industrial-AI-QC/backend/yolo_api.py#L50-L59)) | `yolo_api.py` queries `phase6B_revision1/canonical_model_registry.json` (23 legacy/COCO models, 0 eligible). **Expected:** clean Phase 6C models discoverable & selectable. **Actual:** `POST /yolo/inspect` fails with `403` (default) or `404` (`phase6c_rev1__yolo11s_proto_b__seed42__v1`). | `api_audit_results.json` |
| BUG-05 | **High** | `frontend` | Uncaught `ZodError` breaks Login field validation ([package.json#L13](file:///C:/PROJECTS/Industrial-AI-QC/frontend/package.json#L13), [package.json#L32](file:///C:/PROJECTS/Industrial-AI-QC/frontend/package.json#L32), [LoginPage.tsx](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/pages/login/LoginPage.tsx)) | `@hookform/resolvers ^3.10.0` + `zod ^4.4.3` throws unhandled promise rejection on empty submit (`_runSchema` -> `resolver`). **Expected:** inline `"Enter a valid work email"` & `"Password is required"`. **Actual:** zero UI errors, uncaught console exception. | `cdp_qa_results.json` |
| BUG-06 | **High** | `frontend` / `integration` | Dashboard, History, Reports, Analytics use static mocks & fake `Live`/`GPU Online` status ([DashboardPage.tsx#L13-L36](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/pages/dashboard/DashboardPage.tsx#L13-L36), [DashboardPage.tsx#L95](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/pages/dashboard/DashboardPage.tsx#L95)) | Mock hooks (`use-history.ts#L75`, `use-reports.ts#L87`, `use-analytics.ts#L107`) simulate delays while backend `/history`, `/reports`, `/analytics` return `404`. Even when backend is down, `GPU Inference` stays `Online` and `Live` badge stays green. | [20](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/20_backend_unavailable_dashboard.png) |
| BUG-07 | **High** | `frontend` | `/inspect` never displays `yolo_detections` bounding boxes ([InspectPage.tsx](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/pages/inspect/InspectPage.tsx)) | `yolo_detections` is ignored in UI rendering; no bounding-box overlay component exists. | Code + UI inspection |
| BUG-08 | **High** | `backend` | Missing backend authentication / authorization on all API endpoints ([app.py](file:///C:/PROJECTS/Industrial-AI-QC/backend/app.py), [dev-auth.ts](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/lib/dev-auth.ts)) | Client-side base64 `localStorage` auth only; FastAPI routes have no token/session verification. | `api_audit_results.json` |
| BUG-09 | **Medium** | `frontend` | Settings `Theme` dropdown saves state without applying theme ([SettingsPage.tsx#L34](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/pages/settings/SettingsPage.tsx#L34)) | Selecting `Light Theme` and clicking `Save Settings` updates `useSettingsStore` without calling `useThemeStore`/`applyThemeClass`. | [10](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/10_settings_light_saved_desktop.png) |
| BUG-10 | **Medium** | `frontend` | Broken image preview & no client-side validation for corrupt/empty/unsupported files ([InspectPage.tsx#L58-L62](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/pages/inspect/InspectPage.tsx#L58-L62)) | Corrupt PNG, 0-byte PNG, and `.txt` files render broken `<img>` (`naturalWidth: 0`) with zero error banner; single file only; `confidence ? ... : 'N/A'` at `#L230` hides `0`. | [05](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/05_inspect_corrupt_png_desktop.png) |
| BUG-11 | **Medium** | `frontend` | Table column clipping (`1366px`/`1280px`) and search `<Input>` clipping (`390x844`) on `/history` and `/reports` | Wide fixed tables clip rightmost columns (`CONFIDENCE`, `PROC. TIME`); at `390px` `/history` clips search `<Input>` outside card border. | [06](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/06_history_desktop_1366x768.png), [07](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/07_reports_desktop_1366x768.png), [15](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/15_history_laptop_1280x720.png), [19](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/19_history_mobile_390x844.png) |
| BUG-12 | **Medium** | `backend` | Missing upload size cap on `/yolo/inspect` ([yolo_api.py#L130-L133](file:///C:/PROJECTS/Industrial-AI-QC/backend/yolo_api.py#L130-L133)) | Streamed `36.8 MB` `synth_oversized.png` to temp disk before validation (`MAX_UPLOAD_BYTES` check in [app.py#L233](file:///C:/PROJECTS/Industrial-AI-QC/backend/app.py#L233) is omitted). | `api_audit_results.json` |
| BUG-13 | **Medium** | `backend` | Permissive CORS (`allow_origins=["*"]` + `allow_credentials=True`) ([app.py#L132-L138](file:///C:/PROJECTS/Industrial-AI-QC/backend/app.py#L132-L138)) | Reflects `https://untrusted.example.com` with `access-control-allow-credentials: true`. | `api_audit_results.json` |
| BUG-14 | **Medium** | `backend` | Host filesystem path disclosure in `/yolo/inspect` `404` ([yolo_api.py](file:///C:/PROJECTS/Industrial-AI-QC/backend/yolo_api.py)) | Error body exposes full host path `C:\PROJECTS\Industrial-AI-QC\experiments\...\canonical_model_registry.json`. | `api_audit_results.json` |
| BUG-15 | **Low** | `frontend` | PostCSS `@import` order warning & incomplete Phase 5 routes/bell button ([TopNav.tsx#L78-L82](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/components/layout/TopNav.tsx#L78-L82), [ShellPlaceholderPage.tsx](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/pages/ShellPlaceholderPage.tsx)) | Vite logs `@import must precede all other statements`; 4 sidebar pages render `"Coming in Phase 5"`; notification button permanently disabled. | `task-2956.log`, [09](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase7_revision5/manual_website_qa_screenshots/09_alerts_placeholder_desktop.png) |

---

## 16. Recommendations (Prioritized)

1. **P0 — Fix Dark-Mode Primary Button Contrast:** Set distinct `--accent-industrial` (or explicit dark text `text-zinc-950` / blue brand accent `#2563eb` with white text) in `.dark` inside [tokens.css](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/styles/tokens.css) and [button.tsx](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/components/ui/button.tsx).
2. **P0 — Align `/categories` Contract & Clean Startup Env:** Update `CategoryEntrySchema` in [schemas/api.ts](file:///C:/PROJECTS/Industrial-AI-QC/frontend/src/lib/schemas/api.ts) to accept both legacy/clean formats (`clean_configured`, `model_id`, `protocol`) or expose unified `ready` boolean, surface backend `detail` banners in `/inspect` & `Settings`, and provide a clean startup profile referencing approved Phase 6C PatchCore + YOLO bundle IDs (with clean Phase 6C entries registered in the API registry).
3. **P1 — Fix `zod` v4 + `@hookform/resolvers` Login Exception:** Align versions (`@hookform/resolvers` v5+ for Zod v4, or downgrade Zod to v3) so invalid submissions populate `formState.errors` cleanly without throwing uncaught rejections.
4. **P1 — Harden `/yolo/inspect` & CORS:** Apply `MAX_UPLOAD_BYTES` streaming guard to [yolo_api.py](file:///C:/PROJECTS/Industrial-AI-QC/backend/yolo_api.py), sanitize `404` registry error strings to remove local Windows paths, and replace `allow_origins=["*"]` with explicit allowed frontend origins.
5. **P1 — Wire Live Data & Bounding-Box Overlay:** Implement `/history`, `/reports`, `/analytics`, and real `cuda_available` / `pipeline_ready` telemetry; render `yolo_detections` boxes on `/inspect` alongside `HeatmapViewer`; and support clean backend authentication before production exposure.
6. **P2 — Fix Settings Theme Sync, Upload Validation & Responsive Tables:** Sync `SettingsPage` theme selection with `useThemeStore`, validate decoded image dimensions (`naturalWidth > 0`) on upload with clear error feedback, fix `confidence === 0` display (`confidence != null`), and add responsive mobile cards/horizontal padding on `/history` and `/reports`.
