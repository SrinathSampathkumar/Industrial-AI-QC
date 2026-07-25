# Industrial AI Quality Control Platform
## Frontend Product Requirements Document (PRD)

**Prepared for:** Frontend Engineering Team
**Scope:** Frontend product only — backend (FastAPI, PatchCore, YOLO, OpenCV) is complete and considered a stable contract
**Audience:** Factory Operators, Quality Engineers, Factory Supervisors, Factory Managers

---

## PART 1 — Product Vision

### What this software is

This is the operator-facing and management-facing surface for an AI-powered visual inspection system. The backend already does the hard work — it takes a product image, runs it through a YOLO object/defect detector and a PatchCore anomaly-detection model, and returns a structured verdict: defect type, confidence score, an anomaly heatmap, and a pass/fail classification. Today that intelligence lives behind a REST API that only a developer with Postman could use.

The frontend's job is to turn that raw AI output into something a shift supervisor with fifteen years on a factory floor — who has never used a machine learning tool in her life — can read in under three seconds and act on with confidence.

This is not a demo shell around an API. It is the system of record that a quality team will open every single working hour: to inspect a part, to explain to a plant manager why the defect rate spiked on Tuesday, to prove compliance to an auditor, and to decide whether a production line keeps running or stops.

### Why companies need it

Manufacturing quality failures are expensive in a very specific way — they are invisible until they are catastrophic. A defect that isn't caught at the point of inspection becomes a warranty claim, a recall, a lost contract, or a safety incident three steps down the supply chain. Traditional QC is either fully manual (slow, inconsistent, dependent on individual inspector fatigue) or locked inside six- and seven-figure proprietary machine-vision systems from vendors like Cognex or Keyence that require specialist operators and long integration cycles.

An AI inspection platform sits in between: it gives a plant the consistency and speed of automated inspection without the cost or rigidity of legacy machine vision, and — critically — it makes the AI's reasoning visible (via the heatmap and confidence score) rather than being a black box a factory has to trust blindly.

### Business value

- **Reduced defect leakage** — catching issues at the inspection station instead of downstream, where the cost of a defect multiplies at every stage it travels.
- **Auditable quality trail** — every inspection is logged, timestamped, and reportable, which matters for ISO 9001 and customer quality audits.
- **Lower total cost of ownership** than legacy machine-vision hardware, since the intelligence is software-defined and retrainable per product line.
- **Faster root-cause response** — a supervisor can see a defect-rate spike the same hour it starts, not in next month's report.

### User value by role

| Role | What they need from this product |
|---|---|
| **Factory Operator** | A dead-simple screen: put the part in front of the camera or upload the image, get a clear pass/fail, know immediately what to do next. Zero interpretation required. |
| **Quality Engineer** | Access to the *why* — heatmaps, confidence scores, defect-type breakdowns — to validate the AI's calls, tune thresholds, and investigate edge cases. |
| **Factory Supervisor** | Real-time visibility across a shift or a line: current pass rate, active alerts, which stations need attention right now. |
| **Factory Manager** | Trend-level analytics, historical reporting, and exportable evidence for stakeholders — the view that answers "are we improving month over month." |

---

## PART 2 — Complete User Journey

The platform is role-aware from the first screen. What differs between roles is not the navigation *shell* but which destinations and actions are visible.

```
Login
  ↓
Role-Aware Dashboard
  ↓
Select / Confirm Product Line
  ↓
Upload Image  ──or──  Live Camera Capture
  ↓
Run Inspection (loading state, real-time status)
  ↓
Prediction Result (pass / fail, defect type, confidence)
  ↓
Heatmap & Evidence View (PatchCore overlay, YOLO bounding boxes)
  ↓
Accept Result  ──or──  Flag for Review
  ↓
Report Generated (Markdown / JSON / CSV, auto-attached to history)
  ↓
Inspection History (searchable, filterable log)
  ↓
Analytics (trends, defect breakdowns, line comparisons)
  ↓
Settings (thresholds, users, product lines, notifications)
```

**Step-by-step intent:**

1. **Login** — Authenticates the user and immediately resolves their role, their assigned line(s)/station(s), and their permission set. This determines everything downstream.
2. **Dashboard** — Not a generic landing page. An Operator sees "Start Inspection" as the dominant action. A Manager sees today's pass rate and open alerts front and center.
3. **Select Product Line** — Because the backend model routing depends on product/category, the user confirms what's being inspected before running AI on it. Wrong category = wrong model = wrong answer, so this step is deliberately explicit, not assumed.
4. **Upload / Capture** — Two parallel paths for the same intent: drag-and-drop an image (common for QE spot-checks) or trigger a live camera capture (common on the floor). Both funnel into the same inspection call.
5. **Run Inspection** — The system is transparent about what it's doing while the backend processes: "Analyzing surface... Running anomaly detection... Cross-checking defect classifier..." A silent 2–4 second wait reads as broken; a narrated wait reads as working.
6. **Prediction** — The single most important screen in the product. Pass/fail must be legible from across a room (large, color-coded, unambiguous), with detail available on demand, not forced.
7. **Heatmap & Evidence** — For anyone who needs to trust the pass/fail (QE, auditor, someone contesting a fail), this is where the AI shows its work — PatchCore's anomaly heatmap overlaid on the source image, YOLO's bounding boxes, and the raw confidence number.
8. **Accept or Flag** — A human always has the final word. Accepting closes the loop; flagging routes it into a review queue for a Quality Engineer, which matters both operationally and for building trust in the AI over time.
9. **Report** — Auto-generated the moment an inspection resolves. No one should ever have to manually compile a quality report from scratch.
10. **History** — Every inspection ever run, searchable by product, station, operator, date range, and result. This is the audit trail.
11. **Analytics** — Zooms out from individual inspections to patterns: defect-rate trends, which product lines are struggling, which defect types are most common this month.
12. **Settings** — Where thresholds, users, product/category configuration, and notification rules live — mostly Manager/Admin territory.

---

## PART 3 — Information Architecture

### Sidebar (primary navigation, persistent, collapsible)

- **Dashboard** — home, role-specific
- **Inspect** — the core action: upload / live capture / run
- **History** — searchable inspection log
- **Reports** — generated report archive (Markdown / JSON / CSV exports)
- **Analytics** — trends and charts (hidden or de-emphasized for Operator role)
- **Alerts** — active and past alerts, review queue for flagged inspections
- **Product Lines** — category/product configuration (Quality Engineer, Manager, Admin)
- **Cameras / Stations** — device and station management (Manager, Admin)
- **Users** — team and role management (Manager, Admin only)
- **Settings** — thresholds, notification rules, account, appearance

### Top navigation bar (persistent, always visible)

- Global search (jump to an inspection ID, product, or report)
- Current product line / station selector (context switcher)
- Notification bell with unread count
- Profile menu

### Breadcrumbs

Used on every page two levels deep or more, e.g. `Dashboard / History / Inspection #4821`. Breadcrumbs are clickable at every level — this matters most for Quality Engineers who move between an inspection, its report, and the history list constantly.

### Notifications panel (slide-over from the bell icon)

Categorized into three types, each visually distinct:
- **Critical** — defect-rate threshold breached, camera offline, model unavailable
- **Review needed** — an inspection was flagged and is awaiting a Quality Engineer
- **Informational** — batch inspection complete, scheduled report ready

### Profile menu (top-right avatar)

- Name, role badge, assigned line/station
- Appearance (light / dark)
- Notification preferences
- Log out

### Settings (its own section, tabbed)

- **General** — company/plant name, timezone, units
- **Thresholds** — confidence and anomaly-score thresholds, per product line
- **Product Lines** — add/edit/deactivate categories, assign baseline images
- **Users & Roles** — invite, deactivate, change role
- **Cameras / Stations** — register devices, assign to lines
- **Notifications** — who gets alerted for what, and how (in-app, email)
- **API & Integrations** — read-only reference to backend endpoints, for technical admins only

---

## PART 4 — Page-by-Page Design

### 1. Login

**Purpose:** Authenticate and route into the correct role experience.
**Layout:** Centered card on a quiet industrial background (not a stock photo of a factory — a subtle abstract pattern derived from circuit/blueprint linework, per the Design System). Company logo, email/password fields, "Remember this device," forgot-password link.
**Components:** Input fields with inline validation, primary button with loading spinner state, error banner for failed auth (specific: "Incorrect email or password" — never vague).
**States:** Default, validating, error, redirecting-after-success.
**Responsive:** Full-viewport card on mobile, no side imagery.

### 2. Dashboard (role-aware)

**Purpose:** Answer "what do I need to know or do right now" for whoever is logged in.

**Operator layout:** One dominant "Start Inspection" call-to-action above the fold. Below it: today's count (inspected / passed / failed) as three plain stat cards. No charts — an operator on a moving line doesn't need a trend line, they need the next action.

**Quality Engineer layout:** Stat cards (pass rate, flagged-for-review count, active anomaly categories) + a review queue widget showing the oldest unreviewed flagged inspections + a mini defect-type breakdown chart.

**Supervisor layout:** Live station grid — one card per camera/station showing current status (idle / inspecting / alert), last result, and a shift-level pass rate. Alerts feed pinned to the right.

**Manager layout:** Trend charts (pass rate over time, by line), cost-avoidance estimate, cross-line comparison table, and a "generate executive report" shortcut.

**Components across all variants:** Stat cards, sparkline mini-charts, status badges, an activity feed, empty states for "no inspections yet today."

**Loading state:** Skeleton cards matching final layout shape (never a generic spinner over a blank page).

### 3. Inspect (core workflow page)

**Purpose:** Run a single inspection, start to finish.
**Layout:** Two-path selector at the top — "Upload Image" / "Live Camera" — then a large central drop zone or camera preview. Product line selector is locked to the top of this page, always visible, never assumed.
**Components:**
- Drag-and-drop zone with file-type/size validation feedback
- Live camera preview with a capture shutter button
- Product line dropdown (searchable if the list is long)
- "Run Inspection" primary button, disabled until an image and product line are both set
**States:**
- Empty (no image yet) — clear instructional copy, not just a dashed box
- Image staged, ready to run
- Running — narrated progress (see User Journey step 5)
- Error — camera permission denied, upload failed, backend timeout, each with a specific recovery action
**Responsive:** Camera capture becomes the default path on tablet/mobile (factory floor devices are rarely desktops).

### 4. Prediction Result

**Purpose:** Deliver the verdict, unambiguously, first.
**Layout:** Full-width result banner — green with a check for Pass, red/amber with an alert glyph for Fail — large enough to read from a few feet away. Below the banner: defect type (if any), confidence score as both a number and a simple bar, and two actions — "View Evidence" and "Accept" / "Flag for Review."
**Components:** Result banner, confidence meter, defect-type tag, action buttons.
**States:** Pass, Fail, Uncertain (confidence below threshold — a distinct third state, not forced into pass or fail), Model unavailable (graceful fallback if a category has no trained model yet).

### 5. Heatmap & Evidence View

**Purpose:** Show the AI's reasoning.
**Layout:** Side-by-side (or toggled, on smaller screens) original image and PatchCore heatmap overlay, with YOLO bounding boxes drawn on the original. An opacity slider lets the user blend the heatmap in and out. Raw metrics listed alongside: anomaly score, detection confidence, model version used, inference time.
**Components:** Image comparison viewer, opacity slider, metrics list, download-evidence button.
**States:** Loading (heatmap can take a moment after prediction returns), no-heatmap-available fallback (some categories may not support it yet).

### 6. Reports

**Purpose:** Archive and retrieve generated reports.
**Layout:** Filterable table — date range, product line, format (Markdown / JSON / CSV), station.
**Components:** Data table with sort/filter, format icon badges, bulk-export selector, preview drawer (opens a report without leaving the page).
**States:** Empty (no reports yet, with a shortcut to run an inspection), loading skeleton rows, export-in-progress toast.

### 7. History

**Purpose:** The full, searchable audit log of every inspection.
**Layout:** Data table as the primary surface — columns for timestamp, product line, station, operator, result, confidence, defect type. Filters in a collapsible side panel (date range, result, product, station, operator). Row click opens the full inspection detail (same layout as Prediction + Evidence, read-only).
**Components:** Virtualized table (this log will grow into the tens of thousands of rows), filter panel, saved-filter chips, CSV export.
**States:** Empty, filtered-empty ("no inspections match these filters" with a clear-filters action), loading.

### 8. Analytics

**Purpose:** Pattern-level insight for Quality Engineers and Managers.
**Layout:** Grid of chart cards — pass-rate trend line, defect-type distribution (bar or donut), line-to-line comparison, busiest inspection hours (heatmap calendar), average confidence trend. Global date-range control at the top affects every chart on the page.
**Components:** Recharts line/bar/donut charts, date range picker, chart-level export (PNG/CSV per chart).
**States:** Loading skeletons matching chart shapes, no-data state per chart (not one blanket empty page).

### 9. Alerts / Review Queue

**Purpose:** Surface what needs human attention.
**Layout:** Two tabs — "Active Alerts" (threshold breaches, offline cameras) and "Flagged for Review" (inspections a user marked uncertain). Each item expands into the relevant detail view inline.
**Components:** Alert cards with severity color, resolve/dismiss actions, assign-to-user control on flagged items.
**States:** Empty ("no active alerts" is a good thing — say so plainly, don't just show a blank list).

### 10. Product Lines / Categories

**Purpose:** Configure what the AI is inspecting.
**Layout:** Card grid, one per product category, showing trained/untrained status, baseline image count, last-updated date. "Add Product Line" opens a guided setup flow (name → upload baseline "good" images → confirm).
**Components:** Status badges, setup wizard (multi-step form with Zod validation), image upload grid with thumbnails.

### 11. Cameras / Stations

**Purpose:** Manage physical inspection points.
**Layout:** Table or card grid — station name, assigned product line, connection status, last successful inspection.
**Components:** Status indicator (live ping), add/edit station dialog, test-connection action.

### 12. Users & Roles

**Purpose:** Team management, Manager/Admin only.
**Layout:** Table — name, email, role, assigned line, last active. Invite-user dialog with role selector.
**Components:** Role badge, invite dialog, deactivate confirmation dialog (destructive actions always confirm).

### 13. Settings

**Purpose:** Thresholds, notification rules, appearance, account.
**Layout:** Tabbed layout as described in Information Architecture.
**Components:** Threshold sliders with live preview of impact, toggle switches, form sections with clear save/discard state (never auto-save silently on a page with this much operational consequence).

### Shared patterns across all pages

- **Empty states** always explain *why* it's empty and offer the one relevant next action — never a bare "No data."
- **Loading states** are always skeletons shaped like the real content, never a centered spinner on a blank canvas.
- **Error states** name what happened and what to do about it, in the product's voice — "Couldn't reach the inspection service. Retry, or check your connection." — never a raw stack trace or generic "Something went wrong."
- **Dialogs** are used only for focused, single decisions (confirm delete, invite user) — never for browsing content, which belongs on its own page or a slide-over.
- **Responsive behavior** — the Inspect and Prediction flows are designed mobile/tablet-first, since that's where Operators actually stand; Analytics and Settings are desktop-first, since that's where Managers and Admins actually sit.

---

## PART 5 — Design System

### Direction

Enterprise industrial software, not a startup dashboard template. The reference points are Siemens Xcelerator, Bosch's IoT Suite, and Azure/AWS console density — calm, data-dense, low-chroma, with color reserved almost entirely for status meaning (pass/fail/warning), not decoration. Deliberately avoiding the generic "AI product" look — no warm cream backgrounds, no purple-to-blue gradients, no oversized rounded cards. This should feel like it was built by people who also build SCADA and MES software.

### Typography

- **UI / body face:** **IBM Plex Sans** — has genuine industrial and engineering pedigree (designed for IBM's own enterprise tools), reads clearly at small sizes in dense tables.
- **Data / numeric face:** **IBM Plex Mono** for confidence scores, IDs, timestamps, and anything tabular — tabular figures matter enormously in a data table with thousands of rows.
- **Display face (page titles, dashboard headline numbers):** **IBM Plex Sans**, Medium/Semibold weight — deliberately *not* a separate decorative display font. Restraint is the point here; this product should never feel like it's trying to be exciting.

### Color palette

A cool, low-saturation industrial base with status colors doing all the emotional work:

| Token | Hex | Use |
|---|---|---|
| `--surface-base` | `#F4F5F7` (light) / `#14171C` (dark) | Page background |
| `--surface-card` | `#FFFFFF` (light) / `#1B1F26` (dark) | Cards, panels |
| `--ink-primary` | `#171A21` (light) / `#E7E9EE` (dark) | Primary text |
| `--ink-secondary` | `#5B616E` (light) / `#9BA1AE` (dark) | Secondary text |
| `--line-border` | `#DDE1E7` (light) / `#2A2F38` (dark) | Borders, dividers |
| `--accent-industrial` | `#0F62A8` | Primary actions, active states — a steel/signal blue, not a generic SaaS blue-purple |
| `--status-pass` | `#1C7C46` | Pass verdicts, healthy trends |
| `--status-fail` | `#B3261E` | Fail verdicts, critical alerts |
| `--status-warning` | `#B7791B` | Uncertain results, threshold-near warnings |

Dark mode is a first-class target, not an inverted afterthought — factory floor monitors and control rooms are frequently kept dark to reduce glare.

### Spacing & grid

4px base unit, scaling 4 / 8 / 12 / 16 / 24 / 32 / 48 / 64. A 12-column responsive grid for desktop, collapsing to 4 columns on tablet and single-column on mobile. Consistent 24px card padding, 16px gap between grid items.

### Border radius

Small and consistent: 6px on cards and inputs, 4px on buttons and badges. Nothing above 8px anywhere — the generic "AI startup" look leans on large radii (16–24px); this product deliberately does not.

### Icons

**Lucide** icon set — clean, consistent stroke width, wide enough coverage for industrial concepts (camera, gauge, alert-triangle, clipboard-check) without needing custom icons for the core flows.

### Shadows

Minimal and functional only — a single soft shadow token for elevated surfaces (dropdowns, dialogs, the notification panel), never used decoratively on static cards. Flat design with borders is preferred over shadow-heavy cards, consistent with the Siemens/Bosch reference point.

### Accessibility

WCAG 2.1 AA minimum across both themes — verified contrast ratios for all text/background pairs, visible focus rings on every interactive element (not just default browser outline removed with nothing replacing it), full keyboard navigation through every flow including the Inspect → Prediction → Evidence sequence, and status conveyed by icon + text + color together, never color alone (critical given colorblind operators may be on the floor).

### Component library

**shadcn/ui** as the base — it is unstyled-by-default Radix primitives, which means it inherits this design system's tokens directly rather than fighting an opinionated pre-built theme (unlike, say, Material UI or Ant Design, which both carry their own strong visual identity that would undermine the industrial, non-templated direction here).

---

## PART 6 — Frontend Architecture

| Technology | Why it's the right choice here |
|---|---|
| **React** | Backend team already expects a React frontend; component model fits a page-heavy, data-dense product with a lot of shared UI (tables, cards, status badges) reused across pages. |
| **Vite** | Fast dev server and build times matter for a team iterating quickly across 10+ pages; far lighter than a full Next.js setup this product doesn't need (no SSR requirement — this is an authenticated internal tool, not a public marketing site). |
| **TypeScript** | The backend returns structured, non-trivial JSON (confidence scores, heatmap metadata, defect classifications) — typed contracts between frontend and API prevent an entire class of "field renamed, dashboard silently breaks" bugs that are expensive to catch in a QA context this operationally sensitive. |
| **TailwindCSS** | Enforces the spacing/color token system directly in markup, keeps the industrial design system consistent across a large page count without a sprawling separate CSS architecture. |
| **shadcn/ui** | As discussed in Part 5 — unstyled primitives on top of Radix, fully themeable to the industrial token system, accessible by default (Radix handles focus management and ARIA out of the box, which matters for the accessibility bar this product needs). |
| **React Router** | Standard, well-understood routing for a multi-page authenticated app with role-based route guards. |
| **Axios** | Interceptor support for attaching auth tokens and handling 401s globally is cleaner than raw fetch, and matters a lot once JWT auth is wired in. |
| **TanStack Query** | This product lives and dies on API data — inspection results, history tables, live station status. TanStack Query gives caching, background refetch, retry-on-failure, and loading/error state management for free, instead of hand-rolled `useEffect` data fetching repeated across a dozen pages. |
| **React Hook Form** | The Inspect flow, Settings, Product Line setup, and User invite forms all need performant, validated forms — RHF avoids unnecessary re-renders on forms with many fields (like the threshold settings page). |
| **Zod** | Pairs with React Hook Form for runtime-validated schemas, and can validate the *shape* of API responses too — an extra safety net given how consequential a malformed inspection result would be. |
| **Recharts** | Covers every chart type Analytics needs (line, bar, donut, calendar heatmap via composition) with a React-native API, avoiding a heavier charting library this product doesn't need. |
| **Framer Motion** | Used sparingly and deliberately — the Prediction result reveal, the heatmap overlay fade-in, a subtle page-transition. Per the design system's restraint principle, motion is orchestrated in a few meaningful moments, not scattered across every hover state. |
| **State management** | **Zustand** for lightweight global state (current user/role, active product line context, theme) — TanStack Query already owns all server state, so a heavier state library like Redux would be solving a problem this product doesn't have. |

### Folder structure

```
src/
  app/                    # Route definitions, role-guarded layouts
  pages/
    dashboard/
    inspect/
    history/
    reports/
    analytics/
    alerts/
    product-lines/
    cameras/
    users/
    settings/
    login/
  components/
    ui/                   # shadcn primitives (button, card, dialog, table...)
    layout/               # Sidebar, TopNav, Breadcrumbs, NotificationPanel
    inspection/           # ResultBanner, HeatmapViewer, ConfidenceMeter
    charts/                # Recharts wrapper components
    data-table/            # Shared table primitive used by History, Reports, Users
  hooks/
    use-inspections.ts     # TanStack Query hooks per API domain
    use-auth.ts
    use-product-lines.ts
  lib/
    api-client.ts          # Axios instance + interceptors
    schemas/               # Zod schemas mirroring backend response shapes
    utils.ts
  store/
    session-store.ts       # Zustand: user, role, active line
    theme-store.ts
  styles/
    tokens.css              # Design system CSS variables (Part 5)
```

---

## PART 7 — API Integration Plan

The backend is treated as a fixed contract. This section maps frontend pages to the existing backend capabilities and defines how the frontend consumes them responsibly.

| Page | Backend capability used | Notes |
|---|---|---|
| Inspect | Image Upload → AI Inspection | Multipart upload; on success, response includes YOLO prediction, confidence score, and a reference the frontend uses to fetch the PatchCore heatmap. |
| Prediction Result | Inspection Result | Rendered directly from the inspection response — no extra call needed if the backend returns the full payload in one round trip. |
| Heatmap & Evidence | PatchCore Heatmap | Fetched as a follow-up call keyed by inspection ID, loaded lazily (only when the user opens the Evidence view, not preloaded on the Prediction screen) to keep the initial result fast. |
| Reports | Markdown / JSON / CSV Reports | Report generation is treated as backend-owned; frontend requests the format and displays/downloads what comes back rather than assembling reports client-side. |
| History | Inspection Result (list/query) | Paginated or cursor-based fetching for the virtualized table; filters are sent as query parameters, not filtered client-side, since this log will outgrow client-side filtering quickly. |
| Analytics | Aggregated Inspection Result data | Charts request pre-aggregated or filterable summary data rather than pulling full history client-side and computing stats in the browser. |

### Request flow

Every mutating action (run inspection, accept/flag, save settings) follows the same shape: optimistic UI feedback where safe (e.g., button enters a loading state immediately) → request fires via the shared Axios client → TanStack Query mutation handles success/error → cache for related queries (e.g., History list, Dashboard stats) is invalidated so the UI reflects the change without a manual refresh.

### Loading

Every data-fetching hook exposes `isLoading` / `isFetching` distinctly — `isLoading` drives full skeleton states (first load), `isFetching` drives a subtle inline indicator (background refresh), so a returning user never sees a jarring full-page skeleton for data that's simply revalidating.

### Retry

TanStack Query's retry is configured conservatively for read requests (up to 2 automatic retries with backoff for transient network failures) and disabled for mutating requests like "Run Inspection" — a failed inspection should surface clearly and let the human decide to retry, rather than silently re-running an AI model against a physical part.

### Error handling

A shared Axios response interceptor normalizes backend errors into a consistent shape the UI can render predictably. Errors are categorized: network/timeout (retry available), validation (specific field-level messages, e.g., unsupported image format), and server error (generic but honest, with a support reference ID from the backend's request logging).

### Caching

TanStack Query caches read data with sensible per-domain stale times — Dashboard stats and Alerts refresh frequently (short stale time, background polling), Product Line and User lists are cached longer since they change rarely. History and Analytics queries are keyed by their full filter/date-range state so switching filters and switching back doesn't force a redundant refetch.

### Authentication readiness

The Axios client is built from day one with a request interceptor that attaches a bearer token from the session store, and a response interceptor that catches 401s and redirects to Login — even before the backend's auth endpoints are finalized, so wiring in real authentication later is a configuration change, not a rearchitecture.

---

## PART 8 — Component Hierarchy

```
App
 └─ AuthGate (role resolution, route guarding)
     └─ AppShell
         ├─ Sidebar
         │    ├─ NavSection (role-filtered nav items)
         │    └─ CollapseToggle
         ├─ TopNav
         │    ├─ GlobalSearch
         │    ├─ ProductLineSwitcher
         │    ├─ NotificationBell → NotificationPanel
         │    └─ ProfileMenu
         ├─ Breadcrumbs
         └─ PageOutlet (React Router)
              ├─ DashboardPage
              │    ├─ StatCard (× n)
              │    ├─ StationStatusGrid (Supervisor)
              │    ├─ ReviewQueueWidget (Quality Engineer)
              │    ├─ TrendChartCard (Manager)
              │    └─ ActivityFeed
              ├─ InspectPage
              │    ├─ ProductLineSelector
              │    ├─ UploadDropzone  |  LiveCameraCapture
              │    ├─ InspectionRunButton
              │    └─ InspectionProgressIndicator
              ├─ PredictionResultPage
              │    ├─ ResultBanner
              │    ├─ ConfidenceMeter
              │    ├─ DefectTypeTag
              │    └─ ResultActions (Accept / Flag)
              ├─ HeatmapEvidencePage
              │    ├─ ImageCompareViewer
              │    ├─ OpacitySlider
              │    └─ MetricsList
              ├─ HistoryPage
              │    ├─ FilterPanel
              │    └─ DataTable (virtualized)
              │         └─ InspectionRow → InspectionDetailDrawer
              ├─ ReportsPage
              │    ├─ DataTable
              │    └─ ReportPreviewDrawer
              ├─ AnalyticsPage
              │    ├─ DateRangeControl
              │    └─ ChartCard (× n, wraps Recharts components)
              ├─ AlertsPage
              │    ├─ AlertList
              │    └─ ReviewQueueList
              ├─ ProductLinesPage
              │    ├─ ProductLineCard (× n)
              │    └─ AddProductLineWizard
              ├─ CamerasPage
              │    ├─ StationTable
              │    └─ AddStationDialog
              ├─ UsersPage
              │    ├─ UserTable
              │    └─ InviteUserDialog
              └─ SettingsPage
                   └─ SettingsTabs
                        ├─ GeneralTab
                        ├─ ThresholdsTab
                        ├─ NotificationsTab
                        └─ ApiReferenceTab
```

Shared low-level primitives (`Button`, `Card`, `Badge`, `Dialog`, `Table`, `Tabs`, `Toast`) live in `components/ui/` as the shadcn base layer, consumed throughout the tree above.

---

## PART 9 — Professional UI Improvements

- **Micro-animations** — a brief scale/fade on the Prediction result banner as it resolves (Framer Motion), so a pass/fail doesn't just snap into existence; a smooth cross-fade when the heatmap opacity slider moves.
- **Hover effects** — table rows lift with a subtle background shift on hover (not a shadow), buttons darken by one shade — nothing bouncy or playful, consistent with the industrial tone.
- **Loading skeletons** — shape-matched to final content everywhere (stat cards, table rows, chart areas) rather than generic spinners, so the layout doesn't jump when data arrives.
- **Success messages** — toast confirmations for save actions ("Threshold updated," "Report exported") using active-voice, consistent verb-to-outcome pairing (a button labeled "Save changes" produces a toast that says "Changes saved," never a mismatched phrase).
- **Notifications** — real-time-feeling via TanStack Query polling on the Alerts endpoint (or a websocket upgrade later), with severity-coded styling and a clear read/unread state.
- **Keyboard shortcuts** — `/` focuses global search, `G then D` jumps to Dashboard, `G then I` jumps to Inspect, `Esc` closes any open drawer/dialog — documented in a shortcuts panel accessible from the Profile menu.
- **Accessibility** — every icon-only button has an accessible label, every status uses icon + text + color together, full tab-order sanity across the Inspect → Result → Evidence flow, and a "reduced motion" media-query fallback that disables the Framer Motion transitions for users who need it.
- **Performance** — route-based code splitting so Analytics' chart libraries don't bloat the initial Inspect-page bundle (the page an Operator hits most), virtualized rendering for the History table, and memoized chart components on Analytics so switching date ranges doesn't re-render the entire page.

---

## PART 10 — Implementation Roadmap

### Phase 1 — Foundation
Design tokens (Part 5) implemented as CSS variables and Tailwind config; shadcn/ui installed and themed; AppShell built (Sidebar, TopNav, Breadcrumbs, routing skeleton); Auth flow (Login page, session store, Axios interceptors, route guarding) wired against the backend's auth contract. *Deliverable: a logged-in user can navigate an empty but fully-styled, role-aware shell.*

### Phase 2 — Dashboard
Role-specific Dashboard variants (Operator, Quality Engineer, Supervisor, Manager); StatCard, ActivityFeed, and StationStatusGrid components; TanStack Query hooks for dashboard summary data. *Deliverable: every role has a meaningful, data-connected home screen.*

### Phase 3 — Inspection
Inspect page (upload + live capture paths), Product Line selector, inspection-run flow with progress states, Prediction Result page, Heatmap & Evidence page. This is the core loop and the highest-priority phase after foundation. *Deliverable: a full inspection can be run start to finish against the real backend.*

### Phase 4 — Reports & History
Reports page with format-aware preview and export; History page with the virtualized data table, filter panel, and detail drawer. *Deliverable: every past inspection is retrievable, reportable, and auditable.*

### Phase 5 — Analytics & Alerts
Analytics page with the full chart set and date-range control; Alerts page with active-alerts and review-queue tabs; Product Lines, Cameras, and Users management pages (admin-facing configuration surfaces). *Deliverable: the platform supports ongoing operational management, not just individual inspections.*

### Phase 6 — Polish
Motion pass (Part 9 micro-animations), full accessibility audit (contrast, keyboard nav, screen-reader labeling), performance pass (bundle analysis, code-splitting verification, table virtualization tuning), empty/loading/error state audit across every page for consistency and tone, dark mode QA across the full product. *Deliverable: production-ready, enterprise-grade polish across the entire platform.*

Each phase above is independently demoable and shippable — Phase 3 alone, once complete, is already a usable product for an Operator role even before Analytics or User Management exist.

---

*End of document.*
