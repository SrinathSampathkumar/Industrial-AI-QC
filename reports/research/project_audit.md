# Project audit — Industrial-AI-QC

**Audit date:** 25 November 2026  
**Scope:** read-only audit of source, configuration, experiments, datasets, model artifacts, documentation, Git state, and existing tests. No source, model, dataset, or experiment was modified.

## Executive finding

The repository is a capable **prototype of category-routed industrial inspection**, not yet a research-grade hybrid system. Its strongest verified component is a 73-class supervised YOLO11s V2 experiment. Its most serious scientific issue is that the persisted PatchCore decision thresholds and score scalers were fitted on scores from the MVTec **test** images, so the reported PatchCore F1/accuracy values are test-tuned and cannot be treated as independent generalisation estimates.

The V2 YOLO checkpoint is present and must remain the protected supervised baseline. The deployed hybrid path does **not** use V2; it uses a separate 73-class `best_masks_v1.pt` checkpoint. The YOLO-only API uses yet another `msme_defect_detection-3` checkpoint. This model-selection fragmentation must be eliminated before any comparative claim.

## A. Existing architecture

```text
React/Vite frontend  ── /api proxy ──> FastAPI backend/app.py
                                         |
                                         v
                         HybridInspectionPipeline
                           | PatchCore, category-specific, 256x256
                           | PASS => return immediately
                           v
                     only if anomaly: YOLO 73-class detector
                           |
                   category-prefix filter + report/heatmap
```

| Layer | Observed implementation | Status |
|---|---|---|
| Frontend | React 19, Vite 8, TypeScript, React Query, Zustand | Manual inspection view is wired to `/health`, `/categories`, and `/inspect`; dashboard, history, analytics, and reports use mock data. |
| Primary backend | `backend/app.py`, FastAPI lifespan, `/health`, `/categories`, `/inspect` | Primary documented entrypoint. Upload extension/size checks and UUID filenames are present. |
| Legacy backend | `backend/app_patchcore.py` | A second `/inspect` contract, no size/extension/category validation, and no upload cleanup. Not marked/decommissioned in code. |
| Anomaly detection | Anomalib PatchCore, one checkpoint per MVTec category, model registry cache | 15 MVTec categories are trained according to the registry. Caller supplies category. |
| Known-defect detection | Ultralytics YOLO, 73 class names in `category__defect` form | Several incompatible checkpoints/datasets coexist. |
| Hybrid decision | PatchCore gates YOLO | A normal PatchCore decision returns PASS without running YOLO; hence YOLO cannot rescue a known defect missed by PatchCore. |
| Explainability | PatchCore colour heatmap; an activation-average "GradCAM/EigenCAM-style" webcam overlay | Useful operator visualisations, but no fidelity evaluation and the webcam map is not class-conditional Grad-CAM. |
| Reporting | JSON result and Markdown report per inspection | Files are written locally; no database, retention policy, audit identity, or retrieval API. |
| Training/evaluation | YOLO, PatchCore, data conversion, benchmarking scripts | Useful scripts exist, but protocol and artifact registry are not unified. |

### API endpoints actually present

| Entrypoint | Endpoints | Notes |
|---|---|---|
| `backend.app:app` | `GET /health`, `GET /categories`, `POST /inspect` | Used by frontend. Loads hybrid pipeline at service startup. |
| `backend.app_patchcore:app` | `GET /`, `GET /models/status`, `POST /inspect`, `GET/POST /yolo/*` | Separate legacy API; not equivalent to primary app. |
| `backend.yolo_api` router | `GET /yolo/models`, `POST /yolo/inspect` | Included only by legacy app, despite primary README listing it. |

## B. Verified model and experiment artifacts

### Protected YOLO baseline

`runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/weights/best.pt` exists (19,283,475 bytes) and loads with **73 classes**. Its `comparison_report.json` records a direct validation run:

| Metric | Stored V2 validation result |
|---|---:|
| Precision | 0.7075 |
| Recall | 0.7372 |
| F1 (harmonic P/R) | 0.7221 |
| mAP50 | 0.7619 |
| mAP50-95 | 0.4517 |

Those values match the historical numbers to rounding. The `results.csv` maximum mAP50-95 row is epoch 145 (P 0.7093, R 0.7372, mAP50 0.7635, mAP50-95 0.4522); saved comparison metrics are from a subsequent validation invocation. Both should be retained as **artifact-derived historical baseline metrics**, not re-advertised as a production-system score.

Other preserved experiment artifacts:

| Experiment | Stored normal-validation values | Interpretation |
|---|---|---|
| YOLO11n | mAP50 0.6027, mAP50-95 0.3953 | Earlier supervised baseline. |
| YOLO11s V3 balanced | mAP50 0.7417, mAP50-95 0.4845 | Better localization metric, lower mAP50 than V2. |
| YOLO11s V3 960 | mAP50 0.7380, mAP50-95 0.4639 | More pixels did not improve mAP50. |
| YOLO11s V4 targeted | mAP50 0.7614, mAP50-95 0.4845 | Duplicated targeted samples did not deliver the intended rare-class recovery. |

`models/checkpoints/best_masks_v1.pt` also exists and has 73 classes, but its training result is **not V2**. The hybrid pipeline loads it by default. `configs/yolo_models.yaml` instead points the YOLO-only router to `runs/detect/runs/msme_defect_detection-3/weights/best.pt`. These three model identities are currently conflated in documentation.

### PatchCore artifacts and leakage finding

The registry detects 15 trained MVTec categories. `toothbrush_backup_k5` is listed as a category directory but has no checkpoint under the registry's expected path, so it is an inventory artefact rather than a usable category.

`reports/raw_predictions.csv` contains **1,725** labelled observations. Its per-category row counts exactly equal the raw MVTec `test` image counts in `reports/dataset/categories_summary.csv` (e.g., cable 150, screw 160, zipper 151). `scripts/training/optimize_thresholds.py` selects the F1-maximising threshold over this file; `generate_scalers.py` fits each MinMaxScaler on the same file. `benchmark_patchcore.py` then applies these saved thresholds to the same score snapshot. Consequently:

- `reports/benchmark_results.csv` is a **test-set-tuned resubstitution result**, not a test result.
- The current per-category PatchCore F1, accuracy, and threshold values must not be used to claim independent performance.
- AUROC is threshold-independent but is still evaluated only on this single public benchmark test set; it does not demonstrate domain-shift robustness.

The repository documentation itself says thresholds were “optimized for maximum F1-score on the full MVTec validation set,” but the data layout and counts show this is MVTec's published test partition, not a held-out internal validation partition. The terminology must be corrected before publication.

## C. Dataset audit

| Dataset version | Observation | Audit conclusion |
|---|---|---|
| `datasets_yolo` | 1,008 labelled train PNGs and 250 labelled val PNGs; also one `.npy` file per PNG, so directory file counts are 2,016/500. SHA-256 found zero exact PNG duplicates between train and val. | Frozen YOLO validation has no **exact-byte** train duplicate. Near-duplicate and acquisition-level leakage remain untested. `.npy` by-products need explicit exclusion/documentation. |
| `datasets_yolo_balanced` | Separate experiment dataset. | Preserve as V3 artifact. |
| `datasets_yolo_v4_targeted` | 116 explicit `*_copyN` training filenames; validation points back to the baseline `datasets_yolo/images/val`. | Confirms oversampling-by-repetition. Do not use it as evidence of new data. |
| `datasets_yolo_masks` | Separate large, mask-derived YOLO conversion. | Powers deployed `best_masks_v1.pt`; its protocol should be reconstructed before it is benchmarked against V2. |
| Raw MVTec `datasets/` | 15 category structure present. | Never modify. MVTec's original normal-train / anomalous-test protocol is appropriate for PatchCore, not sufficient for a calibrated production threshold without a calibration split. |
| `datasets_v5_phase1` | Empty staging area. | Correctly not integrated. |

### Verified external-data status

- The ten approved internal `cable__combined` candidates (`test_combined_000–004,006–010`) are present in `test_images/cable/bad`, with documentation explicitly saying **not yet integrated** into the standard YOLO set. Candidate `005` is rejected. The files are present in the mask-derived dataset, so their provenance/split role needs clarification before future use.
- DefectSpectrum audit records 252 DS-VISION candidates (150 screw, 102 wood); its later screening report rejects all 252 for semantic mismatch. DS-MVTec is duplicate-prone by provenance. No DefectSpectrum candidate is currently eligible.
- Electrical Wiring Faults audit records 50 `misrouted` PC-interior images with class-2 boxes, zero exact duplicate hashes in the project's own audit, and **awaiting approval**. The “approved candidate” status is an automated screening label, not evidence of a semantically valid MVTec `cable__cable_swap` mapping. It is a deliberate domain-shift cohort and must remain isolated.

## D. Technical strengths

- A real end-to-end inspection call exists, with upload limits, extension allow-list, UUID storage, cleanup, category-specific PatchCore routing, heatmap generation, and structured response.
- PatchCore checkpoints, category thresholds, and scalers have been collected for all 15 MVTec categories.
- The V2 YOLO baseline is preserved and has a reproducible artifact trail (`args.yaml`, `results.csv`, curves, confusion matrix, weights, comparison JSON).
- YOLO class taxonomy is explicit and category filtering prevents obvious cross-product defect labels.
- Multiple supervised experiments were retained rather than silently overwriting V2.
- The YOLO data split has no exact PNG train/validation duplicate by SHA-256.
- Existing intake/audit scripts and source reports show unusually good awareness of semantic mismatch and provenance risks.

## E. Major weaknesses and critical bugs

| Priority | Evidence | Consequence | Required remediation (do not implement in this phase) |
|---|---|---|---|
| P0 scientific | Thresholds/scalers fitted on `raw_predictions.csv`; rows equal test counts. | PatchCore F1/accuracy and operating point leak test labels. | Freeze a test set; derive thresholds/scalers only from train-derived calibration data or a validation split; rerun once. |
| P0 scientific | Hybrid returns PASS before YOLO for every PatchCore-normal image. | The claimed hybrid cannot demonstrate reduced known-defect misses relative to either constituent model; known defects can be suppressed by the gate. | Evaluate AND/OR/abstain/fusion routing on a calibration split; retain detector-first or parallel alternatives. |
| P0 reproducibility | Hybrid, YOLO API, and V2 refer to three different YOLO weights. | A user cannot know which model produced a result. | One immutable model manifest per deployment/experiment: model checksum, taxonomy, dataset manifest, calibration version. |
| P1 reliability | `inference_patchcore.py` manually disables model preprocessing and supplies a hardcoded 256×256 ImageNet transform. | It may diverge from the training Anomalib transform and silently invalidate calibration. | Serialize/reuse the experiment transform; regression-test score equivalence. |
| P1 correctness | Existing pytest suite fails at first parametrized case: test double has no `.parameters()` but inference calls it. | Claimed category contract tests do not pass. | Repair the test double or make device resolution testable; then run the full suite. |
| P1 API integrity | Primary app does not include `/yolo` router; README lists it. Legacy app shares endpoint names but weaker validation and leaves uploads. | Deployment command changes externally visible API. | Declare one supported app entrypoint and retire/namespace legacy service. |
| P1 security | Primary CORS uses `allow_origins=['*']` with credentials; frontend uses demo auth, a shared visible password, and local client-side token. | Unsafe if exposed beyond local development. | Environment-specific CORS, real server auth/RBAC, secret management, and remove demo credentials before deployment. |
| P1 research | PatchCore category is selected by the operator. | Incorrect category yields meaningless normality score; auto-category is only a comment hook. | Treat product identity as an evaluated module or station configuration, not an assumed input. |
| P2 evidence | Dashboard/history/analytics/reports hooks return mock/random data; no backend endpoints exist. | UI figures cannot be reported as operational telemetry. | Wire auditable persistence and label demos explicitly. |
| P2 explainability | “GradCAM” is channel-mean activation, not gradients of a selected prediction. | Visual overlay should not be called class-causal explanation. | Rename as feature activation map or implement/evaluate true target-conditioned attribution. |
| P2 portability | Dataset audit script hardcodes `C:\PROJECTS\Industrial-AI-QC`; config has stale model paths. | Script portability and reproducibility are weak. | Use root-relative config and fail fast on unresolved artifact IDs. |
| P2 ops | Reports/results may accumulate indefinitely; logging is console only. | Storage, traceability, and data governance missing. | Add retention, structured logs, model/version identifiers, and privacy policy. |

## F. Missing research capabilities

1. A declared task definition separating defect detection, anomaly detection, localisation, and open-set/unknown decision.
2. Calibration data separate from the final test data; repeated seeds, uncertainty intervals, and no-test-tuning safeguards.
3. A hybrid fusion/routing rule trained and evaluated independently of the models it combines.
4. Unknown-defect benchmark cohort and an abstention/review outcome rather than a forced PASS/FAIL plus optional YOLO label.
5. Per-class/defect error analysis linked to image size, box area, class count, and failure mode.
6. ROI/tiled inference baseline for tiny defects; no evidence that 800/960 full-frame resizing is sufficient.
7. Real device measurements: latency distribution, peak VRAM, model-load time, CPU throughput, and energy/thermal constraints on RTX 2050.
8. Dataset manifest, immutable split hashes, source licence records, annotation QA log, and controlled external-domain protocol.
9. CI that runs successfully; API contract and model-manifest tests; frontend build/type-check verification.

## G. Verification record

| Check | Result |
|---|---|
| Git working tree before research reports | Existing user changes/untracked data scripts present; preserved. No reset/checkout used. |
| V2 `best.pt` | Present, 73 classes; not opened for modification. |
| V2 results artifact | `results.csv`, `args.yaml`, curves, confusion matrices, and comparison report present. |
| Frozen YOLO split | 1,008 train / 250 val labelled PNGs; zero exact SHA-256 PNG overlap. |
| Existing Python test | Fails: `_PatchcoreTestDouble` lacks `parameters()` in `tests/test_patchcore_categories.py`. |
| Frontend TypeScript | `tsc --noEmit -p frontend/tsconfig.app.json` completes successfully. |

## H. Immediate, safe next action

**Do not change model architecture yet.** First create an immutable experiment manifest and a leakage-free protocol: freeze raw MVTec test images, split only normal training data into fit/calibration folds for PatchCore, reserve a defect-labelled calibration cohort only where scientifically justified, and define a separate final test/unknown/domain-shift cohort. Then reproduce V2 and PatchCore under that protocol before building the proposed hybrid.

