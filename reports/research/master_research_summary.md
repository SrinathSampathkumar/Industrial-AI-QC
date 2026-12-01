# Master research summary — first-session deliverable

## A. What the project actually does

Industrial-AI-QC provides a React/Vite interface and FastAPI service for **category-selected** MVTec inspection. PatchCore produces a category-specific anomaly score/map; the primary pipeline returns PASS immediately when that score is normal and otherwise invokes a 73-class YOLO detector to localise/name an in-category defect. It stores local heatmaps/reports and has a webcam mode. The manual inspection page is connected to the primary API; most dashboard/history/reporting data are mock placeholders.

The protected supervised baseline is YOLO11s V2 at `runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/weights/best.pt`. Its saved validation report records P 0.7075, R 0.7372, F1 0.7221, mAP50 0.7619 and mAP50-95 0.4517. It must remain untouched.

## B–D. What existing work does better, its remaining limitations, and what is missing here

PatchCore, EfficientAD, RD++, WinCLIP+, AnomalyCLIP, SAHI, and open-set detection already provide strong anomaly, few-shot, latency, small-object, or unknown-rejection building blocks. They do **not** remove the need for a local calibrated decision protocol, semantic data validation, and a station-resource study.

This project currently lacks a leakage-free thresholding protocol, an explicit unknown/review decision, calibrated confidence, model identity/manifest discipline, small-defect ROI evidence, real operational telemetry, and a successful CI test run. Most importantly, PatchCore thresholds and score scalers were fitted on `raw_predictions.csv`, which has the same 1,725 per-category counts as the MVTec test set. Current PatchCore F1/accuracy are therefore test-tuned and cannot support a generalisation claim.

## E. Five advanced proposals

1. **CSDEI:** calibrated selective dual-evidence policy over V2 YOLO and PatchCore — recommended.
2. **ARTE:** adaptive ROI/tile escalation for demonstrably small defects.
3. **PGALT:** provenance-gated active learning and drift triage.
4. **FNPI:** few-normal prototype inspector using frozen foundation embeddings.
5. **EAABS:** edge-adaptive anomaly-backbone selection (PatchCore vs EfficientAD/RD++).

Full trade-offs are in [advanced_architecture_proposals.md](advanced_architecture_proposals.md).

## F–G. Strongest opportunities and recommendation

CSDEI scores 82/100 against the requested weighted criteria, ahead of ARTE and PGALT (75 each). Its contribution is not that it combines models. It is that it evaluates a pre-specified **PASS / FAIL / REVIEW** policy with calibrated known-defect and anomaly evidence, then demonstrates (or refutes) safer false-acceptance/coverage trade-offs against YOLO, PatchCore, and the current hard cascade under 4 GB hardware constraints.

## H. Exact evidence required

- Immutable fit/calibration/final-test manifests and no test-fitted threshold/scaler/temperature/ROI policy.
- B1 YOLO11s V2, B2 recalibrated PatchCore, B3 EfficientAD/PaDiM, B4 hard cascade, and proposed CSDEI on common cohorts.
- mAP/per-class/box-area metrics for detection; AUROC/AUPRO for anomaly localisation; false acceptance/rejection and risk–coverage for quality decisions; ECE/Brier for confidence; P50/P95/P99 latency, VRAM, cold/warm time on RTX 2050.
- A naturally held-out defect/source cohort and separate domain-shift stress test. Do not call PC interior wiring a direct MVTec cable-swap label without expert approval.
- Ablation of calibration, review, each signal, fusion policy, ROI escalation, and data fractions; confidence intervals and error taxonomy.

## I. Realistic publishability

Potentially suitable for an applied industrial AI/engineering venue if the study reports leakage-free, reproducible, statistically credible results and clearly limits claims to benchmark/domain-shift evidence. It is not research-paper level today: current PatchCore test tuning, model inconsistency, mock operational UI, and incomplete tests would be immediate reviewer concerns.

## Paper planning skeleton

**Working title:** *Calibrated Selective Hybrid Inspection for Known and Unknown Industrial Defects Under Edge Resource Constraints*

1. Abstract — only after results exist; no fabricated metric.
2. Keywords — industrial inspection, anomaly detection, open-set recognition, calibration, selective prediction, edge AI.
3. Introduction/motivation/problem statement — rare known and unknown defects under MSME constraints.
4. Objectives and preregistered hypotheses.
5. Literature review and precise gap.
6. Methodology/system architecture/decision policy.
7. Dataset and provenance protocol.
8. Experimental setup and hardware.
9. Results, ablations, comparative/risk–coverage analysis.
10. Explainability/operator evidence and error analysis.
11. Limitations: MVTec domain, category routing, external-data semantics, review burden.
12. Conclusion/future work/references.

Clearly label existing V2/PatchCore artefacts, proposed components, and demonstrated results as separate things.

## J. Next step

Stop here pending approval. The correct next action is **Phase 4: build read-only immutable data/model manifests and a leakage audit**, then reproduce baselines under that protocol. It does not require training, source rewrite, dataset change, framework installation, or model overwrite.

## Delivered files

- `project_audit.md`
- `literature_review.md`
- `existing_project_comparison.md`
- `research_gap_analysis.md`
- `advanced_architecture_proposals.md`
- `proposed_research_contribution.md`
- `experimental_design.md`
- `implementation_roadmap.md`
- this summary and editable diagram `diagrams/csdei_system.mmd`

