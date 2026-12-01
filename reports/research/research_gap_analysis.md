# Research-gap analysis

## Problem statement grounded in the audit

The project has two useful but differently scoped signals:

- **YOLO11s V2** localises one of 73 known MVTec-derived defect classes.
- **PatchCore** scores deviation from category-specific normal images.

The deployed logic is a hard cascade: `PatchCore normal → PASS`; only `PatchCore anomaly → YOLO`. This is operationally convenient but scientifically weak: it cannot recover a known defect that PatchCore marks normal, cannot identify uncertainty, and cannot separate “unknown anomaly” from “no YOLO box.” Further, its threshold has been tuned on test labels.

The gap is therefore not “combine detectors.” It is to develop and evaluate an **independently calibrated decision policy** that uses known-defect, anomaly, and disagreement evidence to make a selective three-way decision: automatic PASS, automatic FAIL with an accountable known label, or **REVIEW / UNKNOWN**. The policy must stay within a 4 GB RTX 2050 budget and prove its value against a hard cascade.

## Existing literature boundary

| What literature already establishes | Why it does not close the gap |
|---|---|
| PatchCore and related methods detect/localise deviations from a normal reference well on MVTec AD. | They do not name a known fine-grained defect and their threshold/rejection protocol is often task-specific. |
| YOLO family models localise closed-set labelled defects efficiently. | They force a known class or background and do not safely handle novel defect morphology. |
| WinCLIP/AnomalyCLIP offer zero/few-shot anomaly signals. | They do not substitute a calibrated local operating policy or demonstrate 4 GB station suitability. |
| SAHI improves small-object detection through tiled inference. | It does not decide when a tile is worth the cost or handle novel defects. |
| Open-set object detectors distinguish known vs unknown object classes. | An unseen defect on a known product is a different industrial open-set problem. |
| Active-learning systems rank uncertain samples. | Ranking alone does not guarantee a safe initial quality decision. |

## Candidate gaps considered

| Candidate | Genuine? | Decision |
|---|---|---|
| "YOLO + PatchCore hybrid" | No, by itself. Numerous systems combine detectors/anomaly maps and two-stage inspection. | Reject as novelty claim. |
| More external data for rare MVTec labels | Not currently. Semantic mismatch and provenance make it invalid. | Acquire only genuine, reviewed local data; do not map look-alikes. |
| Larger detector/backbone | No. V3/960/targeted experiments already show that size/repetition alone is not the bottleneck. | Do not prioritise. |
| ROI-only tiny-defect pipeline | Potentially, but requires proving that current errors are caused by object-pixel size and measuring ROI cost. | Strong second direction. |
| Calibrated selective dual-evidence inspection | Potentially. The audit identifies a concrete failure mechanism: a hard anomaly-first gate and uncalibrated/test-tuned decisions. | Recommended, conditional on a rigorous protocol. |
| Foundation model add-on | Not yet. DINOv2/CLIP/SAM can be baselines/aids, but an add-on is not a contribution. | Defer until simple policy baseline is established. |

## Recommended research question and hypotheses

**RQ:** On an immutable, leakage-free industrial evaluation protocol, does a calibrated selective policy using supervised known-defect evidence and category-conditioned anomaly evidence reduce false acceptance and improve unknown-anomaly handling versus (i) YOLO11s V2 alone, (ii) PatchCore alone, and (iii) the current hard PatchCore→YOLO cascade, without exceeding a defined RTX 2050 memory/latency budget?

Pre-register these falsifiable hypotheses before implementation:

- **H1 — known defects:** Dual evidence reduces false acceptance for known defects relative to the hard cascade at matched false-rejection rate.
- **H2 — unknown/held-out defects:** The REVIEW/UNKNOWN rate captures a larger fraction of defect types withheld from supervised training than a closed-set YOLO confidence rule at a matched automatic-decision coverage.
- **H3 — calibration:** Post-hoc calibration reduces expected calibration error (ECE) and Brier score on a calibration split without degrading held-out detection performance.
- **H4 — edge feasibility:** Sequential (not concurrent) inference plus an ROI escalation policy stays below predeclared peak VRAM and latency thresholds on the RTX 2050. If it fails, feasibility—not accuracy—is the negative result.

## Dataset strategy and safeguards

### Split design

1. Preserve current V2 train and validation folders byte-for-byte; record SHA-256 manifest.
2. Do **not** tune YOLO thresholds, PatchCore threshold, score scaler, ROI trigger, fusion rule, or temperature on the final test cohort.
3. For PatchCore, split normal training images into fit and calibration subsets (or use nested cross-validation if normal data are insufficient); train only on fit normals.
4. Use a defect-labelled **calibration** cohort for operating-point and detector-temperature selection. It must be disjoint from final evaluation files and be clearly labelled as calibration—not test.
5. Create three test cohorts: in-domain known classes; defect-type-held-out or source-held-out unknown anomalies; and external-domain-shift data. Do not aggregate their metrics into a single misleading score.

### Data acquisition policy

- Keep all raw sources, original filename, SHA-256, perceptual hash, source URL, date, licence, annotator, annotation version, semantic review, and split in a provenance table.
- The ten approved internal `cable__combined` candidates may enter a future **training-only** experiment only after source ownership, annotations, and non-overlap with every evaluation cohort are independently checked.
- Electrical Wiring Faults images are a **domain-shift test/ablation cohort**, not direct `cable__cable_swap` training data, unless an expert explicitly approves a new domain label and annotations are mapped/reviewed. Never merge its supplied validation/test images with current validation.
- DefectSpectrum candidates remain rejected; do not re-open without new evidence.
- Use VisA/MPDD/BTAD/Real-IAD for pretraining or cross-dataset evaluation only when licences permit. Never auto-map their defect labels to the 73-class taxonomy.

### Augmentation and synthesis

Photometric/geometric augmentation should be applied **only inside the training fold** and documented per run. Copy-paste or synthetic anomaly generation is admissible only as a separate ablation with masks/placement rules; it cannot be called real-data improvement and must not touch calibration/test. The V4 duplicate-sample outcome is evidence against simple repetition.

## Reviewer-facing risks and answers

| Likely criticism | Evidence a paper must supply |
|---|---|
| “This is a routine ensemble.” | Ablate the hard cascade, parallel OR/AND rule, uncalibrated fusion, calibrated fusion, and review option at matched automatic coverage. Explain the decision rule, not just architecture blocks. |
| “Test leakage inflates results.” | Immutable manifest, held-out test, calibration-only tuning log, code/config/seed release. Reproduce all baselines under same split. |
| “MVTec does not prove factory value.” | State the limitation. Add a distinct domain-shift cohort and report degradation; do not claim production readiness from MVTec alone. |
| “Unknown defects are fabricated.” | Withhold naturally occurring labelled defect types/sources where task definition permits; report their origin separately. Synthetic unknowns only as an auxiliary stress test. |
| “The edge claim is unsupported.” | Median/P95/P99 latency, peak VRAM, cold/warm model load, CPU fallback, model size, input resolution, and exact hardware/software. |
| “Review is a way to hide errors.” | Report coverage, review burden, false acceptance/rejection on auto-decided subset, and review outcome accuracy—not only conditional accuracy. |

## Publishability assessment

**Potentially publishable as an applied industrial-AI/engineering paper**, not yet as a claim of novel fundamental anomaly-detection architecture. It becomes credible only if it provides a leakage-free protocol, statistically reported improvement over the hard cascade and single-model baselines, a natural unknown/domain-shift evaluation, calibrated reliability, and actual low-resource measurements. A paper based solely on current MVTec test-tuned PatchCore numbers and V2 YOLO mAP is not publication-ready.

