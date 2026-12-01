# Proposed research contribution

## Ranked directions

Scoring uses the requested weights. Scores are feasibility assessments, not experimental results.

| Direction | Novelty /20 | Technical feasibility /15 | Scientific contribution /20 | Performance potential /15 | Publication suitability /15 | Implementation /10 | Hardware /5 | Total /100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Calibrated Selective Dual-Evidence Inspection (CSDEI)** | 15 | 13 | 17 | 12 | 13 | 8 | 4 | **82** |
| Adaptive ROI Tiny-Defect Escalation (ARTE) | 13 | 12 | 14 | 13 | 11 | 7 | 5 | **75** |
| Provenance-Gated Active Learning and Drift Triage (PGALT) | 14 | 12 | 15 | 10 | 13 | 7 | 4 | **75** |

## Recommended direction: CSDEI

### Proposed title

**Calibrated Selective Hybrid Inspection for Known and Unknown Industrial Defects Under Edge Resource Constraints**

### Exact contribution claim — conditional, not yet demonstrated

The proposed contribution is a **calibrated, selective decision policy** over a supervised known-defect detector and category-conditioned normality model. Rather than hard-gating the detector on PatchCore, it makes one of three accountable decisions:

1. **PASS** — both calibrated signals support normality and neither uncertainty rule fires.
2. **FAIL-known / FAIL-anomaly** — high calibrated evidence supports a known defect or anomalous condition; retain localisation/map and score provenance.
3. **REVIEW-unknown** — disagreement, low margin, OOD/anomaly evidence without a stable known label, poor calibration confidence, or ROI trigger prevents unsafe automatic acceptance.

This is not a claim that YOLO + PatchCore is novel. It is a claim only if an immutable protocol shows a better risk–coverage trade-off than current hard gating and single models, including withheld/unknown and domain-shift cohorts under the declared RTX 2050 constraint.

### Why existing systems are insufficient for this local problem

- Closed-set YOLO produces useful known-class boxes but cannot safely name unseen defect morphology.
- PatchCore catches deviations but has no known-defect semantics and a memory/latency cost.
- Current project logic places PatchCore in a veto position and has threshold leakage, so a low PatchCore score may override a valid YOLO detection.
- Zero-shot/large foundation models may help later but cannot replace local calibration/provenance or satisfy the 4 GB budget by assertion.

### Proposed modules and contracts

| Module | Input → output | Algorithm/purpose | Evaluation |
|---|---|---|---|
| Product context | station config or product-ID image → category + confidence | Fixed station category initially; product ID only as separately evaluated extension | category accuracy / routing error |
| Known detector | image → boxes, class logits, calibrated confidence, size/quality features | Protected YOLO11s V2 baseline; temperature scaling on calibration split | mAP, AP by class/area, ECE/Brier |
| Anomaly detector | image + category → raw score, map, calibrated anomaly evidence | Existing PatchCore baseline with fit/calibration split | image AUROC, pixel AUROC/AUPRO, FAR/FRR |
| Fusion/policy | detector + anomaly + quality features → PASS/FAIL/REVIEW + rationale | Pre-specified interpretable rule or simple calibrated logistic/monotone model, selected only on calibration data | risk–coverage, false acceptance/rejection, unknown capture |
| ROI escalator | uncertain/small-target image → refined evidence | Optional ARTE ablation; cap tile count | small-object AP vs latency/VRAM |
| Review/provenance | REVIEW output → immutable record/annotation queue | Human-in-the-loop acquisition, not silent retraining | review rate, annotation efficiency, audit completeness |

### Data flow

```text
image + declared product/station
        |                         (sequential execution for 4 GB)
        +--> YOLO11s V2 --> calibrated known-class evidence ----+
        |                                                       |
        +--> PatchCore --> calibrated anomaly evidence/map ------+--> selective policy
                                                                  |--> PASS
                                                                  |--> FAIL + evidence
                                                                  +--> REVIEW / UNKNOWN + reason
```

An ROI refinement is an optional later branch from `REVIEW` or an agreed small-object trigger. It must not be silently enabled after inspecting final-test errors.

### What must be experimentally proven

1. V2, PatchCore, and the hard cascade are faithfully reproduced on the same immutable cohort.
2. Calibration reduces ECE/Brier on validation without test fitting.
3. At matched auto-decision coverage or matched false-rejection rate, CSDEI reduces false acceptance, especially on known defects that a hard PatchCore gate would suppress.
4. On a predeclared unknown/held-out-defect or source-shift cohort, it sends materially more hazardous cases to REVIEW than a closed-set confidence baseline while quantifying review workload.
5. Its P50/P95/P99 latency and peak VRAM are acceptable on the exact RTX 2050 setup. Otherwise the contribution is not edge-feasible.

### Strongest reviewer criticism and answer plan

**Criticism:** “This is a hand-tuned ensemble whose gain comes from tuning on the test set; abstention hides errors.”

**Answer plan:** preregister the policy feature set and operating-point selection; use nested fit/calibration/test partitions; publish manifests/configs/seeds; compare to hard cascade, parallel OR/AND, random review allocation, and single models at equal auto-decision coverage; report the whole risk–coverage curve, false acceptance/rejection, review fraction, and outcomes for every cohort. If gains vanish, report the negative result and do not claim novelty.

### Frontend/backend/deployment implication

No UI/backend change is authorised in this session. Later, the API should return `decision`, `decision_reason`, `known_evidence`, `anomaly_evidence`, `calibration_version`, `model_manifest_id`, and `review_required`; the frontend must display REVIEW distinctly from FAIL. Deployment should load one signed/hashed manifest, execute models sequentially, record warm/cold latency and peak VRAM, and provide CPU fallback only as a separately measured mode.

