# Experimental design — leakage-free hybrid inspection study

## 1. Objectives and comparators

### Primary comparison

| ID | System | Purpose |
|---|---|---|
| B1 | **YOLO11s V2**, protected artifact | Known-defect supervised baseline; do not overwrite its weights or current files. |
| B2 | **PatchCore**, retrained/recalibrated under new split | Normal-only anomaly baseline; replaces test-tuned operating point. |
| B3 | **EfficientAD** (or PaDiM if hardware integration blocks EfficientAD) | Published resource-aware anomaly baseline. The chosen alternative must be declared before results are inspected. |
| B4 | Current hard `PatchCore → YOLO` cascade | Direct architectural baseline; executes YOLO only after PatchCore anomaly. |
| P | CSDEI selective dual-evidence policy | Proposed system: calibrated evidence and PASS/FAIL/REVIEW. |

The same image manifests, preprocessing versions, hardware, and decision cohort definitions must be used wherever a comparison is applicable. Object-detection mAP and anomaly AUROC answer different questions and must never be averaged or claimed as equivalent.

## 2. Immutable data protocol

### Dataset manifests, not folder mutation

Create a new experiment directory such as `experiments/csdei_v1/` with CSV/JSON manifests containing: `sample_id`, source path, SHA-256, source dataset/version/licence, product, defect type, YOLO class ID, split, task cohort, annotator/provenance status, and whether the sample is normal/anomalous. Do not move/copy the protected V2 validation data or edit source labels.

| Cohort | Source / construction | Permitted use |
|---|---|---|
| YOLO fit | A manifest-only subset of the existing V2 train images | Supervised detector fit. |
| Calibration | Disjoint manifest-only subset drawn from V2 train, stratified by class where feasible; normal-fit holdout for AD calibration | Temperature/threshold/scaler/fusion/ROI trigger selection. Never report as final test. |
| In-domain final test | Existing frozen V2 validation PNG/labels, unchanged | One final evaluation only after all choices lock. |
| Unknown-defect test | Predeclared leave-defect-type-out protocol: a fresh experiment model with selected defect types absent from its supervised fit; evaluate them separately. | Tests unknown/review behaviour, not full 73-class mAP. Rotate selected defect types/categories or report a clearly limited subset. |
| Domain-shift stress | Isolated Electrical Wiring Faults `misrouted` cohort plus a matched normal/control cohort only if semantics and licence are documented. | OOD/review stress only. Do **not** call it direct `cable__cable_swap` accuracy. |
| Cross-dataset generalisation | Optional VisA/MPDD/BTAD/Real-IAD under licences. | Separate experiment, never merged into headline MVTec result. |

PatchCore normal images require an additional fit/calibration normal partition. The model sees fit normals only; thresholds and score normalisation are fit/calibrated using only their assigned data. A final MVTec image must not influence a threshold, scaler, temperature, fusion parameter, or failure-driven code change.

### Randomness and reporting

- Use at least three predeclared seeds where training budget permits; report mean ± standard deviation.
- For fixed existing V2 reproduction, report it as a single preserved artefact and do not pretend it has seed variance.
- Bootstrap 95% confidence intervals over final-test images for key differences; retain paired predictions for McNemar/paired-bootstrap analysis where valid.
- Log every command, Git commit, Python/package versions, GPU driver/CUDA, model checksum, dataset manifest checksum, seed, and wall-clock time.

## 3. Metrics

| Question | Metrics | Notes |
|---|---|---|
| Known-defect localisation/classification | Precision, recall, F1 at declared confidence rule; mAP50; mAP50-95; per-class AP; PR curves; confusion matrix; IoU; AP by box-area bin | Report unsupported rare-class uncertainty; do not conceal no-detection as a correct class. |
| Anomaly classification/localisation | Image AUROC, pixel AUROC, AUPRO/PRO, image AP, map qualitative failures | Use pixel metrics only where masks exist and protocol is comparable. |
| Automatic quality decision | False acceptance rate (defect passed), false rejection rate (normal failed), balanced accuracy, PASS/FAIL F1, expected cost if costs are explicitly fixed | Primary safety metric is false acceptance, not headline accuracy. |
| Selective/unknown behaviour | Coverage (auto-decision share), review rate, risk–coverage curve, auto-subset false acceptance/rejection, unknown recall-to-review, AUROC/AUPR for known vs unknown if labels support it | REVIEW cannot be omitted when reporting. |
| Calibration | ECE with binning disclosed, adaptive ECE, Brier score, negative log-likelihood where applicable, reliability diagram | Fit temperature/calibrator only on calibration cohort. |
| Efficiency | P50/P95/P99 end-to-end and model-only latency; FPS; peak allocated/reserved VRAM; CPU time; cold/warm startup; model size; energy if measurable | Batch=1 station workload, exact resolution, 30+ warm runs plus cold starts. |
| Data efficiency | 10%, 25%, 50%, 75%, 100% supervised fit fractions; rare-class AP; review rate | Keep calibration/test fixed and stratify/repeat sampling. |
| Robustness | Lighting/camera/source perturbation planned before test; domain-shift cohort | Report each shift separately; no pooled score that hides collapse. |

## 4. Proposed decision-policy experiment

### Inputs and calibration

For image (x), category (c), detector outputs class evidence (p_Y(k|x)), confidence margin, box area/quality, and PatchCore provides raw score (s_P(x,c))/map. Calibrate detector class confidence with temperature scaling and anomaly score with a calibration-set method chosen before final test. Use model/calibration version identifiers in every response.

Start with an interpretable policy rather than a high-capacity meta-model:

```text
if calibrated known-defect evidence >= fail threshold:      FAIL-known
else if calibrated anomaly evidence >= anomaly-fail threshold
        and uncertainty is low:                             FAIL-anomaly
else if both normality signals meet pass criteria
        and no small-object/OOD trigger fires:              PASS
else:                                                       REVIEW-unknown
```

Tune thresholds and any OOD/ROI trigger solely on calibration data. A simple learned fusion may be tested only as an ablation and must be regularised/interpretable with train/calibration separation.

### Primary endpoint

At a **matched automatic-decision coverage** (and additionally at matched false-rejection rate), compare B1–B4 and P on:

1. false acceptance of any defective image;
2. known-defect detection/localisation performance;
3. review rate and unknown-to-review recall;
4. P95 latency and peak VRAM.

No claim of improvement is allowed if the policy merely routes a large fraction of difficult images to REVIEW without a clear risk–coverage benefit.

## 5. Required ablations

| Ablation | Keeps fixed | Tests |
|---|---|---|
| YOLO only | V2 weights, score threshold | Closed-set known-defect baseline. |
| PatchCore only | recalibrated model/threshold | Normal-only baseline. |
| Current hard cascade | same constituents | Cost of anomaly-first gate. |
| Parallel OR / AND rules | same calibrated signals | Whether simple fusion is sufficient. |
| CSDEI without calibration | same policy features | Value of calibration, not merely another threshold. |
| CSDEI without REVIEW | same auto thresholds | Whether review captures uncertainty rather than hides error. |
| CSDEI without anomaly / without YOLO | policy minus one signal | Marginal contribution of each model. |
| ROI escalation off/on | identical seed/manifests | Small-object accuracy/edge cost trade-off. |
| 10–100% data fractions | same calibration/test | Data efficiency and rare-class stability. |

## 6. Error analysis template

For every false acceptance, false rejection, wrong class, unknown misroute, and high-cost review, record:

- sample ID/hash, cohort, ground truth, model versions, scores/logits/map summary, decision reason;
- defect box area percentile, object/ROI condition, illumination/background, and source/domain;
- failure category: tiny target, visual similarity, annotation ambiguity, wrong category, domain shift, threshold/calibration, localisation, or software error;
- whether it was preventable by proposed policy, ROI escalation, data acquisition, or should remain a limitation.

Show representative image/map/box panels only after quantitative failure counts are frozen; never cherry-pick them as performance evidence.

## 7. Resource plan for RTX 2050 4 GB

1. Benchmark V2 and PatchCore separately at current and proposed resolutions before fusion.
2. Load/run sequentially; clear/reuse model state only through a measured, deterministic policy. Avoid parallel CUDA residency by default.
3. Begin with batch 1, no large DINOv2/SAM/Grounding DINO in the online path.
4. Use FP16/ONNX/OpenVINO/TensorRT only after PyTorch correctness and numerical agreement checks. Measure any accuracy shift.
5. Define a hard feasibility budget before experiment (for example, no CUDA OOM; P95 latency target justified by station cycle time; peak VRAM below available memory with headroom). Report failure honestly.

## 8. Stop rules

- Stop and revise if a test image enters calibration/training or manifest hashes change unexpectedly.
- Stop feature addition if B4/hard-cascade and CSDEI cannot be reproduced from fixed constituent predictions.
- Do not train large foundation models locally without explicit approval and a measured memory estimate.
- Do not integrate external data when semantic mapping, annotation quality, source rights, or split role is unresolved.

