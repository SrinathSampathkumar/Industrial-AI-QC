# Advanced architecture proposals

All proposals solve a stated inspection problem. None is presented as novel before a literature comparison and controlled experiment establish it.

## 1. Calibrated Selective Dual-Evidence Inspection (CSDEI) — recommended

| Item | Design |
|---|---|
| Problem | Current PatchCore-first gate can pass a YOLO-detectable defect, offers no calibrated uncertainty, and makes no explicit unknown/review decision. |
| Research basis | PatchCore; calibrated probabilities/temperature scaling; selective prediction; open-set detection principles. |
| Components | Fixed product/station category; protected YOLO11s V2 known-defect score/box; category PatchCore score/map; calibration layer; disagreement features; three-way policy `PASS`, `FAIL-known/FAIL-anomaly`, `REVIEW-unknown`; evidence report. |
| Data | Existing data under new fit/calibration/test separation; naturally held-out defect/source cohorts; no semantic relabelling. |
| RTX 2050 design | Sequential model execution, model loading/cache policy measured, FP16/ONNX only after functional baseline; no concurrent large models. |
| Strength | Directly addresses false acceptance, unknown handling, and operator workflow while retaining existing assets. |
| Weakness | Fusion may not improve either component; review burden can be too high; it is a systems/methodology contribution rather than new backbone. |
| Novelty condition | A pre-specified calibrated selective policy that demonstrably improves risk/coverage and unknown handling over hard cascade on an independent protocol. |
| Validation | Compare YOLO, PatchCore, hard cascade, uncalibrated parallel rule, calibrated policy, and oracle upper bound; report detection/AD/reliability/latency. |
| Effort | Medium: 6–10 weeks of disciplined implementation/evaluation after protocol setup. |

## 2. Adaptive ROI Tiny-Defect Escalation (ARTE)

| Item | Design |
|---|---|
| Problem | Rare screw/cable/pill/metal-surface defects may occupy too few pixels after full-frame resize. |
| Research basis | Multi-scale detectors, SAHI/tiled inference, ROI inspection, feature pyramids. |
| Components | Product/fixture ROI; low-cost whole-image detector; calibrated small-object/low-margin trigger; overlapping high-resolution tiles or ROI detector; box fusion; optional local anomaly score. |
| Data | Requires box-area audit per class and a locked split; annotate product/fixture only if real annotations can be created. |
| RTX 2050 design | Escalate only selected images/ROIs; cap tiles and image size; compare ROI budget to global 960 resolution. |
| Strength | Directly targets measured small-defect failure instead of enlarging every image. |
| Weakness | ROI error cascades; tiling creates latency/duplicates; may not help logical/configuration defects. |
| Novelty condition | Adaptive cost-constrained escalation, not merely calling SAHI, with class-size-conditioned evidence. |
| Validation | AP by bounding-box area quartile; per-class AP; tile count, latency, VRAM; ablate trigger and ROI source. |
| Effort | Medium–high: 8–12 weeks, after data/box audit. |

## 3. Provenance-Gated Active Learning and Drift Triage (PGALT)

| Item | Design |
|---|---|
| Problem | Rare defects cannot be fixed with copied images or semantically wrong external sources; operators need a controlled way to acquire informative genuine samples. |
| Research basis | Active learning, disagreement sampling, anomaly/OOD scores, human-in-the-loop data curation. |
| Components | CSDEI uncertainty/disagreement score; diversity embedding; source/provenance validator; annotation queue; acceptance QA; immutable split guard; periodic retraining proposal. |
| Data | Real station images plus expert annotations. Needs source consent and annotation budget; public data alone is insufficient. |
| RTX 2050 design | Inference scoring local; diversity/selection can be offline CPU. |
| Strength | Addresses root cause (data scarcity/shift) and makes active learning operationally safe. |
| Weakness | Research contribution depends on obtaining human labels and longitudinal data; requires governance. |
| Novelty condition | Evidence that it reduces annotation cost at matched performance while enforcing provenance/split constraints. |
| Validation | Label-efficiency curves at 10/25/50/75/100%, random vs uncertainty vs disagreement vs diversity sampling, annotation time and acceptance rate. |
| Effort | High: 10–16 weeks plus data collection. |

## 4. Few-Normal Prototype Inspector (FNPI)

| Item | Design |
|---|---|
| Problem | New product variants may have few normal references, making category-specific PatchCore retraining slow. |
| Research basis | DINOv2, WinCLIP+, FastRecon, prototype/metric learning. |
| Components | Frozen compact DINOv2/CLIP visual encoder; clean normal support-set quality gate; multi-view prototypes; distance uncertainty; optional PatchCore fallback. |
| Data | Few normal images per new product plus independent defect test; do not use few-shot protocol to hide standard 73-class imbalance. |
| RTX 2050 design | Start with small frozen backbone/feature caching; large ViTs are offline or cloud comparative only. |
| Strength | Extends beyond fixed MVTec product categories. |
| Weakness | Foundation embeddings may not capture subtle defects; support contamination is dangerous. |
| Novelty condition | Robust support-quality/uncertainty mechanism and cross-product low-data evaluation. |
| Validation | 1/5/10/20 normal shots, multiple support draws, clean vs contaminated support, latency/memory. |
| Effort | Medium–high: 8–12 weeks. |

## 5. Edge-Adaptive Anomaly Backbone Selection (EAABS)

| Item | Design |
|---|---|
| Problem | PatchCore memory bank and model startup may be unsuitable for low-cost stations. |
| Research basis | EfficientAD, RD++, PatchCore, ONNX/OpenVINO/TensorRT optimisation. |
| Components | Reproducible PatchCore vs EfficientAD/RD++ benchmark; product-category profile; resource-aware route; CPU fallback; latency/VRAM monitor. |
| Data | Same frozen anomaly protocol for all methods. |
| RTX 2050 design | Central focus: FP16, batch 1, feature caching where valid, sequential warm/cold tests. |
| Strength | Highly relevant to MSME deployment and produces useful negative/positive evidence. |
| Weakness | Primarily engineering unless the routing policy produces a well-supported new trade-off. |
| Novelty condition | Hardware-aware adaptive policy with accuracy-risk/latency evidence, not generic model export. |
| Validation | Per-category AUROC/AUPRO, latency percentiles, VRAM, model size, CPU/GPU, warm/cold runs. |
| Effort | Medium: 6–9 weeks. |

## Architecture selection

CSDEI should be implemented first because it repairs the most consequential design/evaluation deficiency using current assets. ARTE is its focused second-stage ablation for size-limited classes. PGALT becomes meaningful only after the station produces a provenance-controlled uncertain-sample stream. FNPI and EAABS are valuable alternatives/baselines, not prerequisites.

