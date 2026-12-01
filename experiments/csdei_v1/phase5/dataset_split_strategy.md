# Phase 5.5 — Experimental Dataset & Split Strategy

**Date:** 2026-11-25  
**Basis:** [dataset_leakage_remediation_plan.md](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase5/dataset_leakage_remediation_plan.md), [image_lineage_design.md](file:///c:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase5/image_lineage_design.md)  
**Status:** Design only — **no splits rewritten, no external datasets downloaded.**

---

## 1. Core Design Constraints

1. **Source-Level Grouping (`canonical_source_id`):** Every original image and all its derivatives (resized `256×256` copies, `.jpg` conversions, `*_copyN`, `*_aug_N`, `.rf.<hash>`) share a single `canonical_source_id`. Splits are computed strictly over `canonical_source_id` using `StratifiedGroupKFold` / grouped stratified sampling.
2. **Zero Derivative Cross-Pollination:** `test_images/*/{good,bad}/` (4,538 256×256 MVTec derivatives), `test_images/leather/Leather_1..10.png`, `test_images/screw/screw/`, `test_images/transistor/`, and `industrial_test/` (`72/72` duplicates) are **excluded** from CSDEI v1 dataset construction so MVTec originals exist once per `canonical_source_id`.
3. **Oversampling Isolation:** Any class-balancing duplicates (`*_copyN`, `*_aug_N`) may be generated **only inside the training partition after** train/val/test splitting, and must never be counted as distinct sample support.
4. **Annotation Consistency & Sidecar Hygiene:** Verify YOLO normalized box bounds $[0, 1]$, minimum box area, empty labels for `good` images, and exclude `.npy`/`.cache` sidecars from image manifests.
5. **External Provenance & License Gate:** No external dataset enters `train`, `val`, or `test` without verified upstream license compatibility (note: MVTec AD is **CC BY-NC-SA 4.0 non-commercial**; commercial deployment requires MVTec license or replacing MVTec data).

---

## 2. Evaluation of Strategic Options (A vs B vs C)

| Option | Description | Pros | Cons / Scientific Limitations |
|---|---|---|---|
| **A. Repartition Existing MVTec Data & Retrain Baselines** | Group the 5,354 unique MVTec AD originals into leakage-free `train` / `cal-val` / `test` (e.g., reserving 30–40% of anomalous specimens + 20% of normal specimens as frozen `test`, never seen by PatchCore thresholds/scalers or YOLO training) and retrain all baselines cleanly. | Fixes PatchCore test-tuning leakage (`15/15` categories) and `datasets_yolo_masks` 70.2% val leakage; enables fair apples-to-apples comparison of YOLO vs PatchCore vs Hybrid on identical MVTec splits. | **Cannot claim "untouched external generalization"**: these 5,354 MVTec images have already informed project hyperparameters, defect taxonomies, and model architectures. Rare classes (`cable__cable_swap`: 12 total, `cable__combined`: 11 total) become even sparser if split 3 ways (e.g., 6 train / 2 val / 4 test). |
| **B. Acquire an Independent External Evaluation Dataset** | Keep existing MVTec splits only for training/internal comparison and acquire genuinely new external industrial datasets (e.g. `PyScrew` CC BY 4.0, `CableInspect-AD` MIT/CC BY-NC-SA 4.0, or isolated `electrical_wiring_faults` CC BY 4.0 pending approval) for external evaluation. | Tests true out-of-distribution generalization, unseen lighting/camera rigs, and open-set unknown defects. | Domain shift & label-taxonomy mismatch (`electrical_wiring_faults` is PC-case wiring, not MVTec industrial harness; `DefectSpectrum` DS-VISION failed semantic screening 252/252); does not fix internal MVTec PatchCore leakage by itself. |
| **C. Dual-Protocol Strategy (RECOMMENDED)** | **Protocol 1 (Internal Leakage-Free Benchmark):** Repartition unique `mvtec_ad_raw` specimens into source-grouped `train` / `cal-val` / `test` (plus an **Unknown-Defect Holdout** holding out selected defect classes from YOLO training to test PatchCore + abstention) and **retrain all baselines** cleanly.<br>**Protocol 2 (External Domain-Shift & Verification Cohort):** Keep `electrical_wiring_faults` (`300` images, pending source/license confirmation & user domain-shift approval) and any newly approved external acquisitions (e.g. `PyScrew` for `screw__manipulated_front` after Phase 1 intake QA) **strictly isolated as an external domain-shift / zero-shot stress-test cohort** (never mixed into MVTec `train` without a separate, explicitly documented adaptation run). | Solves both problems cleanly without conflating internal benchmark consistency with external generalization; explicitly preserves `yolo11s_mvtec73_v2-6` as a frozen historical reference while preventing leaked claims. | Highest engineering discipline required: two evaluation tables must be reported separately, and rare-class split sizes in Protocol 1 will have wide confidence intervals (requiring bootstrap CIs). |

---

## 3. Recommended Split Blueprint for Option C (Protocol 1 + Protocol 2)

1. **Protocol 1A — Anomaly Calibration & Detection (`MVTec-CSDEI-v1`, 5,354 unique MVTec images):**
   - `train/good`: **80%** of `datasets/<cat>/train/good` (~2,903 normal images) → PatchCore memory-bank fit + YOLO normal negatives.
   - `val/good`: **20%** of `datasets/<cat>/train/good` (~726 normal images) → PatchCore Option A normal-only FAR quantile calibration.
   - `datasets/<cat>/test` (`1,725` images = `467` good + `1,258` anomalous) split **strictly by specimen** stratified by `(category, defect_type)`:
     - **Option 1 (PatchCore + Hybrid Calibration Split):** `40%` `cal_val` (~690 images) / `60%` `final_test` (~1,035 images).
     - **Option 2 (Supervised YOLO + Hybrid Joint Split):** Because YOLO requires anomalous training images and MVTec has anomalies only in `test`, partition `1,258` anomalous specimens as **60% `yolo_train` (~755) / 20% `joint_cal_val` (~251) / 20% `final_test` (~252)** (plus normal `train/good` & `val/good` & `test/good` stratified proportionally).
     - *Trade-off:* Notice `yolo_train` uses 60% vs V2's 80% (`1,008` train / `250` val), meaning rare classes with 11–12 total images get ~6–7 train / 2 val / 2–3 test. Therefore, **Protocol 1 must use 3-fold or 5-fold `StratifiedGroupKFold` for rare-class variance estimation** in addition to a locked primary test fold!
2. **Protocol 1B — Open-Set / Unknown-Defect Cohort:**
   - Hold out 1–2 defect classes per category (e.g., `cable__combined`, `screw__manipulated_front`, or a designated unseen defect fold) from YOLO training completely so Arm 2/3/4 unknown-defect detection and abstention can be measured rigorously.
3. **Protocol 2 — External Domain-Shift & Newly Acquired Data:**
   - `electrical_wiring_faults` (`300` images, 240 `train01` / 30 `val01` / 30 `test01`): **Only after** user approves domain shift and upstream CC BY 4.0 verification; evaluate zero-shot first before any fine-tuning experiment.
   - `roboflow_dataset` (`120` images, 10 classes): Keep in its separate 10-class MSME track; never merge into 73-class MVTec benchmarks.
   - `datasets_v5_phase1`: Remains empty until external candidates pass `canonical_source_id` dedup, semantic QA, and license verification.
