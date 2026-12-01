# Phase 6C — Calibration & Experimental Design Decisions (Requiring Approval)

**Date:** 2026-11-25  
**Status:** PENDING HUMAN APPROVAL — no ambiguity resolved silently.

---

## Decision 1 — Track A2 `toothbrush` (`n = 12`) at Target $\alpha = 0.05$
Under `protocol_a2_normal_calibrated.csv`, `toothbrush` has `48` `train/good` and `12` `cal_val/good` images. Finite-sample conformal order statistic requires $k = \lceil (12 + 1)(1 - 0.05) \rceil = 13 > 12$.
- **Option 1A (Recommended & Phase 6B Compliant):** Keep `toothbrush` strictly `NOT_CALIBRATABLE_AT_TARGET_ALPHA` at $\alpha=0.05$; report threshold-free AUROC / AUPRC / AUPRO only in A2 tables, with no pooling or linear quantile interpolation.
- **Option 1B:** Report a separate clearly labeled exploratory operating point at relaxed $\alpha=0.10$ ($k = \lceil 13 \times 0.90 \rceil = 12 \le 12$, i.e. $\max$ normal score, giving $\le 10\%$ expected false-reject bound). **Requires explicit human approval; cannot be reported as $\alpha=0.05$.**

---

## Decision 2 — Track A2 Normal-Only Score Scaling (`cal_val` has `0` anomalies)
Because Protocol A2's `726` calibration images contain zero anomalous specimens, `MinMaxScaler(0, 100)` fitted on `cal_val` alone has no defective upper anchor (test anomalies exceed max normal score and clip at `100`).
- **Option 2A (Recommended):** Do not fit a `0–100` `MinMaxScaler` on A2; store raw cosine/kNN distances alongside registered normal-calibration reference quantiles (e.g., normal median/IQR or empirical normal CDF rank $p$-value $1 - \text{FRR}$), keeping anomaly decision strictly raw `score > threshold`.
- **Option 2B:** Fit a `cal_val`-only robust scaler (median/IQR) or `MinMaxScaler` using $[\min_{\text{cal}}, q_{0.95,\text{cal}}]$, accepting clipped `[0, 100]` saturation for defects.

---

## Decision 3 — Protocol B Calibration Policy for PatchCore / Hybrid Comparison
If PatchCore (trained on `2,903` normal Protocol B `train` images) is evaluated on Protocol B (`1,214` `cal_val` = `962` normal + `252` defect; `484` `test`), **`cal_val` offers two scientifically distinct calibration methods**:
- **Alternative B-Norm (Normal-Only Conformal Quantile on `962` normal `cal_val` images):** Unsupervised normal-only control (`normal_false_reject_rate <= 0.05`). *Verified live finding:* **`toothbrush` `cal_val` has `good = 18 < 19` ($k=19 > 18$), so `toothbrush` is ALSO `NOT_CALIBRATABLE_AT_TARGET_ALPHA` under B-Norm at $\alpha=0.05$!** Preserves anomaly blindness during calibration (no overfitting to known `252` `cal_val` defect types).
- **Alternative B-Sup (Supervised Operating-Point Calibration on `962` good + `252` anom):** Uses labeled anomalies in `cal_val` to optimize F1 / Recall subject to `normal_false_reject_rate <= 0.05` (or fit a `MinMaxScaler` / isotonic calibrator cleanly on `cal_val`). Higher anomaly sensitivity, at the risk of optimizing toward the `cal_val` defect mix.
- **Recommendation:** Include **both** B-Norm (unsupervised baseline parity with A2) and B-Sup (supervised operating point prior to Phase 6D hybrid fusion), clearly separated and registered under distinct `threshold_artifact_id`s — **or defer PatchCore Protocol B calibration entirely to Phase 6D if Phase 6C executes only A1, A2, and Track B YOLO11s**. **Awaiting explicit human selection.**

---

## Decision 4 — Track B Initialization (`yolo11s.pt` COCO vs Scratch `yolo11s.yaml`) & Multi-Seed Budget
- **Initialization:**
  - **Option 4A (Recommended):** Generic COCO pretrained **`yolo11s.pt`** (`use_case="generic_pretrained_initializer"`, fresh 73-class head). Avoids severe small-sample collapse across 32 rare defect classes (4–10 train images each). Zero MVTec defect leakage.
  - **Option 4B (Ablation Control):** Random scratch **`yolo11s.yaml`** (`pretrained=False`), isolated to quantify COCO pretraining lift (~60–90 min extra compute).
- **Multiple Seeds:**
  - **Option S1 (Recommended Full):** Sequential 3-seed run `seeds = [42, 123, 456]` (~3–4.5 hours total GPU time at `imgsz=640`, `epochs=120`) reporting mean ± std alongside 1,000-specimen test bootstrap CIs on seed `42`.
  - **Option S2 (Fast Single-Seed):** Single deterministic seed `42` (~60–90 min) with 1,000-specimen test bootstrap CIs; preserves compute time for Phase 6D fusion.

---

## Decision 5 — YOLO Image Resolution (`640` vs `800`) on RTX 2050 4 GB
- **`imgsz=640, batch=4, nbs=64` (Recommended Primary):** Safely stays inside ~2.0–2.5 GB VRAM with FP16 AMP enabled (`yolo11s`), eliminates `800px` `batch=8` OOM risks observed in historical `v2`, and leaves headroom on Windows display WDDM.
- **`imgsz=800, batch=2, nbs=64` (Secondary Resolution Ablation Only):** Feasible via gradient accumulation `32`, ~1.7x slower per epoch; test only as an explicit follow-up if tiny defects (`screw__manipulated_front`, `cable__cable_swap`) show scale starvation at `640`.
