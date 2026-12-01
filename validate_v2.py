"""
Post-training validation and comparison report.
Validates yolo11s_mvtec73_v2/weights/best.pt
Compares against yolo11n_mvtec73 baseline.
"""
import os, json, csv, shutil, hashlib
from datetime import datetime
from ultralytics import YOLO

# ─── Paths ───────────────────────────────────────────────────────────────────
OLD_PT  = r"runs/detect/runs/mvtec/yolo11n_mvtec73/weights/best.pt"
NEW_PT  = r"runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/weights/best.pt"
DATA    = "datasets_yolo/data.yaml"
REPORT_DIR = r"runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/comparison_report"
os.makedirs(REPORT_DIR, exist_ok=True)

# ─── Baseline metrics (from audit) ───────────────────────────────────────────
BASELINE = {
    "model": "yolo11n_mvtec73",
    "precision": 0.643,
    "recall": 0.525,
    "mAP50": 0.604,
    "mAP50_95": 0.397,
}

# Baseline per-class mAP50 from audit run
BASELINE_CLASS = {
    0: ("bottle__broken_large", 0.6200),
    1: ("bottle__broken_small", 0.5379),
    2: ("bottle__contamination", 0.8561),
    3: ("cable__bent_wire", 0.4983),
    4: ("cable__cable_swap", 0.1194),
    5: ("cable__combined", 0.0191),
    6: ("cable__cut_inner_insulation", 0.8300),
    7: ("cable__cut_outer_insulation", 0.5950),
    8: ("cable__missing_cable", 0.9950),
    9: ("cable__missing_wire", 0.5091),
    10: ("cable__poke_insulation", 0.4051),
    11: ("capsule__crack", 0.6565),
    12: ("capsule__faulty_imprint", 0.7450),
    13: ("capsule__poke", 0.4498),
    14: ("capsule__scratch", 0.2142),
    15: ("capsule__squeeze", 0.4141),
    16: ("carpet__color", 0.4950),
    17: ("carpet__cut", 0.9950),
    18: ("carpet__hole", 0.9125),
    19: ("carpet__metal_contamination", 0.9950),
    20: ("carpet__thread", 0.6126),
    21: ("grid__bent", 0.2298),
    22: ("grid__broken", 0.1772),
    23: ("grid__glue", 0.0476),
    24: ("grid__metal_contamination", 0.5211),
    25: ("grid__thread", 0.3702),
    26: ("hazelnut__crack", 0.5063),
    27: ("hazelnut__cut", 0.8561),
    28: ("hazelnut__hole", 0.9950),
    29: ("hazelnut__print", 0.4893),
    30: ("leather__color", 0.7450),
    31: ("leather__cut", 0.5633),
    32: ("leather__fold", 0.8630),
    33: ("leather__glue", 0.8450),
    34: ("leather__poke", 0.8283),
    35: ("metal_nut__bent", 0.6033),
    36: ("metal_nut__color", 0.6813),
    37: ("metal_nut__flip", 0.9950),
    38: ("metal_nut__scratch", 0.6537),
    39: ("pill__color", 0.5659),
    40: ("pill__combined", 0.1605),
    41: ("pill__contamination", 0.8450),
    42: ("pill__crack", 0.4638),
    43: ("pill__faulty_imprint", 0.3739),
    44: ("pill__pill_type", 0.9950),
    45: ("pill__scratch", 0.6415),
    46: ("screw__manipulated_front", 0.0076),
    47: ("screw__scratch_head", 0.7145),
    48: ("screw__scratch_neck", 0.6578),
    49: ("screw__thread_side", 0.2172),
    50: ("screw__thread_top", 0.4111),
    51: ("tile__crack", 0.8630),
    52: ("tile__glue_strip", 0.9950),
    53: ("tile__gray_stroke", 0.9950),
    54: ("tile__oil", 0.9950),
    55: ("tile__rough", 0.9950),
    56: ("toothbrush__defective", 0.5721),
    57: ("transistor__bent_lead", 0.6650),
    58: ("transistor__cut_lead", 0.5617),
    59: ("transistor__damaged_case", 0.6650),
    60: ("transistor__misplaced", 0.6617),
    61: ("wood__color", 0.7320),
    62: ("wood__combined", 0.1697),
    63: ("wood__hole", 0.1306),
    64: ("wood__liquid", 0.9950),
    65: ("wood__scratch", 0.8639),
    66: ("zipper__broken_teeth", 0.1419),
    67: ("zipper__combined", 0.1358),
    68: ("zipper__fabric_border", 0.9950),
    69: ("zipper__fabric_interior", 0.5569),
    70: ("zipper__rough", 0.9950),
    71: ("zipper__split_teeth", 0.4798),
    72: ("zipper__squeezed_teeth", 0.4308),
}

# Focus classes from spec
FOCUS_CLASSES = [
    "screw__manipulated_front",
    "cable__combined",
    "grid__glue",
    "cable__cable_swap",
    "wood__hole",
    "zipper__combined",
    "zipper__broken_teeth",
    "pill__combined",
    "wood__combined",
    "grid__broken",
]

def main():
    # ─── Validate new model ───────────────────────────────────────────────────────
    print("=" * 70)
    print("VALIDATING NEW MODEL: yolo11s_mvtec73_v2")
    print("=" * 70)

    assert os.path.exists(NEW_PT), f"ERROR: New best.pt not found: {NEW_PT}"
    print(f"New model path : {NEW_PT}")
    print(f"New model size : {os.path.getsize(NEW_PT):,} bytes")
    print(f"New model MD5  : {hashlib.md5(open(NEW_PT,'rb').read()).hexdigest()}")

    model = YOLO(NEW_PT)
    print("\nRunning validation on val split...")
    val_results = model.val(
        data=DATA,
        split="val",
        verbose=True,
        plots=True,
        save_json=False,
    )

    # Extract metrics
    new_P   = float(val_results.box.mp)
    new_R   = float(val_results.box.mr)
    new_map50 = float(val_results.box.map50)
    new_map5095 = float(val_results.box.map)
    new_f1  = 2 * new_P * new_R / (new_P + new_R) if (new_P + new_R) > 0 else 0.0

    print(f"\nNew model overall: P={new_P:.4f}  R={new_R:.4f}  mAP50={new_map50:.4f}  mAP50-95={new_map5095:.4f}  F1={new_f1:.4f}")

    # Per-class
    new_class_results = {}
    for i in range(len(val_results.names)):
        name = val_results.names[i]
        try:
            p = float(val_results.box.p[i])
            r = float(val_results.box.r[i])
            ap50 = float(val_results.box.ap50[i])
        except Exception:
            p, r, ap50 = 0.0, 0.0, 0.0
        new_class_results[i] = (name, p, r, ap50)

    # ─── Build comparison ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("PER-CLASS COMPARISON (Old mAP50 → New mAP50)")
    print("=" * 70)

    deltas = []
    for cls_id, (name, np, nr, nap) in new_class_results.items():
        old_name, oap = BASELINE_CLASS.get(cls_id, ("unknown", 0.0))
        delta = nap - oap
        deltas.append((cls_id, name, oap, nap, delta, np, nr))

    # Sort by improvement
    improved = sorted(deltas, key=lambda x: x[4], reverse=True)
    worsened = sorted(deltas, key=lambda x: x[4])
    current_weak = sorted(deltas, key=lambda x: x[3])

    print("\nTop 10 IMPROVED classes:")
    for i, (cid, name, old_ap, new_ap, delta, p, r) in enumerate(improved[:10], 1):
        arrow = "▲" if delta > 0 else "▼"
        print(f"  {i:2d}. {name:<40s} {old_ap:.3f} → {new_ap:.3f}  {arrow}{abs(delta):.3f}")

    print("\nTop 10 REMAINING WEAK classes (by new mAP50):")
    for i, (cid, name, old_ap, new_ap, delta, p, r) in enumerate(current_weak[:10], 1):
        print(f"  {i:2d}. {name:<40s}  mAP50={new_ap:.3f}  P={p:.3f}  R={r:.3f}")

    print("\nFocus class comparison:")
    focus_name_to_id = {v[0]: k for k, v in BASELINE_CLASS.items()}
    print(f"  {'Class':<40s} {'Old mAP50':>10} {'New mAP50':>10} {'Change':>10}")
    print(f"  {'-'*40} {'-'*10} {'-'*10} {'-'*10}")
    for fc in FOCUS_CLASSES:
        cid = focus_name_to_id.get(fc)
        if cid is not None and cid in new_class_results:
            _, np_, nr_, nap_ = new_class_results[cid]
            _, oap_ = BASELINE_CLASS[cid]
            delta_ = nap_ - oap_
            sign = "+" if delta_ >= 0 else ""
            print(f"  {fc:<40s} {oap_:>10.3f} {nap_:>10.3f} {sign}{delta_:>9.3f}")
        else:
            print(f"  {fc:<40s} NOT FOUND")

    # ─── Overall comparison table ─────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("OVERALL MODEL COMPARISON")
    print("=" * 70)
    print(f"  {'Metric':<20s} {'YOLO11n baseline':>18} {'YOLO11s improved':>18} {'Change':>10}")
    print(f"  {'-'*20} {'-'*18} {'-'*18} {'-'*10}")
    def row(name, old, new):
        d = new - old
        sign = "+" if d >= 0 else ""
        print(f"  {name:<20s} {old:>18.3f} {new:>18.3f} {sign}{d:>9.3f}")

    row("Precision", BASELINE["precision"], new_P)
    row("Recall",    BASELINE["recall"],    new_R)
    row("mAP50",     BASELINE["mAP50"],     new_map50)
    row("mAP50-95",  BASELINE["mAP50_95"],  new_map5095)
    b_f1 = 2*BASELINE["precision"]*BASELINE["recall"]/(BASELINE["precision"]+BASELINE["recall"])
    row("F1",        b_f1,                  new_f1)

    # ─── Save JSON report ────────────────────────────────────────────────────────
    report = {
        "timestamp": datetime.now().isoformat(),
        "new_model": NEW_PT,
        "old_model": OLD_PT,
        "overall": {
            "baseline": BASELINE,
            "new": {"precision": new_P, "recall": new_R, "mAP50": new_map50, "mAP50_95": new_map5095, "F1": new_f1},
        },
        "per_class": {
            str(cid): {
                "name": name, "old_mAP50": BASELINE_CLASS[cid][1],
                "new_mAP50": nap, "delta": nap - BASELINE_CLASS[cid][1],
                "new_P": np_, "new_R": nr_
            }
            for cid, (name, np_, nr_, nap) in new_class_results.items()
            if cid in BASELINE_CLASS
        },
        "focus_classes": {
            fc: {
                "old_mAP50": BASELINE_CLASS[focus_name_to_id[fc]][1],
                "new_mAP50": new_class_results[focus_name_to_id[fc]][3],
                "delta": new_class_results[focus_name_to_id[fc]][3] - BASELINE_CLASS[focus_name_to_id[fc]][1],
            }
            for fc in FOCUS_CLASSES if fc in focus_name_to_id and focus_name_to_id[fc] in new_class_results
        }
    }

    json_path = os.path.join(REPORT_DIR, "comparison_report.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n[SAVED] JSON report: {json_path}")

    # ─── Copy key plots ───────────────────────────────────────────────────────────
    val_dir = os.path.dirname(os.path.dirname(NEW_PT))  # runs/mvtec/yolo11s_mvtec73_v2/
    for fname in ["confusion_matrix.png", "confusion_matrix_normalized.png",
                  "BoxPR_curve.png", "BoxF1_curve.png", "BoxP_curve.png",
                  "BoxR_curve.png", "results.png"]:
        src = os.path.join(val_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(REPORT_DIR, fname))
            print(f"[SAVED] {fname}")

    print("\n[DONE] Validation and comparison complete.")
    print(f"[DONE] Report saved to: {REPORT_DIR}")

if __name__ == '__main__':
    main()
