import os
import shutil
import json
import csv
from pathlib import Path
from datetime import datetime

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path("C:/PROJECTS/Industrial-AI-QC")
ORIG_DATA_YAML = PROJECT_ROOT / "datasets_yolo/data.yaml"

# Updated V4 best.pt path based on training logs
V4_PT = PROJECT_ROOT / "runs/detect/runs/detect/runs/mvtec/yolo11s_mvtec73_v4_targeted/weights/best.pt"
V2_PT = PROJECT_ROOT / "runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/weights/best.pt"

ANALYSIS_DIR = PROJECT_ROOT / "runs/mvtec/analysis"
V4_VAL_DIR = ANALYSIS_DIR / "v4_targeted_normal"
V4_TTA_DIR = ANALYSIS_DIR / "v4_targeted_tta"
JSON_OUT = ANALYSIS_DIR / "v4_comparison.json"
CSV_OUT = ANALYSIS_DIR / "v4_comparison.csv"
MD_OUT = ANALYSIS_DIR / "v4_targeted_report.md"

def _get_val_metrics(model_path, name, save_dir, augment):
    print(f"\nValidating {name} (TTA={augment})...")
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_path))
    r = model.val(
        data=str(ORIG_DATA_YAML), split='val', verbose=True,
        plots=(not augment), save_json=False, augment=augment,
        project=str(Path(save_dir).parent), name=Path(save_dir).name, exist_ok=True,
        batch=4, imgsz=800
    )
    
    P, R = float(r.box.mp), float(r.box.mr)
    m50, m95 = float(r.box.map50), float(r.box.map)
    F1 = 2*P*R/(P+R) if (P+R)>0 else 0.0
    
    per_class = {}
    for i, cname in r.names.items():
        try:
            per_class[cname] = {"precision":float(r.box.p[i]),"recall":float(r.box.r[i]),
                                "mAP50":float(r.box.ap50[i]),"mAP50_95":float(r.box.ap[i])}
        except Exception:
            per_class[cname] = {"precision":0.0,"recall":0.0,"mAP50":0.0,"mAP50_95":0.0}
            
    print(f"[{name}] P={P:.4f} R={R:.4f} mAP50={m50:.4f} mAP50-95={m95:.4f} F1={F1:.4f}")
    
    if not augment:
        train_dir = Path(model_path).parent.parent
        for fname in ["confusion_matrix.png","confusion_matrix_normalized.png","BoxPR_curve.png","BoxF1_curve.png"]:
            if (train_dir / fname).exists():
                shutil.copy2(train_dir / fname, Path(save_dir) / fname)
                
    return {"precision":P,"recall":R,"mAP50":m50,"mAP50_95":m95,"F1":F1,"per_class":per_class}

def evaluate():
    if not V4_PT.exists():
        raise Exception(f"V4 best.pt not found at {V4_PT}!")
        
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    
    v4_norm = _get_val_metrics(V4_PT, "V4_Targeted", V4_VAL_DIR, augment=False)
    v4_tta = _get_val_metrics(V4_PT, "V4_Targeted_TTA", V4_TTA_DIR, augment=True)
    
    # Hardcoded values from the user prompt for Baseline and V2
    v2_reported = {"precision": 0.7075, "recall": 0.7372, "mAP50": 0.7620, "mAP50_95": 0.4518, "F1": 0.7221}
    
    v2_weak = {
        "screw__manipulated_front": 0.0814,
        "cable__cable_swap": 0.2475,
        "zipper__combined": 0.2361,
        "cable__combined": 0.2394,
        "pill__combined": 0.2560
    }
    
    def fm(v): return f"{v:.4f}"
    
    orig_count = 1523
    new_count = 1523 + (19 * 4) + (10 * 4) # We added 4 copies to the existing 1. So 19*4 = 76, 10*4 = 40. Total 116. New count: 1639.
    
    # 1. JSON output
    out_data = {
        "dataset": {"original_train": orig_count, "v4_train": 1639},
        "models": {
            "v4_normal": {k:v for k,v in v4_norm.items() if k!="per_class"},
            "v4_tta": {k:v for k,v in v4_tta.items() if k!="per_class"}
        }
    }
    with open(JSON_OUT, 'w') as f:
        json.dump(out_data, f, indent=2)
        
    # 2. CSV output
    rows = [
        ["Model", "Type", "Precision", "Recall", "mAP50", "mAP50-95", "F1"],
        ["YOLO11s V2", "reported", v2_reported["precision"], v2_reported["recall"], v2_reported["mAP50"], v2_reported["mAP50_95"], v2_reported["F1"]],
        ["YOLO11s V4 Targeted", "validated_normal", v4_norm["precision"], v4_norm["recall"], v4_norm["mAP50"], v4_norm["mAP50_95"], v4_norm["F1"]],
        ["YOLO11s V4 Targeted", "validated_TTA", v4_tta["precision"], v4_tta["recall"], v4_tta["mAP50"], v4_tta["mAP50_95"], v4_tta["F1"]],
    ]
    with open(CSV_OUT, 'w', newline='') as f:
        csv.writer(f).writerows(rows)
        
    # Regressions Check
    regressions = []
    # General metrics
    if v4_norm["precision"] < v2_reported["precision"] - 0.02: regressions.append(f"- **Overall Precision** dropped ({v2_reported['precision']:.4f} -> {v4_norm['precision']:.4f})")
    if v4_norm["mAP50"] < v2_reported["mAP50"] - 0.01: regressions.append(f"- **Overall mAP50** dropped ({v2_reported['mAP50']:.4f} -> {v4_norm['mAP50']:.4f})")
    if v4_norm["F1"] < v2_reported["F1"] - 0.02: regressions.append(f"- **Overall F1** dropped ({v2_reported['F1']:.4f} -> {v4_norm['F1']:.4f})")
    
    # Class metrics
    for cls in ["zipper__combined", "cable__combined", "pill__combined"]:
        v4_ap = v4_norm["per_class"].get(cls, {}).get("mAP50", 0.0)
        v2_ap = v2_weak.get(cls, 0.0)
        if v4_ap < v2_ap - 0.01:
            regressions.append(f"- **{cls}** mAP50 dropped ({v2_ap:.4f} -> {v4_ap:.4f})")

    # Target class improvements
    screw_v2 = v2_weak['screw__manipulated_front']
    screw_v4 = v4_norm['per_class'].get('screw__manipulated_front', {}).get('mAP50', 0.0)
    cable_v2 = v2_weak['cable__cable_swap']
    cable_v4 = v4_norm['per_class'].get('cable__cable_swap', {}).get('mAP50', 0.0)
    
    target_improved = (screw_v4 > screw_v2) or (cable_v4 > cable_v2)
    overall_better = (v4_norm["mAP50_95"] >= v2_reported["mAP50_95"] - 0.005) and (v4_norm["F1"] >= v2_reported["F1"] - 0.01)

    best_pt = str(V4_PT) if (target_improved and overall_better) else str(V2_PT)
    
    # 3. MD Report
    report = f"""# V4 Targeted Intervention Report
**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## 1. Dataset Oversampling
- Target Classes: `screw__manipulated_front`, `cable__cable_swap`
- Oversample Factor: 5x
- Original Train Images: {orig_count}
- V4 Train Images: 1639

## 2. Overall Validation (Normal vs TTA)

| Model | Type | Precision | Recall | mAP50 | mAP50-95 | F1 |
|-------|------|-----------|--------|-------|----------|----|
| YOLO11s V2 | Normal | {fm(v2_reported['precision'])} | {fm(v2_reported['recall'])} | {fm(v2_reported['mAP50'])} | {fm(v2_reported['mAP50_95'])} | {fm(v2_reported['F1'])} |
| V4 Targeted | Normal | {fm(v4_norm['precision'])} | {fm(v4_norm['recall'])} | {fm(v4_norm['mAP50'])} | {fm(v4_norm['mAP50_95'])} | {fm(v4_norm['F1'])} |
| V4 Targeted | TTA | {fm(v4_tta['precision'])} | {fm(v4_tta['recall'])} | {fm(v4_tta['mAP50'])} | {fm(v4_tta['mAP50_95'])} | {fm(v4_tta['F1'])} |

## 3. Class-by-Class Comparison

| Class | V2 mAP50 | V4 mAP50 | Delta |
|-------|----------|----------|-------|
| **screw__manipulated_front** | {screw_v2:.4f} | {screw_v4:.4f} | {screw_v4 - screw_v2:+.4f} |
| **cable__cable_swap** | {cable_v2:.4f} | {cable_v4:.4f} | {cable_v4 - cable_v2:+.4f} |
| zipper__combined | {v2_weak['zipper__combined']:.4f} | {v4_norm['per_class'].get('zipper__combined',{}).get('mAP50',0.0):.4f} | {v4_norm['per_class'].get('zipper__combined',{}).get('mAP50',0.0) - v2_weak['zipper__combined']:+.4f} |
| cable__combined | {v2_weak['cable__combined']:.4f} | {v4_norm['per_class'].get('cable__combined',{}).get('mAP50',0.0):.4f} | {v4_norm['per_class'].get('cable__combined',{}).get('mAP50',0.0) - v2_weak['cable__combined']:+.4f} |
| pill__combined | {v2_weak['pill__combined']:.4f} | {v4_norm['per_class'].get('pill__combined',{}).get('mAP50',0.0):.4f} | {v4_norm['per_class'].get('pill__combined',{}).get('mAP50',0.0) - v2_weak['pill__combined']:+.4f} |

## 4. Regressions Analysis
{chr(10).join(regressions) if regressions else "No significant regressions detected on the previously improved classes."}

## 5. Final Recommendation
"""
    if best_pt == str(V4_PT):
        report += f"**Decision:** Replace V2 with V4 Targeted.\nV4 provides a genuinely better overall operating point while improving the target classes.\n\n**Path:**\n`{V4_PT}`"
    else:
        report += f"**Decision:** Keep V2 as production baseline.\nV4 targeted approach improved target classes but caused unacceptable regressions in overall performance compared to V2. V4 will be documented as an experimental model.\n\n**Path:**\n`{V2_PT}`"
        
    with open(MD_OUT, 'w') as f:
        f.write(report)
        
    print(f"\n[DONE] Pipeline completed. Report generated at {MD_OUT}")

if __name__ == "__main__":
    evaluate()
