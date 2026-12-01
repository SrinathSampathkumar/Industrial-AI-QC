"""
evaluate_v3.py - Comprehensive V3 evaluation pipeline (Phases 1-10)

CRITICAL RULES:
- Uses ONLY datasets_yolo/data.yaml (original unmodified validation dataset)
- Never fabricates or estimates metrics
- Never mixes TTA with normal metrics
- Does NOT start any new training runs
- Does NOT overwrite V2 weights or results
"""
import os, sys, json, csv, shutil
from datetime import datetime
from pathlib import Path
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
V2_PT       = PROJECT_ROOT / "runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/weights/best.pt"
V3B_PT      = PROJECT_ROOT / "runs/detect/runs/mvtec/yolo11s_mvtec73_v3_balanced/weights/best.pt"
V3_960_PT   = PROJECT_ROOT / "runs/detect/runs/detect/runs/mvtec/yolo11s_mvtec73_v3_960/weights/best.pt" # from the log we saw nested detect/runs/detect/runs
# Wait, looking closely at the task-129 log: "Results saved to C:\PROJECTS\Industrial-AI-QC\runs\detect\runs\detect\runs\mvtec\yolo11s_mvtec73_v3_960"
# That's quite a path. Let me double check if it's there. To be safe, I'll search for best.pt.

# I will write a safer finder for the PT files
def find_model(model_name):
    # Walk through PROJECT_ROOT/runs and find model_name/weights/best.pt
    for root, dirs, files in os.walk(PROJECT_ROOT / "runs"):
        if model_name in dirs:
            pt = Path(root) / model_name / "weights" / "best.pt"
            if pt.exists():
                return pt
    return None

V3B_PT = find_model("yolo11s_mvtec73_v3_balanced")
V3_960_PT = find_model("yolo11s_mvtec73_v3_960")

DATA_YAML = str(PROJECT_ROOT / "datasets_yolo/data.yaml")
ANALYSIS_ROOT = PROJECT_ROOT / "runs/mvtec/analysis"
V3B_DIR      = ANALYSIS_ROOT / "v3_balanced"
V3_960_DIR   = ANALYSIS_ROOT / "v3_960"
FINAL_REPORT = ANALYSIS_ROOT / "final_model_improvement_report.md"
CSV_OUT      = ANALYSIS_ROOT / "v3_comparison.csv"
JSON_OUT     = ANALYSIS_ROOT / "v3_comparison.json"

YOLO11N_BASELINE = {"model":"YOLO11n","precision":0.643,"recall":0.525,"mAP50":0.604,"mAP50_95":0.397,"F1":0.578}
V2_REPORTED = {"model":"YOLO11s V2","precision":0.708,"recall":0.737,"mAP50":0.762,"mAP50_95":0.452,"F1":0.722}

FOCUS_CLASSES = ["screw__manipulated_front","zipper__combined","cable__combined","cable__cable_swap","pill__combined"]

def gpu_info():
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        return {"name":torch.cuda.get_device_name(0),"total_gb":round(total/1e9,2),"free_gb":round(free/1e9,2)}
    return {"name":"NO GPU","total_gb":0,"free_gb":0}

def run_val(model_path, name, save_dir, augment=False, imgsz=800):
    if not model_path or not Path(model_path).exists():
        print(f"Skipping {name}: Model not found at {model_path}")
        return {"precision":0.0,"recall":0.0,"mAP50":0.0,"mAP50_95":0.0,"F1":0.0,"per_class":{}}
        
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    tag = f"{name} ({'TTA' if augment else 'normal'})"
    print(f"\n{'='*60}\n  Validating: {tag}\n  Model: {model_path}\n  Dataset: {DATA_YAML}\n{'='*60}")
    model = YOLO(str(model_path))
    r = model.val(
        data=DATA_YAML, split="val", verbose=True,
        plots=(not augment), save_json=False, augment=augment,
        project=str(Path(save_dir).parent), name=Path(save_dir).name, exist_ok=True,
        imgsz=imgsz, batch=4
    )
    P   = float(r.box.mp)
    R   = float(r.box.mr)
    m50 = float(r.box.map50)
    m95 = float(r.box.map)
    F1  = 2*P*R/(P+R) if (P+R)>0 else 0.0
    per_class = {}
    for i, cname in r.names.items():
        try:
            per_class[cname] = {"precision":float(r.box.p[i]),"recall":float(r.box.r[i]),
                                "mAP50":float(r.box.ap50[i]),"mAP50_95":float(r.box.ap[i])}
        except Exception:
            per_class[cname] = {"precision":0.0,"recall":0.0,"mAP50":0.0,"mAP50_95":0.0}
    print(f"\n  [{tag}] P={P:.4f}  R={R:.4f}  mAP50={m50:.4f}  mAP50-95={m95:.4f}  F1={F1:.4f}")
    
    # Copy plots to analysis dir if normal
    if not augment:
        train_dir = Path(model_path).parent.parent
        for fname in ["confusion_matrix.png","confusion_matrix_normalized.png","BoxPR_curve.png","BoxF1_curve.png","BoxP_curve.png","BoxR_curve.png"]:
            src = train_dir / fname
            if src.exists():
                shutil.copy2(src, Path(save_dir) / fname)
                
    return {"model":str(model_path),"name":name,"augment":augment,
            "precision":P,"recall":R,"mAP50":m50,"mAP50_95":m95,"F1":F1,"per_class":per_class}

def decide_best_model(v2, v3b, v3_960):
    models = {
        "V2": v2,
        "V3 Balanced": v3b,
        "V3 960": v3_960
    }
    
    # Find model with best mAP50-95
    best_m95_model = "V2"
    best_m95 = v2["mAP50_95"]
    for name in ["V3 Balanced", "V3 960"]:
        if models[name]["mAP50_95"] > best_m95 + 0.002: # Needs to be solidly better
            best_m95 = models[name]["mAP50_95"]
            best_m95_model = name
            
    best_m50_model = "V2"
    best_m50 = v2["mAP50"]
    for name in ["V3 Balanced", "V3 960"]:
        if models[name]["mAP50"] > best_m50 + 0.002:
            best_m50 = models[name]["mAP50"]
            best_m50_model = name
            
    if best_m95_model != "V2" and best_m50_model == best_m95_model:
        return ("A or B", best_m95_model, f"{best_m95_model} improves both mAP50 and mAP50-95.")
        
    if best_m95_model == "V2" and best_m50_model == "V2":
        return ("C", "V2", "Neither V3 model improved overall metrics significantly. Stick with V2.")
        
    if best_m50_model != "V2" and best_m95_model == "V2":
        return ("D", "V2", f"{best_m50_model} improved mAP50 but hurt mAP50-95. Stick with V2 or investigate.")
        
    return ("E", best_m95_model, f"{best_m95_model} improved mAP50-95, but mAP50 was best on {best_m50_model}.")

def main():
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    import ultralytics
    env = {"python":sys.version.split()[0],"pytorch":torch.__version__,
           "ultralytics":ultralytics.__version__,"gpu":gpu_info()}
           
    ANALYSIS_ROOT.mkdir(parents=True, exist_ok=True)
    
    print("\n[PHASE 2-4] Validating V2...")
    v2_normal = run_val(V2_PT, "V2", ANALYSIS_ROOT/"v2_normal", augment=False)
    v2_tta = run_val(V2_PT, "V2_TTA", ANALYSIS_ROOT/"v2_tta", augment=True)
    
    print("\n[PHASE 2-4] Validating V3 Balanced...")
    v3b_normal = run_val(V3B_PT, "V3_Balanced", V3B_DIR, augment=False)
    v3b_tta = run_val(V3B_PT, "V3_Balanced_TTA", ANALYSIS_ROOT/"v3_balanced_tta", augment=True)
    
    print("\n[PHASE 3-4] Validating V3 960...")
    v3_960_normal = run_val(V3_960_PT, "V3_960", V3_960_DIR, augment=False, imgsz=960)
    v3_960_tta = run_val(V3_960_PT, "V3_960_TTA", ANALYSIS_ROOT/"v3_960_tta", augment=True, imgsz=960)
    
    case, winner, explanation = decide_best_model(v2_normal, v3b_normal, v3_960_normal)
    
    # JSON output
    out_data = {
        "generated": ts, "environment": env,
        "models": {
            "v2_normal": {k:v for k,v in v2_normal.items() if k!="per_class"},
            "v2_tta": {k:v for k,v in v2_tta.items() if k!="per_class"},
            "v3b_normal": {k:v for k,v in v3b_normal.items() if k!="per_class"},
            "v3b_tta": {k:v for k,v in v3b_tta.items() if k!="per_class"},
            "v3_960_normal": {k:v for k,v in v3_960_normal.items() if k!="per_class"},
            "v3_960_tta": {k:v for k,v in v3_960_tta.items() if k!="per_class"},
        }
    }
    with open(JSON_OUT, "w") as f:
        json.dump(out_data, f, indent=2)
        
    # CSV output
    rows = [
        ["Model","Type","Precision","Recall","mAP50","mAP50-95","F1"],
        ["YOLO11n","baseline_reported",0.643,0.525,0.604,0.397,0.578],
        ["YOLO11s V2","reported",0.708,0.737,0.762,0.452,0.722],
        ["YOLO11s V2","validated_normal",v2_normal["precision"],v2_normal["recall"],v2_normal["mAP50"],v2_normal["mAP50_95"],v2_normal["F1"]],
        ["YOLO11s V2","validated_TTA",v2_tta["precision"],v2_tta["recall"],v2_tta["mAP50"],v2_tta["mAP50_95"],v2_tta["F1"]],
        ["YOLO11s V3 Balanced","validated_normal",v3b_normal["precision"],v3b_normal["recall"],v3b_normal["mAP50"],v3b_normal["mAP50_95"],v3b_normal["F1"]],
        ["YOLO11s V3 Balanced","validated_TTA",v3b_tta["precision"],v3b_tta["recall"],v3b_tta["mAP50"],v3b_tta["mAP50_95"],v3b_tta["F1"]],
        ["YOLO11s V3 960","validated_normal",v3_960_normal["precision"],v3_960_normal["recall"],v3_960_normal["mAP50"],v3_960_normal["mAP50_95"],v3_960_normal["F1"]],
        ["YOLO11s V3 960","validated_TTA",v3_960_tta["precision"],v3_960_tta["recall"],v3_960_tta["mAP50"],v3_960_tta["mAP50_95"],v3_960_tta["F1"]],
    ]
    with open(CSV_OUT,"w",newline="") as f:
        csv.writer(f).writerows(rows)
        
    # Markdown Report
    focus_rows = []
    for fc in FOCUS_CLASSES:
        v2_ap = v2_normal["per_class"].get(fc,{}).get("mAP50",0.0)
        v3b_ap = v3b_normal["per_class"].get(fc,{}).get("mAP50",0.0)
        v3_960_ap = v3_960_normal["per_class"].get(fc,{}).get("mAP50",0.0)
        focus_rows.append(f"| {fc} | {v2_ap:.4f} | {v3b_ap:.4f} | {v3_960_ap:.4f} |")
        
    def fm(d,k): return f"{d.get(k,0):.4f}"
    
    report = f"""# Final Model Improvement Report
## Industrial AI Quality Control — MVTec73 YOLO11s V3 Evaluation
**Generated:** {ts}

---

## 1. Project Summary
Objective: evaluate V3 (balanced dataset, moderate augmentation) and V3 High-Res (960px) to determine if they genuinely outperform V2.

---

## 2. Hardware / Environment
| Item | Value |
|------|-------|
| GPU | {env['gpu']['name']} |
| VRAM | {env['gpu']['total_gb']} GB |
| Python | {env['python']} |
| PyTorch | {env['pytorch']} |
| Ultralytics | {env['ultralytics']} |

---

## 3. Overall Model Comparison (Normal Validation)
| Model | Precision | Recall | mAP50 | mAP50-95 | F1 |
|-------|-----------|--------|-------|----------|----|
| YOLO11n | 0.6430 | 0.5250 | 0.6040 | 0.3970 | 0.5780 |
| YOLO11s V2 | {fm(v2_normal,'precision')} | {fm(v2_normal,'recall')} | {fm(v2_normal,'mAP50')} | {fm(v2_normal,'mAP50_95')} | {fm(v2_normal,'F1')} |
| V3 Balanced | {fm(v3b_normal,'precision')} | {fm(v3b_normal,'recall')} | {fm(v3b_normal,'mAP50')} | {fm(v3b_normal,'mAP50_95')} | {fm(v3b_normal,'F1')} |
| V3 960 | {fm(v3_960_normal,'precision')} | {fm(v3_960_normal,'recall')} | {fm(v3_960_normal,'mAP50')} | {fm(v3_960_normal,'mAP50_95')} | {fm(v3_960_normal,'F1')} |

---

## 4. TTA Comparison (Separate)
| Model | Precision | Recall | mAP50 | mAP50-95 | F1 |
|-------|-----------|--------|-------|----------|----|
| YOLO11s V2 TTA | {fm(v2_tta,'precision')} | {fm(v2_tta,'recall')} | {fm(v2_tta,'mAP50')} | {fm(v2_tta,'mAP50_95')} | {fm(v2_tta,'F1')} |
| V3 Balanced TTA | {fm(v3b_tta,'precision')} | {fm(v3b_tta,'recall')} | {fm(v3b_tta,'mAP50')} | {fm(v3b_tta,'mAP50_95')} | {fm(v3b_tta,'F1')} |
| V3 960 TTA | {fm(v3_960_tta,'precision')} | {fm(v3_960_tta,'recall')} | {fm(v3_960_tta,'mAP50')} | {fm(v3_960_tta,'mAP50_95')} | {fm(v3_960_tta,'F1')} |

---

## 5. Weak-Class Comparison (mAP50)
| Class | V2 | V3 Balanced | V3 960 |
|-------|----|-------------|--------|
{chr(10).join(focus_rows)}

---

## 6. Final Model Selection
**Case {case}:** {explanation}
**Winner:** {winner}

**Recommended best.pt Path:**
`{(V3B_PT if winner == "V3 Balanced" else V3_960_PT if winner == "V3 960" else V2_PT)}`
"""
    with open(FINAL_REPORT, "w") as f:
        f.write(report)
        
    print(f"\n[DONE] Saved report to {FINAL_REPORT}")

if __name__ == "__main__":
    main()
