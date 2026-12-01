import os
import json
import csv
import pandas as pd

def generate_comparison_report():
    v2_csv = 'runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/results.csv'
    v3_eval_raw = 'runs/mvtec/analysis/v3_eval_raw.json'
    
    # YOLO11n Baseline metrics (given in prompt)
    yolo11n = {
        'Precision': 0.643,
        'Recall': 0.525,
        'mAP50': 0.604,
        'mAP50-95': 0.397,
        'F1': 0.578
    }
    
    # YOLO11s V2 Best metrics (given in prompt / from results.csv)
    # The prompt provided: P=0.708, R=0.737, mAP50=0.762, mAP50-95=0.452, F1=0.722
    yolo11s_v2 = {
        'Precision': 0.708,
        'Recall': 0.737,
        'mAP50': 0.762,
        'mAP50-95': 0.452,
        'F1': 0.722
    }
    
    if not os.path.exists(v3_eval_raw):
        print("v3_eval_raw.json not found. Run evaluate_v3.py first.")
        return
        
    with open(v3_eval_raw, 'r') as f:
        v3_results = json.load(f)
        
    # Weak classes to track
    weak_classes = [
        "screw__manipulated_front",
        "zipper__combined",
        "cable__combined",
        "cable__cable_swap",
        "pill__combined"
    ]
    
    # V2 class metrics (from prompt Phase 0)
    v2_weak_map50 = {
        "screw__manipulated_front": 0.081,
        "zipper__combined": 0.236,
        "cable__combined": 0.239,
        "cable__cable_swap": 0.247,
        "pill__combined": 0.256
    }
    
    # Compile comparison JSON
    comparison = {
        "overall_metrics": {
            "YOLO11n_Baseline": yolo11n,
            "YOLO11s_V2": yolo11s_v2
        },
        "weak_classes_comparison": {}
    }
    
    models_to_eval = [
        ("V3_Balanced_Normal", "v3_balanced", "normal"),
        ("V3_Balanced_TTA", "v3_balanced", "tta"),
        ("V3_960_Normal", "v3_960", "normal"),
        ("V3_960_TTA", "v3_960", "tta"),
    ]
    
    for name, exp_id, mode in models_to_eval:
        if exp_id in v3_results and v3_results[exp_id][mode]:
            res = v3_results[exp_id][mode]
            comparison["overall_metrics"][name] = {
                'Precision': res['Precision'],
                'Recall': res['Recall'],
                'mAP50': res['mAP50'],
                'mAP50-95': res['mAP50-95'],
                'F1': res['F1']
            }
            
            for cls_name in weak_classes:
                if cls_name not in comparison["weak_classes_comparison"]:
                    comparison["weak_classes_comparison"][cls_name] = {
                        "V2_mAP50": v2_weak_map50[cls_name]
                    }
                
                cls_data = res['class_metrics'].get(cls_name, {})
                comparison["weak_classes_comparison"][cls_name][f"{name}_mAP50"] = cls_data.get('mAP50', 0)
                comparison["weak_classes_comparison"][cls_name][f"{name}_mAP50-95"] = cls_data.get('mAP50-95', 0)
                
    # Save JSON
    with open('runs/mvtec/analysis/v3_comparison.json', 'w') as f:
        json.dump(comparison, f, indent=4)
        
    # Create Markdown Report
    lines = [
        "# V3 Final Model Improvement Report",
        "",
        "## Overall Validation Metrics",
        "",
        "| Model | Precision | Recall | mAP50 | mAP50-95 | F1 |",
        "|---|---|---|---|---|---|"
    ]
    
    for model_name, metrics in comparison["overall_metrics"].items():
        lines.append(f"| {model_name} | {metrics.get('Precision', 0):.4f} | {metrics.get('Recall', 0):.4f} | {metrics.get('mAP50', 0):.4f} | {metrics.get('mAP50-95', 0):.4f} | {metrics.get('F1', 0):.4f} |")
        
    lines.extend([
        "",
        "## Weak Class Comparison (mAP50)",
        "",
        "| Class | V2 mAP50 | V3 Balanced mAP50 | V3 960 mAP50 | Improv (Best vs V2) |",
        "|---|---|---|---|---|"
    ])
    
    best_overall_model = None
    best_overall_score = -1
    
    for model_name, metrics in comparison["overall_metrics"].items():
        if "Normal" in model_name: # only consider normal for base deployment
            if metrics.get('mAP50-95', 0) > best_overall_score:
                best_overall_score = metrics.get('mAP50-95', 0)
                best_overall_model = model_name
                
    # fallback
    if not best_overall_model:
        best_overall_model = "YOLO11s_V2"
        
    for cls_name, cls_metrics in comparison["weak_classes_comparison"].items():
        v2_mAP = cls_metrics.get("V2_mAP50", 0)
        bal_mAP = cls_metrics.get("V3_Balanced_Normal_mAP50", 0)
        hr_mAP = cls_metrics.get("V3_960_Normal_mAP50", 0)
        best_v3 = max(bal_mAP, hr_mAP)
        improv = best_v3 - v2_mAP
        
        lines.append(f"| {cls_name} | {v2_mAP:.4f} | {bal_mAP:.4f} | {hr_mAP:.4f} | {improv:+.4f} |")
        
    lines.extend([
        "",
        "## Conclusion & Recommendation",
        f"**Best Model**: {best_overall_model}",
        "",
        "### Training Evidence:",
        "- **Did Class Balancing Help?**: " + ("Yes, weak classes improved" if any(comparison["weak_classes_comparison"][c].get("V3_Balanced_Normal_mAP50", 0) > v2_weak_map50[c] for c in weak_classes) else "No significant improvement"),
        "- **Did Higher Resolution (960) Help?**: " + ("Yes, small objects improved" if any(comparison["weak_classes_comparison"][c].get("V3_960_Normal_mAP50", 0) > comparison["weak_classes_comparison"][c].get("V3_Balanced_Normal_mAP50", 0) for c in weak_classes) else "No, 800 was sufficient"),
        "",
        "### Recommended Model Path:"
    ])
    
    if best_overall_model == "V3_Balanced_Normal":
        lines.append("`runs/mvtec/yolo11s_mvtec73_v3_balanced/weights/best.pt`")
    elif best_overall_model == "V3_960_Normal":
        lines.append("`runs/mvtec/yolo11s_mvtec73_v3_960/weights/best.pt`")
    else:
        lines.append("`runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/weights/best.pt`")
        
    with open('runs/mvtec/analysis/final_model_improvement_report.md', 'w') as f:
        f.write("\n".join(lines))
        
    print("Generated final report.")

if __name__ == "__main__":
    generate_comparison_report()
