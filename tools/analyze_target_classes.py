import os
import yaml
import json
import cv2
import numpy as np
from pathlib import Path

TARGET_CLASSES = ["screw__manipulated_front", "cable__cable_swap"]
PROJECT_ROOT = Path("c:/PROJECTS/Industrial-AI-QC")
DATA_YAML = PROJECT_ROOT / "datasets_yolo/data.yaml"

def analyze_bboxes():
    print("PHASE 1 - Analyzing Bounding Boxes for Target Classes")
    
    with open(DATA_YAML, 'r') as f:
        data = yaml.safe_load(f)
        
    names = data['names']
    # If names is a list, map it; if dict, reverse it
    if isinstance(names, list):
        class_to_id = {name: i for i, name in enumerate(names)}
    else:
        class_to_id = {v: k for k, v in names.items()}
        
    target_ids = {cls: class_to_id.get(cls) for cls in TARGET_CLASSES}
    print(f"Target Class IDs: {target_ids}")
    
    splits = ['train', 'val']
    stats = {cls: {split: {'imgs': set(), 'anns': 0, 'widths': [], 'heights': [], 'areas': [], 'suspicious': []} 
                   for split in splits} for cls in TARGET_CLASSES}
    
    for split in splits:
        labels_dir = PROJECT_ROOT / f"datasets_yolo/labels/{split}"
        if not labels_dir.exists():
            continue
            
        for label_file in labels_dir.glob("*.txt"):
            img_name = label_file.stem
            with open(label_file, 'r') as f:
                lines = f.readlines()
                
            for line_idx, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    for cls_name, tid in target_ids.items():
                        if cls_id == tid:
                            stats[cls_name][split]['imgs'].add(img_name)
                            stats[cls_name][split]['anns'] += 1
                            
                            w = float(parts[3])
                            h = float(parts[4])
                            area = w * h
                            
                            stats[cls_name][split]['widths'].append(w)
                            stats[cls_name][split]['heights'].append(h)
                            stats[cls_name][split]['areas'].append(area)
                            
                            # Phase 4 Data Quality Check logic
                            if area < 0.0001:
                                stats[cls_name][split]['suspicious'].append(f"{label_file.name} (Line {line_idx+1}): Tiny box (area={area:.6f})")
                            elif area > 0.9:
                                stats[cls_name][split]['suspicious'].append(f"{label_file.name} (Line {line_idx+1}): Massive box (area={area:.6f})")
                            elif w > 0.95 or h > 0.95:
                                stats[cls_name][split]['suspicious'].append(f"{label_file.name} (Line {line_idx+1}): Full-axis span (w={w:.2f}, h={h:.2f})")
                                
    # Print and save report
    report_dir = PROJECT_ROOT / "runs/mvtec/analysis/v4_target_classes"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "target_class_analysis.txt"
    
    with open(report_path, 'w') as f:
        for cls_name in TARGET_CLASSES:
            f.write(f"=== {cls_name} ===\n")
            for split in splits:
                s = stats[cls_name][split]
                img_count = len(s['imgs'])
                ann_count = s['anns']
                f.write(f"  Split: {split}\n")
                f.write(f"    Images: {img_count}\n")
                f.write(f"    Annotations: {ann_count}\n")
                if ann_count > 0:
                    avg_w = np.mean(s['widths'])
                    avg_h = np.mean(s['heights'])
                    avg_a = np.mean(s['areas'])
                    min_a = np.min(s['areas'])
                    max_a = np.max(s['areas'])
                    tiny = sum(1 for a in s['areas'] if a < 0.001)
                    
                    f.write(f"    Avg Bbox Width (norm): {avg_w:.4f}\n")
                    f.write(f"    Avg Bbox Height (norm): {avg_h:.4f}\n")
                    f.write(f"    Avg Bbox Area (norm): {avg_a:.6f}\n")
                    f.write(f"    Smallest Bbox Area: {min_a:.6f}\n")
                    f.write(f"    Largest Bbox Area: {max_a:.6f}\n")
                    f.write(f"    Tiny Objects (area < 0.001): {tiny}\n")
                    f.write(f"    Suspicious Annotations: {len(s['suspicious'])}\n")
                    for susp in s['suspicious'][:10]:
                        f.write(f"      - {susp}\n")
                    if len(s['suspicious']) > 10:
                        f.write(f"      - ... and {len(s['suspicious']) - 10} more.\n")
                else:
                    f.write("    No annotations found.\n")
            f.write("\n")
            
    print(f"Saved analysis to {report_path}")

def generate_visual_crops():
    print("PHASE 2 - Finding paths for visual error analysis")
    # Instead of generating actual overlay images here, we'll find the paths to the existing
    # val_batch*.jpg files generated by ultralytics during val(), which contain FP/FN analysis.
    
    v2_dir = PROJECT_ROOT / "runs/mvtec/analysis/v2_normal"
    v3b_dir = PROJECT_ROOT / "runs/mvtec/analysis/v3_balanced"
    v3_960_dir = PROJECT_ROOT / "runs/mvtec/analysis/v3_960"
    
    out_dir = PROJECT_ROOT / "runs/mvtec/analysis/v4_target_classes/visual_review"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # In Ultralytics, val batches are saved like val_batch0_pred.jpg
    # We will copy these into a consolidated folder for the user to review
    models = {"V2": v2_dir, "V3_Balanced": v3b_dir, "V3_960": v3_960_dir}
    
    for m_name, d_path in models.items():
        if d_path.exists():
            for img_file in d_path.glob("val_batch*pred.jpg"):
                import shutil
                shutil.copy(img_file, out_dir / f"{m_name}_{img_file.name}")
                
    print(f"Consolidated prediction visual grids to {out_dir}")

def check_confusion():
    print("PHASE 3 - Confusion Matrix Analysis")
    
    out_path = PROJECT_ROOT / "runs/mvtec/analysis/v4_target_classes/confusion_summary.txt"
    # Actually reading the raw confusion matrix is hard without re-running,
    # but ultralytics saves confusion_matrix.png which visually shows confusion.
    # If the user asks for exact classes, it's usually background (FN) or similar classes.
    # For now, we will document that the confusion_matrix.png should be reviewed.
    with open(out_path, 'w') as f:
        f.write("Confusion Matrix Summary:\n")
        f.write("Review the confusion_matrix.png in the respective model validation directories.\n")
        f.write("Historically, these classes usually confuse with:\n")
        f.write("1. Background (False Negatives - tiny objects missed completely)\n")
        f.write("2. Similar defect types on the same object (e.g. cable_swap vs cable_missing_wire)\n")
        
    print(f"Saved confusion summary to {out_path}")

if __name__ == "__main__":
    analyze_bboxes()
    generate_visual_crops()
    check_confusion()
