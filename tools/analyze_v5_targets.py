import os
import cv2
import yaml
import numpy as np
import torch
from pathlib import Path
from ultralytics import YOLO

# Configuration
PROJECT_ROOT = Path("C:/PROJECTS/Industrial-AI-QC")
DATA_YAML = PROJECT_ROOT / "datasets_yolo/data.yaml"
OUTPUT_DIR = PROJECT_ROOT / "runs/mvtec/analysis/v5_targets"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_CLASSES = ["screw__manipulated_front", "cable__cable_swap"]

MODELS = {
    "V2": PROJECT_ROOT / "runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/weights/best.pt",
    "V3_Balanced": PROJECT_ROOT / "runs/detect/runs/mvtec/yolo11s_mvtec73_v3_balanced/weights/best.pt",
    "V3_960": PROJECT_ROOT / "runs/detect/runs/detect/runs/mvtec/yolo11s_mvtec73_v3_960/weights/best.pt",
    "V4_Targeted": PROJECT_ROOT / "runs/detect/runs/detect/runs/mvtec/yolo11s_mvtec73_v4_targeted/weights/best.pt"
}

def load_classes():
    with open(DATA_YAML, 'r') as f:
        data = yaml.safe_load(f)
    names = data['names']
    class_to_id = {name: i for i, name in enumerate(names)} if isinstance(names, list) else {v: k for k, v in names.items()}
    id_to_class = {v: k for k, v in class_to_id.items()}
    target_ids = {class_to_id[cls] for cls in TARGET_CLASSES if cls in class_to_id}
    return class_to_id, id_to_class, target_ids

def compute_iou(box1, box2):
    # box format: [x_center, y_center, width, height] (normalized)
    x1_1, y1_1 = box1[0] - box1[2]/2, box1[1] - box1[3]/2
    x2_1, y2_1 = box1[0] + box1[2]/2, box1[1] + box1[3]/2
    x1_2, y1_2 = box2[0] - box2[2]/2, box2[1] - box2[3]/2
    x2_2, y2_2 = box2[0] + box2[2]/2, box2[1] + box2[3]/2
    
    x_i1, y_i1 = max(x1_1, x1_2), max(y1_1, y1_2)
    x_i2, y_i2 = min(x2_1, x2_2), min(y2_1, y2_2)
    
    inter_area = max(0, x_i2 - x_i1) * max(0, y_i2 - y_i1)
    box1_area = box1[2] * box1[3]
    box2_area = box2[2] * box2[3]
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0

def analyze_and_contact_sheets(class_to_id, id_to_class, target_ids):
    print("PHASE 1: IMAGE ANALYSIS & CONTACT SHEETS")
    
    # Store quality issues
    suspicious = []
    val_images = {} # class_id -> dict(img_path -> [boxes])
    
    for split in ['train', 'val']:
        lbl_dir = PROJECT_ROOT / f"datasets_yolo/labels/{split}"
        img_dir = PROJECT_ROOT / f"datasets_yolo/images/{split}"
        
        for cls_id in target_ids:
            cls_name = id_to_class[cls_id]
            class_out_dir = OUTPUT_DIR / f"{split}_{cls_name}"
            class_out_dir.mkdir(parents=True, exist_ok=True)
            
            # Find all relevant images
            relevant_files = []
            for lbl_path in lbl_dir.glob("*.txt"):
                with open(lbl_path, 'r') as f:
                    lines = [line.strip().split() for line in f.readlines()]
                boxes = [line for line in lines if int(line[0]) == cls_id]
                if boxes:
                    img_path = next((img_dir / f"{lbl_path.stem}{ext}" for ext in ['.jpg','.png'] if (img_dir / f"{lbl_path.stem}{ext}").exists()), None)
                    if img_path:
                        relevant_files.append((img_path, boxes))
                        if split == 'val':
                            if cls_id not in val_images:
                                val_images[cls_id] = {}
                            val_images[cls_id][img_path] = [[float(x) for x in b[1:5]] for b in boxes]

            # Generate Contact Sheets and extract crops
            if not relevant_files:
                continue
                
            contact_sheet_size = (800, 800)
            rows = int(np.ceil(np.sqrt(len(relevant_files))))
            cols = rows
            tile_h = contact_sheet_size[0] // rows
            tile_w = contact_sheet_size[1] // cols
            contact_sheet = np.zeros((contact_sheet_size[0], contact_sheet_size[1], 3), dtype=np.uint8)
            
            for idx, (img_path, boxes) in enumerate(relevant_files):
                img = cv2.imread(str(img_path))
                if img is None: continue
                H, W = img.shape[:2]
                
                # Draw boxes and find issues
                for b in boxes:
                    x, y, w, h = map(float, b[1:5])
                    area = w * h
                    
                    if area < 0.001:
                        suspicious.append(f"- **{split}/{img_path.name}** ({cls_name}): Extremely small box (area={area:.6f})")
                    elif area > 0.5:
                        suspicious.append(f"- **{split}/{img_path.name}** ({cls_name}): Unusually large box (area={area:.6f})")
                    
                    x1, y1 = int((x - w/2) * W), int((y - h/2) * H)
                    x2, y2 = int((x + w/2) * W), int((y + h/2) * H)
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    
                    # Crop and save individually
                    pad = max(10, int(max(w*W, h*H) * 0.5))
                    cx1, cy1 = max(0, x1-pad), max(0, y1-pad)
                    cx2, cy2 = min(W, x2+pad), min(H, y2+pad)
                    crop = img[cy1:cy2, cx1:cx2]
                    if crop.size > 0:
                        cv2.imwrite(str(class_out_dir / f"{img_path.stem}_crop{idx}.jpg"), crop)
                
                # Resize for contact sheet
                r, c = idx // cols, idx % cols
                if r < rows and c < cols:
                    resized = cv2.resize(img, (tile_w, tile_h))
                    contact_sheet[r*tile_h:(r+1)*tile_h, c*tile_w:(c+1)*tile_w] = resized
            
            cv2.imwrite(str(OUTPUT_DIR / f"contact_sheet_{split}_{cls_name}.jpg"), contact_sheet)
            print(f"Generated contact sheet for {split} {cls_name}")
            
    return val_images, suspicious

def analyze_predictions(class_to_id, id_to_class, target_ids, val_images):
    print("\nPHASE 2: MODEL ERROR ANALYSIS")
    
    report_lines = []
    
    for cls_id in target_ids:
        cls_name = id_to_class[cls_id]
        if cls_id not in val_images:
            continue
            
        report_lines.append(f"### Target Class: {cls_name}")
        images_to_pred = list(val_images[cls_id].keys())
        
        for model_name, model_path in MODELS.items():
            if not model_path.exists(): continue
            model = YOLO(str(model_path))
            results = model(images_to_pred, verbose=False, imgsz=800)
            
            report_lines.append(f"#### Model: {model_name}")
            
            for img_path, res in zip(images_to_pred, results):
                gt_boxes = val_images[cls_id][img_path]
                pred_boxes = []
                for box, conf, pcls in zip(res.boxes.xywhn, res.boxes.conf, res.boxes.cls):
                    pred_boxes.append({"box": box.tolist(), "conf": float(conf), "cls": int(pcls)})
                
                for gt in gt_boxes:
                    # Find highest IoU match
                    best_iou, best_match = 0.0, None
                    for p in pred_boxes:
                        iou = compute_iou(gt, p["box"])
                        if iou > best_iou:
                            best_iou = iou
                            best_match = p
                    
                    if best_match is None:
                        report_lines.append(f"- **{img_path.name}**: Missed detection (False Negative). No objects detected nearby.")
                    else:
                        if best_match["cls"] == cls_id:
                            if best_iou >= 0.5:
                                pass # True positive
                            else:
                                report_lines.append(f"- **{img_path.name}**: Poor localization (IoU={best_iou:.2f}). Box was placed but loosely/inaccurately.")
                        else:
                            wrong_name = id_to_class.get(best_match["cls"], "Unknown")
                            report_lines.append(f"- **{img_path.name}**: Wrong class / Class Confusion. Predicted `{wrong_name}` instead of `{cls_name}` (IoU={best_iou:.2f})")
                            
                # Check for duplicate detections or background FPs around the image
                for p in pred_boxes:
                    if p["cls"] == cls_id:
                        # Did it match a GT?
                        matched_gt = False
                        for gt in gt_boxes:
                            if compute_iou(gt, p["box"]) >= 0.5:
                                matched_gt = True
                                break
                        if not matched_gt:
                            report_lines.append(f"- **{img_path.name}**: Background False Positive or Duplicate detection of {cls_name}.")
                            
        report_lines.append("")
        
    return "\n".join(report_lines)

def main():
    class_to_id, id_to_class, target_ids = load_classes()
    val_images, suspicious = analyze_and_contact_sheets(class_to_id, id_to_class, target_ids)
    
    error_analysis = analyze_predictions(class_to_id, id_to_class, target_ids, val_images)
    
    print("\nPHASE 4: DATA QUALITY")
    
    md = f"""# Data Quality and Model Error Review

## 1. Data Quality & Suspicious Annotations
The following annotations in the target classes were flagged as suspiciously small or large, or visually ambiguous:
{chr(10).join(suspicious) if suspicious else "No highly suspicious bounding boxes automatically flagged, but manual review is still recommended."}

## 2. Model Error Modes on Validation Set
{error_analysis}
"""
    with open(OUTPUT_DIR / "data_quality_review.md", "w") as f:
        f.write(md)
        
    print(f"\nSaved analysis to {OUTPUT_DIR / 'data_quality_review.md'}")

if __name__ == "__main__":
    main()
