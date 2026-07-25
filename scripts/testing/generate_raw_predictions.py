"""Generate raw_predictions.csv for all 15 MVTec categories."""
import csv
import logging
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.v2 import Compose, Normalize, Resize, ToImage, ToDtype

project_root = str(Path(__file__).resolve().parents[2])
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from scripts.registry.model_registry import ModelRegistry

logging.basicConfig(level=logging.WARNING)

CATEGORIES = (
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
)
DATASETS_DIR = Path(project_root) / "datasets"
OUTPUT = Path(project_root) / "reports" / "raw_predictions.csv"

transform = Compose([
    ToImage(),
    ToDtype(torch.float32, scale=True),
    Resize((256, 256), antialias=True),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def get_true_label(defect_type: str) -> str:
    return "Normal" if defect_type == "good" else "Anomaly"

def main():
    registry = ModelRegistry()
    rows = []
    start = time.perf_counter()

    for category in CATEGORIES:
        cat_start = time.perf_counter()
        print(f"{category}: loading model...", end=" ", flush=True)
        model = registry.load(category)
        model.pre_processor = None
        model.eval()

        test_dir = DATASETS_DIR / category / "test"
        if not test_dir.exists():
            print(f"SKIP (no test dir)")
            continue

        cat_rows = 0
        for defect_dir in sorted(test_dir.iterdir()):
            if not defect_dir.is_dir():
                continue
            defect_type = defect_dir.name
            true_label = get_true_label(defect_type)

            for img_path in sorted(defect_dir.glob("*.png")):
                image = Image.open(img_path).convert("RGB")
                image_tensor = transform(image).unsqueeze(0)

                with torch.no_grad():
                    output = model(image_tensor)

                raw_score = 0.0
                if hasattr(output, "pred_score") and output.pred_score is not None:
                    raw_score = float(output.pred_score.item())

                pred = "Anomaly" if raw_score >= 0.5 else "Normal"

                rows.append({
                    "category": category,
                    "image": img_path.name,
                    "defect_type": defect_type,
                    "true_label": true_label,
                    "prediction": pred,
                    "score": raw_score,
                    "threshold": "",
                })
                cat_rows += 1

        elapsed = time.perf_counter() - cat_start
        print(f"{cat_rows} images ({elapsed:.1f}s)")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["category", "image", "defect_type", "true_label", "prediction", "score", "threshold"]
    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    total = time.perf_counter() - start
    print(f"\nWrote {len(rows)} rows to {OUTPUT} ({total:.1f}s total)")

if __name__ == "__main__":
    main()
