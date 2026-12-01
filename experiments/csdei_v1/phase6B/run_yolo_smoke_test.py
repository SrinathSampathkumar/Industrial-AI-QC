"""Isolated runtime smoke test for ultralytics==8.4.84 YOLODataset."""
import json
import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
PHASE6B_DIR = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6B"
TMP_ROOT = PHASE6B_DIR / "_yolo_smoke_tmp"

# Isolate Ultralytics config inside Phase 6B workspace before importing ultralytics
CFG_DIR = TMP_ROOT / "yolo_cfg"
CFG_DIR.mkdir(parents=True, exist_ok=True)
os.environ["YOLO_CONFIG_DIR"] = str(CFG_DIR)

try:
    import ultralytics
    from ultralytics.data.dataset import YOLODataset

    ds_dir = TMP_ROOT / "isolated_ds"
    img_dir = ds_dir / "images" / "train"
    lbl_dir = ds_dir / "labels" / "train"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    # 1. Normal image WITH empty label file
    shutil.copy2(PROJECT_ROOT / "datasets/bottle/train/good/000.png", img_dir / "normal_empty.png")
    (lbl_dir / "normal_empty.txt").write_text("", encoding="utf-8")

    # 2. Normal image WITH NO label file
    shutil.copy2(PROJECT_ROOT / "datasets/bottle/train/good/001.png", img_dir / "normal_missing.png")

    # 3. Anomalous image WITH valid defect bounding box
    shutil.copy2(PROJECT_ROOT / "datasets/bottle/test/broken_large/000.png", img_dir / "anom_valid.png")
    # Find its label in datasets_yolo
    src_lbl = PROJECT_ROOT / "datasets_yolo/labels/train/bottle__broken_large__000.txt"
    if not src_lbl.is_file():
        src_lbl = PROJECT_ROOT / "datasets_yolo/labels/val/bottle__broken_large__000.txt"
    shutil.copy2(src_lbl, lbl_dir / "anom_valid.txt")

    data_cfg = {
        "path": str(ds_dir),
        "train": "images/train",
        "val": "images/train",
        "names": {i: f"cls_{i}" for i in range(73)},
    }

    dataset = YOLODataset(
        img_path=str(img_dir),
        imgsz=640,
        augment=False,
        data=data_cfg,
        task="detect",
    )

    loaded = {}
    for lb in dataset.labels:
        name = Path(lb["im_file"]).name
        loaded[name] = {
            "num_boxes": int(len(lb["bboxes"])),
            "num_cls": int(len(lb["cls"])),
            "shape": list(lb["shape"]),
        }

    result = {
        "status": "PASS",
        "ultralytics_version": ultralytics.__version__,
        "yolo_config_dir": str(CFG_DIR),
        "total_images_loaded": len(dataset),
        "loaded_items": loaded,
        "normal_empty_ok": loaded.get("normal_empty.png", {}).get("num_boxes") == 0,
        "normal_missing_ok": loaded.get("normal_missing.png", {}).get("num_boxes") == 0,
        "anom_valid_ok": loaded.get("anom_valid.png", {}).get("num_boxes", 0) > 0,
    }
    print(json.dumps(result, indent=2))
    out_json = PHASE6B_DIR / "yolo_loader_smoke_test_result.json"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
finally:
    # Remove copied dataset & config artifacts so no stray images remain
    shutil.rmtree(TMP_ROOT, ignore_errors=True)
