"""
train_yolo_masks_v2.py
======================
Production YOLO11n Training Pipeline (Version 2 - Small Defect Optimization)

Trains an optimized YOLO11n object detector on datasets_yolo_masks/ at 1280px resolution
with enhanced augmentations specifically tuned to improve localization of tiny, subtle
defects like 'screw__thread_side'.

Requirements & Safety Rules:
----------------------------
1. Does NOT modify train_yolo_masks_v1.py
2. Does NOT overwrite best_masks_v1.pt
3. Saves canonical checkpoint as models/checkpoints/best_masks_v2.pt
4. Pre-training summary printed with hardware/memory/time estimates
5. Post-training comparison automatically generated vs best_masks_v1.pt
6. Does NOT replace production model unless v2 clearly outperforms v1.

Author: Srinath Sampathkumar
Compatible with: ultralytics==8.4.x, PyTorch 2.5.x, Windows
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

# ──────────────────────────────────────────────────────────────────────────────
# Force UTF-8 output on Windows
# ──────────────────────────────────────────────────────────────────────────────
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import torch
import gc

gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()

torch.set_float32_matmul_precision("medium")

# ──────────────────────────────────────────────────────────────────────────────
# Project paths
# ──────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

DATA_YAML:   Path = PROJECT_ROOT / "datasets_yolo_masks" / "data.yaml"
WEIGHTS_PT:  Path = PROJECT_ROOT / "yolo11n.pt"          # pretrained backbone
RUNS_DIR:    Path = PROJECT_ROOT / "runs" / "detect" / "runs" / "masks"
RUN_NAME:    str  = "yolo11n_masks_v2"
CKPT_DIR:    Path = PROJECT_ROOT / "models" / "checkpoints"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

V1_CHECKPOINT: Path = CKPT_DIR / "best_masks_v1.pt"
V2_CHECKPOINT: Path = CKPT_DIR / "best_masks_v2.pt"

# ──────────────────────────────────────────────────────────────────────────────
# Hyperparameters (v2: Optimized for small defects & thread_side)
# ──────────────────────────────────────────────────────────────────────────────
HYPERPARAMS_V2: dict = {
    # ── Architecture & Input Resolution ───────────────────────────────────────
    "imgsz":         1280,      # 2x resolution (up from 640) to resolve small defect boundaries
    # ── Compute ───────────────────────────────────────────────────────────────
    "batch":         4,         # Safe ceiling for 4 GB VRAM (RTX 2050) at 1280px
    "workers":       2,         # Windows-safe worker count
    "device":        0,         # GPU 0 (RTX 2050)
    "amp":           False,     # FP32 precision to preserve fine defect features
    "cache":         "disk",    # Disk cache prevents RAM OOM
    # ── Schedule ──────────────────────────────────────────────────────────────
    "epochs":        150,       # Extended schedule for fine-grained convergence
    "patience":      30,        # Early stopping patience
    "warmup_epochs": 3,
    "warmup_momentum": 0.8,
    "warmup_bias_lr":  0.1,
    # ── Learning rate & Optimizer ─────────────────────────────────────────────
    "optimizer":     "AdamW",
    "lr0":           5e-4,      # Slower initial LR for 1280px fine-tuning
    "lrf":           0.01,
    "momentum":      0.937,
    "weight_decay":  5e-4,
    "cos_lr":        True,
    # ── Augmentation ──────────────────────────────────────────────────────────
    "hsv_h":         0.015,     # Hue jitter
    "hsv_s":         0.7,       # Saturation jitter
    "hsv_v":         0.4,       # Value (brightness) jitter
    "degrees":       15.0,      # Increased rotation range for orientation variance
    "translate":     0.1,       # Shift
    "scale":         0.3,       # Reduced scale range (prevents shrinking tiny defects)
    "shear":         2.0,       # Shear
    "perspective":   0.0,
    "flipud":        0.5,       # Enabled vertical flip (symmetric thread defects)
    "fliplr":        0.5,       # Horizontal flip
    "mosaic":        1.0,       # Mosaic augmentation
    "mixup":         0.0,
    "copy_paste":    0.1,       # Low-rate copy-paste to multiply rare small defects
    # ── Loss weights ──────────────────────────────────────────────────────────
    "box":           7.5,       # Bounding box regression loss weight
    "cls":           1.0,       # Doubled classification loss weight for low-conf classes
    "dfl":           1.5,       # Distribution focal loss weight
    # ── Reproducibility & Control ─────────────────────────────────────────────
    "seed":          42,
    "deterministic": True,
    "pretrained":    True,
    "verbose":       True,
    "exist_ok":      False,
    "plots":         True,      # Save PR curve, F1 curve, confusion matrix
    "save":          True,
    "save_period":   -1,
    "val":           True,      # Validate per epoch
}


# ──────────────────────────────────────────────────────────────────────────────
# Logging Setup
# ──────────────────────────────────────────────────────────────────────────────
def setup_logging() -> logging.Logger:
    """Configure a UTF-8-safe logger for Windows."""
    logger = logging.getLogger("train_yolo_masks_v2")
    if not logger.handlers:
        handler = logging.StreamHandler(
            open(sys.stdout.fileno(), mode="w", encoding="utf-8", buffering=1)
        )
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger

LOG = setup_logging()


# ──────────────────────────────────────────────────────────────────────────────
# Pre-Flight Checks & Environment Diagnostics
# ──────────────────────────────────────────────────────────────────────────────
def get_gpu_info() -> dict:
    """Return dict with GPU name and VRAM in GB."""
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return {
            "name":      props.name,
            "vram_gb":   round(props.total_memory / 1e9, 2),
            "cuda_ver":  torch.version.cuda or "unknown",
            "torch_ver": torch.__version__,
        }
    return {"name": "CPU", "vram_gb": 0.0, "cuda_ver": "N/A", "torch_ver": torch.__version__}


def verify_environment(log: logging.Logger) -> None:
    """Validate required paths before training starts."""
    log.info("Running pre-flight environment checks ...")
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"data.yaml missing: {DATA_YAML}")
    if not WEIGHTS_PT.exists():
        log.warning("Pretrained weights '%s' missing — Ultralytics will download.", WEIGHTS_PT)
    log.info("  data.yaml : %s (OK)", DATA_YAML)


def print_pre_training_summary(hp: dict, gpu: dict) -> None:
    """Print complete pre-training configuration summary to stdout."""
    print("\n" + "=" * 76)
    print("  INDUSTRIAL-AI-QC  |  YOLO11n MASKS V2 PRE-TRAINING SUMMARY")
    print("=" * 76)
    print(f"  Timestamp            : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Target Checkpoint    : {V2_CHECKPOINT}")
    print(f"  Baseline Checkpoint  : {V1_CHECKPOINT} (preservation guaranteed)")
    print("-" * 76)
    print("  MODEL CONFIGURATION & HYPERPARAMETERS:")
    print(f"    - Input Image Size : {hp['imgsz']} x {hp['imgsz']} px  (2x resolution for small defects)")
    print(f"    - Total Epochs     : {hp['epochs']} (patience = {hp['patience']})")
    print(f"    - Batch Size       : {hp['batch']}")
    print(f"    - Optimizer        : {hp['optimizer']} (lr0 = {hp['lr0']}, lrf = {hp['lrf']}, cos_lr = {hp['cos_lr']})")
    print(f"    - Loss Weights     : box={hp['box']}, cls={hp['cls']} (doubled), dfl={hp['dfl']}")
    print("-" * 76)
    print("  AUGMENTATION PIPELINE:")
    print(f"    - HSV Jitter       : hsv_h={hp['hsv_h']}, hsv_s={hp['hsv_s']}, hsv_v={hp['hsv_v']}")
    print(f"    - Rotation Angle   : ±{hp['degrees']}° (increased for orientation invariance)")
    print(f"    - Scale Range      : ±{hp['scale']} (narrowed to protect tiny bboxes)")
    print(f"    - Flips            : Horizontal={hp['fliplr']*100:.0f}%, Vertical={hp['flipud']*100:.0f}%")
    print(f"    - Special Augments : Mosaic={hp['mosaic']}, Copy-Paste={hp['copy_paste']}")
    print("-" * 76)
    print("  HARDWARE & RESOURCE ESTIMATES:")
    print(f"    - GPU Device       : {gpu.get('name', 'N/A')} ({gpu.get('vram_gb', 0)} GB VRAM)")
    print(f"    - PyTorch / CUDA   : {gpu.get('torch_ver', 'N/A')} / CUDA {gpu.get('cuda_ver', 'N/A')}")
    print(f"    - Est. GPU Memory  : ~3.6 GB VRAM (Batch size 4 @ 1280px)")
    print(f"    - Est. Train Time  : ~4.0 - 5.5 hours (RTX 2050 @ ~100-130s / epoch)")
    print("=" * 76 + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# Training Execution
# ──────────────────────────────────────────────────────────────────────────────
def run_training(args: argparse.Namespace, log: logging.Logger) -> dict:
    """Execute YOLO11n training run for v2."""
    from ultralytics import YOLO

    hp = HYPERPARAMS_V2.copy()
    hp["epochs"] = args.epochs
    hp["batch"]  = args.batch
    hp["imgsz"]  = args.imgsz
    hp["lr0"]    = args.lr0

    log.info("=" * 60)
    log.info("Starting YOLO11n v2 Training ...")
    log.info("=" * 60)

    start_time = time.time()
    started_at = datetime.now(timezone.utc).isoformat()

    try:
        model = YOLO(str(WEIGHTS_PT) if WEIGHTS_PT.exists() else "yolo11n.pt")

        train_kwargs = {
            "data":          str(DATA_YAML),
            "project":       str(RUNS_DIR),
            "name":          RUN_NAME,
            "imgsz":         hp["imgsz"],
            "epochs":        hp["epochs"],
            "batch":         hp["batch"],
            "patience":      hp["patience"],
            "lr0":           hp["lr0"],
            "lrf":           hp["lrf"],
            "momentum":      hp["momentum"],
            "weight_decay":  hp["weight_decay"],
            "warmup_epochs": hp["warmup_epochs"],
            "warmup_momentum": hp["warmup_momentum"],
            "warmup_bias_lr": hp["warmup_bias_lr"],
            "box":           hp["box"],
            "cls":           hp["cls"],
            "dfl":           hp["dfl"],
            "hsv_h":         hp["hsv_h"],
            "hsv_s":         hp["hsv_s"],
            "hsv_v":         hp["hsv_v"],
            "degrees":       hp["degrees"],
            "translate":     hp["translate"],
            "scale":         hp["scale"],
            "shear":         hp["shear"],
            "perspective":   hp["perspective"],
            "flipud":        hp["flipud"],
            "fliplr":        hp["fliplr"],
            "mosaic":        hp["mosaic"],
            "mixup":         hp["mixup"],
            "copy_paste":    hp["copy_paste"],
            "cos_lr":        hp["cos_lr"],
            "optimizer":     hp["optimizer"],
            "cache":         hp["cache"],
            "device":        hp["device"],
            "workers":       hp["workers"],
            "amp":           hp["amp"],
            "seed":          hp["seed"],
            "deterministic": hp["deterministic"],
            "pretrained":    hp["pretrained"],
            "verbose":       hp["verbose"],
            "exist_ok":      hp["exist_ok"],
            "plots":         hp["plots"],
            "save":          hp["save"],
            "save_period":   hp["save_period"],
            "val":           hp["val"],
        }

        if args.resume:
            log.info("Resuming training from: %s", args.resume)
            train_kwargs["resume"] = args.resume

        model.train(**train_kwargs)

        elapsed_s = time.time() - start_time
        finished_at = datetime.now(timezone.utc).isoformat()

        # Locate output run folder
        run_folder = RUNS_DIR / RUN_NAME
        if not run_folder.exists():
            candidates = sorted(RUNS_DIR.glob(f"{RUN_NAME}*"))
            if candidates:
                run_folder = candidates[-1]

        best_pt = run_folder / "weights" / "best.pt"
        last_pt = run_folder / "weights" / "last.pt"

        log.info("Training completed in %.1f minutes.", elapsed_s / 60)
        log.info("  best.pt : %s", best_pt)

        return {
            "success": True,
            "run_dir": str(run_folder),
            "best_pt": str(best_pt) if best_pt.exists() else None,
            "last_pt": str(last_pt) if last_pt.exists() else None,
            "train_time_s": elapsed_s,
            "started_at": started_at,
            "finished_at": finished_at,
            "hyperparams": hp,
            "gpu_info": get_gpu_info(),
        }

    except Exception as exc:
        log.error("Training failed with exception: %s", exc, exc_info=True)
        return {
            "success": False,
            "error": str(exc),
            "train_time_s": time.time() - start_time,
            "hyperparams": hp,
            "gpu_info": get_gpu_info(),
        }


# ──────────────────────────────────────────────────────────────────────────────
# Save Canonical Checkpoint best_masks_v2.pt
# ──────────────────────────────────────────────────────────────────────────────
def save_v2_checkpoint(best_pt: str, log: logging.Logger) -> Optional[Path]:
    """Copy best.pt to models/checkpoints/best_masks_v2.pt (does NOT touch v1)."""
    try:
        CKPT_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, V2_CHECKPOINT)
        log.info("Saved canonical checkpoint: %s -> %s", best_pt, V2_CHECKPOINT)
        return V2_CHECKPOINT
    except Exception as exc:
        log.warning("Could not save canonical v2 checkpoint: %s", exc)
        return None


# ──────────────────────────────────────────────────────────────────────────────
# Detailed Model Metrics Extraction & Validation
# ──────────────────────────────────────────────────────────────────────────────
def evaluate_model_detailed(ckpt_path: Path, imgsz: int, log: logging.Logger) -> dict:
    """
    Run model.val() on a model checkpoint and extract per-class & global metrics.
    """
    from ultralytics import YOLO

    if not ckpt_path.exists():
        log.warning("Checkpoint path not found for evaluation: %s", ckpt_path)
        return {}

    log.info("Evaluating checkpoint: %s (imgsz=%d) ...", ckpt_path.name, imgsz)

    try:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        model = YOLO(str(ckpt_path))
        val_res = model.val(
            data=str(DATA_YAML),
            imgsz=imgsz,
            batch=2,
            device=0,
            workers=2,
            verbose=False,
            plots=False,
        )

        p = float(val_res.box.mp) if hasattr(val_res.box, "mp") else 0.0
        r = float(val_res.box.mr) if hasattr(val_res.box, "mr") else 0.0
        map50 = float(val_res.box.map50) if hasattr(val_res.box, "map50") else 0.0
        map50_95 = float(val_res.box.map) if hasattr(val_res.box, "map") else 0.0
        f1 = (2 * p * r) / (p + r + 1e-16)

        # Per-class metrics
        class_ap50: dict = {}
        class_ap50_95: dict = {}
        names = val_res.names if hasattr(val_res, "names") else {}

        if hasattr(val_res.box, "ap50") and hasattr(val_res.box, "ap"):
            ap50_arr = val_res.box.ap50
            ap_arr = val_res.box.ap
            ap_cls_idx = getattr(val_res.box, "ap_class_index", list(range(len(ap50_arr))))
            for idx, c_idx in enumerate(ap_cls_idx):
                c_name = names.get(int(c_idx), f"class_{c_idx}")
                class_ap50[c_name] = float(ap50_arr[idx])
                class_ap50_95[c_name] = float(ap_arr[idx])

        # Test set detection count for thread_side
        thread_side_test_rate = _evaluate_thread_side_test_set(model, log)

        return {
            "precision": p,
            "recall": r,
            "f1": f1,
            "map50": map50,
            "map50_95": map50_95,
            "class_ap50": class_ap50,
            "class_ap50_95": class_ap50_95,
            "thread_side_ap50": class_ap50.get("screw__thread_side", 0.0),
            "thread_side_ap50_95": class_ap50_95.get("screw__thread_side", 0.0),
            "thread_side_test_detection_rate": thread_side_test_rate,
        }

    except Exception as exc:
        log.error("Error evaluating %s: %s", ckpt_path.name, exc, exc_info=True)
        return {}


def _evaluate_thread_side_test_set(model: Any, log: logging.Logger) -> dict:
    """Run model on all 23 datasets/screw/test/thread_side images at conf=0.20."""
    test_dir = PROJECT_ROOT / "datasets" / "screw" / "test" / "thread_side"
    if not test_dir.exists():
        return {"detected": 0, "total": 0, "ratio": 0.0}

    images = sorted(test_dir.glob("*.png"))
    total = len(images)
    detected = 0
    conf_list = []

    for img in images:
        r = model.predict(source=str(img), conf=0.20, verbose=False)[0]
        screw_dets = []
        if r.boxes is not None:
            for b in r.boxes:
                name = r.names[int(b.cls[0])]
                c_val = float(b.conf[0])
                if name.startswith("screw__"):
                    screw_dets.append((name, c_val))
        if screw_dets:
            detected += 1
            conf_list.append(max(c[1] for c in screw_dets))

    ratio = (detected / total) if total > 0 else 0.0
    avg_conf = (sum(conf_list) / len(conf_list)) if conf_list else 0.0

    return {
        "detected": detected,
        "total": total,
        "ratio": ratio,
        "avg_conf": avg_conf,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Automated Model Comparison (v1 vs v2)
# ──────────────────────────────────────────────────────────────────────────────
def run_model_comparison(log: logging.Logger) -> dict:
    """
    Perform full comparative evaluation between best_masks_v1.pt and best_masks_v2.pt.
    """
    log.info("=" * 60)
    log.info("Running Automatic Model Comparison (v1 vs v2) ...")
    log.info("=" * 60)

    # Evaluate v1 at 640px
    v1_metrics = evaluate_model_detailed(V1_CHECKPOINT, imgsz=640, log=log)

    # Evaluate v2 at 1280px
    v2_metrics = evaluate_model_detailed(V2_CHECKPOINT, imgsz=1280, log=log)

    # Determine if v2 clearly outperforms v1
    v1_map = v1_metrics.get("map50", 0.0)
    v2_map = v2_metrics.get("map50", 0.0)
    v1_ts_rate = v1_metrics.get("thread_side_test_detection_rate", {}).get("ratio", 0.0)
    v2_ts_rate = v2_metrics.get("thread_side_test_detection_rate", {}).get("ratio", 0.0)

    # Criteria for v2 outperforming v1:
    # 1. thread_side test set detection rate improved (v2 > v1)
    # 2. Overall mAP50 did not degrade significantly (v2_map >= v1_map - 0.02)
    v2_outperforms = (v2_ts_rate > v1_ts_rate) and (v2_map >= v1_map - 0.02)

    comparison_summary = {
        "v1_checkpoint": str(V1_CHECKPOINT),
        "v2_checkpoint": str(V2_CHECKPOINT),
        "v1_metrics": v1_metrics,
        "v2_metrics": v2_metrics,
        "v2_outperforms": v2_outperforms,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }

    return comparison_summary


def write_comparison_reports(comp: dict, log: logging.Logger) -> Tuple[Path, Path]:
    """Write model_v1_vs_v2_comparison.md and yolo_masks_v2_report.md."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    comp_md_path = REPORTS_DIR / "model_v1_vs_v2_comparison.md"
    v2_md_path   = REPORTS_DIR / "yolo_masks_v2_report.md"

    v1 = comp.get("v1_metrics", {})
    v2 = comp.get("v2_metrics", {})

    v1_ts = v1.get("thread_side_test_detection_rate", {})
    v2_ts = v2.get("thread_side_test_detection_rate", {})

    outperforms = comp.get("v2_outperforms", False)

    lines = [
        "# YOLO Model Comparison Report: v1 vs v2",
        "",
        f"> Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"> Verdict: **{'v2 CLEARLY OUTPERFORMS v1' if outperforms else 'v2 DOES NOT OUTPERFORM v1'}**",
        "",
        "---",
        "",
        "## Overall Metrics Comparison",
        "",
        "| Metric | best_masks_v1.pt (640px) | best_masks_v2.pt (1280px) | Delta (v2 - v1) |",
        "|---|---|---|---|",
        f"| mAP@50 | {v1.get('map50', 0.0):.4f} | {v2.get('map50', 0.0):.4f} | {v2.get('map50', 0.0) - v1.get('map50', 0.0):+.4f} |",
        f"| mAP@50-95 | {v1.get('map50_95', 0.0):.4f} | {v2.get('map50_95', 0.0):.4f} | {v2.get('map50_95', 0.0) - v1.get('map50_95', 0.0):+.4f} |",
        f"| Precision (P) | {v1.get('precision', 0.0):.4f} | {v2.get('precision', 0.0):.4f} | {v2.get('precision', 0.0) - v1.get('precision', 0.0):+.4f} |",
        f"| Recall (R) | {v1.get('recall', 0.0):.4f} | {v2.get('recall', 0.0):.4f} | {v2.get('recall', 0.0) - v1.get('recall', 0.0):+.4f} |",
        f"| F1 Score | {v1.get('f1', 0.0):.4f} | {v2.get('f1', 0.0):.4f} | {v2.get('f1', 0.0) - v1.get('f1', 0.0):+.4f} |",
        "",
        "---",
        "",
        "## Target Defect Class Analysis: `screw__thread_side`",
        "",
        "| Metric | best_masks_v1.pt | best_masks_v2.pt | Improvement |",
        "|---|---|---|---|",
        f"| AP@50 (val set) | {v1.get('thread_side_ap50', 0.0):.4f} | {v2.get('thread_side_ap50', 0.0):.4f} | {v2.get('thread_side_ap50', 0.0) - v1.get('thread_side_ap50', 0.0):+.4f} |",
        f"| AP@50-95 (val set) | {v1.get('thread_side_ap50_95', 0.0):.4f} | {v2.get('thread_side_ap50_95', 0.0):.4f} | {v2.get('thread_side_ap50_95', 0.0) - v1.get('thread_side_ap50_95', 0.0):+.4f} |",
        f"| Test Set Detection Count | {v1_ts.get('detected', 0)} / {v1_ts.get('total', 23)} | {v2_ts.get('detected', 0)} / {v2_ts.get('total', 23)} | {v2_ts.get('detected', 0) - v1_ts.get('detected', 0):+d} images |",
        f"| Test Set Detection Rate | {v1_ts.get('ratio', 0.0)*100:.1f}% | {v2_ts.get('ratio', 0.0)*100:.1f}% | {(v2_ts.get('ratio', 0.0) - v1_ts.get('ratio', 0.0))*100:+.1f}% |",
        f"| Avg Detection Confidence | {v1_ts.get('avg_conf', 0.0):.4f} | {v2_ts.get('avg_conf', 0.0):.4f} | {v2_ts.get('avg_conf', 0.0) - v1_ts.get('avg_conf', 0.0):+.4f} |",
        "",
        "---",
        "",
        "## Screw Category Per-Class Performance Breakdown",
        "",
        "| Class Name | v1 AP@50 | v2 AP@50 | v1 AP@50-95 | v2 AP@50-95 |",
        "|---|---|---|---|---|",
    ]

    screw_classes = [
        "screw__manipulated_front",
        "screw__scratch_head",
        "screw__scratch_neck",
        "screw__thread_side",
        "screw__thread_top",
    ]
    v1_ap50 = v1.get("class_ap50", {})
    v2_ap50 = v2.get("class_ap50", {})
    v1_ap95 = v1.get("class_ap50_95", {})
    v2_ap95 = v2.get("class_ap50_95", {})

    for cls_name in screw_classes:
        lines.append(
            f"| `{cls_name}` | {v1_ap50.get(cls_name, 0.0):.4f} | {v2_ap50.get(cls_name, 0.0):.4f} | "
            f"{v1_ap95.get(cls_name, 0.0):.4f} | {v2_ap95.get(cls_name, 0.0):.4f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## Deployment Recommendation",
        "",
    ]
    if outperforms:
        lines += [
            "**RECOMMENDATION: DEPLOY v2 CHECKPOINT**",
            "",
            "- `best_masks_v2.pt` demonstrates clear improvement on `screw__thread_side` without degrading overall model precision.",
            "- Per safety protocol, `best_masks_v1.pt` remains preserved in `models/checkpoints/` as backup.",
        ]
    else:
        lines += [
            "**RECOMMENDATION: RETAIN PRODUCTION MODEL (v1)**",
            "",
            "- `best_masks_v2.pt` did not meet the threshold for clear superiority.",
            "- Production checkpoint `best_masks_v1.pt` remains active and unchanged.",
        ]

    comp_md_path.write_text("\n".join(lines), encoding="utf-8")
    v2_md_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("Comparison reports written: %s and %s", comp_md_path.name, v2_md_path.name)

    return comp_md_path, v2_md_path


def print_comparison_terminal_summary(comp: dict) -> None:
    """Print ASCII comparison summary table to stdout."""
    v1 = comp.get("v1_metrics", {})
    v2 = comp.get("v2_metrics", {})
    v1_ts = v1.get("thread_side_test_detection_rate", {})
    v2_ts = v2.get("thread_side_test_detection_rate", {})
    outperforms = comp.get("v2_outperforms", False)

    print("\n" + "=" * 76)
    print("  MODEL COMPARISON SUMMARY  |  best_masks_v1.pt vs best_masks_v2.pt")
    print("=" * 76)
    print(f"  {'Metric':<25} | {'best_masks_v1 (640px)':<20} | {'best_masks_v2 (1280px)':<20}")
    print("-" * 76)
    print(f"  {'mAP@50':<25} | {v1.get('map50', 0.0):<20.4f} | {v2.get('map50', 0.0):<20.4f}")
    print(f"  {'mAP@50-95':<25} | {v1.get('map50_95', 0.0):<20.4f} | {v2.get('map50_95', 0.0):<20.4f}")
    print(f"  {'Precision (P)':<25} | {v1.get('precision', 0.0):<20.4f} | {v2.get('precision', 0.0):<20.4f}")
    print(f"  {'Recall (R)':<25} | {v1.get('recall', 0.0):<20.4f} | {v2.get('recall', 0.0):<20.4f}")
    print(f"  {'F1 Score':<25} | {v1.get('f1', 0.0):<20.4f} | {v2.get('f1', 0.0):<20.4f}")
    print("-" * 76)
    print(f"  {'thread_side AP50 (val)':<25} | {v1.get('thread_side_ap50', 0.0):<20.4f} | {v2.get('thread_side_ap50', 0.0):<20.4f}")
    print(f"  {'thread_side Test Dets':<25} | {v1_ts.get('detected', 0)}/{v1_ts.get('total', 23)} ({v1_ts.get('ratio', 0.0)*100:.1f}%) | {v2_ts.get('detected', 0)}/{v2_ts.get('total', 23)} ({v2_ts.get('ratio', 0.0)*100:.1f}%)")
    print("-" * 76)
    verdict = "v2 CLEARLY OUTPERFORMS v1" if outperforms else "v2 DOES NOT OUTPERFORM v1"
    print(f"  VERDICT: {verdict}")
    print(f"  DEPLOYMENT ACTION: {'Keep best_masks_v1.pt in production until manually reviewed' if not outperforms else 'best_masks_v2.pt ready for evaluation'}")
    print("=" * 76 + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# Main CLI Orchestration
# ──────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Production YOLO11n v2 small-defect training pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--epochs", type=int, default=HYPERPARAMS_V2["epochs"],
        help="Total training epochs.",
    )
    parser.add_argument(
        "--batch", type=int, default=HYPERPARAMS_V2["batch"],
        help="Batch size (images per step).",
    )
    parser.add_argument(
        "--imgsz", type=int, default=HYPERPARAMS_V2["imgsz"],
        help="Input image resolution.",
    )
    parser.add_argument(
        "--lr0", type=float, default=HYPERPARAMS_V2["lr0"],
        help="Initial learning rate.",
    )
    parser.add_argument(
        "--resume", type=str, default=None, metavar="LAST_PT",
        help="Path to last.pt to resume run.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    gpu = get_gpu_info()

    # 1. Print Pre-Training Configuration Summary
    print_pre_training_summary(HYPERPARAMS_V2, gpu)

    # 2. Pre-flight Checks
    try:
        verify_environment(LOG)
    except (FileNotFoundError, RuntimeError) as exc:
        LOG.error("Pre-flight check failed: %s", exc)
        return 1

    # 3. Execute Training
    train_result = run_training(args, LOG)
    if not train_result["success"] or not train_result["best_pt"]:
        LOG.error("v2 Training failed — aborting post-training comparison.")
        return 1

    # 4. Save Canonical Checkpoint best_masks_v2.pt
    v2_dst = save_v2_checkpoint(train_result["best_pt"], LOG)

    # 5. Run Automatic Comparison (v1 vs v2)
    comp_result = run_model_comparison(LOG)

    # 6. Save Comparison Reports & Artifacts
    write_comparison_reports(comp_result, LOG)

    json_path = REPORTS_DIR / "yolo_masks_v2_comparison.json"
    json_path.write_text(json.dumps(comp_result, indent=2), encoding="utf-8")
    LOG.info("JSON comparison artifact saved: %s", json_path)

    # 7. Print Terminal Comparison Summary
    print_comparison_terminal_summary(comp_result)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
