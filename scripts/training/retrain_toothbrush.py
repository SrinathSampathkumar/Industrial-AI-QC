"""
retrain_toothbrush.py
=====================
Targeted PatchCore retrain: Toothbrush only.
Change: num_neighbors 5 -> 9   |   coreset_ratio stays at 0.05

Steps
-----
1. Backup existing toothbrush model artifacts
2. Retrain with new hyperparameter
3. Evaluate on original MVTec test set
4. Apply acceptance criteria (FP <= old, FN <= old, F1 >= old)
5. Keep or auto-restore

Author  : Srinath Sampathkumar
Modified: 2026-07-25  (targeted retrain script)
"""

import sys
import io
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torchvision.transforms.v2 import Compose, Normalize, Resize, ToImage, ToDtype
from PIL import Image

# ── Force UTF-8 output on Windows ────────────────────────────────────────────
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

torch.set_float32_matmul_precision("medium")

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).resolve().parents[2]
CATEGORY      = "toothbrush"
DATASET_ROOT  = PROJECT_ROOT / "datasets"
MODELS_DIR    = PROJECT_ROOT / "models" / "patchcore"
MODEL_DIR     = MODELS_DIR / CATEGORY
BACKUP_DIR    = MODELS_DIR / f"{CATEGORY}_backup_k5"
THRESHOLD_FILE = PROJECT_ROOT / "models" / "thresholds" / "thresholds.json"
RAW_CSV       = PROJECT_ROOT / "reports" / "raw_predictions.csv"

# ── Hyperparameters ───────────────────────────────────────────────────────────
OLD_NUM_NEIGHBORS = 5
NEW_NUM_NEIGHBORS = 9
BACKBONE          = "wide_resnet50_2"
LAYERS            = ["layer2", "layer3"]
CORESET_RATIO     = 0.05    # unchanged
BATCH_SIZE        = 16      # unchanged

# ── Threshold (unchanged by this script) ─────────────────────────────────────
with open(THRESHOLD_FILE, "r", encoding="utf-8") as f:
    THRESHOLD_DATA = json.load(f)
THRESHOLD = THRESHOLD_DATA[CATEGORY]["threshold"]

# ── Target images for spotlight reporting ─────────────────────────────────────
SPOTLIGHT_IMAGES = {"005.png", "006.png", "007.png"}

SEP = "=" * 68


def log(msg: str = "") -> None:
    print(msg, flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 0: Baseline from raw_predictions.csv
# ─────────────────────────────────────────────────────────────────────────────

def load_baseline() -> dict:
    """Load before-retrain scores from raw_predictions.csv."""
    df = pd.read_csv(RAW_CSV)
    tb = df[df["category"] == CATEGORY].copy()
    tb = tb.sort_values("image").reset_index(drop=True)

    y_true = (tb["true_label"] == "Anomaly").astype(int).values
    scores = tb["score"].values
    y_pred = (scores >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    # The raw_predictions.csv has "image" column as just "005.png", and true_label as "Normal".
    # For matching keys, we can reconstruct the subdir from true_label:
    def make_key(row):
        subdir = "good" if row["true_label"] == "Normal" else "defective"
        return f"{subdir}/{row['image']}"

    baseline = {
        "threshold":  THRESHOLD,
        "fp":         int(fp),
        "fn":         int(fn),
        "tp":         int(tp),
        "tn":         int(tn),
        "precision":  round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":     round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1":         round(f1_score(y_true, y_pred, zero_division=0), 4),
        "auroc":      round(roc_auc_score(y_true, scores), 4),
        "per_image":  {make_key(row): row["score"] for _, row in tb.iterrows()},
        "n_total":    len(tb),
    }
    return baseline


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Backup
# ─────────────────────────────────────────────────────────────────────────────

def backup_model() -> None:
    log(SEP)
    log("  STEP 1 — BACKUP EXISTING MODEL")
    log(SEP)

    if BACKUP_DIR.exists():
        log(f"  Removing stale backup: {BACKUP_DIR}")
        shutil.rmtree(BACKUP_DIR)

    shutil.copytree(MODEL_DIR, BACKUP_DIR, ignore=shutil.ignore_patterns('latest'))
    log(f"  Backup created : {BACKUP_DIR}")
    backup_size_mb = sum(
        f.stat().st_size for f in BACKUP_DIR.rglob("*") if f.is_file()
    ) / 1024 / 1024
    log(f"  Backup size    : {backup_size_mb:.1f} MB")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Retrain
# ─────────────────────────────────────────────────────────────────────────────

def retrain() -> tuple[object, object, dict]:
    """Run PatchCore training. Returns (model, engine, result_dict)."""
    log()
    log(SEP)
    log("  STEP 2 — RETRAINING TOOTHBRUSH PATCHCORE")
    log(f"  num_neighbors : {OLD_NUM_NEIGHBORS} -> {NEW_NUM_NEIGHBORS}")
    log(f"  coreset_ratio : {CORESET_RATIO}  (unchanged)")
    log(f"  backbone      : {BACKBONE}  (unchanged)")
    log(f"  layers        : {LAYERS}  (unchanged)")
    log(f"  batch_size    : {BATCH_SIZE}  (unchanged)")
    log(SEP)

    from anomalib.data import MVTecAD
    from anomalib.engine import Engine
    from anomalib.models import Patchcore

    datamodule = MVTecAD(
        root=str(DATASET_ROOT),
        category=CATEGORY,
        train_batch_size=BATCH_SIZE,
        eval_batch_size=BATCH_SIZE,
        num_workers=0,
    )
    datamodule.setup()

    log(f"  train_data : {len(datamodule.train_data)} images")
    log(f"  test_data  : {len(datamodule.test_data)} images")
    log(f"  val_data   : {len(datamodule.val_data)} images")

    model = Patchcore(
        backbone=BACKBONE,
        layers=LAYERS,
        coreset_sampling_ratio=CORESET_RATIO,
        num_neighbors=NEW_NUM_NEIGHBORS,
    )

    accel = "gpu" if torch.cuda.is_available() else "cpu"
    engine = Engine(
        accelerator=accel,
        devices=1,
        default_root_dir=str(MODEL_DIR),
    )

    t0 = time.time()
    engine.fit(model=model, datamodule=datamodule)
    elapsed = time.time() - t0
    log(f"  Training complete in {elapsed:.1f}s")

    log("  Running anomalib test evaluation...")
    test_results = engine.test(model=model, datamodule=datamodule)
    metrics = {k: float(v) for k, v in (test_results[0] if test_results else {}).items()}
    log(f"  image_AUROC   : {metrics.get('image_AUROC', 'N/A'):.4f}")
    log(f"  image_F1Score : {metrics.get('image_F1Score', 'N/A'):.4f}")

    return model, engine, datamodule, metrics, elapsed


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Inference on test set with new model
# ─────────────────────────────────────────────────────────────────────────────

def run_test_inference(model) -> dict:
    """
    Run inference on every image in datasets/toothbrush/test/ using the new
    model directly. Returns {image_path: score} mapping.
    Matches the exact logic in scripts/inference/inference_patchcore.py.
    """
    log()
    log(SEP)
    log("  STEP 3 — PER-IMAGE INFERENCE ON ORIGINAL TEST SET")
    log(SEP)

    transform = Compose([
        ToImage(),
        Resize((256, 256)),
        ToDtype(torch.float32, scale=True),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    model.eval()
    model.pre_processor = None
    device = next(model.parameters()).device

    test_root = DATASET_ROOT / CATEGORY / "test"
    results = {}

    t_start = time.time()
    for subdir in sorted(test_root.iterdir()):
        if not subdir.is_dir():
            continue
        label = "Anomaly" if subdir.name != "good" else "Normal"
        for img_path in sorted(subdir.glob("*.png")):
            img = Image.open(img_path).convert("RGB")
            tensor = transform(img).unsqueeze(0).to(device)

            with torch.no_grad():
                output = model(tensor)

            if hasattr(output, "pred_score") and output.pred_score is not None:
                score = float(output.pred_score.squeeze().cpu())
            elif hasattr(output, "anomaly_map") and output.anomaly_map is not None:
                score = float(output.anomaly_map.squeeze().max().cpu())
            else:
                score = 0.0

            key = f"{subdir.name}/{img_path.name}"
            results[key] = {
                "score":      score,
                "true_label": label,
                "subdir":     subdir.name,
                "filename":   img_path.name,
            }
            log(f"    [{label[:3]}] {key}  score={score:.6f}")

    t_end = time.time()
    inference_time = t_end - t_start
    log(f"\n  Inference complete: {len(results)} images in {inference_time:.2f}s")
    log(f"  Avg per image    : {inference_time/len(results)*1000:.0f}ms")

    return results, inference_time


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: Compute after-retrain metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_new_metrics(results: dict, inference_time: float) -> dict:
    names   = sorted(results.keys())
    y_true  = np.array([(1 if results[n]["true_label"] == "Anomaly" else 0) for n in names])
    scores  = np.array([results[n]["score"] for n in names])

    new_min, new_max = scores.min(), scores.max()
    log(f"\n  Score range (new model):  {new_min:.4f} – {new_max:.4f}")
    log(f"  Threshold applied      :  {THRESHOLD}")

    y_pred = (scores >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    new_metrics = {
        "threshold":      THRESHOLD,
        "fp":             int(fp),
        "fn":             int(fn),
        "tp":             int(tp),
        "tn":             int(tn),
        "precision":      round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":         round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1":             round(f1_score(y_true, y_pred, zero_division=0), 4),
        "auroc":          round(roc_auc_score(y_true, scores), 4),
        "inference_time": round(inference_time, 2),
        "per_image":      {n: results[n]["score"] for n in names},
    }
    return new_metrics


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: Acceptance criteria check
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_acceptance(old: dict, new: dict) -> tuple[bool, list[str]]:
    """Returns (passed, reasons)."""
    passed = True
    reasons = []

    # Criterion 1: FP must not increase
    if new["fp"] > old["fp"]:
        passed = False
        reasons.append(f"FAIL C1: FP increased {old['fp']} -> {new['fp']}")
    else:
        reasons.append(f"PASS C1: FP {old['fp']} -> {new['fp']} (no increase)")

    # Criterion 2: FN must not increase
    if new["fn"] > old["fn"]:
        passed = False
        reasons.append(f"FAIL C2: FN increased {old['fn']} -> {new['fn']}")
    else:
        reasons.append(f"PASS C2: FN {old['fn']} -> {new['fn']} (no increase)")

    # Criterion 3: F1 must not decrease
    if new["f1"] < old["f1"]:
        passed = False
        reasons.append(f"FAIL C3: F1 decreased {old['f1']:.4f} -> {new['f1']:.4f}")
    else:
        reasons.append(f"PASS C3: F1 {old['f1']:.4f} -> {new['f1']:.4f}")

    # Criterion 4: Overall test set regression check (AUROC must not drop > 2%)
    auroc_drop = old["auroc"] - new["auroc"]
    if auroc_drop > 0.02:
        passed = False
        reasons.append(f"FAIL C4: AUROC regression {old['auroc']:.4f} -> {new['auroc']:.4f} (drop={auroc_drop:.4f})")
    else:
        reasons.append(f"PASS C4: AUROC {old['auroc']:.4f} -> {new['auroc']:.4f}")

    return passed, reasons


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6: Save new artifacts if accepted
# ─────────────────────────────────────────────────────────────────────────────

def save_new_artifacts(model, engine, anomalib_metrics: dict, elapsed: float) -> None:
    """Persist model.pt, metadata.json, metrics.json for the new model."""
    out = MODEL_DIR

    # model.pt
    try:
        save_dict = {
            "model_state_dict":       model.state_dict(),
            "backbone":               BACKBONE,
            "layers":                 LAYERS,
            "num_neighbors":          NEW_NUM_NEIGHBORS,
            "coreset_sampling_ratio": CORESET_RATIO,
            "category":               CATEGORY,
        }
        try:
            save_dict["memory_bank"] = model.model.memory_bank
        except Exception:
            pass
        torch.save(save_dict, out / "model.pt")
        log("  model.pt saved.")
    except Exception as e:
        log(f"  WARNING: Could not save model.pt: {e}")

    # metadata.json
    metadata = {
        "category":               CATEGORY,
        "backbone":               BACKBONE,
        "layers":                 LAYERS,
        "coreset_sampling_ratio": CORESET_RATIO,
        "num_neighbors":          NEW_NUM_NEIGHBORS,
        "batch_size":             BATCH_SIZE,
        "training_images":        60,
        "training_time_s":        round(elapsed, 1),
        "accelerator":            "gpu" if torch.cuda.is_available() else "cpu",
        "anomalib_version":       _anomalib_version(),
        "torch_version":          torch.__version__,
        "metrics":                anomalib_metrics,
        "status":                 "SUCCESS",
        "retrain_note":           "num_neighbors changed 5->9 (targeted FP reduction)",
    }
    with open(out / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    log("  metadata.json saved.")

    # metrics.json
    with open(out / "metrics.json", "w") as f:
        json.dump(anomalib_metrics, f, indent=2)
    log("  metrics.json saved.")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7: Restore backup on failure
# ─────────────────────────────────────────────────────────────────────────────

def restore_backup() -> None:
    log()
    log(SEP)
    log("  AUTO-RESTORE: Restoring previous Toothbrush model from backup")
    log(SEP)

    # Find and delete the new checkpoint (highest vN)
    ckpt_root = MODEL_DIR / "Patchcore" / "MVTecAD" / CATEGORY
    if ckpt_root.exists():
        versions = sorted(
            [d for d in ckpt_root.iterdir() if d.is_dir() and d.name.startswith("v")],
            key=lambda p: int(p.name[1:])
        )
        if len(versions) > 1:
            newest = versions[-1]
            log(f"  Deleting new checkpoint: {newest}")
            shutil.rmtree(newest)

    # Restore model.pt, metadata.json, metrics.json from backup
    for fname in ["model.pt", "metadata.json", "metrics.json", "threshold.json"]:
        src = BACKUP_DIR / fname
        dst = MODEL_DIR / fname
        if src.exists():
            shutil.copy2(src, dst)
            log(f"  Restored: {fname}")

    log("  Restore complete. Previous model is active.")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 8: Print final report
# ─────────────────────────────────────────────────────────────────────────────

def print_report(
    old: dict,
    new: dict,
    acceptance_passed: bool,
    criteria_reasons: list[str],
    elapsed: float,
) -> None:
    log()
    log(SEP)
    log("  BEFORE vs AFTER — COMPARISON REPORT")
    log(SEP)

    log(f"\n  {'Metric':<22} {'OLD (k=5)':>12} {'NEW (k=9)':>12}  {'Delta':>10}")
    log("  " + "-" * 60)

    def delta_str(old_v, new_v, lower_is_better=False):
        d = new_v - old_v
        if d == 0:
            return "no change"
        if lower_is_better:
            return f"{'BETTER' if d < 0 else 'WORSE'} ({d:+.4f})"
        return f"{'BETTER' if d > 0 else 'WORSE'} ({d:+.4f})"

    rows = [
        ("Threshold",    old["threshold"],  new["threshold"],  False),
        ("True Positive", old["tp"],         new["tp"],          False),
        ("True Negative", old["tn"],         new["tn"],          False),
        ("False Positive", old["fp"],        new["fp"],          True),
        ("False Negative", old["fn"],        new["fn"],          True),
        ("Precision",    old["precision"],   new["precision"],   False),
        ("Recall",       old["recall"],      new["recall"],      False),
        ("F1 Score",     old["f1"],          new["f1"],          False),
        ("AUROC",        old["auroc"],       new["auroc"],       False),
    ]

    for label, o, n, lib in rows:
        if isinstance(o, float):
            log(f"  {label:<22} {o:>12.4f} {n:>12.4f}  {delta_str(o, n, lib)}")
        else:
            d = n - o
            mark = "better" if (lib and d < 0) or (not lib and d > 0) else ("worse" if d != 0 else "no change")
            log(f"  {label:<22} {o:>12d} {n:>12d}  {d:+d} ({mark})")

    log()
    log(SEP)
    log("  SPOTLIGHT — IMAGES 005.png / 006.png / 007.png")
    log(SEP)
    log(f"\n  {'Image':<14} {'OLD score':>12} {'NEW score':>12} {'OLD verdict':>14} {'NEW verdict':>14}")
    log("  " + "-" * 70)
    for img in ["good/005.png", "good/006.png", "good/007.png"]:
        old_score = old["per_image"].get(img, float("nan"))
        new_score = new["per_image"].get(img, float("nan"))
        old_verd  = "FAIL (FP)" if old_score >= THRESHOLD else "PASS"
        new_verd  = "FAIL (FP)" if new_score >= THRESHOLD else "PASS"
        improved  = " <-- FIXED" if old_verd.startswith("FAIL") and new_verd == "PASS" else ""
        log(f"  {img:<14} {old_score:>12.6f} {new_score:>12.6f} {old_verd:>14} {new_verd:>14}{improved}")

    log()
    log(SEP)
    log("  ACCEPTANCE CRITERIA EVALUATION")
    log(SEP)
    for r in criteria_reasons:
        log(f"  {r}")

    log()
    log(SEP)
    if acceptance_passed:
        log("  FINAL DECISION : DEPLOY NEW MODEL (k=9)")
        log(f"  Training time  : {elapsed:.1f}s")
        log(f"  Backup kept at : {BACKUP_DIR}")
    else:
        log("  FINAL DECISION : KEEP OLD MODEL (k=5)")
        log("  New model REJECTED — previous model has been auto-restored.")
        log(f"  Failed checkpoint removed. Backup at: {BACKUP_DIR}")
    log(SEP)


def _anomalib_version() -> str:
    try:
        import anomalib
        return anomalib.__version__
    except Exception:
        return "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    log()
    log(SEP)
    log("  TOOTHBRUSH PATCHCORE TARGETED RETRAIN")
    log(f"  Change: num_neighbors {OLD_NUM_NEIGHBORS} -> {NEW_NUM_NEIGHBORS}")
    log(f"  Threshold kept at: {THRESHOLD}  (unchanged)")
    log(SEP)

    # 0. Load baseline
    log("\n  Loading baseline from raw_predictions.csv ...")
    old_metrics = load_baseline()
    log(f"  Baseline — FP={old_metrics['fp']}  FN={old_metrics['fn']}  "
        f"F1={old_metrics['f1']:.4f}  AUROC={old_metrics['auroc']:.4f}")

    # 1. Backup
    backup_model()

    acceptance_passed = False
    criteria_reasons  = []
    new_metrics       = {}
    elapsed           = 0.0

    try:
        # 2. Retrain
        model, engine, datamodule, anomalib_metrics, elapsed = retrain()

        # 3. Inference
        results, infer_time = run_test_inference(model)

        # 4. Compute metrics
        log()
        log(SEP)
        log("  STEP 4 — COMPUTING COMPARISON METRICS")
        log(SEP)
        new_metrics = compute_new_metrics(results, infer_time)
        log(f"  New model — FP={new_metrics['fp']}  FN={new_metrics['fn']}  "
            f"F1={new_metrics['f1']:.4f}  AUROC={new_metrics['auroc']:.4f}")

        # 5. Acceptance check
        acceptance_passed, criteria_reasons = evaluate_acceptance(old_metrics, new_metrics)

        if acceptance_passed:
            # 6a. Save new artifacts
            log()
            log(SEP)
            log("  STEP 5 — SAVING NEW MODEL ARTIFACTS")
            log(SEP)
            save_new_artifacts(model, engine, anomalib_metrics, elapsed)
        else:
            # 6b. Restore old model
            restore_backup()

    except Exception as exc:
        log(f"\n  ERROR during retrain: {exc}")
        import traceback
        traceback.print_exc()
        criteria_reasons = [f"FAIL: Exception during retrain: {exc}"]
        acceptance_passed = False
        restore_backup()

    # 7. Print final report
    if new_metrics:
        print_report(old_metrics, new_metrics, acceptance_passed, criteria_reasons, elapsed)
    else:
        log()
        log(SEP)
        log("  FINAL DECISION : KEEP OLD MODEL (retrain failed before evaluation)")
        log("  Auto-restore has been applied.")
        log(SEP)


if __name__ == "__main__":
    main()
