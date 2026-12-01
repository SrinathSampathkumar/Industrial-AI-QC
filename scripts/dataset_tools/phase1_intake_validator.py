# -*- coding: utf-8 -*-
"""
Phase 1 Data Acquisition -- Intake Validator
=============================================
Drop new images + labels into datasets_v5_phase1/incoming/<class_name>/
then run this script to validate every image before it is counted as Approved.

Usage:
    python scripts/dataset_tools/phase1_intake_validator.py

Outputs:
    - Console report per image (PASS / FAIL / WARN)
    - runs/mvtec/analysis/phase1_intake_report.csv
    - Updated tracking table at end

Does NOT modify any existing dataset.
"""

import os
import csv
import hashlib
import sys
from pathlib import Path
from datetime import datetime

# ── Configuration ────────────────────────────────────────────────────────────
ROOT         = Path(__file__).resolve().parents[2]
STAGE_INCOMING = ROOT / "datasets_v5_phase1" / "incoming"
REPORT_PATH  = ROOT / "runs" / "mvtec" / "analysis" / "phase1_intake_report.csv"

# Existing dataset image directories to check for duplicates
EXISTING_IMAGE_DIRS = [
    ROOT / "datasets" / "screw" / "test" / "manipulated_front",
    ROOT / "datasets" / "cable" / "test" / "cable_swap",
    ROOT / "datasets" / "cable" / "test" / "combined",
    ROOT / "datasets_yolo" / "images" / "train",
    ROOT / "datasets_yolo" / "images" / "val",
    ROOT / "test_images",
]

# Class definitions
CLASS_CONFIG = {
    "screw__manipulated_front": {
        "class_id": 46,
        "min_resolution": (900, 900),
        "min_bbox_area": 0.004,
        "roi_threshold": 0.008,
        "valid_extensions": {".jpg", ".jpeg", ".png"},
        "index_start": 24,
        "required": 36,
    },
    "cable__cable_swap": {
        "class_id": 4,
        "min_resolution": (700, 700),
        "min_bbox_area": 0.01,
        "roi_threshold": None,
        "valid_extensions": {".jpg", ".jpeg", ".png"},
        "index_start": 12,
        "required": 40,
    },
    "cable__combined": {
        "class_id": 5,
        "min_resolution": (700, 700),
        "min_bbox_area": 0.0025,  # w*h minimum per bbox
        "roi_threshold": None,
        "valid_extensions": {".jpg", ".jpeg", ".png"},
        "index_start": 11,
        "required": 31,
    },
}

TOTAL_REQUIRED = 107


# ── Utilities ─────────────────────────────────────────────────────────────────
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_image_size(path: Path):
    """Return (width, height) without PIL if PIL not available."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size  # (width, height)
    except ImportError:
        # Fallback: read PNG/JPEG header bytes
        with open(path, "rb") as f:
            header = f.read(24)
        if header[:8] == b"\x89PNG\r\n\x1a\n":
            import struct
            w, h = struct.unpack(">II", header[16:24])
            return (w, h)
        elif header[:2] == b"\xff\xd8":
            # JPEG — scan for SOF marker
            f = open(path, "rb")
            f.read(2)
            while True:
                marker, = __import__("struct").unpack(">H", f.read(2))
                length, = __import__("struct").unpack(">H", f.read(2))
                if marker in (0xFFC0, 0xFFC2):
                    f.read(1)
                    h, w = __import__("struct").unpack(">HH", f.read(4))
                    f.close()
                    return (w, h)
                f.read(length - 2)
        return (0, 0)


def parse_label(label_path: Path):
    """Parse YOLO label file. Returns list of (class_id, cx, cy, w, h)."""
    boxes = []
    if not label_path.exists():
        return None  # missing
    with open(label_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                return "MALFORMED"
            try:
                cls = int(parts[0])
                cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                boxes.append((cls, cx, cy, w, h))
            except ValueError:
                return "MALFORMED"
    return boxes


def build_existing_hash_set():
    """Compute SHA-256 hashes of all images in existing datasets."""
    print("Building existing image hash index (this may take a moment)...")
    hashes = set()
    for d in EXISTING_IMAGE_DIRS:
        if not d.exists():
            continue
        for img in d.rglob("*"):
            if img.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                try:
                    hashes.add(sha256_file(img))
                except Exception:
                    pass
    print(f"  Indexed {len(hashes)} existing images for duplicate detection.")
    return hashes


def detect_class(filename: str):
    """Determine which Phase 1 class this filename belongs to."""
    stem = Path(filename).stem
    for cls in CLASS_CONFIG:
        if stem.startswith(cls + "__"):
            return cls
    return None


# ── Per-image validation ───────────────────────────────────────────────────────
def validate_image(img_path: Path, existing_hashes: set, stage_hashes: dict) -> dict:
    """
    Run all checks on a single image + its label.
    Returns a result dict with keys: filename, class, status, issues, roi_flag, notes
    """
    result = {
        "filename": img_path.name,
        "class": None,
        "status": "PASS",
        "issues": [],
        "warnings": [],
        "roi_flag": "N/A",
        "image_size": "?",
        "num_bboxes": 0,
        "bbox_min_area": "?",
        "hash": "",
    }

    # ── 1. Detect class from filename
    cls_name = detect_class(img_path.name)
    if cls_name is None:
        result["status"] = "FAIL"
        result["issues"].append("UNKNOWN_CLASS: filename does not start with a known Phase 1 class prefix")
        return result
    result["class"] = cls_name
    cfg = CLASS_CONFIG[cls_name]

    # ── 2. Extension check
    if img_path.suffix.lower() not in cfg["valid_extensions"]:
        result["status"] = "FAIL"
        result["issues"].append(f"INVALID_EXTENSION: {img_path.suffix} not in {cfg['valid_extensions']}")

    # ── 3. Hash / duplicate check against existing datasets
    try:
        h = sha256_file(img_path)
        result["hash"] = h[:16] + "..."
        if h in existing_hashes:
            result["status"] = "FAIL"
            result["issues"].append("DUPLICATE: identical file exists in an existing dataset directory")
        if h in stage_hashes:
            result["status"] = "FAIL"
            result["issues"].append("DUPLICATE: identical file already present in staging batch")
        stage_hashes[h] = img_path.name
    except Exception as e:
        result["warnings"].append(f"HASH_ERROR: {e}")

    # ── 4. Resolution check
    try:
        w_px, h_px = get_image_size(img_path)
        result["image_size"] = f"{w_px}x{h_px}"
        min_w, min_h = cfg["min_resolution"]
        if w_px < min_w or h_px < min_h:
            result["status"] = "FAIL"
            result["issues"].append(
                f"LOW_RESOLUTION: {w_px}x{h_px} < required {min_w}x{min_h}"
            )
    except Exception as e:
        result["warnings"].append(f"SIZE_READ_ERROR: {e}")

    # ── 5. Label file existence
    label_path = img_path.with_suffix(".txt")
    if not label_path.exists():
        result["status"] = "FAIL"
        result["issues"].append(f"MISSING_LABEL: {label_path.name} not found alongside image")
        return result

    # ── 6. Parse label
    boxes = parse_label(label_path)
    if boxes is None:
        result["status"] = "FAIL"
        result["issues"].append("EMPTY_LABEL: label file exists but has no annotations")
        return result
    if boxes == "MALFORMED":
        result["status"] = "FAIL"
        result["issues"].append("MALFORMED_LABEL: label file has invalid format (expected 5 values per line)")
        return result

    result["num_bboxes"] = len(boxes)

    # ── 7. Class ID check
    wrong_ids = [b[0] for b in boxes if b[0] != cfg["class_id"]]
    if wrong_ids:
        result["status"] = "FAIL"
        result["issues"].append(
            f"WRONG_CLASS_ID: found IDs {set(wrong_ids)}, expected {cfg['class_id']}"
        )

    # ── 8. Coordinate range check
    out_of_range = [b for b in boxes if not (0.0 <= b[1] <= 1.0 and 0.0 <= b[2] <= 1.0
                                              and 0.0 < b[3] <= 1.0 and 0.0 < b[4] <= 1.0)]
    if out_of_range:
        result["status"] = "FAIL"
        result["issues"].append(f"BBOX_OUT_OF_RANGE: {len(out_of_range)} box(es) have coordinates outside [0,1]")

    # ── 9. Minimum bbox area check + ROI flagging (per-box)
    min_area = cfg["min_bbox_area"]
    roi_thresh = cfg.get("roi_threshold")
    areas = [b[3] * b[4] for b in boxes]
    min_detected = min(areas) if areas else 0
    result["bbox_min_area"] = f"{min_detected:.5f}"

    if min_detected < min_area:
        if cls_name == "screw__manipulated_front":
            result["status"] = "WARN" if result["status"] == "PASS" else result["status"]
            result["warnings"].append(
                f"TINY_BBOX: min area {min_detected:.5f} < {min_area} — manual ROI review required"
            )
        else:
            result["status"] = "FAIL"
            result["issues"].append(f"TINY_BBOX: min bbox area {min_detected:.5f} < minimum {min_area}")

    # ── 10. ROI flag (screw only)
    if cls_name == "screw__manipulated_front" and roi_thresh:
        avg_area = sum(areas) / len(areas) if areas else 0
        if avg_area < min_area:
            result["roi_flag"] = "ROI_REQUIRED"
        elif avg_area < roi_thresh:
            result["roi_flag"] = "ROI_RECOMMENDED"
        else:
            result["roi_flag"] = "ROI_NOT_NEEDED"

    # ── 11. cable__combined: require >= 2 bboxes
    if cls_name == "cable__combined" and len(boxes) < 2:
        result["status"] = "WARN" if result["status"] == "PASS" else result["status"]
        result["warnings"].append(
            "FEW_BBOXES: cable__combined image has only 1 annotation — "
            "confirm this is an approved edge case, not a single-defect image"
        )

    return result


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("PHASE 1 INTAKE VALIDATOR")
    print(f"Staged images: {STAGE_INCOMING}")
    print("=" * 70)

    if not STAGE_INCOMING.exists():
        print("ERROR: Staging directory not found. Run Phase 1 setup first.")
        sys.exit(1)

    # Collect all images in staging area recursively
    staged_imgs = sorted([
        p for p in STAGE_INCOMING.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ])

    if not staged_imgs:
        print("\n[EMPTY] No images found in datasets_v5_phase1/incoming/")
        print("        Drop new images there and run this validator again.")
        _print_tracking({}, [])
        return

    # Build existing hash set
    existing_hashes = build_existing_hash_set()

    # Validate each image
    print(f"\nValidating {len(staged_imgs)} staged image(s)...\n")
    results = []
    stage_hashes = {}  # track hashes within this batch
    for img_path in staged_imgs:
        r = validate_image(img_path, existing_hashes, stage_hashes)
        results.append(r)
        icon = {"PASS": "[PASS]", "FAIL": "[FAIL]", "WARN": "[WARN]"}.get(r["status"], "[?]  ")
        print(f"  {icon} {r['filename']:<55} {r['status']}")
        if r["issues"]:
            for issue in r["issues"]:
                print(f"         ISSUE: {issue}")
        if r["warnings"]:
            for w in r["warnings"]:
                print(f"         WARN:  {w}")
        if r["roi_flag"] not in ("N/A", "ROI_NOT_NEEDED"):
            print(f"         ROI:   {r['roi_flag']}")

    # Write CSV report
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "filename", "class", "status", "image_size", "num_bboxes",
            "bbox_min_area", "roi_flag", "issues", "warnings", "hash"
        ])
        writer.writeheader()
        for r in results:
            writer.writerow({
                **r,
                "issues": "; ".join(r["issues"]),
                "warnings": "; ".join(r["warnings"]),
            })
    print(f"\nFull report written to: {REPORT_PATH}")

    # Tracking summary
    _print_tracking(results, staged_imgs)


def _print_tracking(results, staged_imgs):
    cls_stats = {cls: {"pass": 0, "warn": 0, "fail": 0} for cls in CLASS_CONFIG}
    for r in results:
        if r["class"] in cls_stats:
            key = r["status"].lower() if r["status"] in ("PASS", "WARN") else "fail"
            cls_stats[r["class"]][key] += 1

    print("\n" + "=" * 70)
    print("TRACKING TABLE")
    print("=" * 70)
    print(f"{'Class':<35} {'Required':>9} {'In Staging':>11} {'PASS':>6} {'WARN':>6} {'FAIL':>6} {'Remaining':>10}")
    print("-" * 70)

    total_req = total_staged = total_pass = total_warn = total_fail = 0
    for cls, cfg in CLASS_CONFIG.items():
        req = cfg["required"]
        staged = cls_stats[cls]["pass"] + cls_stats[cls]["warn"] + cls_stats[cls]["fail"]
        p = cls_stats[cls]["pass"]
        w = cls_stats[cls]["warn"]
        ff = cls_stats[cls]["fail"]
        approved = p + w  # WARN = pending manual review, not hard fail
        remaining = max(0, req - approved)
        print(f"  {cls:<33} {req:>9} {staged:>11} {p:>6} {w:>6} {ff:>6} {remaining:>10}")
        total_req += req
        total_staged += staged
        total_pass += p
        total_warn += w
        total_fail += ff

    total_approved = total_pass + total_warn
    print("-" * 70)
    print(f"  {'TOTAL':<33} {total_req:>9} {total_staged:>11} {total_pass:>6} {total_warn:>6} {total_fail:>6} {max(0,total_req-total_approved):>10}")
    print()
    print(f"  Approved (PASS+WARN): {total_approved} / {total_req}")
    print(f"  Hard failures (FAIL): {total_fail}")
    print(f"  Still needed:         {max(0, total_req - total_approved)}")
    if total_fail > 0:
        print("\n  ACTION: Fix all FAIL images before proceeding. See report CSV for details.")
    if total_approved == total_req:
        print("\n  COMPLETE: All 117 images acquired and passing. Ready for duplicate + merge step.")
    print("=" * 70)


if __name__ == "__main__":
    main()
