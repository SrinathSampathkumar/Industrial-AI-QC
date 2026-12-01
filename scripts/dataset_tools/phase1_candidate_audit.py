#!/usr/bin/env python3
"""
Phase 1 Candidate Audit Tool
Industrial-AI-QC — Dataset Expansion Phase A

Purpose:
  Audits incoming candidate images against:
  - SHA256 exact duplicate detection
  - Perceptual hash (pHash) near-duplicate detection
  - Existing dataset fingerprints (datasets_yolo, datasets_yolo_balanced,
    datasets_yolo_masks, datasets_yolo_v4_targeted, datasets_v5_phase1)
  - Image dimension validation
  - YOLO label format validation
  - Annotation existence checks

IMPORTANT:
  This tool NEVER automatically approves uncertain images.
  All flagged candidates require manual human review before integration.
  The validation set MUST NEVER be modified.

Usage:
  python scripts/dataset_tools/phase1_candidate_audit.py [--class CLASS_NAME]

Author: Industrial-AI-QC Phase A Automation
"""

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Optional

# --------------------------------------------------------------------------- #
# Optional imports — graceful degradation if not available
# --------------------------------------------------------------------------- #
try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False
    print("[WARNING] Pillow not installed. Image dimension checks will be skipped.")
    print("          Install with: pip install Pillow")

try:
    import imagehash
    IMAGEHASH_AVAILABLE = True
except ImportError:
    IMAGEHASH_AVAILABLE = False
    print("[WARNING] imagehash not installed. Perceptual hash checks will be skipped.")
    print("          Install with: pip install imagehash")

# --------------------------------------------------------------------------- #
# Project paths
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

INCOMING_ROOT = PROJECT_ROOT / "datasets_v5_phase1" / "incoming"
APPROVED_ROOT = PROJECT_ROOT / "datasets_v5_phase1" / "approved"
REJECTED_ROOT = PROJECT_ROOT / "datasets_v5_phase1" / "rejected"

ANALYSIS_DIR = PROJECT_ROOT / "runs" / "mvtec" / "analysis"
TRACKER_CSV = ANALYSIS_DIR / "phase1_acquisition_tracker.csv"

# Existing datasets to check for duplicates
EXISTING_DATASET_ROOTS = [
    PROJECT_ROOT / "datasets_yolo" / "images" / "train",
    PROJECT_ROOT / "datasets_yolo" / "images" / "val",
    PROJECT_ROOT / "datasets_yolo_balanced",
    PROJECT_ROOT / "datasets_yolo_masks" / "images",
    PROJECT_ROOT / "datasets_yolo_v4_targeted",
    PROJECT_ROOT / "datasets_v5_phase1" / "approved",
]

# Validation set path — MUST NEVER BE TOUCHED
FROZEN_VAL_PATH = PROJECT_ROOT / "datasets_yolo" / "images" / "val"

# Target classes
TARGET_CLASSES = [
    "screw__manipulated_front",
    "cable__cable_swap",
    "cable__combined",
    "zipper__combined",
    "pill__combined",
    "cable__cable_poke_insulation",
    "metal_nut__scratch",
    "wood__combined",
    "wood__hole",
    "grid__broken",
]

# Minimum acceptable image dimensions
MIN_WIDTH = 256
MIN_HEIGHT = 256

# Perceptual hash similarity threshold (lower = more strict)
# Hamming distance > PHASH_THRESHOLD means NOT a near-duplicate
PHASH_THRESHOLD = 10

# YOLO label constraints
MAX_COORD = 1.0
MIN_COORD = 0.0
MIN_BOX_SIZE = 0.001  # minimum normalized width or height

# --------------------------------------------------------------------------- #
# Fingerprint cache
# --------------------------------------------------------------------------- #

def compute_sha256(filepath: Path) -> str:
    """Compute SHA256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_phash(filepath: Path) -> Optional[object]:
    """Compute perceptual hash of an image. Returns None if unavailable."""
    if not IMAGEHASH_AVAILABLE or not PIL_AVAILABLE:
        return None
    try:
        img = Image.open(filepath).convert("RGB")
        return imagehash.phash(img)
    except Exception as e:
        print(f"  [WARN] pHash failed for {filepath.name}: {e}")
        return None


def build_existing_fingerprints(verbose: bool = True) -> dict:
    """
    Scan all existing datasets and build SHA256 + pHash fingerprint database.

    Returns:
        dict with keys:
          'sha256': {hash_str: list of paths}
          'phash':  {hash_obj: list of paths}
    """
    db = {"sha256": {}, "phash": {}}
    total_scanned = 0

    for dataset_root in EXISTING_DATASET_ROOTS:
        if not dataset_root.exists():
            if verbose:
                print(f"  [SKIP] Does not exist: {dataset_root}")
            continue

        image_files = []
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff", "*.webp"):
            image_files.extend(dataset_root.rglob(ext))

        for img_path in image_files:
            # SAFETY CHECK: never fingerprint val images (we just record them for detection)
            sha = compute_sha256(img_path)
            db["sha256"].setdefault(sha, []).append(str(img_path))

            if IMAGEHASH_AVAILABLE and PIL_AVAILABLE:
                ph = compute_phash(img_path)
                if ph is not None:
                    db["phash"].setdefault(str(ph), []).append(str(img_path))

            total_scanned += 1

    if verbose:
        print(f"  [INFO] Fingerprinted {total_scanned} existing images across {len(EXISTING_DATASET_ROOTS)} dataset roots")
        print(f"  [INFO] Unique SHA256: {len(db['sha256'])}")
        if IMAGEHASH_AVAILABLE:
            print(f"  [INFO] Unique pHash: {len(db['phash'])}")

    return db


# --------------------------------------------------------------------------- #
# Validation helpers
# --------------------------------------------------------------------------- #

def check_image_dimensions(filepath: Path) -> tuple:
    """
    Returns (width, height, is_acceptable, reason)
    """
    if not PIL_AVAILABLE:
        return (None, None, None, "PIL not available")
    try:
        with Image.open(filepath) as img:
            w, h = img.size
        acceptable = (w >= MIN_WIDTH and h >= MIN_HEIGHT)
        reason = "" if acceptable else f"Resolution {w}x{h} below minimum {MIN_WIDTH}x{MIN_HEIGHT}"
        return (w, h, acceptable, reason)
    except Exception as e:
        return (None, None, False, f"Cannot open image: {e}")


def validate_yolo_label(label_path: Path, num_classes: int = 73) -> tuple:
    """
    Validate a YOLO label file.

    Returns (is_valid, issues: list[str], box_count: int)
    """
    issues = []
    box_count = 0

    if not label_path.exists():
        return (False, ["Label file not found"], 0)

    try:
        with open(label_path, "r") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]
    except Exception as e:
        return (False, [f"Cannot read label file: {e}"], 0)

    if len(lines) == 0:
        return (False, ["Label file is empty"], 0)

    for i, line in enumerate(lines):
        parts = line.split()
        if len(parts) < 5:
            issues.append(f"Line {i+1}: Too few fields ({len(parts)}, expected >=5)")
            continue

        try:
            cls_id = int(parts[0])
            coords = [float(p) for p in parts[1:5]]
        except ValueError as e:
            issues.append(f"Line {i+1}: Invalid numeric value: {e}")
            continue

        # Class ID check
        if cls_id < 0 or cls_id >= num_classes:
            issues.append(f"Line {i+1}: Class ID {cls_id} out of range [0, {num_classes-1}]")

        # Coordinate range check
        cx, cy, bw, bh = coords
        for name, val in [("cx", cx), ("cy", cy), ("bw", bw), ("bh", bh)]:
            if val < MIN_COORD or val > MAX_COORD:
                issues.append(f"Line {i+1}: {name}={val:.6f} out of valid range [0, 1]")

        # Zero-area box check
        if bw < MIN_BOX_SIZE:
            issues.append(f"Line {i+1}: box width {bw:.6f} is near-zero (< {MIN_BOX_SIZE})")
        if bh < MIN_BOX_SIZE:
            issues.append(f"Line {i+1}: box height {bh:.6f} is near-zero (< {MIN_BOX_SIZE})")

        # Boundary check (box must not go outside image)
        if (cx - bw/2) < 0 or (cx + bw/2) > 1.0:
            issues.append(f"Line {i+1}: box extends outside horizontal boundary")
        if (cy - bh/2) < 0 or (cy + bh/2) > 1.0:
            issues.append(f"Line {i+1}: box extends outside vertical boundary")

        box_count += 1

    is_valid = len(issues) == 0
    return (is_valid, issues, box_count)


def check_duplicate(sha256: str, phash_obj, db: dict, candidate_path: Path) -> tuple:
    """
    Check a candidate image against the existing database.

    Returns (status, detail)
    status: 'EXACT_DUPLICATE' | 'NEAR_DUPLICATE' | 'CLEAN' | 'UNKNOWN'
    """
    # Exact duplicate check
    if sha256 in db["sha256"]:
        matching = db["sha256"][sha256]
        # Filter out self-references
        matching = [p for p in matching if Path(p) != candidate_path]
        if matching:
            return ("EXACT_DUPLICATE", f"Matches: {matching[0]}")

    # Perceptual duplicate check
    if phash_obj is not None and IMAGEHASH_AVAILABLE:
        phash_str = str(phash_obj)
        for existing_phash_str, existing_paths in db["phash"].items():
            try:
                existing_phash = imagehash.hex_to_hash(existing_phash_str)
                distance = phash_obj - existing_phash
                if distance <= PHASH_THRESHOLD:
                    matching = [p for p in existing_paths if Path(p) != candidate_path]
                    if matching:
                        return ("NEAR_DUPLICATE", f"pHash distance={distance} to: {matching[0]}")
            except Exception:
                continue

    if not IMAGEHASH_AVAILABLE:
        return ("UNKNOWN", "pHash not available — install imagehash for full check")

    return ("CLEAN", "")


# --------------------------------------------------------------------------- #
# Main audit logic
# --------------------------------------------------------------------------- #

def audit_class_folder(
    class_name: str,
    incoming_dir: Path,
    db: dict,
    labels_dir: Optional[Path] = None,
) -> list:
    """
    Audit all candidate images in a class incoming folder.

    Returns list of result dicts.
    """
    results = []

    if not incoming_dir.exists():
        print(f"  [SKIP] Incoming folder not found: {incoming_dir}")
        return results

    image_files = []
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tiff", "*.webp"):
        image_files.extend(incoming_dir.glob(ext))

    if not image_files:
        print(f"  [INFO] No images found in: {incoming_dir}")
        return results

    print(f"  [INFO] Found {len(image_files)} candidate images for {class_name}")

    for img_path in sorted(image_files):
        result = {
            "candidate_id": f"CAND_{class_name}_{img_path.stem}",
            "target_class": class_name,
            "source": "INCOMING",
            "original_filename": img_path.name,
            "local_filename": str(img_path),
            "sha256": None,
            "phash": None,
            "width": None,
            "height": None,
            "dimension_ok": None,
            "dimension_reason": "",
            "duplicate_status": "UNKNOWN",
            "duplicate_detail": "",
            "annotation_found": False,
            "annotation_path": "",
            "annotation_valid": None,
            "annotation_issues": [],
            "box_count": 0,
            "flags": [],
            "review_status": "REQUIRES_MANUAL_REVIEW",
            "auto_decision": "HOLD",
        }

        print(f"    Auditing: {img_path.name}")

        # --- Step 1: SHA256 ---
        try:
            sha = compute_sha256(img_path)
            result["sha256"] = sha
        except Exception as e:
            result["flags"].append(f"SHA256_FAILED: {e}")

        # --- Step 2: pHash ---
        phash_obj = compute_phash(img_path)
        if phash_obj is not None:
            result["phash"] = str(phash_obj)

        # --- Step 3: Duplicate check ---
        if result["sha256"]:
            dup_status, dup_detail = check_duplicate(result["sha256"], phash_obj, db, img_path)
            result["duplicate_status"] = dup_status
            result["duplicate_detail"] = dup_detail
            if dup_status == "EXACT_DUPLICATE":
                result["flags"].append("EXACT_DUPLICATE")
                result["auto_decision"] = "REJECT"
            elif dup_status == "NEAR_DUPLICATE":
                result["flags"].append("NEAR_DUPLICATE — MANUAL REVIEW REQUIRED")

        # --- Step 4: Dimension check ---
        w, h, dim_ok, dim_reason = check_image_dimensions(img_path)
        result["width"] = w
        result["height"] = h
        result["dimension_ok"] = dim_ok
        result["dimension_reason"] = dim_reason
        if dim_ok is False:
            result["flags"].append(f"LOW_RESOLUTION: {dim_reason}")

        # --- Step 5: Annotation check ---
        if labels_dir and labels_dir.exists():
            label_path = labels_dir / (img_path.stem + ".txt")
            if label_path.exists():
                result["annotation_found"] = True
                result["annotation_path"] = str(label_path)
                is_valid, issues, box_count = validate_yolo_label(label_path)
                result["annotation_valid"] = is_valid
                result["annotation_issues"] = issues
                result["box_count"] = box_count
                if not is_valid:
                    result["flags"].append(f"INVALID_ANNOTATION: {'; '.join(issues[:3])}")
                if box_count == 0:
                    result["flags"].append("ZERO_BOXES")
            else:
                result["annotation_found"] = False
                result["flags"].append("ANNOTATION_MISSING")
        else:
            result["annotation_found"] = None
            result["flags"].append("ANNOTATION_DIR_NOT_SPECIFIED")

        # --- Step 6: Final auto-decision ---
        if result["auto_decision"] != "REJECT":
            if "EXACT_DUPLICATE" in result["flags"]:
                result["auto_decision"] = "REJECT"
            elif result["flags"]:
                result["auto_decision"] = "HOLD — REQUIRES MANUAL REVIEW"
                result["review_status"] = "MANUAL_REVIEW_REQUIRED"
            else:
                result["auto_decision"] = "HOLD — PASSED AUTOMATED CHECKS — AWAITING HUMAN APPROVAL"
                result["review_status"] = "PENDING_HUMAN_APPROVAL"

        # Print summary
        flag_str = " | ".join(result["flags"]) if result["flags"] else "NONE"
        print(f"      SHA256: {result['sha256'][:16]}... | Dup: {result['duplicate_status']} | "
              f"Dims: {w}x{h} | Annot: {result['annotation_found']} | Flags: {flag_str}")

        results.append(result)

    return results


def print_statistics(all_results: list):
    """Print candidate statistics summary."""
    print("\n" + "="*70)
    print("CANDIDATE AUDIT STATISTICS")
    print("="*70)

    by_class = {}
    for r in all_results:
        cls = r["target_class"]
        by_class.setdefault(cls, []).append(r)

    total = len(all_results)
    exact_dups = sum(1 for r in all_results if r["duplicate_status"] == "EXACT_DUPLICATE")
    near_dups = sum(1 for r in all_results if r["duplicate_status"] == "NEAR_DUPLICATE")
    low_res = sum(1 for r in all_results if r["dimension_ok"] is False)
    missing_annot = sum(1 for r in all_results if r["annotation_found"] is False)
    passed_auto = sum(1 for r in all_results if "PASSED AUTOMATED CHECKS" in r["auto_decision"])

    print(f"\nTotal candidates scanned:  {total}")
    print(f"Exact duplicates:          {exact_dups}")
    print(f"Near duplicates:           {near_dups}")
    print(f"Low resolution:            {low_res}")
    print(f"Missing annotations:       {missing_annot}")
    print(f"Passed automated checks:   {passed_auto}")
    print(f"Requiring manual review:   {total - exact_dups - passed_auto}")
    print()

    print(f"{'Class':<40} {'Total':>6} {'ExactDup':>9} {'NearDup':>8} {'Passed':>7}")
    print("-"*70)
    for cls in TARGET_CLASSES:
        results = by_class.get(cls, [])
        n = len(results)
        ed = sum(1 for r in results if r["duplicate_status"] == "EXACT_DUPLICATE")
        nd = sum(1 for r in results if r["duplicate_status"] == "NEAR_DUPLICATE")
        pa = sum(1 for r in results if "PASSED AUTOMATED CHECKS" in r["auto_decision"])
        print(f"{cls:<40} {n:>6} {ed:>9} {nd:>8} {pa:>7}")

    print("\n" + "="*70)
    print("IMPORTANT: No image has been automatically approved.")
    print("All candidates require human review before integration.")
    print("Validation set has NOT been modified.")
    print("="*70)


def save_audit_report(all_results: list, output_path: Path):
    """Save full audit results to JSON."""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n[INFO] Detailed audit report saved: {output_path}")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(
        description="Phase 1 Candidate Audit Tool — Industrial-AI-QC"
    )
    parser.add_argument(
        "--class", dest="class_name", default=None,
        help="Audit a specific class only. If omitted, audits all classes."
    )
    parser.add_argument(
        "--labels-dir", dest="labels_dir", default=None,
        help="Path to YOLO labels directory for annotation validation."
    )
    parser.add_argument(
        "--output", dest="output", default=None,
        help="Output JSON report path. Default: runs/mvtec/analysis/candidate_audit_report.json"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable verbose output."
    )
    args = parser.parse_args()

    # Safety check: confirm validation set untouched
    if FROZEN_VAL_PATH.exists():
        val_count = len(list(FROZEN_VAL_PATH.glob("*.png")))
        print(f"[SAFETY] Validation set contains {val_count} images — FROZEN, not modified.")
    else:
        print(f"[WARNING] Validation set path not found: {FROZEN_VAL_PATH}")

    print("\n[Phase 1 Audit] Building existing dataset fingerprints...")
    db = build_existing_fingerprints(verbose=True)

    labels_dir = Path(args.labels_dir) if args.labels_dir else None

    classes_to_audit = [args.class_name] if args.class_name else TARGET_CLASSES

    all_results = []
    for cls in classes_to_audit:
        print(f"\n[Auditing class: {cls}]")
        incoming_dir = INCOMING_ROOT / cls
        results = audit_class_folder(cls, incoming_dir, db, labels_dir)
        all_results.extend(results)

    if all_results:
        print_statistics(all_results)

        output_path = Path(args.output) if args.output else \
            ANALYSIS_DIR / "candidate_audit_report.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_audit_report(all_results, output_path)
    else:
        print("\n[INFO] No candidate images found in incoming folders.")
        print("       Place candidates in:")
        for cls in classes_to_audit:
            print(f"         datasets_v5_phase1/incoming/{cls}/")

    print("\n[STOP] Audit complete. DO NOT integrate any image without human approval.")
    print("       DO NOT train. DO NOT modify validation set.")


if __name__ == "__main__":
    main()
