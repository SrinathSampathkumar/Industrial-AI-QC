r"""Phase 6A — Image Lineage, Protocol A/B Manifests, Eligibility & Open-Set Candidates.

Strictly read-only with respect to all datasets, annotations, checkpoints, scalers,
thresholds, production scripts, Phase 4 reports, and Phase 5 reports.
Writes all deliverables exclusively inside ``experiments/csdei_v1/phase6A/``.

Usage (from repository root):
    venv\Scripts\python.exe experiments\csdei_v1\phase6A\build_phase6a_manifests.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from sklearn.model_selection import StratifiedGroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PHASE4_DIR = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase4" / "audit_20261125T112608Z"
PHASE6A_DIR = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6A"

COPY_SUFFIX = re.compile(r"_copy\d+$", re.IGNORECASE)
AUG_SUFFIX = re.compile(r"_aug_\d+$", re.IGNORECASE)
ROBOFLOW_RF_PATTERN = re.compile(r"\.rf\.[0-9a-f]{16,}$", re.IGNORECASE)

SPLIT_SEED = 42


def load_phase4_manifest() -> list[dict[str, str]]:
    manifest_path = PHASE4_DIR / "dataset_manifest.csv"
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_yolo_names() -> dict[int, str]:
    data_yaml = PROJECT_ROOT / "datasets_yolo" / "data.yaml"
    loaded = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = loaded.get("names", {})
    if isinstance(names, list):
        return {i: str(v) for i, v in enumerate(names)}
    return {int(k): str(v) for k, v in names.items()}


def validate_yolo_label_file(label_path: Path, class_names: dict[int, str]) -> tuple[bool, int, list[str], str]:
    """Validate YOLO bbox syntax, bounds [0,1], and class mapping without modifying anything."""
    if not label_path.is_file():
        return False, 0, [], "missing_label_file"
    try:
        lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except UnicodeDecodeError:
        lines = [ln.strip() for ln in label_path.read_text(errors="replace").splitlines() if ln.strip()]
    if not lines:
        return False, 0, [], "empty_label_file"

    classes: list[str] = []
    for ln in lines:
        parts = ln.split()
        if len(parts) != 5:
            return False, len(lines), classes, "malformed_field_count"
        try:
            cid = int(parts[0])
            cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        except ValueError:
            return False, len(lines), classes, "non_numeric_bbox"
        if cid not in class_names:
            return False, len(lines), classes, f"unknown_class_id_{cid}"
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            return False, len(lines), classes, "bbox_out_of_bounds"
        cname = class_names[cid]
        if cname not in classes:
            classes.append(cname)
    return True, len(lines), classes, "valid"


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def hamming64(hex_a: str, hex_b: str) -> int:
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def build_image_lineage(manifest: list[dict[str, str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build 4-identifier image lineage table without blindly merging by pHash alone."""
    images = [r for r in manifest if r["file_kind"] == "inspection_image"]

    # Index MVTec AD originals by pixel_sha256 and (category, defect, stem)
    mvtec_imgs = [r for r in images if r["dataset_name"] == "mvtec_ad_raw"]
    mvtec_by_px: dict[str, dict[str, str]] = {r["pixel_sha256"]: r for r in mvtec_imgs}
    mvtec_by_cat: dict[str, list[dict[str, str]]] = defaultdict(list)
    mvtec_by_key: dict[tuple[str, str, str], dict[str, str]] = {}
    for r in mvtec_imgs:
        mvtec_by_cat[r["category"]].append(r)
        stem = Path(r["relative_path"]).stem
        mvtec_by_key[(r["category"], r["defect_class"], stem)] = r

    # Group all images by pixel_sha256 to track dataset/split/experiment exposure
    by_px: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in images:
        by_px[r["pixel_sha256"]].append(r)

    ds_to_exp = {
        "mvtec_ad_raw": "patchcore_mvtec15(train=train/good,leaked_cal=test)",
        "yolo_v2": "yolo11n_mvtec73;yolo11s_mvtec73_v2-6",
        "yolo_v3_balanced": "yolo11s_mvtec73_v3_balanced;yolo11s_mvtec73_v3_960",
        "yolo_v4_targeted": "yolo11s_mvtec73_v4_targeted",
        "yolo_masks": "yolo11n_masks_v1(best_masks_v1.pt)",
        "roboflow_dataset": "msme_defect_detection-3",
        "industrial_test": "test_industrial_dataset.py",
        "electrical_wiring_faults": "NONE(isolated_candidate)",
        "internal_test_images": "yolo11n_masks_v1(partial)",
    }

    lineage_rows: list[dict[str, Any]] = []
    unresolved_rows: list[dict[str, Any]] = []

    for r in images:
        ds = r["dataset_name"]
        rel = r["relative_path"]
        px = r["pixel_sha256"]
        sha = r["sha256"]
        ph = r["phash64"]
        stem = Path(rel).stem
        peers = by_px[px]

        exact_file_id = f"sha_{sha[:16]}"
        pixel_equiv_id = f"px_{px[:16]}"

        # Determine verified_specimen_id & relationship_status without blind pHash grouping
        mv_exact = mvtec_by_px.get(px)
        nearest_dist = ""
        nearest_path = ""

        if ds == "mvtec_ad_raw":
            verified_specimen_id = f"spec_mvtec_{r['category']}_{r['split']}_{r['defect_class']}_{stem}"
            deriv_group_id = verified_specimen_id
            rel_status = "ORIGINAL_ROOT"
            orig_source = "MVTec_AD"
        elif mv_exact is not None:
            m_stem = Path(mv_exact["relative_path"]).stem
            verified_specimen_id = f"spec_mvtec_{mv_exact['category']}_{mv_exact['split']}_{mv_exact['defect_class']}_{m_stem}"
            deriv_group_id = verified_specimen_id
            rel_status = "EXACT_SAME_SPECIMEN"
            orig_source = "MVTec_AD"
        elif ds == "internal_test_images" and r["split"] == "UNASSIGNED" and r["width"] == "256":
            # Check multi-evidence derivative: exact (category, defect, idx) stem + pHash <= 2
            matched_mv = None
            if stem.startswith("test_"):
                rest = stem[5:]
                parts = rest.rsplit("_", 1)
                if len(parts) == 2:
                    d_part, idx_part = parts
                    cand = mvtec_by_key.get((r["category"], d_part, idx_part))
                    if cand is not None:
                        d_val = hamming64(ph, cand["phash64"])
                        nearest_dist = str(d_val)
                        nearest_path = cand["relative_path"]
                        if d_val <= 2:
                            matched_mv = cand
            if matched_mv is not None:
                m_stem = Path(matched_mv["relative_path"]).stem
                verified_specimen_id = f"spec_mvtec_{matched_mv['category']}_{matched_mv['split']}_{matched_mv['defect_class']}_{m_stem}"
                deriv_group_id = verified_specimen_id
                rel_status = "CONFIRMED_DERIVATIVE"
                orig_source = "MVTec_AD_Derived_256px"
            else:
                # Find nearest same-category MVTec pHash for manual-review logging only
                cands = mvtec_by_cat.get(r["category"], [])
                if cands and ph:
                    best_d, best_m = min(((hamming64(ph, m["phash64"]), m) for m in cands), key=lambda x: x[0])
                    nearest_dist = str(best_d)
                    nearest_path = best_m["relative_path"]
                # Keep own unmerged specimen ID; mark PENDING_REVIEW
                verified_specimen_id = f"spec_unverified_{px[:16]}"
                deriv_group_id = f"pending_review_{px[:16]}"
                rel_status = "PENDING_REVIEW"
                orig_source = "UNKNOWN_256px_CANDIDATE"
                unresolved_rows.append({
                    "relative_path": rel,
                    "dataset_name": ds,
                    "issue_type": "UNVERIFIED_CROSS_RESOLUTION_CANDIDATE",
                    "nearest_mvtec_path": nearest_path,
                    "phash_distance": nearest_dist,
                    "status": "PENDING_REVIEW",
                    "notes": "256x256 image without unambiguous (category,defect,index) stem match; not merged by pHash alone.",
                })
        elif ds == "yolo_masks":
            # Derived from either mvtec_ad_raw or internal_test_images (checked via exact pixel_sha256)
            ti_peer = next((p for p in peers if p["dataset_name"] == "internal_test_images"), None)
            if ti_peer is not None:
                ti_stem = Path(ti_peer["relative_path"]).stem
                matched_mv = None
                if ti_stem.startswith("test_"):
                    rest = ti_stem[5:]
                    parts = rest.rsplit("_", 1)
                    if len(parts) == 2:
                        cand = mvtec_by_key.get((ti_peer["category"], parts[0], parts[1]))
                        if cand is not None and hamming64(ti_peer["phash64"], cand["phash64"]) <= 2:
                            matched_mv = cand
                if matched_mv is not None:
                    m_stem = Path(matched_mv["relative_path"]).stem
                    verified_specimen_id = f"spec_mvtec_{matched_mv['category']}_{matched_mv['split']}_{matched_mv['defect_class']}_{m_stem}"
                    deriv_group_id = verified_specimen_id
                    rel_status = "CONFIRMED_DERIVATIVE"
                    orig_source = "MVTec_AD_Derived_256px"
                else:
                    verified_specimen_id = f"spec_unverified_{px[:16]}"
                    deriv_group_id = f"pending_review_{px[:16]}"
                    rel_status = "PENDING_REVIEW"
                    orig_source = "UNKNOWN_256px_CANDIDATE"
            else:
                verified_specimen_id = f"spec_unverified_{px[:16]}"
                deriv_group_id = verified_specimen_id
                rel_status = "PENDING_REVIEW"
                orig_source = "UNKNOWN"
        elif ds == "industrial_test":
            # All 72 match either mvtec_ad_raw or internal_test_images via pixel_sha256
            ti_peer = next((p for p in peers if p["dataset_name"] == "internal_test_images"), None)
            verified_specimen_id = f"spec_unverified_{px[:16]}"
            deriv_group_id = f"pending_review_{px[:16]}"
            rel_status = "PENDING_REVIEW"
            orig_source = "UNKNOWN_DUPLICATE_OF_TEST_IMAGES"
            if ti_peer is not None:
                ti_stem = Path(ti_peer["relative_path"]).stem
                if ti_stem.startswith("test_"):
                    parts = ti_stem[5:].rsplit("_", 1)
                    if len(parts) == 2:
                        cand = mvtec_by_key.get((ti_peer["category"], parts[0], parts[1]))
                        if cand is not None and hamming64(ti_peer["phash64"], cand["phash64"]) <= 2:
                            m_stem = Path(cand["relative_path"]).stem
                            verified_specimen_id = f"spec_mvtec_{cand['category']}_{cand['split']}_{cand['defect_class']}_{m_stem}"
                            deriv_group_id = verified_specimen_id
                            rel_status = "CONFIRMED_DERIVATIVE"
                            orig_source = "MVTec_AD_Derived_256px"
            unresolved_rows.append({
                "relative_path": rel,
                "dataset_name": ds,
                "issue_type": "UNPROVENANCED_EVALUATION_COLLECTION",
                "nearest_mvtec_path": ti_peer["relative_path"] if ti_peer else "",
                "phash_distance": "0",
                "status": "PENDING_REVIEW",
                "notes": "industrial_test lacks source provenance and duplicates existing repository images.",
            })
        elif ds == "roboflow_dataset":
            base_stem = ROBOFLOW_RF_PATTERN.sub("", stem)
            verified_specimen_id = f"spec_roboflow_{base_stem}"
            deriv_group_id = verified_specimen_id
            rel_status = "CONFIRMED_DERIVATIVE" if ROBOFLOW_RF_PATTERN.search(stem) else "ORIGINAL_ROOT"
            orig_source = "Roboflow_MSME_v1"
        elif ds == "electrical_wiring_faults":
            verified_specimen_id = f"spec_ewf_{r['split']}_{stem}"
            deriv_group_id = verified_specimen_id
            rel_status = "UNIQUE_EXTERNAL"
            orig_source = "Kaggle_Electrical_Wiring_Faults"
        else:
            verified_specimen_id = f"spec_unknown_{px[:16]}"
            deriv_group_id = f"pending_review_{px[:16]}"
            rel_status = "PENDING_REVIEW"
            orig_source = "UNKNOWN"

        peer_roles = {p["intended_usage"] for p in peers}
        peer_exps = sorted({ds_to_exp.get(p["dataset_name"], p["dataset_name"]) for p in peers})

        lineage_rows.append({
            "exact_file_id": exact_file_id,
            "pixel_equiv_id": pixel_equiv_id,
            "verified_specimen_id": verified_specimen_id,
            "possible_derivative_group_id": deriv_group_id,
            "relationship_status": rel_status,
            "sha256": sha,
            "pixel_hash": px,
            "perceptual_hash": ph,
            "original_source": orig_source,
            "dataset_location": rel,
            "dataset_name": ds,
            "original_category": r["category"],
            "defect_class": r["defect_class"],
            "split_assignment": r["split"],
            "used_for_training": "train" in peer_roles,
            "used_for_validation": "validation" in peer_roles,
            "used_for_testing": ("test" in peer_roles) or any(p["dataset_name"] == "industrial_test" for p in peers),
            "experiments_used_in": ";".join(peer_exps),
            "nearest_mvtec_phash_dist": nearest_dist,
            "nearest_mvtec_path": nearest_path,
        })

    return lineage_rows, unresolved_rows


def build_protocol_manifests(
    manifest: list[dict[str, str]],
    yolo_names: dict[int, str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Protocol A (Official MVTec), Protocol B (Custom CSDEI v1), rare-class, and open-set reports."""
    imgs = [r for r in manifest if r["file_kind"] == "inspection_image"]
    mv_imgs = sorted(
        [r for r in imgs if r["dataset_name"] == "mvtec_ad_raw"],
        key=lambda x: x["relative_path"],
    )
    yv2_by_px = {
        r["pixel_sha256"]: r
        for r in imgs
        if r["dataset_name"] == "yolo_v2"
    }

    # Pre-validate YOLO labels in datasets_yolo for all MVTec test anomalous images
    yolo_meta_by_px: dict[str, dict[str, Any]] = {}
    for px, yr in yv2_by_px.items():
        y_rel = Path(yr["dataset_relative_path"])  # images/train/xxx.png
        lbl_path = PROJECT_ROOT / "datasets_yolo" / "labels" / y_rel.parts[1] / f"{y_rel.stem}.txt"
        is_valid, box_cnt, cls_list, status = validate_yolo_label_file(lbl_path, yolo_names)
        yolo_meta_by_px[px] = {
            "yolo_label_available": lbl_path.is_file(),
            "yolo_label_valid": is_valid,
            "yolo_box_count": box_cnt,
            "yolo_classes": ";".join(cls_list),
            "yolo_label_status": status,
            "yolo_label_path": lbl_path.relative_to(PROJECT_ROOT).as_posix() if lbl_path.is_file() else "",
            "yolo_v2_split": yr["split"],
        }

    # --- Protocol A: Official MVTec Reference ---
    # Normal train/good stays training; normal-only cal_val fold (20% of train/good) is optional Option A;
    # official test (1,725) is strictly final_eval only and never used for training, thresholds, or scalers.
    train_good = [r for r in mv_imgs if r["split"] == "train"]
    sgkf_norm = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
    norm_groups = [f"{r['category']}_{Path(r['relative_path']).stem}" for r in train_good]
    norm_y = [r["category"] for r in train_good]
    norm_val_idx = set(next(sgkf_norm.split(train_good, norm_y, norm_groups))[1])
    norm_val_paths = {train_good[i]["relative_path"] for i in norm_val_idx}

    protocol_a_rows: list[dict[str, Any]] = []
    for r in mv_imgs:
        px = r["pixel_sha256"]
        ymeta = yolo_meta_by_px.get(px, {})
        is_train = r["split"] == "train"
        is_optA_cal = r["relative_path"] in norm_val_paths
        mask_ok = r["annotation_status"] == "PAIRED_MASK"
        yolo_ok = bool(ymeta.get("yolo_label_valid", False))

        protocol_a_rows.append({
            "protocol": "OFFICIAL_MVTEC_REFERENCE",
            "specimen_id": f"spec_mvtec_{r['category']}_{r['split']}_{r['defect_class']}_{Path(r['relative_path']).stem}",
            "relative_path": r["relative_path"],
            "sha256": r["sha256"],
            "pixel_sha256": px,
            "category": r["category"],
            "defect_class": r["defect_class"],
            "original_mvtec_split": r["split"],
            "official_role": "normal_only_cal_val_optionA" if is_optA_cal else ("train_good" if is_train else "official_test_untouched"),
            "eligible_patchcore_normal_train": is_train,
            "eligible_patchcore_cal_val": is_optA_cal,
            "eligible_yolo_train": False,
            "eligible_yolo_val": False,
            "eligible_final_eval": not is_train,
            "mask_available": mask_ok,
            "yolo_label_available": ymeta.get("yolo_label_available", False),
            "yolo_label_valid": yolo_ok,
            "yolo_box_count": ymeta.get("yolo_box_count", 0),
            "yolo_classes": ymeta.get("yolo_classes", ""),
            "provenance_status": r["provenance_status"],
        })

    # --- Protocol B: Custom CSDEI v1 (Specimen-Grouped Train / Cal-Val / Test) ---
    # Stratified 5-fold over anomalous (3 train folds = 60%, 1 cal_val = 20%, 1 test = 20%)
    # and over normal train/good + test/good.
    test_anom = [r for r in mv_imgs if r["split"] == "test" and r["defect_class"] != "good"]
    test_good = [r for r in mv_imgs if r["split"] == "test" and r["defect_class"] == "good"]

    def assign_3way_folds(items: list[dict[str, str]], stratify_fn) -> dict[str, str]:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
        y = [stratify_fn(r) for r in items]
        groups = [f"{r['category']}_{r['split']}_{r['defect_class']}_{Path(r['relative_path']).stem}" for r in items]
        assignment: dict[str, str] = {}
        for fold_idx, (_, val_indices) in enumerate(sgkf.split(items, y, groups)):
            split_label = "test" if fold_idx == 0 else ("cal_val" if fold_idx == 1 else "train")
            for idx in val_indices:
                assignment[items[idx]["relative_path"]] = split_label
        return assignment

    anom_splits = assign_3way_folds(test_anom, lambda r: f"{r['category']}__{r['defect_class']}")
    # For train/good: 4 folds (80%) train, 1 fold (20%) cal_val (keeps normal memory bank large)
    train_good_splits: dict[str, str] = {}
    for r in train_good:
        train_good_splits[r["relative_path"]] = "cal_val" if r["relative_path"] in norm_val_paths else "train"
    # For test/good: 50% cal_val, 50% test (never used in training memory bank so test has untouched good samples)
    test_good_splits: dict[str, str] = {}
    by_cat_tg: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in test_good:
        by_cat_tg[r["category"]].append(r)
    for cat, cat_items in sorted(by_cat_tg.items()):
        for idx, item in enumerate(sorted(cat_items, key=lambda x: x["relative_path"])):
            test_good_splits[item["relative_path"]] = "cal_val" if (idx % 2 == 0) else "test"

    protocol_b_rows: list[dict[str, Any]] = []
    rare_class_stats: dict[str, Counter[str]] = defaultdict(Counter)

    for r in mv_imgs:
        rel = r["relative_path"]
        px = r["pixel_sha256"]
        ymeta = yolo_meta_by_px.get(px, {})
        is_good = r["defect_class"] == "good"
        if r["split"] == "train":
            csdei_split = train_good_splits[rel]
        elif is_good:
            csdei_split = test_good_splits[rel]
        else:
            csdei_split = anom_splits[rel]
            rare_class_stats[f"{r['category']}__{r['defect_class']}"][csdei_split] += 1

        mask_ok = r["annotation_status"] == "PAIRED_MASK"
        yolo_ok = bool(ymeta.get("yolo_label_valid", False))

        protocol_b_rows.append({
            "protocol": "CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
            "specimen_id": f"spec_mvtec_{r['category']}_{r['split']}_{r['defect_class']}_{Path(rel).stem}",
            "relative_path": rel,
            "sha256": r["sha256"],
            "pixel_sha256": px,
            "category": r["category"],
            "defect_class": r["defect_class"],
            "original_mvtec_split": r["split"],
            "csdei_v1_split": csdei_split,
            "eligible_patchcore_normal_train": is_good and csdei_split == "train",
            "eligible_patchcore_cal_val": csdei_split == "cal_val",
            "eligible_yolo_train": (csdei_split == "train") and (yolo_ok if not is_good else True),
            "eligible_yolo_val": (csdei_split == "cal_val") and (yolo_ok if not is_good else True),
            "eligible_final_eval": csdei_split == "test",
            "mask_available": mask_ok,
            "yolo_label_available": ymeta.get("yolo_label_available", False),
            "yolo_label_valid": yolo_ok,
            "yolo_box_count": ymeta.get("yolo_box_count", 0),
            "yolo_classes": ymeta.get("yolo_classes", ""),
            "provenance_status": r["provenance_status"],
        })

    # --- Rare-Class Feasibility Report (all 73 classes, highlighting 4 target classes) ---
    priority_rare = {"cable__cable_swap", "cable__combined", "grid__broken", "screw__manipulated_front"}
    rare_rows: list[dict[str, Any]] = []
    for cls_name in sorted(rare_class_stats):
        cnts = rare_class_stats[cls_name]
        total = sum(cnts.values())
        tr, cv, te = cnts["train"], cnts["cal_val"], cnts["test"]
        stat_ok = (tr >= 10 and cv >= 3 and te >= 3)
        if cls_name in priority_rare or total < 15:
            limitation = (
                "STATISTICALLY_UNDERPOWERED_3WAY_SPLIT: small n per partition; requires k-fold CV + bootstrap CIs"
                if not stat_ok else "LOW_SUPPORT_CLASS: interpret per-class AP with wide CI"
            )
        else:
            limitation = "ADEQUATE_INTERNAL_SPLIT"
        rare_rows.append({
            "class_name": cls_name,
            "priority_rare_flag": cls_name in priority_rare,
            "original_image_count": total,
            "csdei_train": tr,
            "csdei_cal_val": cv,
            "csdei_test": te,
            "statistically_reliable_single_split": stat_ok,
            "limitation_note": limitation,
        })

    # --- Open-Set Holdout Candidates (PENDING_REVIEW) ---
    # Select 1 candidate defect class per multi-defect category (excluding priority rare classes where possible,
    # or explicitly flagging rare-class limitations when a category has sparse classes).
    by_cat_defects: dict[str, Counter[str]] = defaultdict(Counter)
    for r in test_anom:
        by_cat_defects[r["category"]][r["defect_class"]] += 1

    open_set_rows: list[dict[str, Any]] = []
    for cat in sorted(by_cat_defects):
        defects = by_cat_defects[cat]
        if len(defects) < 2:
            # e.g., toothbrush has only 'defective'
            only_def, cnt = next(iter(defects.items()))
            open_set_rows.append({
                "category": cat,
                "candidate_defect_class": f"{cat}__{only_def}",
                "available_original_image_count": cnt,
                "proposed_training_exclusion": "NOT_RECOMMENDED (only 1 defect class in category)",
                "proposed_evaluation_availability": f"{cnt} total if entire category defect held out",
                "rare_class_limitations": "Single defect class in category; holding out removes all supervised defects for category.",
                "status": "PENDING_REVIEW",
            })
            continue
        # Propose up to 2 candidate classes per category (preferring >=15 images, plus noting smallest rare class)
        sorted_defs = sorted(defects.items(), key=lambda kv: abs(kv[1] - 18))
        for dname, cnt in sorted_defs[:2]:
            full_cls = f"{cat}__{dname}"
            rare_note = (
                f"Priority rare class ({cnt} total images); holding out eliminates supervised training completely."
                if full_cls in priority_rare or cnt < 15
                else f"Moderate support ({cnt} images); feasible open-set holdout candidate."
            )
            open_set_rows.append({
                "category": cat,
                "candidate_defect_class": full_cls,
                "available_original_image_count": cnt,
                "proposed_training_exclusion": f"Exclude all {cnt} {full_cls} images from YOLO train/cal_val",
                "proposed_evaluation_availability": f"{cnt} unseen-defect images available for open-set PatchCore/abstention evaluation",
                "rare_class_limitations": rare_note,
                "status": "PENDING_REVIEW",
            })

    return protocol_a_rows, protocol_b_rows, rare_rows, open_set_rows


def validate_phase6a(
    lineage_rows: list[dict[str, Any]],
    proto_a: list[dict[str, Any]],
    proto_b: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run strict validation checks on all Phase 6A outputs."""
    missing_paths = sum(1 for r in lineage_rows if not (PROJECT_ROOT / r["dataset_location"]).is_file())

    # Check Protocol A never puts official test in train or cal_val
    a_test_leaked = sum(
        1 for r in proto_a
        if r["original_mvtec_split"] == "test"
        and (r["eligible_patchcore_normal_train"] or r["eligible_patchcore_cal_val"] or r["eligible_yolo_train"])
    )

    # Check Protocol B zero specimen / pixel_sha256 / sha256 cross-split leakage
    spec_splits: dict[str, set[str]] = defaultdict(set)
    px_splits: dict[str, set[str]] = defaultdict(set)
    for r in proto_b:
        spec_splits[r["specimen_id"]].add(r["csdei_v1_split"])
        px_splits[r["pixel_sha256"]].add(r["csdei_v1_split"])
    b_spec_cross = sum(1 for s in spec_splits.values() if len(s) > 1)
    b_px_cross = sum(1 for s in px_splits.values() if len(s) > 1)

    # Check YOLO label validity for all anomalous images in Protocol B
    anom_b = [r for r in proto_b if r["defect_class"] != "good"]
    anom_invalid_yolo = sum(1 for r in anom_b if not r["yolo_label_valid"])
    anom_missing_mask = sum(1 for r in anom_b if not r["mask_available"])

    return {
        "total_lineage_images": len(lineage_rows),
        "missing_image_paths": missing_paths,
        "protocol_a_count": len(proto_a),
        "protocol_a_official_test_leaked": a_test_leaked,
        "protocol_b_count": len(proto_b),
        "protocol_b_specimen_cross_split_leakage": b_spec_cross,
        "protocol_b_pixel_cross_split_leakage": b_px_cross,
        "protocol_b_anomalous_invalid_yolo_labels": anom_invalid_yolo,
        "protocol_b_anomalous_missing_masks": anom_missing_mask,
        "all_checks_passed": (
            missing_paths == 0
            and a_test_leaked == 0
            and b_spec_cross == 0
            and b_px_cross == 0
            and anom_invalid_yolo == 0
            and anom_missing_mask == 0
        ),
    }


def write_summary_md(
    generated_at: str,
    lineage_rows: list[dict[str, Any]],
    unresolved_rows: list[dict[str, Any]],
    proto_a: list[dict[str, Any]],
    proto_b: list[dict[str, Any]],
    rare_rows: list[dict[str, Any]],
    open_set_rows: list[dict[str, Any]],
    validation: dict[str, Any],
) -> None:
    rel_counts = Counter(r["relationship_status"] for r in lineage_rows)
    unique_specimens = len({r["verified_specimen_id"] for r in lineage_rows})
    unique_pixels = len({r["pixel_equiv_id"] for r in lineage_rows})
    unique_exact = len({r["exact_file_id"] for r in lineage_rows})

    b_split_counts = Counter(r["csdei_v1_split"] for r in proto_b)
    b_anom_counts = Counter(r["csdei_v1_split"] for r in proto_b if r["defect_class"] != "good")
    b_good_counts = Counter(r["csdei_v1_split"] for r in proto_b if r["defect_class"] == "good")

    lines = [
        "# Phase 6A — Lineage, Split Manifests & Validation Report",
        "",
        f"**Generated (UTC):** {generated_at}  ",
        "**Output Directory:** `experiments/csdei_v1/phase6A/`  ",
        "**Mode:** Read-only across all datasets, models, scalers, thresholds, Phase 4/5 reports, and production scripts.",
        "",
        "## 1. Image Identity & Lineage Summary",
        "",
        f"- **Total inspection images indexed:** {len(lineage_rows)}",
        f"- **Distinct `exact_file_id` (`sha256`):** {unique_exact}",
        f"- **Distinct `pixel_equiv_id` (`pixel_sha256`):** {unique_pixels}",
        f"- **Distinct `verified_specimen_id`:** {unique_specimens}",
        "",
        "| Relationship status | Image count | Meaning |",
        "|---|---:|---|",
    ]
    for status, cnt in sorted(rel_counts.items()):
        lines.append(f"| `{status}` | {cnt} | See `image_lineage.csv` |")

    lines += [
        "",
        "## 2. Protocol Separation Summary",
        "",
        "### Protocol A — `OFFICIAL_MVTEC_REFERENCE` (`protocol_a_official_mvtec_reference.csv`)",
        f"- Total images: **{len(proto_a)}**",
        f"- Official `train/good` (`eligible_patchcore_normal_train`): **{sum(r['eligible_patchcore_normal_train'] for r in proto_a)}** (of which **{sum(r['eligible_patchcore_cal_val'] for r in proto_a)}** form Option A normal-only `cal_val`)",
        f"- Official `test` (`eligible_final_eval`): **{sum(r['eligible_final_eval'] for r in proto_a)}** (never moved into training, thresholds, or scalers)",
        "",
        "### Protocol B — `CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY` (`protocol_b_custom_csdei_v1.csv`)",
        f"- Total unique MVTec specimens: **{len(proto_b)}**",
        f"- Split totals: `train`={b_split_counts['train']} (`good`={b_good_counts['train']}, `anomalous`={b_anom_counts['train']}), "
        f"`cal_val`={b_split_counts['cal_val']} (`good`={b_good_counts['cal_val']}, `anomalous`={b_anom_counts['cal_val']}), "
        f"`test`={b_split_counts['test']} (`good`={b_good_counts['test']}, `anomalous`={b_anom_counts['test']})",
        f"- PatchCore normal-train eligible: **{sum(r['eligible_patchcore_normal_train'] for r in proto_b)}** | cal_val eligible: **{sum(r['eligible_patchcore_cal_val'] for r in proto_b)}**",
        f"- YOLO train eligible: **{sum(r['eligible_yolo_train'] for r in proto_b)}** | YOLO val eligible: **{sum(r['eligible_yolo_val'] for r in proto_b)}**",
        "",
        "## 3. Rare-Class Three-Way Split Feasibility (`rare_class_feasibility.csv`)",
        "",
        "| Class | Original count | CSDEI train | CSDEI cal_val | CSDEI test | Reliable single split? |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for rr in [r for r in rare_rows if r["priority_rare_flag"] or r["original_image_count"] < 15]:
        lines.append(
            f"| `{rr['class_name']}` | {rr['original_image_count']} | {rr['csdei_train']} | "
            f"{rr['csdei_cal_val']} | {rr['csdei_test']} | {rr['statistically_reliable_single_split']} |"
        )

    lines += [
        "",
        "## 4. Open-Set Holdout Candidates (`open_set_candidates.csv` — `PENDING_REVIEW`)",
        "",
        f"- Total candidate entries listed: **{len(open_set_rows)}** (all marked `PENDING_REVIEW` awaiting user selection; no classes excluded or finalized yet).",
        "",
        "## 5. Unresolved Cases (`unresolved_cases.csv`)",
        "",
        f"- Total unresolved / `PENDING_REVIEW` entries logged: **{len(unresolved_rows)}** (ambiguous `test_images` 256x256 items without exact stem match + `industrial_test` unverified evaluation collection).",
        "",
        "## 6. Automated Validation Checks",
        "",
        f"- `all_checks_passed`: **{validation['all_checks_passed']}**",
        f"- Missing image paths: **{validation['missing_image_paths']}**",
        f"- Protocol A official test leakage: **{validation['protocol_a_official_test_leaked']}**",
        f"- Protocol B specimen cross-split leakage: **{validation['protocol_b_specimen_cross_split_leakage']}**",
        f"- Protocol B pixel cross-split leakage: **{validation['protocol_b_pixel_cross_split_leakage']}**",
        f"- Protocol B anomalous invalid YOLO labels: **{validation['protocol_b_anomalous_invalid_yolo_labels']}**",
        f"- Protocol B anomalous missing MVTec masks: **{validation['protocol_b_anomalous_missing_masks']}**",
    ]
    (PHASE6A_DIR / "phase6a_validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    PHASE6A_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_phase4_manifest()
    yolo_names = load_yolo_names()

    lineage_rows, unresolved_rows = build_image_lineage(manifest)
    proto_a, proto_b, rare_rows, open_set_rows = build_protocol_manifests(manifest, yolo_names)
    validation = validate_phase6a(lineage_rows, proto_a, proto_b)

    write_csv(PHASE6A_DIR / "image_lineage.csv", lineage_rows, list(lineage_rows[0].keys()))
    write_csv(PHASE6A_DIR / "unresolved_cases.csv", unresolved_rows, list(unresolved_rows[0].keys()))
    write_csv(PHASE6A_DIR / "protocol_a_official_mvtec_reference.csv", proto_a, list(proto_a[0].keys()))
    write_csv(PHASE6A_DIR / "protocol_b_custom_csdei_v1.csv", proto_b, list(proto_b[0].keys()))
    write_csv(PHASE6A_DIR / "rare_class_feasibility.csv", rare_rows, list(rare_rows[0].keys()))
    write_csv(PHASE6A_DIR / "open_set_candidates.csv", open_set_rows, list(open_set_rows[0].keys()))

    generated_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    (PHASE6A_DIR / "phase6a_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    write_summary_md(generated_at, lineage_rows, unresolved_rows, proto_a, proto_b, rare_rows, open_set_rows, validation)

    print(f"[phase6A] complete: {PHASE6A_DIR}")
    print(f"[phase6A] validation: {validation}")
    return 0 if validation["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
