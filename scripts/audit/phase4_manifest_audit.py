r"""Read-only Phase 4 dataset/model manifest, provenance, and leakage audit.

This utility never modifies any dataset, annotation, model checkpoint, scaler,
threshold, application code, or prior report.  It fingerprints registered local
assets and writes all Phase 4 deliverables exclusively into a new, timestamped
directory under ``experiments/csdei_v1/phase4/audit_<timestamp>/`` (or an
explicit ``--output-dir`` that does not already contain output files).

Usage (from repository root):
    venv\Scripts\python.exe scripts\audit\phase4_manifest_audit.py
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib.util
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import yaml
from PIL import Image, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUDIT_BASE = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase4"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
MODEL_EXTENSIONS = {".pt", ".ckpt", ".onnx", ".pkl"}

COPY_SUFFIX = re.compile(r"_copy\d+$", re.IGNORECASE)
AUG_SUFFIX = re.compile(r"_aug_\d+$", re.IGNORECASE)
ROBOFLOW_RF_PATTERN = re.compile(r"\.rf\.[0-9a-f]{16,}$", re.IGNORECASE)

MVTEC_CATEGORIES = {
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
}

PROTECTED_V2_MODEL = "runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/weights/best.pt"
HYBRID_PIPELINE_MODEL = "models/checkpoints/best_masks_v1.pt"
YOLO_API_MODEL = "runs/detect/runs/msme_defect_detection-3/weights/best.pt"

APPROVED_INTERNAL_CABLE_COMBINED = {
    f"test_combined_{idx:03d}" for idx in (0, 1, 2, 3, 4, 6, 7, 8, 9, 10)
}
REJECTED_INTERNAL_CABLE_COMBINED = {"test_combined_005"}


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    relative_root: str
    source: str
    source_url: str
    licence: str
    provenance_status: str
    purpose: str


DATASETS = (
    DatasetSpec(
        "mvtec_ad_raw",
        "datasets",
        "MVTec AD (local license.txt/readme.txt present)",
        "https://www.mvtec.com/company/research/datasets/mvtec-ad",
        "CC BY-NC-SA 4.0 (non-commercial research; verify commercial terms)",
        "VERIFIED",
        "raw normal-train, anomalous-test, and ground_truth mask source",
    ),
    DatasetSpec(
        "yolo_v2",
        "datasets_yolo",
        "Derived from local MVTec AD via scripts/dataset_tools/convert_mvtec_to_yolo.py",
        "local script + conversion_summary.json",
        "inherits MVTec AD CC BY-NC-SA 4.0",
        "VERIFIED",
        "YOLO11s V2 supervised 73-class train/validation split",
    ),
    DatasetSpec(
        "yolo_masks",
        "datasets_yolo_masks",
        "Mixed: MVTec AD (datasets/) + undocumented internal test_images/ via create_dataset_from_masks_v2.py",
        "local conversion_report.json",
        "mixed; MVTec CC BY-NC-SA 4.0 + unverified internal test_images",
        "RECORDED BUT NOT VERIFIED",
        "mask-derived 73-class YOLO experiment powering best_masks_v1.pt",
    ),
    DatasetSpec(
        "yolo_v3_balanced",
        "datasets_yolo_balanced",
        "Derived from datasets_yolo via tools/create_balanced_dataset.py",
        "local script",
        "inherits MVTec AD CC BY-NC-SA 4.0",
        "VERIFIED",
        "V3 oversampling experiment (*_aug_N copies)",
    ),
    DatasetSpec(
        "yolo_v4_targeted",
        "datasets_yolo_v4_targeted",
        "Derived from datasets_yolo via tools/run_v4_pipeline.py",
        "local script",
        "inherits MVTec AD CC BY-NC-SA 4.0",
        "VERIFIED",
        "V4 targeted oversampling experiment (*_copyN copies; external val pointer)",
    ),
    DatasetSpec(
        "phase1_staging",
        "datasets_v5_phase1",
        "Local Phase 1 acquisition staging directory",
        "datasets_v5_phase1/README.md",
        "pending acquisition-specific verification",
        "PENDING APPROVAL",
        "controlled future intake staging area (currently unpopulated)",
    ),
    DatasetSpec(
        "electrical_wiring_faults",
        "external_datasets/electrical_wiring_faults",
        "Electrical Wiring Faults Detection (recorded in cable_swap_external_report.md)",
        "https://www.kaggle.com/datasets/warcoder/electrical-wiring-faults-detection",
        "CC BY 4.0 as recorded in local report; verify at upstream source",
        "PENDING APPROVAL",
        "isolated external PC-case domain-shift candidate; NOT approved for cable__cable_swap mapping",
    ),
    DatasetSpec(
        "internal_test_images",
        "test_images",
        "Mixed local internal/candidate images plus nested screw/transistor MVTec trees",
        "partially recorded in runs/mvtec/analysis/cable_combined_internal_review.md",
        "mixed/undocumented except nested MVTec license.txt/readme.txt",
        "UNKNOWN",
        "unassigned candidate/internal image collection",
    ),
    DatasetSpec(
        "roboflow_dataset",
        "roboflow_dataset",
        "Roboflow MSME-Defect-Detection v1 export (README.dataset.txt)",
        "https://universe.roboflow.com/srinath-s-i0d9k/msme-defect-detection",
        "CC BY 4.0 as recorded in README.dataset.txt; verify upstream rights",
        "RECORDED BUT NOT VERIFIED",
        "separate 10-class detection dataset for YOLO-only API",
    ),
    DatasetSpec(
        "industrial_test",
        "industrial_test",
        "Local industrial evaluation image collection",
        "not documented",
        "not documented",
        "UNKNOWN",
        "unassigned evaluation candidate collection",
    ),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_path(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def parse_names(data_yaml: Path) -> dict[int, str]:
    try:
        loaded = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
        names = loaded.get("names", {})
        if isinstance(names, list):
            return {index: str(value) for index, value in enumerate(names)}
        return {int(key): str(value) for key, value in names.items()}
    except (OSError, ValueError, yaml.YAMLError, TypeError):
        return {}


def infer_kind(path: Path, dataset: str) -> str:
    ext = path.suffix.lower()
    name_lower = path.name.lower()
    parts = [part.lower() for part in path.parts]

    if ext in IMAGE_EXTENSIONS:
        if "ground_truth" in parts:
            return "ground_truth_mask"
        # test_images/<category>/{good,bad}/*.bmp are paired 256x256 uint8 masks.
        if dataset == "internal_test_images" and ext == ".bmp" and ({"good", "bad"} & set(parts)):
            return "ground_truth_mask"
        return "inspection_image"

    if ext == ".txt":
        is_meta_txt = (
            name_lower in {"classes.txt", "license.txt", "readme.txt"}
            or name_lower.startswith("readme")
            or "report" in name_lower
        )
        if "labels" in parts and not is_meta_txt:
            return "annotation_label"
        return "metadata"

    if ext in {".yaml", ".yml"}:
        return "configuration"
    if ext == ".npy":
        return "auxiliary_numpy"
    if ext == ".cache":
        return "cache"
    if ext in {".json", ".csv", ".md"} or name_lower in {"notes", "license", "readme"}:
        return "metadata"
    return "other"


def infer_split_and_usage(dataset: str, relative: Path, kind: str) -> tuple[str, str]:
    """Return (split, intended_usage) without guessing splits from filenames."""
    parts = [part.lower() for part in relative.parts]

    if kind == "ground_truth_mask":
        return "ground_truth", "annotation_mask"

    explicit_splits = {
        "train": ("train", "train"),
        "val": ("val", "validation"),
        "valid": ("valid", "validation"),
        "validation": ("validation", "validation"),
        "test": ("test", "test"),
        "train01": ("train01", "train"),
        "val01": ("val01", "validation"),
        "test01": ("test01", "test"),
    }

    if dataset == "phase1_staging":
        if kind in {"configuration", "metadata", "cache", "other"}:
            return "UNASSIGNED", kind
        return "UNASSIGNED", "staging_not_integrated"

    if dataset == "internal_test_images":
        if kind in {"configuration", "metadata", "cache", "other"}:
            return "UNASSIGNED", kind
        if any(token in parts for token in ("train", "test")):
            return "UNKNOWN", "ambiguous_nested_mvtec_copy"
        return "UNASSIGNED", "unassigned_internal_candidate"

    if dataset == "industrial_test":
        if kind in {"configuration", "metadata", "cache", "other"}:
            return "UNASSIGNED", kind
        return "UNASSIGNED", "unassigned_evaluation_candidate"

    if dataset == "mvtec_ad_raw":
        if "train" in parts:
            return ("train", "train") if kind == "inspection_image" else ("train", kind)
        if "test" in parts:
            return ("test", "test") if kind == "inspection_image" else ("test", kind)
        return "UNASSIGNED", kind

    for token, (split_name, role_name) in explicit_splits.items():
        if token in parts:
            if kind == "inspection_image":
                return split_name, role_name
            return split_name, kind

    if kind in {"configuration", "metadata", "cache", "other"}:
        return "UNASSIGNED", kind
    return "UNKNOWN", "unassigned"


def read_yolo_label_classes(label_path: Path, class_names: dict[int, str]) -> tuple[list[str], int]:
    """Read class names from a YOLO label file without modifying it."""
    if not label_path.is_file():
        return [], 0
    try:
        text = label_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = label_path.read_text(errors="replace")
    found: list[str] = []
    seen: set[str] = set()
    box_count = 0
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        try:
            cid = int(float(fields[0]))
        except ValueError:
            continue
        box_count += 1
        cname = class_names.get(cid, f"class_{cid}")
        if cname not in seen:
            seen.add(cname)
            found.append(cname)
    return found, box_count


def resolve_paired_label_path(dataset_root: Path, dataset_name: str, relative: Path) -> Path | None:
    parts = list(relative.parts)
    if dataset_name == "roboflow_dataset":
        if len(parts) >= 3 and parts[1].lower() == "images":
            return dataset_root / parts[0] / "labels" / Path(*parts[2:]).with_suffix(".txt")
        return None
    if "images" in [p.lower() for p in parts]:
        idx = [p.lower() for p in parts].index("images")
        rel_after = Path(*parts[idx + 1:]).with_suffix(".txt")
        return dataset_root / Path(*parts[:idx]) / "labels" / rel_after
    return None


def resolve_paired_mask_path(dataset_root: Path, dataset_name: str, relative: Path) -> Path | None:
    parts = relative.parts
    if dataset_name == "mvtec_ad_raw" and len(parts) >= 4 and parts[1].lower() == "test" and parts[2].lower() != "good":
        candidate = dataset_root / parts[0] / "ground_truth" / parts[2] / f"{relative.stem}_mask.png"
        return candidate if candidate.is_file() else None
    if dataset_name == "internal_test_images" and len(parts) >= 3:
        if parts[1].lower() in {"good", "bad"}:
            candidate = dataset_root / relative.with_suffix(".bmp")
            return candidate if candidate.is_file() else None
        if "test" in [p.lower() for p in parts]:
            t_idx = [p.lower() for p in parts].index("test")
            if t_idx + 2 < len(parts) and parts[t_idx + 1].lower() != "good":
                candidate = dataset_root / Path(*parts[:t_idx]) / "ground_truth" / parts[t_idx + 1] / f"{relative.stem}_mask.png"
                return candidate if candidate.is_file() else None
    return None


def infer_category_defect_and_annotation(
    spec: DatasetSpec,
    path: Path,
    relative: Path,
    kind: str,
    yolo_names_by_dataset: dict[str, dict[int, str]],
) -> tuple[str, str, str]:
    """Return (category, defect_class, annotation_status) strictly from structure/labels."""
    parts = relative.parts
    dataset_root = PROJECT_ROOT / spec.relative_root

    if kind not in {"inspection_image", "ground_truth_mask", "annotation_label"}:
        kind_status = {
            "configuration": "CONFIG_FILE",
            "auxiliary_numpy": "AUXILIARY_NUMPY",
            "cache": "CACHE_FILE",
            "metadata": "METADATA_FILE",
            "other": "OTHER_FILE",
        }.get(kind, "NON_IMAGE_ASSET")
        return "N/A", "N/A", kind_status

    category = "UNKNOWN"
    defect_class = "UNKNOWN"

    if spec.name == "mvtec_ad_raw":
        if parts and parts[0] in MVTEC_CATEGORIES:
            category = parts[0]
        if len(parts) >= 4 and parts[1].lower() in {"train", "test", "ground_truth"}:
            defect_class = parts[2]
    elif spec.name in {"yolo_v2", "yolo_masks", "yolo_v3_balanced", "yolo_v4_targeted"}:
        stem = relative.stem
        if "__" in stem:
            head = stem.split("__", 2)
            if head[0] in MVTEC_CATEGORIES:
                category = head[0]
                if len(head) >= 2:
                    defect_class = head[1]
    elif spec.name == "electrical_wiring_faults":
        category = "electrical_wiring"
        prefix = relative.stem.split("_", 1)[0].lower()
        if prefix in {"normal", "damaged", "disconnected", "misrouted"}:
            defect_class = prefix
    elif spec.name == "internal_test_images":
        if parts and parts[0] in MVTEC_CATEGORIES:
            category = parts[0]
        if len(parts) >= 3 and parts[1].lower() == "good":
            defect_class = "good"
        elif "train" in [p.lower() for p in parts] or "test" in [p.lower() for p in parts] or "ground_truth" in [p.lower() for p in parts]:
            for marker in ("train", "test", "ground_truth"):
                if marker in [p.lower() for p in parts]:
                    idx = [p.lower() for p in parts].index(marker)
                    if idx + 1 < len(parts) - 1:
                        defect_class = parts[idx + 1]
                    break
        elif len(parts) >= 3 and parts[1].lower() == "bad":
            defect_class = "bad_unverified"
    elif spec.name == "industrial_test":
        if parts and parts[0] in MVTEC_CATEGORIES:
            category = parts[0]
        defect_class = "UNKNOWN"
    elif spec.name == "roboflow_dataset":
        category = "msme_roboflow"
    elif spec.name == "phase1_staging":
        for cls_candidate in parts:
            if "__" in cls_candidate:
                cat_part, def_part = cls_candidate.split("__", 1)
                if cat_part in MVTEC_CATEGORIES:
                    category = cat_part
                    defect_class = def_part
                    break

    if kind == "ground_truth_mask":
        return category, defect_class, "MASK_FILE"
    if kind == "annotation_label":
        names = yolo_names_by_dataset.get(spec.name, {})
        classes, box_count = read_yolo_label_classes(path, names)
        if classes and defect_class == "UNKNOWN":
            defect_class = ";".join(classes) if len(classes) > 1 else classes[0]
        elif box_count == 0 and defect_class == "UNKNOWN":
            defect_class = "empty_label"
        return category, defect_class, ("ANNOTATION_FILE" if box_count > 0 else "EMPTY_ANNOTATION_FILE")

    # Inspection image annotation status
    label_path = resolve_paired_label_path(dataset_root, spec.name, relative)
    if label_path is not None:
        if label_path.is_file():
            names = yolo_names_by_dataset.get(spec.name, {})
            classes, box_count = read_yolo_label_classes(label_path, names)
            if box_count > 0:
                if defect_class == "UNKNOWN":
                    defect_class = ";".join(classes) if len(classes) > 1 else classes[0]
                return category, defect_class, "PAIRED_YOLO_LABEL"
            if defect_class == "good":
                return category, defect_class, "GOOD_EMPTY_LABEL"
            return category, defect_class, "EMPTY_YOLO_LABEL"
        return category, defect_class, "MISSING_PAIRED_LABEL"

    mask_path = resolve_paired_mask_path(dataset_root, spec.name, relative)
    if mask_path is not None:
        return category, defect_class, "PAIRED_MASK"
    if defect_class == "good":
        return category, defect_class, "GOOD_NO_DEFECT"
    return category, defect_class, "UNANNOTATED"


def file_provenance_status(spec: DatasetSpec, relative: Path) -> str:
    if spec.name != "internal_test_images":
        return spec.provenance_status
    parts = [p.lower() for p in relative.parts]
    stem = relative.stem
    if stem in REJECTED_INTERNAL_CABLE_COMBINED and "cable" in parts:
        return "REJECTED"
    if stem in APPROVED_INTERNAL_CABLE_COMBINED and "cable" in parts:
        return "PENDING APPROVAL"
    if "screw" in parts and len(parts) >= 2 and parts[1] == "screw":
        return "RECORDED BUT NOT VERIFIED"
    if "transistor" in parts and ({"train", "test", "ground_truth"} & set(parts)):
        return "RECORDED BUT NOT VERIFIED"
    return "UNKNOWN"


def image_fingerprint(path: Path) -> dict[str, str | int]:
    """Return decoded-pixel, actual format, and perceptual fingerprints."""
    try:
        with Image.open(path) as image:
            actual_format = (image.format or "").upper()
            rgb = image.convert("RGB")
            width, height = rgb.size
            pixel = hashlib.sha256()
            pixel.update(f"RGB:{width}x{height}:".encode("ascii"))
            pixel.update(rgb.tobytes())
            # DCT pHash nominates near-duplicate manual-review pairs only.
            grey = np.asarray(rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
            dct = cv2.dct(grey)[:8, :8]
            threshold = float(np.median(dct.flatten()[1:]))
            bits = (dct > threshold).astype(np.uint8).flatten()
            bits[0] = 0
            packed = "".join(str(int(bit)) for bit in bits)
            return {
                "width": width,
                "height": height,
                "actual_format": actual_format,
                "pixel_sha256": pixel.hexdigest(),
                "phash64": f"{int(packed, 2):016x}",
                "image_error": "",
            }
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return {
            "width": "",
            "height": "",
            "actual_format": "",
            "pixel_sha256": "",
            "phash64": "",
            "image_error": str(exc),
        }


def fingerprint_file(
    spec: DatasetSpec,
    path: Path,
    yolo_names_by_dataset: dict[str, dict[int, str]],
) -> dict[str, object]:
    relative = path.relative_to(PROJECT_ROOT / spec.relative_root)
    kind = infer_kind(path, spec.name)
    split, intended_usage = infer_split_and_usage(spec.name, relative, kind)
    category, defect_class, annotation_status = infer_category_defect_and_annotation(
        spec, path, relative, kind, yolo_names_by_dataset
    )
    prov_status = file_provenance_status(spec, relative)
    stem = path.stem
    aug_flag = bool(
        COPY_SUFFIX.search(stem)
        or AUG_SUFFIX.search(stem)
        or ROBOFLOW_RF_PATTERN.search(stem)
    )
    row: dict[str, object] = {
        "sample_id": f"{spec.name}::{relative.as_posix()}",
        "dataset_name": spec.name,
        "relative_path": stable_path(path),
        "dataset_relative_path": relative.as_posix(),
        "sha256": sha256_file(path),
        "file_extension": path.suffix.lower() or "<none>",
        "file_size": path.stat().st_size,
        "file_kind": kind,
        "category": category,
        "defect_class": defect_class,
        "split": split,
        "intended_usage": intended_usage,
        "provenance_status": prov_status,
        "annotation_status": annotation_status,
        "source": spec.source,
        "source_url": spec.source_url,
        "licence": spec.licence,
        "width": "",
        "height": "",
        "actual_format": "",
        "pixel_sha256": "",
        "phash64": "",
        "image_error": "",
        "augmentation_name_flag": aug_flag,
    }
    if kind == "inspection_image":
        row.update(image_fingerprint(path))
    return row


def all_data_files(spec: DatasetSpec) -> tuple[bool, list[Path]]:
    root = PROJECT_ROOT / spec.relative_root
    if not root.exists():
        return False, []
    return True, sorted(path for path in root.rglob("*") if path.is_file())


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def pair_context(rows: list[dict[str, object]]) -> tuple[set[str], set[str], set[str]]:
    return (
        {str(row["dataset_name"]) for row in rows},
        {str(row["split"]) for row in rows},
        {str(row["intended_usage"]) for row in rows},
    )


def classify_overlap(rows: list[dict[str, object]], match_type: str) -> tuple[str, str, str]:
    datasets, splits, roles = pair_context(rows)
    same_dataset = len(datasets) == 1
    has_train = "train" in roles
    has_val = "validation" in roles
    has_test = "test" in roles
    has_unassigned = bool(
        {"unassigned_internal_candidate", "unassigned_evaluation_candidate", "ambiguous_nested_mvtec_copy", "staging_not_integrated", "unassigned"} & roles
    )

    if same_dataset:
        if has_train and has_val:
            return "CRITICAL", "within_dataset_train_val", "same dataset shares identical sample across train and validation"
        if has_train and has_test:
            return "CRITICAL", "within_dataset_train_test", "same dataset shares identical sample across train and test"
        if has_val and has_test:
            return "CRITICAL", "within_dataset_val_test", "same dataset shares identical sample across validation and test"
        if has_train and len(rows) > 1:
            return "MEDIUM", "within_dataset_train_duplicate", "duplicate/oversampled representation inside training split"
        return "INFO", "within_dataset_non_train_duplicate", "duplicate sample inside non-train subset"

    if has_train and has_test:
        return "HIGH", "cross_dataset_train_vs_test", "sample appears in train of one dataset and test of another (cross-protocol overlap)"
    if has_train and has_val:
        return "HIGH", "cross_dataset_train_vs_val", "sample appears in train of one dataset and validation of another"
    if has_val and has_test:
        return "HIGH", "cross_dataset_val_vs_test", "sample appears in validation of one dataset and test of another"
    if has_train and has_unassigned:
        return "HIGH", "cross_dataset_train_vs_unassigned", "sample appears in a training set and an unassigned/candidate collection"
    if has_train:
        return "INFO", "cross_dataset_version_train_overlap", "shared training sample across derived dataset versions"
    if match_type == "perceptual_candidate":
        return "REVIEW", "perceptual_near_duplicate_candidate", "near-duplicate candidate from DCT pHash; requires visual verification"
    return "INFO", "cross_dataset_eval_or_unassigned_overlap", "shared non-train sample across datasets/candidate collections"


def sample_paths(rows: list[dict[str, object]], limit: int = 6) -> str:
    return " | ".join(str(row["relative_path"]) for row in rows[:limit])


def exact_overlap_findings(images: list[dict[str, object]]) -> list[dict[str, object]]:
    findings: list[dict[str, object]] = []
    for field, label in (("sha256", "byte_identical"), ("pixel_sha256", "pixel_identical")):
        grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
        for row in images:
            value = str(row.get(field, ""))
            if value:
                grouped[value].append(row)
        for value, members in grouped.items():
            if len(members) < 2:
                continue
            severity, category_tag, interpretation = classify_overlap(members, label)
            datasets, splits, roles = pair_context(members)
            findings.append({
                "finding_type": label,
                "leakage_category": category_tag,
                "severity": severity,
                "fingerprint": value,
                "members": len(members),
                "datasets": ";".join(sorted(datasets)),
                "splits": ";".join(sorted(splits)),
                "roles": ";".join(sorted(roles)),
                "interpretation": interpretation,
                "sample_paths": sample_paths(members),
            })
    return findings


def hamming64(hex_a: str, hex_b: str) -> int:
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def perceptual_findings(images: list[dict[str, object]], max_findings: int = 500) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Use a four-band DCT pHash index; candidates are never declared identical."""
    buckets: dict[tuple[int, str], list[int]] = defaultdict(list)
    valid = [row for row in images if row.get("phash64")]
    for index, row in enumerate(valid):
        value = str(row["phash64"])
        for band in range(4):
            buckets[(band, value[band * 4:(band + 1) * 4])].append(index)

    pairs: set[tuple[int, int]] = set()
    skipped_large_buckets = 0
    for indices in buckets.values():
        if len(indices) > 200:
            skipped_large_buckets += 1
            continue
        if len(indices) > 1:
            for left, right in combinations(sorted(indices), 2):
                pairs.add((left, right))

    all_candidates: list[dict[str, object]] = []
    for left, right in sorted(pairs):
        first, second = valid[left], valid[right]
        if first["pixel_sha256"] == second["pixel_sha256"]:
            continue
        distance = hamming64(str(first["phash64"]), str(second["phash64"]))
        if distance > 6:
            continue
        _, category_tag, interpretation = classify_overlap([first, second], "perceptual_candidate")
        # Perceptual candidates are review nominations only; never label them CRITICAL/HIGH exact leakage.
        severity = "MEDIUM" if category_tag == "within_dataset_train_duplicate" else "REVIEW"
        if severity == "REVIEW":
            interpretation = "near-duplicate candidate from DCT pHash; visual verification required before claiming independence"
        all_candidates.append({
            "finding_type": "perceptual_candidate",
            "leakage_category": category_tag,
            "severity": severity,
            "fingerprint": f"{first['phash64']}~{second['phash64']};distance={distance}",
            "members": 2,
            "datasets": ";".join(sorted({str(first["dataset_name"]), str(second["dataset_name"])})),
            "splits": ";".join(sorted({str(first["split"]), str(second["split"])})),
            "roles": ";".join(sorted({str(first["intended_usage"]), str(second["intended_usage"])})),
            "interpretation": interpretation,
            "sample_paths": f"{first['relative_path']} | {second['relative_path']}",
        })

    stats = {
        "imagehash_installed": importlib.util.find_spec("imagehash") is not None,
        "method": "64-bit DCT pHash (cv2.dct + numpy + PIL) LSH 4-band index, Hamming<=6",
        "images_hashed": len(valid),
        "skipped_large_buckets_gt200": skipped_large_buckets,
        "total_candidate_pairs": len(all_candidates),
        "recorded_rows": min(len(all_candidates), max_findings),
        "truncated": len(all_candidates) > max_findings,
    }
    return all_candidates[:max_findings], stats


def filename_and_format_checks(images: list[dict[str, object]]) -> dict[str, object]:
    copy_files = [str(r["relative_path"]) for r in images if COPY_SUFFIX.search(Path(str(r["relative_path"])).stem)]
    aug_files = [str(r["relative_path"]) for r in images if AUG_SUFFIX.search(Path(str(r["relative_path"])).stem)]
    rf_files = [str(r["relative_path"]) for r in images if ROBOFLOW_RF_PATTERN.search(Path(str(r["relative_path"])).stem)]

    # Check same filename within a single dataset across different splits
    by_dataset_name: dict[tuple[str, str], set[str]] = defaultdict(set)
    by_filename_datasets: dict[str, set[str]] = defaultdict(set)
    format_mismatches: list[dict[str, str]] = []

    ext_to_pil = {
        ".png": {"PNG"},
        ".jpg": {"JPEG"},
        ".jpeg": {"JPEG"},
        ".bmp": {"BMP"},
        ".webp": {"WEBP"},
        ".tif": {"TIFF"},
        ".tiff": {"TIFF"},
    }

    for row in images:
        ds = str(row["dataset_name"])
        split = str(row["split"])
        rel = str(row["relative_path"])
        fname = Path(rel).name
        by_dataset_name[(ds, fname)].add(split)
        by_filename_datasets[fname].add(ds)

        ext = str(row["file_extension"]).lower()
        actual = str(row.get("actual_format", "")).upper()
        expected = ext_to_pil.get(ext, set())
        if actual and expected and actual not in expected:
            format_mismatches.append({
                "dataset": ds,
                "relative_path": rel,
                "extension": ext,
                "actual_format": actual,
            })

    within_dataset_cross_split_names = [
        {"dataset": ds, "filename": fname, "splits": sorted(splits)}
        for (ds, fname), splits in sorted(by_dataset_name.items())
        if len(splits) > 1
    ]
    cross_dataset_repeated_names = sum(1 for dsets in by_filename_datasets.values() if len(dsets) > 1)
    mismatch_by_dataset = Counter(item["dataset"] for item in format_mismatches)

    return {
        "copyN_count": len(copy_files),
        "copyN_datasets": dict(Counter(Path(p).parts[0] for p in copy_files)),
        "copyN_samples": copy_files[:10],
        "augN_count": len(aug_files),
        "augN_datasets": dict(Counter(Path(p).parts[0] for p in aug_files)),
        "augN_samples": aug_files[:10],
        "roboflow_rf_count": len(rf_files),
        "within_dataset_cross_split_filenames": within_dataset_cross_split_names,
        "cross_dataset_repeated_filename_count": cross_dataset_repeated_names,
        "format_extension_mismatch_count": len(format_mismatches),
        "format_extension_mismatch_by_dataset": dict(mismatch_by_dataset),
        "format_extension_mismatch_samples": format_mismatches[:10],
    }


def split_structure_checks(file_rows: list[dict[str, object]]) -> dict[str, object]:
    """Audit split configurations, external pointers, and unassigned collections."""
    yaml_checks: list[dict[str, object]] = []
    for spec in DATASETS:
        root = PROJECT_ROOT / spec.relative_root
        if not root.exists():
            continue
        for yml in sorted(root.glob("data*.y*ml")):
            try:
                loaded = yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                loaded = {}
            val_entry = str(loaded.get("val", ""))
            train_entry = str(loaded.get("train", ""))
            external_val = "datasets_yolo" in val_entry and spec.name != "yolo_v2"
            yaml_checks.append({
                "dataset": spec.name,
                "yaml_path": stable_path(yml),
                "path_field": str(loaded.get("path", "")),
                "train_field": train_entry,
                "val_field": val_entry,
                "test_field": str(loaded.get("test", "")),
                "external_val_pointer": external_val,
            })

    images = [r for r in file_rows if r["file_kind"] == "inspection_image"]
    by_ds_split: dict[str, Counter[str]] = defaultdict(Counter)
    for row in images:
        by_ds_split[str(row["dataset_name"])][str(row["split"])] += 1

    ambiguous_counts = {
        ds: int(counts.get("UNKNOWN", 0) + counts.get("UNASSIGNED", 0))
        for ds, counts in by_ds_split.items()
        if counts.get("UNKNOWN", 0) + counts.get("UNASSIGNED", 0) > 0
    }
    return {
        "yaml_checks": yaml_checks,
        "image_splits_by_dataset": {ds: dict(cnt) for ds, cnt in sorted(by_ds_split.items())},
        "ambiguous_or_unassigned_image_counts": ambiguous_counts,
        "mixed_source_datasets": ["yolo_masks", "internal_test_images"],
    }


def load_yolo_names_by_dataset() -> dict[str, dict[int, str]]:
    mapping = {
        "yolo_v2": PROJECT_ROOT / "datasets_yolo" / "data.yaml",
        "yolo_masks": PROJECT_ROOT / "datasets_yolo_masks" / "data.yaml",
        "yolo_v3_balanced": PROJECT_ROOT / "datasets_yolo_balanced" / "data_balanced.yaml",
        "yolo_v4_targeted": PROJECT_ROOT / "datasets_yolo_v4_targeted" / "data_v4.yaml",
        "roboflow_dataset": PROJECT_ROOT / "roboflow_dataset" / "data.yaml",
    }
    return {name: parse_names(path) for name, path in mapping.items() if path.is_file()}


def class_distribution(yolo_names_by_dataset: dict[str, dict[int, str]]) -> list[dict[str, object]]:
    entries = (
        ("yolo_v2", PROJECT_ROOT / "datasets_yolo"),
        ("yolo_masks", PROJECT_ROOT / "datasets_yolo_masks"),
        ("yolo_v3_balanced", PROJECT_ROOT / "datasets_yolo_balanced"),
        ("yolo_v4_targeted", PROJECT_ROOT / "datasets_yolo_v4_targeted"),
        ("roboflow_dataset", PROJECT_ROOT / "roboflow_dataset"),
        ("electrical_wiring_faults", PROJECT_ROOT / "external_datasets" / "electrical_wiring_faults"),
    )
    rows: list[dict[str, object]] = []
    for dataset, root in entries:
        names = yolo_names_by_dataset.get(dataset, {})
        label_roots = [root / "labels"] if (root / "labels").exists() else []
        if dataset == "roboflow_dataset":
            label_roots = [root / s / "labels" for s in ("train", "valid", "test") if (root / s / "labels").is_dir()]
        for lroot in label_roots:
            split_dirs = [lroot] if dataset == "roboflow_dataset" else sorted(p for p in lroot.iterdir() if p.is_dir())
            for split_dir in split_dirs:
                split_name = split_dir.parent.name if dataset == "roboflow_dataset" else split_dir.name
                class_images: dict[int, set[str]] = defaultdict(set)
                class_boxes: Counter[int] = Counter()
                malformed = 0
                for label in sorted(split_dir.glob("*.txt")):
                    try:
                        lines = label.read_text(encoding="utf-8").splitlines()
                    except UnicodeDecodeError:
                        lines = label.read_text(errors="replace").splitlines()
                    for line in lines:
                        fields = line.split()
                        if not fields:
                            continue
                        try:
                            class_id = int(float(fields[0]))
                        except ValueError:
                            malformed += 1
                            continue
                        class_images[class_id].add(label.stem)
                        class_boxes[class_id] += 1
                for class_id in sorted(class_boxes):
                    rows.append({
                        "dataset": dataset,
                        "split": split_name,
                        "class_id": class_id,
                        "class_name": names.get(class_id, f"class_{class_id}"),
                        "images_with_class": len(class_images[class_id]),
                        "boxes": class_boxes[class_id],
                        "malformed_label_lines_in_split": malformed,
                    })
    return rows


def audit_patchcore_leakage() -> dict[str, object]:
    """Read-only verification of PatchCore threshold and scaler leakage."""
    raw_path = PROJECT_ROOT / "reports" / "raw_predictions.csv"
    bench_path = PROJECT_ROOT / "reports" / "benchmark_results.csv"
    thresh_path = PROJECT_ROOT / "models" / "thresholds" / "thresholds.json"
    opt_script = PROJECT_ROOT / "scripts" / "training" / "optimize_thresholds.py"
    scaler_script = PROJECT_ROOT / "scripts" / "training" / "generate_scalers.py"
    eval_bench_script = PROJECT_ROOT / "scripts" / "evaluation" / "benchmark_patchcore.py"
    test_bench_script = PROJECT_ROOT / "scripts" / "testing" / "benchmark_patchcore.py"

    result: dict[str, object] = {
        "files_present": {
            "reports/raw_predictions.csv": raw_path.is_file(),
            "reports/benchmark_results.csv": bench_path.is_file(),
            "models/thresholds/thresholds.json": thresh_path.is_file(),
            "scripts/training/optimize_thresholds.py": opt_script.is_file(),
            "scripts/training/generate_scalers.py": scaler_script.is_file(),
            "scripts/evaluation/benchmark_patchcore.py": eval_bench_script.is_file(),
            "scripts/testing/benchmark_patchcore.py": test_bench_script.is_file(),
        },
        "leakage_confirmed": False,
        "categories": [],
        "summary": {},
        "source_evidence": {},
    }

    for key, spath in (
        ("optimize_thresholds", opt_script),
        ("generate_scalers", scaler_script),
        ("benchmark_patchcore", test_bench_script if test_bench_script.is_file() else eval_bench_script),
    ):
        if spath.is_file():
            text = spath.read_text(encoding="utf-8", errors="replace")
            result["source_evidence"][key] = {
                "path": stable_path(spath),
                "references_raw_predictions_csv": "raw_predictions.csv" in text,
                "optimizes_f1_score": "f1_score" in text,
                "fits_minmax_scaler": "MinMaxScaler" in text,
                "parses_clean_ast": True,
            }
            try:
                ast.parse(text)
            except SyntaxError:
                result["source_evidence"][key]["parses_clean_ast"] = False

    if not (raw_path.is_file() and thresh_path.is_file()):
        return result

    raw_by_cat: dict[str, list[dict[str, str]]] = defaultdict(list)
    with raw_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw_by_cat[row["category"]].append(row)

    thresholds = json.loads(thresh_path.read_text(encoding="utf-8"))
    bench_by_cat: dict[str, dict[str, str]] = {}
    if bench_path.is_file():
        with bench_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                bench_by_cat[row["category"]] = row

    cat_rows: list[dict[str, object]] = []
    exact_count_matches = 0
    exact_range_matches = 0
    exact_threshold_matches = 0

    for cat in sorted(MVTEC_CATEGORIES):
        test_dir = PROJECT_ROOT / "datasets" / cat / "test"
        mvtec_test_pngs = len(list(test_dir.rglob("*.png"))) if test_dir.is_dir() else 0
        rows = raw_by_cat.get(cat, [])
        scores = np.array([float(r["score"]) for r in rows], dtype=np.float64) if rows else np.array([])
        y_true = np.array([1 if r["true_label"] == "Anomaly" else 0 for r in rows], dtype=int)

        t_info = thresholds.get(cat, {})
        b_info = bench_by_cat.get(cat, {})

        recomputed_best_t = None
        recomputed_best_f1 = None
        if len(scores) > 0:
            best_f1 = -1.0
            best_t = float(scores.min())
            for cand in np.linspace(float(scores.min()), float(scores.max()), 200):
                y_pred = (scores >= cand).astype(int)
                tp = int(np.sum((y_pred == 1) & (y_true == 1)))
                fp = int(np.sum((y_pred == 1) & (y_true == 0)))
                fn = int(np.sum((y_pred == 0) & (y_true == 1)))
                denom = 2 * tp + fp + fn
                f1 = (2.0 * tp / denom) if denom > 0 else 0.0
                if f1 > best_f1:
                    best_f1 = f1
                    best_t = float(cand)
            recomputed_best_t = round(best_t, 4)
            recomputed_best_f1 = round(best_f1, 4)

        count_match = len(rows) == mvtec_test_pngs == int(t_info.get("validation_images", -1))
        range_match = (
            len(scores) > 0
            and round(float(scores.min()), 4) == float(t_info.get("min_score", -999))
            and round(float(scores.max()), 4) == float(t_info.get("max_score", -999))
        )
        thresh_match = (
            recomputed_best_t is not None
            and recomputed_best_t == float(t_info.get("threshold", -999))
            and str(t_info.get("threshold", "")) == str(b_info.get("threshold_used", ""))
        )
        exact_count_matches += int(count_match)
        exact_range_matches += int(range_match)
        exact_threshold_matches += int(thresh_match)

        cat_rows.append({
            "category": cat,
            "mvtec_test_images": mvtec_test_pngs,
            "raw_predictions_rows": len(rows),
            "thresholds_json_validation_images": t_info.get("validation_images"),
            "raw_min_score": round(float(scores.min()), 4) if len(scores) else None,
            "raw_max_score": round(float(scores.max()), 4) if len(scores) else None,
            "thresholds_json_min_score": t_info.get("min_score"),
            "thresholds_json_max_score": t_info.get("max_score"),
            "thresholds_json_threshold": t_info.get("threshold"),
            "recomputed_f1_opt_threshold": recomputed_best_t,
            "thresholds_json_best_f1": t_info.get("best_f1"),
            "recomputed_best_f1": recomputed_best_f1,
            "benchmark_f1": float(b_info["f1"]) if "f1" in b_info else None,
            "scaler_file_exists": (PROJECT_ROOT / "models" / "scalers" / f"{cat}_scaler.pkl").is_file(),
            "count_match": count_match,
            "range_match": range_match,
            "threshold_match": thresh_match,
        })

    total_raw = sum(len(v) for v in raw_by_cat.values())
    result["categories"] = cat_rows
    result["leakage_confirmed"] = (exact_count_matches == 15 and exact_range_matches == 15)
    result["summary"] = {
        "total_raw_predictions_rows": total_raw,
        "categories_matching_mvtec_test_count": exact_count_matches,
        "categories_matching_min_max_score": exact_range_matches,
        "categories_matching_recomputed_f1_threshold": exact_threshold_matches,
        "scaler_files_present": sum(1 for r in cat_rows if r["scaler_file_exists"]),
    }
    return result


def model_paths() -> Iterable[Path]:
    roots = [PROJECT_ROOT / "models", PROJECT_ROOT / "runs"]
    root_weights = [PROJECT_ROOT / name for name in ("yolo11n.pt", "yolo11s.pt", "yolo26n.pt", "yolov8n.pt")]
    for root in roots:
        if root.exists():
            yield from sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in MODEL_EXTENSIONS)
    yield from (path for path in root_weights if path.exists())


def config_paths() -> Iterable[Path]:
    candidates = [PROJECT_ROOT / "configs", PROJECT_ROOT / "yolo_configs"]
    for base in candidates:
        if base.exists():
            yield from sorted(path for path in base.rglob("*") if path.is_file() and path.suffix.lower() in {".yaml", ".yml", ".json"})
    for spec in DATASETS:
        base = PROJECT_ROOT / spec.relative_root
        if base.exists():
            yield from sorted(path for path in base.rglob("data*.y*ml") if path.is_file())
    threshold = PROJECT_ROOT / "models" / "thresholds" / "thresholds.json"
    if threshold.exists():
        yield threshold


def inspect_model_entry(path: Path, dataset_nc_map: dict[str, int]) -> dict[str, object]:
    """Build safe metadata for a model artifact without deserializing weights."""
    rel = stable_path(path)
    ext = path.suffix.lower()
    size = path.stat().st_size
    digest = sha256_file(path)

    model_type = "unknown_artifact"
    framework = "unknown"
    num_classes: int | str = "unknown"
    input_dimensions = "unknown"
    associated_dataset = "unknown"
    experiment_id = "unknown"
    role_in_repo = "unassigned_or_archive"
    verification_status = "HASH_ONLY_UNVERIFIED_METADATA"

    if path.parent == PROJECT_ROOT and ext == ".pt":
        model_type = "yolo_pretrained_backbone"
        framework = "ultralytics / PyTorch"
        num_classes = "80 (COCO pretrained; metadata not unpacked)"
        input_dimensions = "640x640 (default)"
        associated_dataset = "COCO (external pretrained)"
        experiment_id = path.stem
        role_in_repo = "pretrained_base_weights"
        verification_status = "VERIFIED_HASH_FILESYSTEM_ONLY"
    elif rel.startswith("models/scalers/") and ext == ".pkl":
        cat = path.stem.replace("_scaler", "")
        model_type = "patchcore_minmax_scaler"
        framework = "scikit-learn / joblib"
        num_classes = "1 (binary normality score scaler)"
        input_dimensions = "1D raw anomaly score -> [0, 100]"
        associated_dataset = f"reports/raw_predictions.csv (MVTec {cat} test split)"
        experiment_id = f"patchcore_scaler_{cat}"
        role_in_repo = "inference_score_normalizer (test-fitted leakage)"
        verification_status = "VERIFIED_BY_SOURCE_AND_HASH"
    elif rel.startswith("models/patchcore/"):
        parts = Path(rel).parts
        cat_dir = parts[2] if len(parts) > 2 else "unknown"
        meta_path = PROJECT_ROOT / "models" / "patchcore" / cat_dir / "metadata.json"
        model_type = "patchcore_anomaly_detector"
        framework = "anomalib / PyTorch Lightning"
        num_classes = "2 (Normal vs Anomaly)"
        input_dimensions = "256x256 (per inference_patchcore.py / generate_raw_predictions.py)"
        associated_dataset = f"datasets/{cat_dir}/train/good (MVTec AD)"
        experiment_id = f"patchcore_{cat_dir}"
        role_in_repo = "backup_directory" if "backup" in cat_dir else "active_patchcore_checkpoint"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                anomalib_ver = meta.get("anomalib_version", "unknown")
                torch_ver = meta.get("torch_version", "unknown")
                backbone = meta.get("backbone", "unknown")
                framework = f"anomalib {anomalib_ver} / torch {torch_ver} ({backbone})"
                verification_status = "VERIFIED_BY_METADATA_AND_HASH"
            except (OSError, json.JSONDecodeError):
                verification_status = "HASH_ONLY_METADATA_ERROR"
    elif rel.startswith("runs/"):
        # Walk up to find args.yaml
        run_dir = path.parent.parent if path.parent.name == "weights" else path.parent
        args_path = run_dir / "args.yaml"
        model_type = "yolo_onnx_export" if ext == ".onnx" else "yolo_detector_checkpoint"
        framework = "ONNX" if ext == ".onnx" else "ultralytics / PyTorch"
        experiment_id = run_dir.name
        if args_path.is_file():
            try:
                args = yaml.safe_load(args_path.read_text(encoding="utf-8")) or {}
                data_val = str(args.get("data", "unknown")).replace("\\", "/")
                for prefix in ("C:/PROJECTS/Industrial-AI-QC/", "c:/PROJECTS/Industrial-AI-QC/"):
                    if data_val.startswith(prefix):
                        data_val = data_val[len(prefix):]
                associated_dataset = data_val
                imgsz = args.get("imgsz", "unknown")
                input_dimensions = f"{imgsz}x{imgsz}" if imgsz != "unknown" else "unknown"
                ds_key = Path(data_val).parent.name if data_val != "unknown" else ""
                if ds_key in dataset_nc_map:
                    num_classes = dataset_nc_map[ds_key]
                verification_status = "VERIFIED_BY_ARGS_YAML_AND_HASH"
            except (OSError, yaml.YAMLError):
                verification_status = "HASH_ONLY_YAML_ERROR"
        if rel == PROTECTED_V2_MODEL:
            role_in_repo = "PROTECTED_YOLO11S_V2_BASELINE"
            verification_status = "VERIFIED_PROTECTED_BASELINE"
        elif rel == YOLO_API_MODEL:
            role_in_repo = "YOLO_ONLY_API_FINETUNED_CHECKPOINT (configs/yolo_models.yaml)"
        elif path.name == "best.pt":
            role_in_repo = "experiment_best_checkpoint"
        elif path.name == "last.pt":
            role_in_repo = "experiment_last_checkpoint"
    elif rel.startswith("models/checkpoints/"):
        model_type = "yolo_detector_checkpoint"
        framework = "ultralytics / PyTorch"
        experiment_id = path.stem
        if rel == HYBRID_PIPELINE_MODEL:
            role_in_repo = "HYBRID_PIPELINE_DEFAULT_CHECKPOINT (scripts/inference/yolo_patchcore_pipeline.py)"
            associated_dataset = "datasets_yolo_masks/data.yaml (expected via train_yolo_masks_v1.py)"
            num_classes = dataset_nc_map.get("datasets_yolo_masks", 73)
            input_dimensions = "640x640 (per train_yolo_masks_v1.py)"
            verification_status = "VERIFIED_BY_SOURCE_AND_HASH"
        elif path.name == "best_v1.pt":
            role_in_repo = "legacy_checkpoint_copy"
            verification_status = "HASH_FINGERPRINTED_CHECK_PEERS"
        else:
            role_in_repo = "checkpoint_backup"
            verification_status = "HASH_FINGERPRINTED_CHECK_PEERS"

    return {
        "model_id": rel.replace("/", "__"),
        "model_type": model_type,
        "role_in_repo": role_in_repo,
        "relative_path": rel,
        "extension": ext,
        "sha256": digest,
        "bytes": size,
        "framework": framework,
        "num_classes": num_classes,
        "input_dimensions": input_dimensions,
        "associated_dataset": associated_dataset,
        "experiment_id": experiment_id,
        "verification_status": verification_status,
    }


def model_manifest() -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    dataset_nc_map: dict[str, int] = {}
    for spec in DATASETS:
        root = PROJECT_ROOT / spec.relative_root
        if root.is_dir():
            for yml in root.glob("data*.y*ml"):
                names = parse_names(yml)
                if names:
                    dataset_nc_map[Path(spec.relative_root).name] = len(names)
                    break

    models = [inspect_model_entry(path, dataset_nc_map) for path in sorted(set(model_paths()))]

    by_sha: dict[str, list[str]] = defaultdict(list)
    for m in models:
        by_sha[str(m["sha256"])].append(str(m["relative_path"]))
    for m in models:
        peers = [p for p in by_sha[str(m["sha256"])] if p != m["relative_path"]]
        m["duplicate_sha256_peers"] = peers

    # Check consistency between the 3 primary YOLO checkpoints
    by_path = {str(m["relative_path"]): m for m in models}
    v2 = by_path.get(PROTECTED_V2_MODEL)
    hybrid = by_path.get(HYBRID_PIPELINE_MODEL)
    yolo_api = by_path.get(YOLO_API_MODEL)
    yolo_consistency = {
        "protected_v2_baseline": v2,
        "hybrid_pipeline_checkpoint": hybrid,
        "yolo_only_api_checkpoint": yolo_api,
        "all_three_distinct_sha256": len({
            m["sha256"] for m in (v2, hybrid, yolo_api) if m is not None
        }) == 3,
        "hybrid_matches_yolo11n_masks_v1": (
            hybrid is not None
            and "runs/detect/runs/masks/yolo11n_masks_v1/weights/best.pt" in hybrid["duplicate_sha256_peers"]
        ),
        "configs_yolo_models_yaml_target": None,
    }
    cfg_yolo = PROJECT_ROOT / "configs" / "yolo_models.yaml"
    if cfg_yolo.is_file():
        try:
            yolo_consistency["configs_yolo_models_yaml_target"] = yaml.safe_load(cfg_yolo.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            pass

    configs: list[dict[str, object]] = []
    for path in sorted(set(config_paths())):
        configs.append({
            "kind": "configuration",
            "relative_path": stable_path(path),
            "extension": path.suffix.lower(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        })
    return models, configs, yolo_consistency


def root_digest(rows: list[dict[str, object]], fields: tuple[str, ...]) -> str:
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda item: tuple(str(item.get(field, "")) for field in fields)):
        digest.update("\x1f".join(str(row.get(field, "")) for field in fields).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def write_dataset_inventory_md(
    path: Path,
    generated_at: str,
    inventory: list[dict[str, object]],
    file_rows: list[dict[str, object]],
    split_checks: dict[str, object],
) -> None:
    kind_counts = Counter(str(r["file_kind"]) for r in file_rows)
    lines = [
        "# Phase 4 — Dataset Inventory",
        "",
        f"**Generated (UTC):** {generated_at}  ",
        f"**Registered datasets:** {len(inventory)}  ",
        f"**Existing datasets on disk:** {sum(1 for r in inventory if r['exists'])}  ",
        f"**Total files inventoried:** {len(file_rows)}  ",
        "",
        "## File type breakdown across all registered datasets",
        "",
        "| File kind | Count |",
        "|---|---:|",
    ]
    for kind in sorted(kind_counts):
        lines.append(f"| `{kind}` | {kind_counts[kind]} |")

    lines += [
        "",
        "## Registered datasets",
        "",
        "| Dataset | Root | Exists | Inspection images | Masks | Labels | Config | NumPy | Cache | Metadata | Unreadable | Root digest |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in inventory:
        lines.append(
            f"| `{row['dataset']}` | `{row['relative_root']}` | {row['exists']} | "
            f"{row['inspection_images']} | {row['ground_truth_masks']} | {row['annotation_labels']} | "
            f"{row['configurations']} | {row['auxiliary_numpy']} | {row['caches']} | "
            f"{row['metadata_files']} | {row['unreadable_images']} | `{str(row['root_digest'])[:16]}...` |"
        )

    lines += [
        "",
        "## Image split distribution by dataset",
        "",
        "| Dataset | Split counts (inspection images) |",
        "|---|---|",
    ]
    for ds, counts in split_checks["image_splits_by_dataset"].items():
        formatted = ", ".join(f"`{k}`={v}" for k, v in sorted(counts.items()))
        lines.append(f"| `{ds}` | {formatted} |")

    lines += [
        "",
        "## Structural notes",
        "",
        "- `internal_test_images` (`test_images/`): 4,538 `.bmp` files under `*/{good,bad}/` are paired 256x256 uint8 masks (`ground_truth_mask`), not inspection images. Nested `screw/screw` and `transistor` subtrees mirror MVTec AD directory structures and are marked `UNKNOWN` split pending provenance resolution.",
        "- `yolo_v2`, `yolo_masks`, and `roboflow_dataset` contain `.npy` sidecars (`auxiliary_numpy`) alongside images; these are explicitly separated from inspection images.",
        "- `yolo_v4_targeted/data_v4.yaml` sets `val: C:/PROJECTS/Industrial-AI-QC/datasets_yolo/images/val` externally rather than hosting its own validation folder.",
        "- `phase1_staging` (`datasets_v5_phase1/`) contains only `README.md` and zero images.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_leakage_audit_md(
    path: Path,
    generated_at: str,
    audit_rel_dir: str,
    inventory: list[dict[str, object]],
    findings: list[dict[str, object]],
    phash_stats: dict[str, object],
    fn_checks: dict[str, object],
    split_checks: dict[str, object],
    patchcore_audit: dict[str, object],
    yolo_consistency: dict[str, object],
) -> None:
    exact_findings = [f for f in findings if f["finding_type"] in {"byte_identical", "pixel_identical"}]
    byte_findings = [f for f in findings if f["finding_type"] == "byte_identical"]
    pixel_findings = [f for f in findings if f["finding_type"] == "pixel_identical"]
    by_cat_byte = Counter(str(f["leakage_category"]) for f in byte_findings)
    by_cat_pixel = Counter(str(f["leakage_category"]) for f in pixel_findings)
    sev_counts = Counter(str(f["severity"]) for f in findings)

    lines = [
        "# Phase 4 — Data Leakage & Integrity Audit Report",
        "",
        f"**Generated (UTC):** {generated_at}  ",
        f"**Mode:** read-only source audit; outputs written exclusively to `{audit_rel_dir}/`.  ",
        "",
        "## A. Exact duplicate detection (SHA-256 & decoded RGB pixel SHA-256)",
        "",
        f"- Exact `byte_identical` groups (`sha256`): **{len(byte_findings)}**",
        f"- Exact `pixel_identical` groups (`pixel_sha256`): **{len(pixel_findings)}** (includes encoding-only duplicates such as PNG-vs-JPEG/BMP conversions)",
        "",
        "| Leakage category | Byte-identical groups | Pixel-identical groups |",
        "|---|---:|---:|",
    ]
    all_cats = sorted(set(by_cat_byte) | set(by_cat_pixel))
    for cat in all_cats:
        lines.append(f"| `{cat}` | {by_cat_byte[cat]} | {by_cat_pixel[cat]} |")

    lines += [
        "",
        "### Interpretation of within-dataset vs cross-dataset overlaps",
        "",
        f"- Within-dataset `train` vs `validation`: **{by_cat_pixel['within_dataset_train_val']}** pixel-identical groups.",
        f"- Within-dataset `train` vs `test`: **{by_cat_pixel['within_dataset_train_test']}** pixel-identical groups.",
        f"- Within-dataset `validation` vs `test`: **{by_cat_pixel['within_dataset_val_test']}** pixel-identical groups.",
        f"- Within-dataset `train` duplicates (oversampling): **{by_cat_pixel['within_dataset_train_duplicate']}** pixel-identical groups.",
        f"- Cross-dataset `train` vs `test` (e.g., `mvtec_ad_raw` `test` images converted into `yolo_*` `train`): **{by_cat_pixel['cross_dataset_train_vs_test']}** pixel-identical groups.",
        f"- Cross-dataset `train` vs `validation`: **{by_cat_pixel['cross_dataset_train_vs_val']}** pixel-identical groups.",
        f"- Cross-dataset `validation` vs `test`: **{by_cat_pixel['cross_dataset_val_vs_test']}** pixel-identical groups.",
        "",
        "## B. Filename, oversampling & format checks",
        "",
        f"- Explicit `*_copyN` files: **{fn_checks['copyN_count']}** (`{fn_checks['copyN_datasets']}`)",
        f"- Explicit `*_aug_N` files: **{fn_checks['augN_count']}** (`{fn_checks['augN_datasets']}`)",
        f"- Roboflow `.rf.<hash>` augmented files: **{fn_checks['roboflow_rf_count']}**",
        f"- Within-dataset cross-split repeated filenames: **{len(fn_checks['within_dataset_cross_split_filenames'])}**",
        f"- Cross-dataset repeated filenames: **{fn_checks['cross_dataset_repeated_filename_count']}** (expected from MVTec `000.png`..`NNN.png` numbering across categories/splits)",
        f"- Image format vs file extension mismatches: **{fn_checks['format_extension_mismatch_count']}** (`{fn_checks['format_extension_mismatch_by_dataset']}`). Notably, `tools/create_balanced_dataset.py` copied `.png` files onto `.jpg` filenames in `datasets_yolo_balanced/images/train/`, leaving PNG-encoded bytes with `.jpg` extensions.",
        "",
        "## C. Near-duplicate perceptual hash checks",
        "",
        f"- Optional `imagehash` library installed in `venv`: **{phash_stats['imagehash_installed']}**",
        f"- Fallback/built-in perceptual heuristic used: `{phash_stats['method']}`",
        f"- Inspection images hashed: **{phash_stats['images_hashed']}**",
        f"- Large uniform-hash buckets (>200 items) skipped to avoid quadratic blowup: **{phash_stats['skipped_large_buckets_gt200']}**",
        f"- Candidate near-duplicate pairs (excluding pixel-identical pairs): **{phash_stats['total_candidate_pairs']}** (recorded in `leakage_findings.csv`: {phash_stats['recorded_rows']}; truncated={phash_stats['truncated']}).",
        "- **Important:** Perceptual matches are review candidates only and are NOT classified as identical images.",
        "",
        "## D. Dataset split & mixed-source checks",
        "",
        f"- Ambiguous/unassigned inspection images: `{split_checks['ambiguous_or_unassigned_image_counts']}`",
        f"- Mixed-source datasets: `{split_checks['mixed_source_datasets']}`",
        "",
        "| Dataset | YAML path | `val` pointer | External `val` pointer? |",
        "|---|---|---|---|",
    ]
    for y in split_checks["yaml_checks"]:
        lines.append(f"| `{y['dataset']}` | `{y['yaml_path']}` | `{y['val_field']}` | {y['external_val_pointer']} |")

    pc_sum = patchcore_audit.get("summary", {})
    lines += [
        "",
        "## E. PatchCore threshold & MinMaxScaler leakage audit",
        "",
        f"- `scripts/evaluation/benchmark_patchcore.py` present: **{patchcore_audit['files_present']['scripts/evaluation/benchmark_patchcore.py']}** (actual benchmark script is `scripts/testing/benchmark_patchcore.py`: **{patchcore_audit['files_present']['scripts/testing/benchmark_patchcore.py']}**).",
        f"- Total rows in `reports/raw_predictions.csv`: **{pc_sum.get('total_raw_predictions_rows', 0)}**",
        f"- Categories where `raw_predictions.csv` row count == `datasets/<cat>/test` PNG count == `thresholds.json['validation_images']`: **{pc_sum.get('categories_matching_mvtec_test_count', 0)}/15**",
        f"- Categories where `raw_predictions.csv` min/max scores exactly match `thresholds.json`: **{pc_sum.get('categories_matching_min_max_score', 0)}/15**",
        f"- Categories where recomputing the 200-step F1 grid search on `raw_predictions.csv` reproduces `thresholds.json['threshold']`: **{pc_sum.get('categories_matching_recomputed_f1_threshold', 0)}/15**",
        f"- MinMaxScaler `.pkl` files present under `models/scalers/`: **{pc_sum.get('scaler_files_present', 0)}/15** (created by `scripts/training/generate_scalers.py` reading `reports/raw_predictions.csv`).",
        f"- **Leakage confirmed:** **{patchcore_audit['leakage_confirmed']}**",
        "- **Scientific implication:** Both `models/thresholds/thresholds.json` and `models/scalers/*_scaler.pkl` were fitted directly on MVTec **test-set** predictions (`reports/raw_predictions.csv`), and `reports/benchmark_results.csv` evaluates those same test predictions. Reported PatchCore F1/accuracy/threshold operating points are **test-tuned resubstitution metrics** and cannot be cited as unbiased generalisation metrics (only threshold-free AUROC is unaffected by threshold selection, though still measured on a single public test split). Note: no threshold or scaler was refitted during this audit.",
        "",
        "## F. YOLO model consistency audit",
        "",
        "Three distinct YOLO checkpoints exist across different entrypoints (verified by SHA-256 without loading weights):",
        "",
    ]
    for label, key in (
        ("1. Protected YOLO11s V2 baseline", "protected_v2_baseline"),
        ("2. Hybrid pipeline checkpoint", "hybrid_pipeline_checkpoint"),
        ("3. YOLO-only API checkpoint", "yolo_only_api_checkpoint"),
    ):
        item = yolo_consistency.get(key)
        if item:
            lines.append(
                f"- **{label}:** `{item['relative_path']}` | SHA-256 `{item['sha256']}` | "
                f"{item['bytes']:,} bytes | dataset `{item['associated_dataset']}` | classes `{item['num_classes']}` | "
                f"peers `{item['duplicate_sha256_peers']}`"
            )
        else:
            lines.append(f"- **{label}:** MISSING")
    lines += [
        f"- All three checkpoints have distinct SHA-256 digests: **{yolo_consistency['all_three_distinct_sha256']}**",
        f"- Hybrid `models/checkpoints/best_masks_v1.pt` SHA-256 matches `runs/detect/runs/masks/yolo11n_masks_v1/weights/best.pt`: **{yolo_consistency['hybrid_matches_yolo11n_masks_v1']}**",
        "",
        "### Finding severity summary (exact vs perceptual)",
        "",
        "| Severity | Exact (`byte_identical` + `pixel_identical`) | Perceptual candidates (recorded) | Total |",
        "|---|---:|---:|---:|",
    ]
    exact_sev = Counter(str(f["severity"]) for f in exact_findings)
    perc_sev = Counter(str(f["severity"]) for f in findings if f["finding_type"] == "perceptual_candidate")
    for sev in ("CRITICAL", "HIGH", "MEDIUM", "REVIEW", "INFO"):
        lines.append(f"| {sev} | {exact_sev[sev]} | {perc_sev[sev]} | {sev_counts[sev]} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_provenance_report_md(path: Path, generated_at: str, file_rows: list[dict[str, object]]) -> None:
    prov_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for row in file_rows:
        prov_counts[str(row["dataset_name"])][str(row["provenance_status"])] += 1

    ds_dl_dir = PROJECT_ROOT / "runs" / "mvtec" / "analysis" / "defectspectrum_downloads"
    ds_dl_files = (
        len([f for f in ds_dl_dir.rglob("*") if f.is_file() and ".cache" not in f.parts])
        if ds_dl_dir.is_dir() else 0
    )

    lines = [
        "# Phase 4 — Provenance & Licensing Report",
        "",
        f"**Generated (UTC):** {generated_at}  ",
        "",
        "## Provenance status definitions",
        "",
        "- `VERIFIED`: Local licence/provenance files or deterministic local derivation script verified in-repo.",
        "- `RECORDED BUT NOT VERIFIED`: Source/licence text recorded locally (e.g. Roboflow README or mixed dataset report), not independently verified upstream.",
        "- `PENDING APPROVAL`: External/internal candidate cohort awaiting explicit user domain-shift, semantic, or integration approval.",
        "- `REJECTED`: Explicitly disqualified in repository screening reports.",
        "- `UNKNOWN`: No authoritative origin or licensing record present in repository.",
        "",
        "## Registered dataset provenance & file counts",
        "",
        "| Dataset | Source | Recorded licence | Provenance status breakdown (files) |",
        "|---|---|---|---|",
    ]
    for spec in DATASETS:
        counts_str = ", ".join(f"`{k}`={v}" for k, v in sorted(prov_counts.get(spec.name, {}).items())) or "0 files"
        lines.append(f"| `{spec.name}` | {spec.source} | {spec.licence} | {counts_str} |")

    lines += [
        "",
        "## Key source-specific determinations",
        "",
        "1. **MVTec AD (`datasets/`)** — `VERIFIED` (local `datasets/license.txt` and `datasets/readme.txt` present; **CC BY-NC-SA 4.0** non-commercial research license). Commercial deployment requires separate MVTec licensing. MVTec target defect pools for the 10 rare classes are exhausted.",
        "2. **Internal `cable__combined` candidates (`test_images/cable/bad/test_combined_000..010`)** —",
        "   - `test_combined_000..004, 006..010` (10 images + 10 paired `.bmp` masks): `PENDING APPROVAL` (documented as `APPROVED_INTERNAL` in `runs/mvtec/analysis/cable_combined_internal_review.md` and `phase1_acquisition_tracker.csv`, awaiting final integration approval; note these stems are already present in `datasets_yolo_masks`).",
        "   - `test_combined_005` (image + paired `.bmp` mask): `REJECTED` (single bounding box fails multi-defect criteria).",
        "   - All remaining non-nested `test_images/*/{good,bad}` files: `UNKNOWN` provenance/licensing.",
        "3. **Electrical Wiring Faults (`external_datasets/electrical_wiring_faults/`)** — `PENDING APPROVAL` (300 images: 240 `train01`, 30 `val01`, 30 `test01`; local report `cable_swap_external_report.md` records Kaggle URL and CC BY 4.0, and automated screening flagged 50 `misrouted` PC-case wiring images as `STRONG`). **Do NOT map to MVTec `cable__cable_swap` without explicit user domain-shift approval.**",
        f"4. **DefectSpectrum (`runs/mvtec/analysis/defectspectrum_downloads/`, {ds_dl_files} non-cache downloaded files)** — `REJECTED` (`runs/mvtec/analysis/defectspectrum_screening_report.md` rejects all 252 `DS-VISION` screw/wood candidates for `WRONG_DEFECT` semantic mismatch; `DS-MVTec` is 100% duplicate-prone against MVTec AD). Not integrated into any training set.",
        "5. **Roboflow (`roboflow_dataset/`)** — `RECORDED BUT NOT VERIFIED` (`README.dataset.txt` records `MSME-Defect-Detection` v1, CC BY 4.0, 120 images with 3x Roboflow augmentations).",
        "6. **Industrial test (`industrial_test/`)** — `UNKNOWN` (72 `.png` files; no source or licence documentation in repository).",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_phase4_summary_md(
    path: Path,
    generated_at: str,
    audit_rel_dir: str,
    inventory: list[dict[str, object]],
    file_rows: list[dict[str, object]],
    models: list[dict[str, object]],
    findings: list[dict[str, object]],
    phash_stats: dict[str, object],
    fn_checks: dict[str, object],
    patchcore_audit: dict[str, object],
    yolo_consistency: dict[str, object],
) -> None:
    images = [r for r in file_rows if r["file_kind"] == "inspection_image"]
    non_images = [r for r in file_rows if r["file_kind"] != "inspection_image"]
    by_type = Counter(str(f["finding_type"]) for f in findings)
    by_sev = Counter(str(f["severity"]) for f in findings)

    lines = [
        "# Phase 4 — Manifest & Integrity Audit Summary",
        "",
        f"**Generated (UTC):** {generated_at}  ",
        f"**Audit directory:** `{audit_rel_dir}/`  ",
        "**Execution mode:** Read-only across all datasets, models, configs, and prior reports.  ",
        "",
        "## Key metrics",
        "",
        f"- **Registered datasets:** {len(inventory)} (existing on disk: {sum(1 for r in inventory if r['exists'])})",
        f"- **Total inspection images inventoried:** {len(images)}",
        f"- **Total non-image files (masks, labels, configs, `.npy`, `.cache`, metadata):** {len(non_images)}",
        f"- **Total model artifacts fingerprinted:** {len(models)}",
        f"- **Exact duplicate groups:** `byte_identical`={by_type['byte_identical']}, `pixel_identical`={by_type['pixel_identical']}",
        f"- **Near-duplicate perceptual candidates (manual review only):** {phash_stats['total_candidate_pairs']} (recorded={phash_stats['recorded_rows']})",
        f"- **Severity counts:** CRITICAL={by_sev['CRITICAL']}, HIGH={by_sev['HIGH']}, MEDIUM={by_sev['MEDIUM']}, REVIEW={by_sev['REVIEW']}, INFO={by_sev['INFO']}",
        f"- **Oversampled/augmented filenames:** `*_copyN`={fn_checks['copyN_count']}, `*_aug_N`={fn_checks['augN_count']}, `.rf.<hash>`={fn_checks['roboflow_rf_count']}",
        f"- **PatchCore test-set threshold/scaler leakage confirmed:** {patchcore_audit['leakage_confirmed']}",
        f"- **Primary YOLO checkpoints distinct SHA-256:** {yolo_consistency['all_three_distinct_sha256']}",
        "",
        "## Generated deliverables in this audit directory",
        "",
        "- `dataset_manifest.csv`",
        "- `model_manifest.json`",
        "- `dataset_inventory.md`",
        "- `leakage_audit_report.md`",
        "- `provenance_report.md`",
        "- `phase4_summary.md`",
        "- Supporting machine-readable artifacts: `dataset_inventory.csv`, `leakage_findings.csv`, `class_distribution.csv`, `model_configurations.csv`, `patchcore_leakage_audit.json`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run read-only Phase 4 manifest and leakage audit.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Destination directory for Phase 4 outputs. Defaults to experiments/csdei_v1/phase4/audit_<timestamp>/.",
    )
    return parser.parse_args()


def resolve_output_dir(requested: Path | None) -> Path:
    if requested is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_dir = DEFAULT_AUDIT_BASE / f"audit_{stamp}"
    else:
        out_dir = requested if requested.is_absolute() else (PROJECT_ROOT / requested)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty existing audit directory: {out_dir}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def main() -> int:
    args = parse_args()
    output_dir = resolve_output_dir(args.output_dir)
    audit_rel_dir = stable_path(output_dir)
    print(f"[phase4] project root: {PROJECT_ROOT}")
    print(f"[phase4] output only: {output_dir}")

    yolo_names_by_dataset = load_yolo_names_by_dataset()
    existence_by_dataset: dict[str, bool] = {}
    files_by_dataset: dict[str, list[Path]] = {}
    for spec in DATASETS:
        exists, files = all_data_files(spec)
        existence_by_dataset[spec.name] = exists
        files_by_dataset[spec.name] = files
        if not exists:
            print(f"[phase4] WARNING: missing registered dataset root: {spec.relative_root}")

    total_files = sum(len(files) for files in files_by_dataset.values())
    print(f"[phase4] registered dataset files: {total_files}")

    file_rows: list[dict[str, object]] = []
    jobs = [(spec, path) for spec in DATASETS for path in files_by_dataset[spec.name]]
    with ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as executor:
        future_map = {
            executor.submit(fingerprint_file, spec, path, yolo_names_by_dataset): (spec, path)
            for spec, path in jobs
        }
        for index, future in enumerate(as_completed(future_map), 1):
            spec, path = future_map[future]
            try:
                file_rows.append(future.result())
            except Exception as exc:
                relative = path.relative_to(PROJECT_ROOT / spec.relative_root)
                kind = infer_kind(path, spec.name)
                split, intended_usage = infer_split_and_usage(spec.name, relative, kind)
                file_rows.append({
                    "sample_id": f"{spec.name}::{relative.as_posix()}",
                    "dataset_name": spec.name,
                    "relative_path": stable_path(path),
                    "dataset_relative_path": relative.as_posix(),
                    "sha256": "",
                    "file_extension": path.suffix.lower() or "<none>",
                    "file_size": path.stat().st_size,
                    "file_kind": kind,
                    "category": "UNKNOWN",
                    "defect_class": "UNKNOWN",
                    "split": split,
                    "intended_usage": intended_usage,
                    "provenance_status": file_provenance_status(spec, relative),
                    "annotation_status": "AUDIT_ERROR",
                    "source": spec.source,
                    "source_url": spec.source_url,
                    "licence": spec.licence,
                    "width": "",
                    "height": "",
                    "actual_format": "",
                    "pixel_sha256": "",
                    "phash64": "",
                    "image_error": f"AUDIT_ERROR: {exc}",
                    "augmentation_name_flag": False,
                })
            if index % 2000 == 0 or index == total_files:
                print(f"[phase4] fingerprinted {index}/{total_files}")

    file_rows.sort(key=lambda row: str(row["relative_path"]))
    manifest_fields = list(file_rows[0].keys()) if file_rows else []
    write_csv(output_dir / "dataset_manifest.csv", file_rows, manifest_fields)

    images = [row for row in file_rows if row["file_kind"] == "inspection_image"]

    inventory: list[dict[str, object]] = []
    for spec in DATASETS:
        rows = [row for row in file_rows if row["dataset_name"] == spec.name]
        inventory.append({
            "dataset": spec.name,
            "relative_root": spec.relative_root,
            "exists": existence_by_dataset[spec.name],
            "source": spec.source,
            "source_url": spec.source_url,
            "licence": spec.licence,
            "provenance_status": spec.provenance_status,
            "purpose": spec.purpose,
            "total_files": len(rows),
            "inspection_images": sum(row["file_kind"] == "inspection_image" for row in rows),
            "ground_truth_masks": sum(row["file_kind"] == "ground_truth_mask" for row in rows),
            "annotation_labels": sum(row["file_kind"] == "annotation_label" for row in rows),
            "configurations": sum(row["file_kind"] == "configuration" for row in rows),
            "auxiliary_numpy": sum(row["file_kind"] == "auxiliary_numpy" for row in rows),
            "caches": sum(row["file_kind"] == "cache" for row in rows),
            "metadata_files": sum(row["file_kind"] == "metadata" for row in rows),
            "other_files": sum(row["file_kind"] == "other" for row in rows),
            "unreadable_images": sum(bool(row["image_error"]) for row in rows if row["file_kind"] == "inspection_image"),
            "root_digest": root_digest(rows, ("relative_path", "sha256")),
        })
    write_csv(output_dir / "dataset_inventory.csv", inventory, list(inventory[0].keys()))

    print("[phase4] analysing exact duplicates, near-duplicates, filenames, and splits")
    findings = exact_overlap_findings(images)
    phash_rows, phash_stats = perceptual_findings(images)
    findings.extend(phash_rows)
    findings.sort(key=lambda row: (str(row["severity"]), str(row["finding_type"]), str(row["sample_paths"])))
    finding_fields = (
        list(findings[0].keys())
        if findings
        else ["finding_type", "leakage_category", "severity", "fingerprint", "members", "datasets", "splits", "roles", "interpretation", "sample_paths"]
    )
    write_csv(output_dir / "leakage_findings.csv", findings, finding_fields)

    fn_checks = filename_and_format_checks(images)
    split_checks = split_structure_checks(file_rows)

    print("[phase4] parsing class distribution and auditing PatchCore leakage")
    distributions = class_distribution(yolo_names_by_dataset)
    dist_fields = (
        list(distributions[0].keys())
        if distributions
        else ["dataset", "split", "class_id", "class_name", "images_with_class", "boxes", "malformed_label_lines_in_split"]
    )
    write_csv(output_dir / "class_distribution.csv", distributions, dist_fields)

    patchcore_audit = audit_patchcore_leakage()
    (output_dir / "patchcore_leakage_audit.json").write_text(
        json.dumps(patchcore_audit, indent=2), encoding="utf-8"
    )

    print("[phase4] hashing model artifacts and configurations")
    model_rows, config_rows, yolo_consistency = model_manifest()
    write_csv(
        output_dir / "model_configurations.csv",
        config_rows,
        list(config_rows[0].keys()) if config_rows else ["kind", "relative_path", "extension", "bytes", "sha256"],
    )

    generated_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    model_manifest_doc = {
        "schema_version": "phase4.model-manifest.v2",
        "generated_at": generated_at,
        "audit_directory": audit_rel_dir,
        "deserialization_policy": "SAFE_FILESYSTEM_AND_TEXT_METADATA_ONLY (no pickle/torch checkpoint loading)",
        "model_artifact_count": len(model_rows),
        "configuration_count": len(config_rows),
        "model_root_digest": root_digest(model_rows, ("relative_path", "sha256")),
        "configuration_root_digest": root_digest(config_rows, ("relative_path", "sha256")),
        "yolo_model_consistency": yolo_consistency,
        "models": model_rows,
        "configurations": config_rows,
    }
    (output_dir / "model_manifest.json").write_text(json.dumps(model_manifest_doc, indent=2), encoding="utf-8")

    write_dataset_inventory_md(output_dir / "dataset_inventory.md", generated_at, inventory, file_rows, split_checks)
    write_leakage_audit_md(
        output_dir / "leakage_audit_report.md",
        generated_at,
        audit_rel_dir,
        inventory,
        findings,
        phash_stats,
        fn_checks,
        split_checks,
        patchcore_audit,
        yolo_consistency,
    )
    write_provenance_report_md(output_dir / "provenance_report.md", generated_at, file_rows)
    write_phase4_summary_md(
        output_dir / "phase4_summary.md",
        generated_at,
        audit_rel_dir,
        inventory,
        file_rows,
        model_rows,
        findings,
        phash_stats,
        fn_checks,
        patchcore_audit,
        yolo_consistency,
    )

    print(f"[phase4] complete: {output_dir}")
    print(f"[phase4] images={len(images)} non_images={len(file_rows) - len(images)} findings={len(findings)} models={len(model_rows)} configs={len(config_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
