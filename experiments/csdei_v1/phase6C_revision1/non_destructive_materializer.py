"""Non-destructive manifest-driven dataset materializer (real copies only).

Guarantees:
- Reads exclusively approved Phase 6A Revision 1 manifests after SHA-256 verification.
- Uses ONLY real byte copies (shutil.copyfile + mtime metadata); NEVER creates hardlinks,
  symlinks, or Windows NTFS junctions (actively asserts st_nlink==1, different inodes, and
  absence of reparse points / symlinks).
- Verifies destination SHA-256 == manifest SHA-256 and rechecks source SHA-256 after copy.
- Preserves empty and missing normal label semantics (no synthetic empty files created).
- Enforces strict test isolation: training materializers refuse any test split items and
  never place test paths inside data.yaml or cal_val directories.
- Refuses to overwrite existing destination directories.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.registry.canonical_registry import RegistryIntegrityError, sha256_file

REV1_6A_DIR = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6A_revision1"
DEFAULT_MVTEC73_YAML = PROJECT_ROOT / "datasets_yolo" / "data.yaml"


class MaterializationError(RuntimeError):
    """Raised on link detection, hash mismatch, overwrite attempt, or test leakage."""


def _assert_not_link_or_junction(path: Path) -> None:
    """Reject symlinks, NTFS reparse points / junctions, and multi-hardlink files."""
    if path.is_symlink():
        raise MaterializationError(f"Symlink detected and prohibited: {path}")
    st = os.lstat(path)
    file_attrs = getattr(st, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    if file_attrs & reparse_flag:
        raise MaterializationError(f"NTFS reparse point / junction detected and prohibited: {path}")


def _real_copy_and_verify(src: Path, dst: Path, expected_sha256: str | None = None) -> tuple[str, str]:
    """Perform a true independent file copy and verify SHA-256 before and after."""
    if not src.is_file():
        raise FileNotFoundError(f"Source file missing during materialization: {src}")
    _assert_not_link_or_junction(src)

    src_sha_before = sha256_file(src)
    if expected_sha256 is not None and src_sha_before != expected_sha256:
        raise MaterializationError(
            f"Source SHA-256 mismatch before copy for {src}: expected={expected_sha256}, actual={src_sha_before}"
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing destination file: {dst}")

    with src.open("rb") as fsrc, dst.open("wb") as fdst:
        shutil.copyfileobj(fsrc, fdst, length=1024 * 1024)
    shutil.copystat(src, dst)

    _assert_not_link_or_junction(dst)
    src_stat = os.lstat(src)
    dst_stat = os.lstat(dst)
    if dst_stat.st_nlink != 1:
        raise MaterializationError(f"Hardlink detected (st_nlink={dst_stat.st_nlink} != 1): {dst}")
    if src_stat.st_ino != 0 and dst_stat.st_ino != 0 and src_stat.st_ino == dst_stat.st_ino:
        raise MaterializationError(f"Destination shares inode with source (hardlink prohibited): {dst}")

    dst_sha = sha256_file(dst)
    src_sha_after = sha256_file(src)
    if src_sha_after != src_sha_before:
        raise MaterializationError(f"Source SHA-256 changed during copy for {src}!")
    if dst_sha != src_sha_before:
        raise MaterializationError(f"Copied file SHA-256 mismatch at {dst}: {dst_sha} != {src_sha_before}")
    return src_sha_after, dst_sha


def _build_label_lookup(project_root: Path, rev1_6a_dir: Path) -> dict[str, dict[str, str]]:
    sem_path = rev1_6a_dir / "yolo_label_semantics_audit.csv"
    with sem_path.open(encoding="utf-8") as f:
        return {row["relative_path"]: row for row in csv.DictReader(f)}


def _load_verified_manifest(manifest_path: Path, expected_manifest_sha256: str) -> list[dict[str, str]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    actual = sha256_file(manifest_path)
    if actual != expected_manifest_sha256:
        raise RegistryIntegrityError(
            f"Manifest SHA-256 mismatch for {manifest_path}: expected={expected_manifest_sha256}, actual={actual}"
        )
    with manifest_path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def materialize_yolo_protocol_b(
    *,
    dest_root: Path,
    manifest_path: Path,
    expected_manifest_sha256: str,
    class_mapping_yaml: Path = DEFAULT_MVTEC73_YAML,
    expected_class_mapping_sha256: str | None = None,
    project_root: Path = PROJECT_ROOT,
    rev1_6a_dir: Path = REV1_6A_DIR,
    rows_limit: int | None = None,
) -> dict[str, Any]:
    """Materialize Protocol B train & cal_val ONLY (test is strictly excluded)."""
    if dest_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing materialized workspace: {dest_root}")

    if expected_class_mapping_sha256 and sha256_file(class_mapping_yaml) != expected_class_mapping_sha256:
        raise RegistryIntegrityError("datasets_yolo/data.yaml SHA-256 mismatch before materialization.")

    base_yaml = yaml.safe_load(class_mapping_yaml.read_text(encoding="utf-8"))
    names = base_yaml["names"]
    if len(names) != 73:
        raise MaterializationError(f"Expected 73 YOLO classes in {class_mapping_yaml}, found {len(names)}.")

    rows = _load_verified_manifest(manifest_path, expected_manifest_sha256)
    label_lookup = _build_label_lookup(project_root, rev1_6a_dir)

    allowed_rows = [r for r in rows if r["csdei_v1_split"] in {"train", "cal_val"}]
    if rows_limit is not None:
        # Balanced slice preserving both train/cal_val and good/anom when smoke-testing
        train_slice = [r for r in allowed_rows if r["csdei_v1_split"] == "train"][: max(1, rows_limit // 2)]
        val_slice = [r for r in allowed_rows if r["csdei_v1_split"] == "cal_val"][: max(1, rows_limit - len(train_slice))]
        allowed_rows = train_slice + val_slice

    dest_root.mkdir(parents=True, exist_ok=False)
    for split_folder in ("train", "cal_val"):
        (dest_root / "images" / split_folder).mkdir(parents=True, exist_ok=True)
        (dest_root / "labels" / split_folder).mkdir(parents=True, exist_ok=True)

    ledger_rows: list[dict[str, str]] = []
    counts = {
        "train_images": 0,
        "cal_val_images": 0,
        "test_excluded_rows": sum(1 for r in rows if r["csdei_v1_split"] == "test"),
        "labels_non_empty": 0,
        "labels_empty_preserved": 0,
        "labels_missing_preserved": 0,
    }

    for r in allowed_rows:
        if r["csdei_v1_split"] == "test" or r["eligible_final_eval"] == "True":
            raise MaterializationError(f"Test split leaked into training materialization row: {r['relative_path']}")
        split_name = r["csdei_v1_split"]
        rel_img = r["relative_path"]
        src_img = project_root / rel_img
        stem = f"{r['category']}__{r['defect_class']}__{src_img.stem}"
        dst_img = dest_root / "images" / split_name / f"{stem}{src_img.suffix}"

        src_sha, dst_sha = _real_copy_and_verify(src_img, dst_img, expected_sha256=r["sha256"])
        if split_name == "train":
            counts["train_images"] += 1
        else:
            counts["cal_val_images"] += 1

        lbl_meta = label_lookup.get(rel_img, {})
        lbl_state = lbl_meta.get("label_file_state", "LABEL_DOES_NOT_EXIST")
        lbl_rel = lbl_meta.get("label_source_checked", "")
        lbl_dst_str = ""
        lbl_sha = ""
        if lbl_state == "LABEL_DOES_NOT_EXIST":
            counts["labels_missing_preserved"] += 1
        else:
            src_lbl = project_root / lbl_rel
            dst_lbl = dest_root / "labels" / split_name / f"{stem}.txt"
            _, lbl_sha = _real_copy_and_verify(src_lbl, dst_lbl)
            lbl_dst_str = dst_lbl.as_posix()
            if lbl_state == "LABEL_EXISTS_NON_EMPTY":
                counts["labels_non_empty"] += 1
            else:
                counts["labels_empty_preserved"] += 1

        ledger_rows.append(
            {
                "split": split_name,
                "category": r["category"],
                "defect_class": r["defect_class"],
                "src_image_path": rel_img,
                "dst_image_path": dst_img.as_posix(),
                "image_sha256": dst_sha,
                "label_state": lbl_state,
                "src_label_path": lbl_rel,
                "dst_label_path": lbl_dst_str,
                "label_sha256": lbl_sha,
            }
        )

    # Note: 'test' key intentionally OMITTED so training scripts cannot see test paths
    data_yaml_doc = {
        "path": str(dest_root.resolve()),
        "train": "images/train",
        "val": "images/cal_val",
        "nc": 73,
        "names": names,
    }
    data_yaml_path = dest_root / "data.yaml"
    data_yaml_path.write_text(yaml.safe_dump(data_yaml_doc, sort_keys=False), encoding="utf-8")

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "protocol": "CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
        "manifest_path": str(manifest_path),
        "manifest_sha256": expected_manifest_sha256,
        "data_yaml_path": str(data_yaml_path),
        "data_yaml_sha256": sha256_file(data_yaml_path),
        "real_copies_only": True,
        "hardlinks_used": False,
        "symlinks_used": False,
        "junctions_used": False,
        "test_excluded_from_workspace": True,
        "counts": counts,
    }
    (dest_root / "materialization_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if ledger_rows:
        with (dest_root / "file_copy_ledger.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ledger_rows[0].keys()))
            w.writeheader()
            w.writerows(ledger_rows)
    return summary


def materialize_patchcore_train_cal(
    *,
    protocol_id: str,
    dest_root: Path,
    manifest_path: Path,
    expected_manifest_sha256: str,
    project_root: Path = PROJECT_ROOT,
    categories: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Materialize ONLY PatchCore normal train (and A2 cal_val) using real copies; zero test files."""
    if dest_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing PatchCore workspace: {dest_root}")
    if protocol_id not in {"PROTOCOL_A1_STANDARD_MVTEC_REFERENCE", "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE"}:
        raise MaterializationError(f"Unsupported PatchCore materialization protocol: {protocol_id}")

    rows = _load_verified_manifest(manifest_path, expected_manifest_sha256)
    dest_root.mkdir(parents=True, exist_ok=False)

    ledger_rows: list[dict[str, str]] = []
    counts = {"train_normal": 0, "cal_normal": 0, "test_excluded": 0}

    for r in rows:
        cat = r["category"]
        if categories and cat not in categories:
            continue
        is_train = r["eligible_patchcore_normal_train"] == "True"
        is_cal = r["eligible_patchcore_cal_val"] == "True"
        is_test = r["eligible_final_eval"] == "True" or "test" in str(r.get("partition_role", ""))

        if is_test:
            counts["test_excluded"] += 1
            if is_train or is_cal:
                raise MaterializationError(f"Contaminated manifest row marked both test and train/cal: {r['relative_path']}")
            continue

        if is_train:
            src = project_root / r["relative_path"]
            dst = dest_root / cat / "train" / "good" / f"{r['source_image_id']}_{src.name}"
            _, dst_sha = _real_copy_and_verify(src, dst, expected_sha256=r["sha256"])
            counts["train_normal"] += 1
            ledger_rows.append(
                {
                    "role": "train_normal",
                    "category": cat,
                    "src_path": r["relative_path"],
                    "dst_path": dst.as_posix(),
                    "sha256": dst_sha,
                }
            )
        elif is_cal:
            if protocol_id != "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE":
                raise MaterializationError("Calibration rows unexpected under Protocol A1.")
            src = project_root / r["relative_path"]
            dst = dest_root / cat / "cal_val" / "good" / f"{r['source_image_id']}_{src.name}"
            _, dst_sha = _real_copy_and_verify(src, dst, expected_sha256=r["sha256"])
            counts["cal_normal"] += 1
            ledger_rows.append(
                {
                    "role": "cal_normal",
                    "category": cat,
                    "src_path": r["relative_path"],
                    "dst_path": dst.as_posix(),
                    "sha256": dst_sha,
                }
            )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "protocol": protocol_id,
        "manifest_path": str(manifest_path),
        "manifest_sha256": expected_manifest_sha256,
        "real_copies_only": True,
        "test_excluded_from_workspace": True,
        "counts": counts,
    }
    (dest_root / "materialization_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if ledger_rows:
        with (dest_root / "file_copy_ledger.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ledger_rows[0].keys()))
            w.writeheader()
            w.writerows(ledger_rows)
    return summary


def materialize_sealed_test_staging(
    *,
    protocol_id: str,
    dest_root: Path,
    manifest_path: Path,
    expected_manifest_sha256: str,
    gate_invocation_id: str,
    class_mapping_yaml: Path = DEFAULT_MVTEC73_YAML,
    project_root: Path = PROJECT_ROOT,
    rev1_6a_dir: Path = REV1_6A_DIR,
) -> dict[str, Any]:
    """Materialize final test split ONLY inside an authorized sealed-gate test evaluation session."""
    if not gate_invocation_id or not gate_invocation_id.strip():
        raise MaterializationError("Refusing to materialize final test split without an open SealedTestEvaluationGate invocation_id.")
    if dest_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing test staging dir: {dest_root}")

    rows = _load_verified_manifest(manifest_path, expected_manifest_sha256)
    test_rows = [r for r in rows if r["eligible_final_eval"] == "True"]
    dest_root.mkdir(parents=True, exist_ok=False)

    copied = 0
    if protocol_id == "CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY":
        base_yaml = yaml.safe_load(class_mapping_yaml.read_text(encoding="utf-8"))
        label_lookup = _build_label_lookup(project_root, rev1_6a_dir)
        (dest_root / "images" / "test").mkdir(parents=True, exist_ok=True)
        (dest_root / "labels" / "test").mkdir(parents=True, exist_ok=True)
        for r in test_rows:
            src_img = project_root / r["relative_path"]
            stem = f"{r['category']}__{r['defect_class']}__{src_img.stem}"
            dst_img = dest_root / "images" / "test" / f"{stem}{src_img.suffix}"
            _real_copy_and_verify(src_img, dst_img, expected_sha256=r["sha256"])
            copied += 1
            lbl_meta = label_lookup.get(r["relative_path"], {})
            if lbl_meta.get("label_file_state") != "LABEL_DOES_NOT_EXIST" and lbl_meta.get("label_source_checked"):
                _real_copy_and_verify(
                    project_root / lbl_meta["label_source_checked"],
                    dest_root / "labels" / "test" / f"{stem}.txt",
                )
        test_yaml = {
            "path": str(dest_root.resolve()),
            "train": "images/test",
            "val": "images/test",
            "test": "images/test",
            "nc": 73,
            "names": base_yaml["names"],
        }
        (dest_root / "test_data.yaml").write_text(yaml.safe_dump(test_yaml, sort_keys=False), encoding="utf-8")
    else:
        for r in test_rows:
            cat = r["category"]
            defect = r["defect_class"]
            src_img = project_root / r["relative_path"]
            dst_img = dest_root / cat / "test" / defect / f"{r['source_image_id']}_{src_img.name}"
            _real_copy_and_verify(src_img, dst_img, expected_sha256=r["sha256"])
            copied += 1

    return {
        "gate_invocation_id": gate_invocation_id,
        "protocol": protocol_id,
        "test_images_copied": copied,
        "real_copies_only": True,
    }
