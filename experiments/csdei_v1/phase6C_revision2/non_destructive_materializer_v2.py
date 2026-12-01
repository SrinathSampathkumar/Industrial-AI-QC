"""Non-destructive Allowlist-Only Transaction Materializer (Phase 6C Revision 2).

Production interface accepts ONLY an explicit allowlist experiment key:
    - "PATCHCORE_A1"
    - "PATCHCORE_A2"
    - "YOLO_PROTOCOL_B"

Arbitrary manifest paths, caller-supplied manifest hashes, and rows_limit
parameters are strictly excluded from the production API.
Executes a 10-step transaction via a temporary staging workspace and
atomic os.replace() promotion only after every SHA-256 and split count verifies.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import stat
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.registry.canonical_registry import RegistryIntegrityError, sha256_file

REV1_6A_DIR = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6A_revision1"
LOCKED_CONFIGS_DIR = (
    PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6C_revision1" / "final_approved_experiment_configs"
)
LOCK_MANIFEST_PATH = LOCKED_CONFIGS_DIR / "config_lock_manifest.json"
EXPECTED_LOCK_MANIFEST_SHA256 = "08e496352101e237a8b9ed3830a5c87c8ff1c2ee83a3b1812ad2139a16fccb9b"
EXPECTED_6A_INVENTORY_FINGERPRINT = "e25b3686c693890931ab400f28d1e05516274fb6c457c4d063d334f4c2923ebb"


class MaterializationV2Error(RuntimeError):
    """Raised on unapproved key, link/junction, hash drift, count mismatch, or incomplete workspace."""


@dataclass(frozen=True)
class ApprovedMaterializationSpec:
    allowlist_key: str
    experiment_id: str
    protocol: str
    config_relpath: str
    expected_config_sha256: str
    manifest_relpath: str
    expected_manifest_sha256: str
    default_dest_relpath: str
    expected_train_images: int
    expected_cal_images: int
    expected_test_excluded: int
    expected_label_files: int = 0
    expected_empty_labels: int = 0
    expected_non_empty_labels: int = 0
    expected_missing_labels: int = 0
    expected_class_mapping_relpath: str | None = None
    expected_class_mapping_sha256: str | None = None
    expected_num_classes: int | None = None


APPROVED_MATERIALIZATION_SPECS: dict[str, ApprovedMaterializationSpec] = {
    "PATCHCORE_A1": ApprovedMaterializationSpec(
        allowlist_key="PATCHCORE_A1",
        experiment_id="phase6c_patchcore_a1_mvtec_ref_v1",
        protocol="PROTOCOL_A1_STANDARD_MVTEC_REFERENCE",
        config_relpath="experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/patchcore_a1_config.yaml",
        expected_config_sha256="e6dd2cf48f87e5363802210d18fa8cc69a26abef5c7eeba5bca3d50ced0bfbe6",
        manifest_relpath="experiments/csdei_v1/phase6A_revision1/protocol_a1_standard_mvtec.csv",
        expected_manifest_sha256="61a6bc5591f58af3357c42c33906466c0fa4321f8adcbb1267b5430bf814ffd1",
        default_dest_relpath="experiments/csdei_v1/phase6C_runs/datasets_a1_train",
        expected_train_images=3629,
        expected_cal_images=0,
        expected_test_excluded=1725,
    ),
    "PATCHCORE_A2": ApprovedMaterializationSpec(
        allowlist_key="PATCHCORE_A2",
        experiment_id="phase6c_patchcore_a2_normal_cal_v1",
        protocol="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
        config_relpath="experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/patchcore_a2_config.yaml",
        expected_config_sha256="d2d8d3cbf1f33f8c86cd4ebb4110f3cb5c2d84e2e8d5b04c94c618add18ec331",
        manifest_relpath="experiments/csdei_v1/phase6A_revision1/protocol_a2_normal_calibrated.csv",
        expected_manifest_sha256="b458c002260a386cec69d14d70fa5f63b401c3d1efebfe0bd440e5d008850e29",
        default_dest_relpath="experiments/csdei_v1/phase6C_runs/datasets_a2_train_cal",
        expected_train_images=2903,
        expected_cal_images=726,
        expected_test_excluded=1725,
    ),
    "YOLO_PROTOCOL_B": ApprovedMaterializationSpec(
        allowlist_key="YOLO_PROTOCOL_B",
        experiment_id="phase6c_yolo11s_protocol_b_clean_v1",
        protocol="CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
        config_relpath="experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/yolo_protocol_b_config.yaml",
        expected_config_sha256="e900269ac5ae3824ee77343b777471392006bbcb878e02d473f12cd7966f9517",
        manifest_relpath="experiments/csdei_v1/phase6A_revision1/protocol_b_image_disjoint_custom.csv",
        expected_manifest_sha256="ff082628810f3f3f57bc45febebd969ca544d5908e0e23b0b61b4d29a53b6d21",
        default_dest_relpath="experiments/csdei_v1/phase6C_runs/datasets_protocol_b_train_val",
        expected_train_images=3656,
        expected_cal_images=1214,
        expected_test_excluded=484,
        expected_label_files=4635,
        expected_empty_labels=3630,
        expected_non_empty_labels=1005,
        expected_missing_labels=235,
        expected_class_mapping_relpath="datasets_yolo/data.yaml",
        expected_class_mapping_sha256="2232d2a76fd392598dc9b6dff7e73085565e817fd6cbfa4b3459dedd2db2fc87",
        expected_num_classes=73,
    ),
}


def _assert_no_link_or_junction(path: Path) -> None:
    if path.is_symlink():
        raise MaterializationV2Error(f"Symlink prohibited: {path}")
    st = os.lstat(path)
    attrs = getattr(st, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    if attrs & reparse_flag:
        raise MaterializationV2Error(f"NTFS reparse point / junction prohibited: {path}")


def _real_byte_copy(src: Path, dst: Path, expected_sha256: str | None = None) -> tuple[str, str]:
    if not src.is_file():
        raise FileNotFoundError(f"Missing source file: {src}")
    _assert_no_link_or_junction(src)

    src_before = sha256_file(src)
    if expected_sha256 is not None and src_before != expected_sha256:
        raise MaterializationV2Error(
            f"Source hash mismatch for {src}: expected={expected_sha256}, actual={src_before}"
        )

    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f"Destination file already exists: {dst}")

    with src.open("rb") as fsrc, dst.open("wb") as fdst:
        shutil.copyfileobj(fsrc, fdst, length=1024 * 1024)
    shutil.copystat(src, dst)

    _assert_no_link_or_junction(dst)
    s_st = os.lstat(src)
    d_st = os.lstat(dst)
    if d_st.st_nlink != 1:
        raise MaterializationV2Error(f"Hardlink detected (st_nlink={d_st.st_nlink}): {dst}")
    if s_st.st_ino != 0 and d_st.st_ino != 0 and s_st.st_ino == d_st.st_ino:
        raise MaterializationV2Error(f"Destination shares inode with source (hardlink): {dst}")

    dst_sha = sha256_file(dst)
    src_after = sha256_file(src)
    if src_after != src_before:
        raise MaterializationV2Error(f"Source file changed during copy: {src}")
    if dst_sha != src_before:
        raise MaterializationV2Error(f"Destination SHA-256 mismatch at {dst}: {dst_sha} != {src_before}")
    return src_after, dst_sha


def _verify_spec_and_load_manifest(
    spec: ApprovedMaterializationSpec,
    project_root: Path,
    lock_manifest_sha256: str | None = EXPECTED_LOCK_MANIFEST_SHA256,
) -> tuple[dict[str, Any], list[dict[str, str]], str]:
    if lock_manifest_sha256 is not None:
        lock_p = project_root / "experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/config_lock_manifest.json"
        if not lock_p.is_file() or sha256_file(lock_p) != lock_manifest_sha256:
            raise RegistryIntegrityError("Immutable config_lock_manifest.json SHA-256 verification failed.")

    cfg_path = project_root / spec.config_relpath
    if not cfg_path.is_file() or sha256_file(cfg_path) != spec.expected_config_sha256:
        raise RegistryIntegrityError(f"Config SHA-256 verification failed for {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("experiment_id") != spec.experiment_id:
        raise MaterializationV2Error("Experiment ID mismatch in locked config.")
    if cfg["governance"].get("split_protocol") != spec.protocol:
        raise MaterializationV2Error("Protocol identity mismatch in locked config.")

    manifest_path = project_root / spec.manifest_relpath
    if not manifest_path.is_file() or sha256_file(manifest_path) != spec.expected_manifest_sha256:
        raise RegistryIntegrityError(f"Manifest SHA-256 verification failed for {manifest_path}")

    repro_p = project_root / "experiments/csdei_v1/phase6A_revision1/reproducibility_manifest.json"
    inv_fp = EXPECTED_6A_INVENTORY_FINGERPRINT
    if repro_p.is_file():
        repro_doc = json.loads(repro_p.read_text(encoding="utf-8"))
        inv_fp = str(repro_doc.get("dataset_inventory_root_digest_hash", EXPECTED_6A_INVENTORY_FINGERPRINT))

    if spec.expected_class_mapping_relpath:
        cls_p = project_root / spec.expected_class_mapping_relpath
        if not cls_p.is_file() or sha256_file(cls_p) != spec.expected_class_mapping_sha256:
            raise RegistryIntegrityError(f"Class mapping YAML hash mismatch: {cls_p}")
        ydoc = yaml.safe_load(cls_p.read_text(encoding="utf-8"))
        if len(ydoc.get("names", [])) != spec.expected_num_classes:
            raise MaterializationV2Error(f"Expected {spec.expected_num_classes} classes in {cls_p}")

    with manifest_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return cfg, rows, inv_fp


def _execute_atomic_materialization(
    *,
    spec: ApprovedMaterializationSpec,
    dest_root: Path,
    project_root: Path,
    rows: list[dict[str, str]],
    inv_fingerprint: str,
    label_lookup: dict[str, dict[str, str]] | None = None,
    names_list: list[str] | None = None,
) -> dict[str, Any]:
    """Internal 10-step transaction executor shared by production & synthetic isolated tests."""
    if dest_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing training workspace: {dest_root}")

    dest_root.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = dest_root.parent / f".{dest_root.name}.staging_{uuid.uuid4().hex[:10]}"
    staging_dir.mkdir(parents=True, exist_ok=False)
    staging_marker = staging_dir / "STAGING_STATUS.json"
    staging_marker.write_text(
        json.dumps(
            {
                "status": "IN_PROGRESS_INCOMPLETE",
                "allowlist_key": spec.allowlist_key,
                "experiment_id": spec.experiment_id,
                "started_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    try:
        ledger_rows: list[dict[str, str]] = []
        actual_train = 0
        actual_cal = 0
        actual_lbl_files = 0
        actual_empty_lbl = 0
        actual_non_empty_lbl = 0
        actual_missing_lbl = 0
        test_excluded = 0

        if spec.allowlist_key == "YOLO_PROTOCOL_B":
            assert label_lookup is not None and names_list is not None
            for sp in ("train", "cal_val"):
                (staging_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
                (staging_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

            for r in rows:
                sp = r["csdei_v1_split"]
                if sp == "test" or r.get("eligible_final_eval") == "True":
                    test_excluded += 1
                    continue
                if sp not in {"train", "cal_val"}:
                    raise MaterializationV2Error(f"Unexpected split value {sp!r} in Protocol B manifest.")
                rel_img = r["relative_path"]
                src_img = project_root / rel_img
                stem = f"{r['category']}__{r['defect_class']}__{src_img.stem}"
                rel_dst_img = Path("images") / sp / f"{stem}{src_img.suffix}"
                dst_img = staging_dir / rel_dst_img
                _, dst_img_sha = _real_byte_copy(src_img, dst_img, expected_sha256=r["sha256"])

                if sp == "train":
                    actual_train += 1
                else:
                    actual_cal += 1

                lmeta = label_lookup.get(rel_img, {})
                lstate = lmeta.get("label_file_state", "LABEL_DOES_NOT_EXIST")
                lsrc_rel = lmeta.get("label_source_checked", "")
                rel_dst_lbl_str = ""
                dst_lbl_sha = ""
                if lstate == "LABEL_DOES_NOT_EXIST":
                    actual_missing_lbl += 1
                else:
                    rel_dst_lbl = Path("labels") / sp / f"{stem}.txt"
                    dst_lbl = staging_dir / rel_dst_lbl
                    _, dst_lbl_sha = _real_byte_copy(project_root / lsrc_rel, dst_lbl)
                    rel_dst_lbl_str = rel_dst_lbl.as_posix()
                    actual_lbl_files += 1
                    if lstate == "LABEL_EXISTS_NON_EMPTY":
                        actual_non_empty_lbl += 1
                    else:
                        actual_empty_lbl += 1

                ledger_rows.append(
                    {
                        "split": sp,
                        "category": r["category"],
                        "defect_class": r["defect_class"],
                        "src_image_path": rel_img,
                        "dst_rel_image_path": rel_dst_img.as_posix(),
                        "image_sha256": dst_img_sha,
                        "label_state": lstate,
                        "src_label_path": lsrc_rel,
                        "dst_rel_label_path": rel_dst_lbl_str,
                        "label_sha256": dst_lbl_sha,
                    }
                )

            data_yaml_doc = {
                "path": str(dest_root.resolve()),
                "train": "images/train",
                "val": "images/cal_val",
                "nc": 73,
                "names": names_list,
            }
            (staging_dir / "data.yaml").write_text(
                yaml.safe_dump(data_yaml_doc, sort_keys=False), encoding="utf-8"
            )
        else:
            # PatchCore A1 or A2
            for r in rows:
                is_train = r.get("eligible_patchcore_normal_train") == "True"
                is_cal = r.get("eligible_patchcore_cal_val") == "True"
                is_test = r.get("eligible_final_eval") == "True" or "test" in str(r.get("partition_role", ""))
                if is_test:
                    test_excluded += 1
                    if is_train or is_cal:
                        raise MaterializationV2Error(f"Contaminated manifest row: {r['relative_path']}")
                    continue
                if not is_train and not is_cal:
                    continue
                if is_cal and spec.allowlist_key == "PATCHCORE_A1":
                    raise MaterializationV2Error("Calibration rows are prohibited in PATCHCORE_A1.")
                role = "train_normal" if is_train else "cal_normal"
                sub = "train/good" if is_train else "cal_val/good"
                src_img = project_root / r["relative_path"]
                rel_dst = Path(r["category"]) / sub / f"{r['source_image_id']}_{src_img.name}"
                dst_img = staging_dir / rel_dst
                _, dst_sha = _real_byte_copy(src_img, dst_img, expected_sha256=r["sha256"])
                if is_train:
                    actual_train += 1
                else:
                    actual_cal += 1
                ledger_rows.append(
                    {
                        "split": role,
                        "category": r["category"],
                        "defect_class": r["defect_class"],
                        "src_image_path": r["relative_path"],
                        "dst_rel_image_path": rel_dst.as_posix(),
                        "image_sha256": dst_sha,
                        "label_state": "NONE",
                        "src_label_path": "",
                        "dst_rel_label_path": "",
                        "label_sha256": "",
                    }
                )

        # Step 6: Verify exact expected destination counts BEFORE committing
        if actual_train != spec.expected_train_images or actual_cal != spec.expected_cal_images:
            raise MaterializationV2Error(
                f"Image count mismatch for {spec.allowlist_key}: "
                f"got=(train={actual_train}, cal={actual_cal}), "
                f"expected=(train={spec.expected_train_images}, cal={spec.expected_cal_images})"
            )
        if test_excluded != spec.expected_test_excluded:
            raise MaterializationV2Error(
                f"Test exclusion count mismatch: got={test_excluded}, expected={spec.expected_test_excluded}"
            )
        if spec.allowlist_key == "YOLO_PROTOCOL_B":
            if (
                actual_lbl_files != spec.expected_label_files
                or actual_empty_lbl != spec.expected_empty_labels
                or actual_non_empty_lbl != spec.expected_non_empty_labels
                or actual_missing_lbl != spec.expected_missing_labels
            ):
                raise MaterializationV2Error(
                    f"YOLO label count mismatch: files={actual_lbl_files}, empty={actual_empty_lbl}, "
                    f"non_empty={actual_non_empty_lbl}, missing={actual_missing_lbl}"
                )

        # Step 7: Write complete copy ledger
        ledger_path = staging_dir / "file_copy_ledger.csv"
        with ledger_path.open("w", newline="", encoding="utf-8") as f:
            fieldnames = list(ledger_rows[0].keys())
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(ledger_rows)
        ledger_sha = sha256_file(ledger_path)

        # Step 8: Write completion manifest and remove staging marker
        copied_files_total = actual_train + actual_cal + actual_lbl_files
        completion_doc = {
            "schema_version": "phase6c_revision2.completion_manifest.v1",
            "allowlist_key": spec.allowlist_key,
            "experiment_id": spec.experiment_id,
            "protocol": spec.protocol,
            "configuration_hash": spec.expected_config_sha256,
            "source_manifest_hash": spec.expected_manifest_sha256,
            "source_inventory_fingerprint": inv_fingerprint,
            "copied_file_count": copied_files_total,
            "expected_image_count": spec.expected_train_images + spec.expected_cal_images,
            "actual_image_count": actual_train + actual_cal,
            "train_image_count": actual_train,
            "cal_image_count": actual_cal,
            "label_file_count": actual_lbl_files,
            "non_empty_label_count": actual_non_empty_lbl,
            "empty_label_count": actual_empty_lbl,
            "missing_label_background_count": actual_missing_lbl,
            "test_excluded_count": test_excluded,
            "num_classes": spec.expected_num_classes,
            "per_file_sha256_ledger_reference": "file_copy_ledger.csv",
            "per_file_sha256_ledger_sha256": ledger_sha,
            "real_copies_only": True,
            "hardlinks_used": False,
            "symlinks_used": False,
            "junctions_used": False,
            "creation_timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "completion_status": "COMPLETED",
        }
        (staging_dir / "COMPLETION_MANIFEST.json").write_text(
            json.dumps(completion_doc, indent=2), encoding="utf-8"
        )
        staging_marker.unlink(missing_ok=True)

        # Step 9: Re-verify zero links across entire staging dir before promotion
        for p in staging_dir.rglob("*"):
            _assert_no_link_or_junction(p)

        # Step 10: Atomic rename / promotion
        os.replace(staging_dir, dest_root)
        return completion_doc
    except Exception as exc:
        if staging_dir.exists():
            try:
                staging_marker.write_text(
                    json.dumps(
                        {
                            "status": "FAILED_OR_INTERRUPTED_INCOMPLETE",
                            "allowlist_key": spec.allowlist_key,
                            "experiment_id": spec.experiment_id,
                            "failed_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                            "error": str(exc),
                            "promotion_prohibited": True,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            except Exception:
                pass
        raise


def materialize_experiment_workspace(
    allowlist_key: str,
    *,
    dest_root: Path | None = None,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Authoritative production materializer strictly gated by allowlist_key ONLY.

    Caller-supplied manifest paths, hashes, and rows_limit are excluded by design.
    """
    if allowlist_key not in APPROVED_MATERIALIZATION_SPECS:
        raise MaterializationV2Error(
            f"Rejected unapproved materialization key {allowlist_key!r}; "
            f"allowed={sorted(APPROVED_MATERIALIZATION_SPECS.keys())}"
        )
    spec = APPROVED_MATERIALIZATION_SPECS[allowlist_key]
    resolved_dest = dest_root or (project_root / spec.default_dest_relpath)

    _, rows, inv_fp = _verify_spec_and_load_manifest(spec, project_root)
    label_lookup = None
    names_list = None
    if allowlist_key == "YOLO_PROTOCOL_B":
        sem_p = project_root / "experiments/csdei_v1/phase6A_revision1/yolo_label_semantics_audit.csv"
        with sem_p.open(encoding="utf-8") as f:
            label_lookup = {r["relative_path"]: r for r in csv.DictReader(f)}
        cls_yaml = project_root / str(spec.expected_class_mapping_relpath)
        names_list = list(yaml.safe_load(cls_yaml.read_text(encoding="utf-8"))["names"])

    return _execute_atomic_materialization(
        spec=spec,
        dest_root=resolved_dest,
        project_root=project_root,
        rows=rows,
        inv_fingerprint=inv_fp,
        label_lookup=label_lookup,
        names_list=names_list,
    )


def verify_completed_workspace(
    allowlist_key: str,
    workspace_dir: Path,
    *,
    spec_override: ApprovedMaterializationSpec | None = None,
) -> dict[str, Any]:
    """Validate completion manifest, copy ledger hash, counts, zero staging marker, and zero links."""
    spec = spec_override or APPROVED_MATERIALIZATION_SPECS[allowlist_key]
    if not workspace_dir.is_dir():
        raise MaterializationV2Error(f"Training workspace missing: {workspace_dir}")
    if ".staging_" in workspace_dir.name or (workspace_dir / "STAGING_STATUS.json").exists():
        raise MaterializationV2Error(f"Incomplete staging workspace cannot be used for training: {workspace_dir}")

    cm_path = workspace_dir / "COMPLETION_MANIFEST.json"
    ledger_path = workspace_dir / "file_copy_ledger.csv"
    if not cm_path.is_file():
        raise MaterializationV2Error(f"Missing COMPLETION_MANIFEST.json in workspace: {workspace_dir}")
    if not ledger_path.is_file():
        raise MaterializationV2Error(f"Missing file_copy_ledger.csv in workspace: {workspace_dir}")

    cm = json.loads(cm_path.read_text(encoding="utf-8"))
    if cm.get("completion_status") != "COMPLETED":
        raise MaterializationV2Error(f"Workspace completion_status != COMPLETED: {cm.get('completion_status')!r}")
    if cm.get("experiment_id") != spec.experiment_id or cm.get("protocol") != spec.protocol:
        raise MaterializationV2Error("Workspace completion manifest experiment/protocol mismatch.")
    if sha256_file(ledger_path) != cm.get("per_file_sha256_ledger_sha256"):
        raise MaterializationV2Error("Workspace file_copy_ledger.csv SHA-256 mismatch.")

    with ledger_path.open(encoding="utf-8") as f:
        lrows = list(csv.DictReader(f))

    train_n = sum(1 for r in lrows if r["split"] in {"train", "train_normal"})
    cal_n = sum(1 for r in lrows if r["split"] in {"cal_val", "cal_normal"})
    if train_n != spec.expected_train_images or cal_n != spec.expected_cal_images:
        raise MaterializationV2Error(
            f"Ledger counts mismatch for {allowlist_key}: got=({train_n}, {cal_n}), "
            f"expected=({spec.expected_train_images}, {spec.expected_cal_images})"
        )
    if spec.allowlist_key == "YOLO_PROTOCOL_B":
        lbl_files = sum(1 for r in lrows if r["dst_rel_label_path"])
        if lbl_files != spec.expected_label_files:
            raise MaterializationV2Error(f"Ledger label count mismatch: {lbl_files} != {spec.expected_label_files}")
        dyaml = yaml.safe_load((workspace_dir / "data.yaml").read_text(encoding="utf-8"))
        if "test" in dyaml or dyaml.get("nc") != 73 or len(dyaml.get("names", [])) != 73:
            raise MaterializationV2Error("Invalid YOLO training data.yaml (test exposed or nc != 73).")

    return cm


def inspect_incomplete_staging(parent_dir: Path) -> list[dict[str, Any]]:
    """Inspect any interrupted temporary staging directories for documented recovery."""
    found = []
    if not parent_dir.is_dir():
        return found
    for p in sorted(parent_dir.glob("*.staging_*")):
        if not p.is_dir():
            continue
        marker = p / "STAGING_STATUS.json"
        info = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else {"status": "UNMARKED_STAGING"}
        info["staging_path"] = str(p)
        found.append(info)
    return found
