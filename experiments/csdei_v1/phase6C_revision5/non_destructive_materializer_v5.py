"""Phase 6C Revision 5 — Isolated Collision-Free Non-Destructive Dataset Materializer.

Preserves Revision 2 (`non_destructive_materializer_v2.py`) and Revision 4
(`yolo_protocol_b_runner_v4.py`) untouched while fixing the YOLO Protocol B
destination filename collision (`category__defect_class__src_img.stem`) by using:

    category__defect_class__<source_image_id><suffix>

for both images and corresponding YOLO label files.
"""

from __future__ import annotations

import csv
import json
import os
import re
import sys
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
    ApprovedMaterializationSpec,
    _assert_no_link_or_junction,
    _execute_atomic_materialization,
    _real_byte_copy,
    _verify_spec_and_load_manifest,
)
from experiments.csdei_v1.phase6C_revision3.hardened_materializer import _load_yolo_labels_for_spec
from experiments.csdei_v1.phase6C_revision3.workspace_integrity_verifier import verify_workspace_full
from scripts.registry.canonical_registry import RegistryIntegrityError, sha256_file

MATERIALIZER_VERSION = "phase6c_revision5.non_destructive_materializer_v5"
REV2_MATERIALIZER_RELPATH = "experiments/csdei_v1/phase6C_revision2/non_destructive_materializer_v2.py"
EXPECTED_REV2_MATERIALIZER_SHA256 = "75012d8869116a0d5b3c0b07f1c8abf2d5fdc81c1b393a0cf0504b80b56bee2c"
PRESERVED_FAILED_STAGING_RELPATH = "experiments/csdei_v1/phase6C_runs/.datasets_protocol_b_train_val.staging_10cedfde87"

SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class MaterializationV5Error(RegistryIntegrityError):
    """Raised when Revision 5 source_image_id, collision, path-safety, or manifest checks fail."""


def sanitize_filename_token(value: Any, field_name: str) -> str:
    """Validate and return a safe single-component filename token (no path traversal)."""
    if not isinstance(value, str):
        raise MaterializationV5Error(f"{field_name} must be a non-empty string, got {value!r}")
    token = value.strip()
    if not token:
        raise MaterializationV5Error(f"{field_name} is missing or empty.")
    if token in {".", ".."} or "/" in token or "\\" in token or "\x00" in token:
        raise MaterializationV5Error(f"Unsafe path traversal token in {field_name}: {token!r}")
    if not SAFE_TOKEN_RE.match(token):
        raise MaterializationV5Error(
            f"Unsupported characters in {field_name}={token!r}; allowed pattern: [A-Za-z0-9._-]+"
        )
    return token


def build_yolo_destination_stem(row: dict[str, str]) -> str:
    """Construct collision-free filename stem: category__defect_class__source_image_id."""
    cat = sanitize_filename_token(row.get("category"), "category")
    defect_cls = sanitize_filename_token(row.get("defect_class"), "defect_class")
    source_id = sanitize_filename_token(row.get("source_image_id"), "source_image_id")
    return f"{cat}__{defect_cls}__{source_id}"


def validate_yolo_materialization_plan(
    rows: list[dict[str, str]],
    *,
    spec: ApprovedMaterializationSpec,
    label_lookup: dict[str, dict[str, str]],
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Validate every row, source_image_id uniqueness, zero filename/path collisions, and label pairing.

    Reads manifest and label-audit metadata only — never opens or copies test images/labels.
    """
    if spec.allowlist_key != "YOLO_PROTOCOL_B":
        raise MaterializationV5Error(f"validate_yolo_materialization_plan supports YOLO_PROTOCOL_B only, got {spec.allowlist_key!r}")

    eligible_plan: list[dict[str, Any]] = []
    seen_source_ids: set[str] = set()
    seen_dest_img_relpaths: set[str] = set()
    seen_dest_lbl_relpaths: set[str] = set()
    seen_dest_filenames_by_split: dict[str, set[str]] = {"train": set(), "cal_val": set()}
    seen_global_stems: set[str] = set()
    legacy_filenames: list[tuple[str, str]] = []

    train_count = 0
    cal_val_count = 0
    train_normal = 0
    train_anomaly = 0
    cal_val_normal = 0
    cal_val_anomaly = 0
    test_excluded = 0
    test_normal = 0
    test_anomaly = 0

    lbl_files = 0
    lbl_empty = 0
    lbl_non_empty = 0
    lbl_missing = 0

    for idx, r in enumerate(rows):
        sp = str(r.get("csdei_v1_split", "")).strip()
        final_eval = str(r.get("eligible_final_eval", "")).strip()
        is_ytr = str(r.get("eligible_yolo_train", "")).strip() == "True"
        is_yval = str(r.get("eligible_yolo_val", "")).strip() == "True"
        defect_cls = str(r.get("defect_class", "")).strip()
        is_good = defect_cls == "good"

        # Reject and exclude test rows BEFORE ever touching their files
        if sp == "test" or final_eval == "True":
            if is_ytr or is_yval:
                raise MaterializationV5Error(f"Contaminated test row at index {idx}: eligible_yolo_train/val is True.")
            test_excluded += 1
            if is_good:
                test_normal += 1
            else:
                test_anomaly += 1
            continue

        if sp == "train":
            if not (is_ytr and not is_yval and final_eval == "False"):
                raise MaterializationV5Error(f"Invalid train eligibility flags at row {idx}: {r!r}")
            train_count += 1
            if is_good:
                train_normal += 1
            else:
                train_anomaly += 1
        elif sp == "cal_val":
            if not (is_yval and not is_ytr and final_eval == "False"):
                raise MaterializationV5Error(f"Invalid cal_val eligibility flags at row {idx}: {r!r}")
            cal_val_count += 1
            if is_good:
                cal_val_normal += 1
            else:
                cal_val_anomaly += 1
        else:
            raise MaterializationV5Error(f"Disallowed csdei_v1_split={sp!r} at row {idx}")

        rel_img = str(r.get("relative_path", "")).strip()
        if not rel_img:
            raise MaterializationV5Error(f"Empty relative_path at row {idx}")
        rel_p = Path(rel_img)
        suffix = rel_p.suffix
        if not suffix or "/" in suffix or "\\" in suffix:
            raise MaterializationV5Error(f"Invalid image suffix {suffix!r} for {rel_img!r}")

        source_id = sanitize_filename_token(r.get("source_image_id"), "source_image_id")
        if source_id in seen_source_ids:
            raise MaterializationV5Error(f"Duplicate source_image_id detected across eligible rows: {source_id!r}")
        seen_source_ids.add(source_id)

        stem = build_yolo_destination_stem(r)
        if stem in seen_global_stems:
            raise MaterializationV5Error(f"Duplicate Revision 5 destination stem detected: {stem!r}")
        seen_global_stems.add(stem)

        dest_filename = f"{stem}{suffix}"
        if dest_filename in seen_dest_filenames_by_split[sp]:
            raise MaterializationV5Error(f"Destination filename collision in split {sp!r}: {dest_filename!r}")
        seen_dest_filenames_by_split[sp].add(dest_filename)

        rel_dst_img = (Path("images") / sp / dest_filename).as_posix()
        if rel_dst_img in seen_dest_img_relpaths:
            raise MaterializationV5Error(f"Destination image path collision: {rel_dst_img!r}")
        seen_dest_img_relpaths.add(rel_dst_img)

        # Record legacy scheme collision diagnostic
        cat_tok = sanitize_filename_token(r.get("category"), "category")
        def_tok = sanitize_filename_token(r.get("defect_class"), "defect_class")
        legacy_filenames.append((sp, f"{cat_tok}__{def_tok}__{rel_p.stem}{suffix}"))

        # Label pairing check
        lmeta = label_lookup.get(rel_img, {})
        lstate = lmeta.get("label_file_state", "LABEL_DOES_NOT_EXIST")
        lsrc_rel = str(lmeta.get("label_source_checked", "")).strip()
        rel_dst_lbl = ""
        if lstate == "LABEL_DOES_NOT_EXIST":
            lbl_missing += 1
        else:
            if not lsrc_rel:
                raise MaterializationV5Error(f"Missing label_source_checked for {rel_img!r} with state={lstate!r}")
            rel_dst_lbl = (Path("labels") / sp / f"{stem}.txt").as_posix()
            if rel_dst_lbl in seen_dest_lbl_relpaths:
                raise MaterializationV5Error(f"Destination label path collision: {rel_dst_lbl!r}")
            seen_dest_lbl_relpaths.add(rel_dst_lbl)
            # Confirm image-label stem pairing matches 1-to-1
            if Path(rel_dst_lbl).stem != Path(rel_dst_img).stem:
                raise MaterializationV5Error(f"Image-label stem mismatch: {rel_dst_img} vs {rel_dst_lbl}")
            lbl_files += 1
            if lstate == "LABEL_EXISTS_NON_EMPTY":
                lbl_non_empty += 1
            elif lstate == "LABEL_EXISTS_EMPTY":
                lbl_empty += 1
            else:
                raise MaterializationV5Error(f"Unexpected label_file_state={lstate!r} for {rel_img!r}")

        eligible_plan.append(
            {
                "row_index": idx,
                "split": sp,
                "category": cat_tok,
                "defect_class": def_tok,
                "source_image_id": source_id,
                "src_image_relpath": rel_img,
                "expected_image_sha256": str(r["sha256"]).strip(),
                "dst_rel_image_path": rel_dst_img,
                "label_state": lstate,
                "src_label_relpath": lsrc_rel,
                "dst_rel_label_path": rel_dst_lbl,
            }
        )

    # Exact dataset membership and split counts
    if train_count != spec.expected_train_images:
        raise MaterializationV5Error(f"Train row count mismatch: {train_count} != {spec.expected_train_images}")
    if cal_val_count != spec.expected_cal_images:
        raise MaterializationV5Error(f"Cal_val row count mismatch: {cal_val_count} != {spec.expected_cal_images}")
    if len(eligible_plan) != (spec.expected_train_images + spec.expected_cal_images):
        raise MaterializationV5Error(f"Eligible total mismatch: {len(eligible_plan)} != 4870")
    if test_excluded != spec.expected_test_excluded:
        raise MaterializationV5Error(f"Test excluded mismatch: {test_excluded} != {spec.expected_test_excluded}")
    if (
        lbl_files != spec.expected_label_files
        or lbl_empty != spec.expected_empty_labels
        or lbl_non_empty != spec.expected_non_empty_labels
        or lbl_missing != spec.expected_missing_labels
    ):
        raise MaterializationV5Error(
            f"Label breakdown mismatch: files={lbl_files}, empty={lbl_empty}, non_empty={lbl_non_empty}, missing={lbl_missing}"
        )

    legacy_dups = {f"{sp}/{fn}": cnt for (sp, fn), cnt in Counter(legacy_filenames).items() if cnt > 1}

    return {
        "schema_version": "phase6c_revision5.collision_audit.v1",
        "materializer_version": MATERIALIZER_VERSION,
        "allowlist_key": spec.allowlist_key,
        "manifest_relpath": spec.manifest_relpath,
        "manifest_sha256": spec.expected_manifest_sha256,
        "counts": {
            "train_total": train_count,
            "train_normal": train_normal,
            "train_anomaly": train_anomaly,
            "cal_val_total": cal_val_count,
            "cal_val_normal": cal_val_normal,
            "cal_val_anomaly": cal_val_anomaly,
            "eligible_total": len(eligible_plan),
            "test_excluded_total": test_excluded,
            "test_excluded_normal": test_normal,
            "test_excluded_anomaly": test_anomaly,
        },
        "labels": {
            "label_file_count": lbl_files,
            "empty_label_count": lbl_empty,
            "non_empty_label_count": lbl_non_empty,
            "missing_label_background_count": lbl_missing,
        },
        "source_image_id_unique_count": len(seen_source_ids),
        "legacy_filename_collisions": {
            "unique_colliding_targets": len(legacy_dups),
            "duplicate_collision_count": sum(c - 1 for c in legacy_dups.values()),
            "sample_collisions": list(legacy_dups.items())[:10],
        },
        "revision5_collisions": {
            "destination_filename_collisions": 0,
            "destination_image_path_collisions": 0,
            "destination_label_path_collisions": 0,
            "test_images_opened_or_copied": 0,
        },
        "plan": eligible_plan,
    }


def run_yolo_collision_audit(
    *,
    spec_override: ApprovedMaterializationSpec | None = None,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Run read-only Revision 5 collision & mapping validation against the approved Protocol B manifest."""
    root = project_root.resolve()
    spec = spec_override or APPROVED_MATERIALIZATION_SPECS["YOLO_PROTOCOL_B"]
    _, rows, _ = _verify_spec_and_load_manifest(spec, root)
    label_lookup, _ = _load_yolo_labels_for_spec(
        project_root=root,
        class_mapping_relpath=str(spec.expected_class_mapping_relpath),
    )
    audit = validate_yolo_materialization_plan(rows, spec=spec, label_lookup=label_lookup, project_root=root)
    audit_no_plan = {k: v for k, v in audit.items() if k != "plan"}
    return audit_no_plan


def _safe_resolve_under(base_dir: Path, relpath: str) -> Path:
    resolved = (base_dir / relpath).resolve()
    try:
        resolved.relative_to(base_dir.resolve())
    except ValueError as exc:
        raise MaterializationV5Error(f"Path traversal blocked: {relpath!r} escapes {base_dir}") from exc
    return resolved


def _execute_atomic_yolo_materialization_v5(
    *,
    spec: ApprovedMaterializationSpec,
    dest_root: Path,
    project_root: Path,
    rows: list[dict[str, str]],
    inv_fingerprint: str,
    label_lookup: dict[str, dict[str, str]],
    names_list: list[str],
) -> dict[str, Any]:
    """Execute collision-free 10-step atomic YOLO Protocol B materialization."""
    root = project_root.resolve()
    dest_abs = dest_root.resolve()
    if dest_abs.exists():
        raise FileExistsError(f"Refusing to overwrite existing training workspace: {dest_abs}")

    # Mandatory pre-copy validation of uniqueness, zero collisions, and exact counts
    validation = validate_yolo_materialization_plan(rows, spec=spec, label_lookup=label_lookup, project_root=root)
    plan = validation["plan"]

    preserved_old = root / PRESERVED_FAILED_STAGING_RELPATH
    dest_abs.parent.mkdir(parents=True, exist_ok=True)

    # Always allocate a brand-new Revision 5 staging dir; never reuse or delete failed staging evidence
    staging_dir = dest_abs.parent / f".{dest_abs.name}.rev5_staging_{uuid.uuid4().hex[:10]}"
    if staging_dir == preserved_old or staging_dir.exists():
        raise MaterializationV5Error(f"Invalid or colliding staging directory: {staging_dir}")
    staging_dir.mkdir(parents=True, exist_ok=False)

    staging_marker = staging_dir / "STAGING_STATUS.json"
    staging_marker.write_text(
        json.dumps(
            {
                "status": "IN_PROGRESS_INCOMPLETE",
                "materializer_version": MATERIALIZER_VERSION,
                "allowlist_key": spec.allowlist_key,
                "experiment_id": spec.experiment_id,
                "started_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    try:
        for sp in ("train", "cal_val"):
            (staging_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
            (staging_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

        ledger_rows: list[dict[str, str]] = []
        actual_train = 0
        actual_cal = 0
        actual_lbl_files = 0
        actual_empty_lbl = 0
        actual_non_empty_lbl = 0
        actual_missing_lbl = 0

        for item in plan:
            src_img = _safe_resolve_under(root, item["src_image_relpath"])
            dst_img = _safe_resolve_under(staging_dir, item["dst_rel_image_path"])
            _, dst_img_sha = _real_byte_copy(src_img, dst_img, expected_sha256=item["expected_image_sha256"])

            if item["split"] == "train":
                actual_train += 1
            else:
                actual_cal += 1

            lstate = item["label_state"]
            dst_lbl_sha = ""
            if lstate == "LABEL_DOES_NOT_EXIST":
                actual_missing_lbl += 1
            else:
                src_lbl = _safe_resolve_under(root, item["src_label_relpath"])
                dst_lbl = _safe_resolve_under(staging_dir, item["dst_rel_label_path"])
                _, dst_lbl_sha = _real_byte_copy(src_lbl, dst_lbl)
                actual_lbl_files += 1
                if lstate == "LABEL_EXISTS_NON_EMPTY":
                    actual_non_empty_lbl += 1
                else:
                    actual_empty_lbl += 1

            ledger_rows.append(
                {
                    "split": item["split"],
                    "category": item["category"],
                    "defect_class": item["defect_class"],
                    "source_image_id": item["source_image_id"],
                    "src_image_path": item["src_image_relpath"],
                    "dst_rel_image_path": item["dst_rel_image_path"],
                    "image_sha256": dst_img_sha,
                    "label_state": lstate,
                    "src_label_path": item["src_label_relpath"],
                    "dst_rel_label_path": item["dst_rel_label_path"],
                    "label_sha256": dst_lbl_sha,
                }
            )

        if actual_train != spec.expected_train_images or actual_cal != spec.expected_cal_images:
            raise MaterializationV5Error(f"Post-copy image count mismatch: ({actual_train}, {actual_cal})")
        if (
            actual_lbl_files != spec.expected_label_files
            or actual_empty_lbl != spec.expected_empty_labels
            or actual_non_empty_lbl != spec.expected_non_empty_labels
            or actual_missing_lbl != spec.expected_missing_labels
        ):
            raise MaterializationV5Error("Post-copy label count mismatch.")

        data_yaml_doc = {
            "path": str(dest_abs),
            "train": "images/train",
            "val": "images/cal_val",
            "nc": 73,
            "names": names_list,
        }
        (staging_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml_doc, sort_keys=False), encoding="utf-8")

        ledger_path = staging_dir / "file_copy_ledger.csv"
        with ledger_path.open("w", newline="", encoding="utf-8") as fh:
            fieldnames = list(ledger_rows[0].keys())
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(ledger_rows)
        ledger_sha = sha256_file(ledger_path)

        copied_files_total = actual_train + actual_cal + actual_lbl_files
        completion_doc = {
            "schema_version": "phase6c_revision2.completion_manifest.v1",
            "materializer_version": MATERIALIZER_VERSION,
            "materializer_sha256": sha256_file(Path(__file__)),
            "filename_strategy": "category__defect_class__source_image_id",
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
            "test_excluded_count": validation["counts"]["test_excluded_total"],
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
        (staging_dir / "COMPLETION_MANIFEST.json").write_text(json.dumps(completion_doc, indent=2), encoding="utf-8")
        staging_marker.unlink(missing_ok=True)

        for p in staging_dir.rglob("*"):
            _assert_no_link_or_junction(p)

        os.replace(staging_dir, dest_abs)
        return completion_doc
    except Exception as exc:
        if staging_dir.exists():
            try:
                staging_marker.write_text(
                    json.dumps(
                        {
                            "status": "FAILED_OR_INTERRUPTED_INCOMPLETE",
                            "materializer_version": MATERIALIZER_VERSION,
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


def materialize_hardened_dataset_v5(
    allowlist_key: str,
    *,
    dest_root: Path | None = None,
    project_root: Path = PROJECT_ROOT,
    spec_override: ApprovedMaterializationSpec | None = None,
) -> dict[str, Any]:
    """Revision 5 allowlist-only hardened materializer with collision-free YOLO naming."""
    if spec_override is None and allowlist_key not in APPROVED_MATERIALIZATION_SPECS:
        raise MaterializationV5Error(
            f"Rejected unapproved allowlist_key={allowlist_key!r}; allowed={sorted(APPROVED_MATERIALIZATION_SPECS)}"
        )
    spec = spec_override or APPROVED_MATERIALIZATION_SPECS[allowlist_key]
    root = project_root.resolve()
    target_root = (dest_root or (root / spec.default_dest_relpath)).resolve()

    _, rows, inv_fp = (
        _verify_spec_and_load_manifest(spec, root, lock_manifest_sha256=None)
        if spec_override is not None
        else _verify_spec_and_load_manifest(spec, root)
    )

    if spec.allowlist_key == "YOLO_PROTOCOL_B":
        if not spec.expected_class_mapping_relpath:
            raise MaterializationV5Error("YOLO_PROTOCOL_B missing class mapping path.")
        label_lookup, names_list = _load_yolo_labels_for_spec(
            project_root=root,
            class_mapping_relpath=spec.expected_class_mapping_relpath,
        )
        completion_summary = _execute_atomic_yolo_materialization_v5(
            spec=spec,
            dest_root=target_root,
            project_root=root,
            rows=rows,
            inv_fingerprint=inv_fp,
            label_lookup=label_lookup,
            names_list=names_list,
        )
    else:
        completion_summary = _execute_atomic_materialization(
            spec=spec,
            dest_root=target_root,
            project_root=root,
            rows=rows,
            inv_fingerprint=inv_fp,
            label_lookup=None,
            names_list=None,
        )

    full_verification = verify_workspace_full(
        allowlist_key=spec.allowlist_key,
        workspace_dir=target_root,
        spec_override=spec_override,
    )
    return {
        "completion_manifest": completion_summary,
        "full_disk_verification": full_verification,
    }
