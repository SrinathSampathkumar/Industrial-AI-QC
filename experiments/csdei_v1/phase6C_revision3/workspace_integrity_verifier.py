"""Full-Workspace Post-Materialization Integrity Verifier (Phase 6C Revision 3).

Never trusts prior materialization completion flags. Before any training run
starts, re-scans the entire workspace disk inventory and recomputes every image
and label SHA-256 against the verified file_copy_ledger.csv.
Rejects:
- Incomplete staging directories or missing completion manifest/ledger
- Extra unexpected files on disk
- Missing expected files on disk
- Modified images, modified labels, altered metadata, or path substitutions
- Symlinks, hardlinks (st_nlink != 1), or NTFS junctions
"""

from __future__ import annotations

import csv
import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
    ApprovedMaterializationSpec,
)
from scripts.registry.canonical_registry import RegistryIntegrityError, sha256_file


class WorkspaceIntegrityError(RegistryIntegrityError):
    """Raised when workspace files, counts, metadata, or SHA-256 hashes deviate from ledger."""


def _assert_not_link(path: Path) -> None:
    if path.is_symlink():
        raise WorkspaceIntegrityError(f"Symlink detected in workspace: {path}")
    st = os.lstat(path)
    attrs = getattr(st, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
    if attrs & reparse_flag:
        raise WorkspaceIntegrityError(f"NTFS reparse/junction detected in workspace: {path}")
    if path.is_file() and st.st_nlink != 1:
        raise WorkspaceIntegrityError(f"Hardlink detected (st_nlink={st.st_nlink}) in workspace: {path}")


def verify_workspace_full(
    *,
    allowlist_key: str,
    workspace_dir: Path,
    spec_override: ApprovedMaterializationSpec | None = None,
) -> dict[str, Any]:
    """Perform a full disk-level SHA-256 and file-inventory revalidation of workspace_dir."""
    if spec_override is not None:
        spec = spec_override
    else:
        if allowlist_key not in APPROVED_MATERIALIZATION_SPECS:
            raise WorkspaceIntegrityError(f"Unapproved allowlist_key: {allowlist_key!r}")
        spec = APPROVED_MATERIALIZATION_SPECS[allowlist_key]

    if not workspace_dir.is_dir():
        raise WorkspaceIntegrityError(f"Materialized workspace missing: {workspace_dir}")
    if ".staging_" in workspace_dir.name or (workspace_dir / "STAGING_STATUS.json").exists():
        raise WorkspaceIntegrityError(f"Incomplete staging workspace prohibited: {workspace_dir}")

    cm_path = workspace_dir / "COMPLETION_MANIFEST.json"
    ledger_path = workspace_dir / "file_copy_ledger.csv"
    if not cm_path.is_file() or not ledger_path.is_file():
        raise WorkspaceIntegrityError(f"Missing COMPLETION_MANIFEST.json or file_copy_ledger.csv in {workspace_dir}")

    cm = json.loads(cm_path.read_text(encoding="utf-8"))
    if cm.get("completion_status") != "COMPLETED":
        raise WorkspaceIntegrityError(f"Invalid completion_status: {cm.get('completion_status')!r}")
    if cm.get("experiment_id") != spec.experiment_id or cm.get("protocol") != spec.protocol:
        raise WorkspaceIntegrityError("Completion manifest experiment/protocol metadata mismatch.")
    if cm.get("configuration_hash") != spec.expected_config_sha256:
        raise WorkspaceIntegrityError("Completion manifest configuration_hash mismatch.")
    if cm.get("source_manifest_hash") != spec.expected_manifest_sha256:
        raise WorkspaceIntegrityError("Completion manifest source_manifest_hash mismatch.")
    if sha256_file(ledger_path) != cm.get("per_file_sha256_ledger_sha256"):
        raise WorkspaceIntegrityError("file_copy_ledger.csv SHA-256 differs from completion manifest.")

    with ledger_path.open(encoding="utf-8") as f:
        lrows = list(csv.DictReader(f))

    expected_files: dict[str, str] = {}
    train_n = 0
    cal_n = 0
    lbl_n = 0
    empty_lbl_n = 0
    non_empty_lbl_n = 0
    missing_lbl_n = 0

    for row in lrows:
        sp = row["split"]
        rel_img = row["dst_rel_image_path"]
        img_sha = row["image_sha256"]
        if not rel_img or not img_sha:
            raise WorkspaceIntegrityError(f"Malformed ledger row: {row}")
        if rel_img in expected_files:
            raise WorkspaceIntegrityError(f"Duplicate destination path in ledger: {rel_img}")
        expected_files[rel_img] = img_sha
        if sp in {"train", "train_normal"}:
            train_n += 1
        elif sp in {"cal_val", "cal_normal"}:
            cal_n += 1
        else:
            raise WorkspaceIntegrityError(f"Disallowed split {sp!r} in training workspace ledger.")

        rel_lbl = row.get("dst_rel_label_path", "")
        lbl_sha = row.get("label_sha256", "")
        lstate = row.get("label_state", "")
        if rel_lbl:
            if not lbl_sha:
                raise WorkspaceIntegrityError(f"Missing label hash for {rel_lbl}")
            expected_files[rel_lbl] = lbl_sha
            lbl_n += 1
            if lstate == "LABEL_EXISTS_NON_EMPTY":
                non_empty_lbl_n += 1
            elif lstate == "LABEL_EXISTS_EMPTY":
                empty_lbl_n += 1
        elif lstate == "LABEL_DOES_NOT_EXIST":
            missing_lbl_n += 1

    # Verify exact expected counts match both spec & completion metadata
    if train_n != spec.expected_train_images or cal_n != spec.expected_cal_images:
        raise WorkspaceIntegrityError(
            f"Image count mismatch: got=(train={train_n}, cal={cal_n}), "
            f"expected=(train={spec.expected_train_images}, cal={spec.expected_cal_images})"
        )
    if (
        int(cm.get("train_image_count", -1)) != train_n
        or int(cm.get("cal_image_count", -1)) != cal_n
        or int(cm.get("actual_image_count", -1)) != (train_n + cal_n)
    ):
        raise WorkspaceIntegrityError("Completion manifest metadata counts disagree with copy ledger.")

    control_files = {"COMPLETION_MANIFEST.json", "file_copy_ledger.csv"}
    if spec.allowlist_key == "YOLO_PROTOCOL_B":
        if (
            lbl_n != spec.expected_label_files
            or empty_lbl_n != spec.expected_empty_labels
            or non_empty_lbl_n != spec.expected_non_empty_labels
            or missing_lbl_n != spec.expected_missing_labels
        ):
            raise WorkspaceIntegrityError("YOLO label counts disagree with locked spec.")
        dyaml_p = workspace_dir / "data.yaml"
        if not dyaml_p.is_file():
            raise WorkspaceIntegrityError("Missing YOLO data.yaml in workspace.")
        dyaml = yaml.safe_load(dyaml_p.read_text(encoding="utf-8"))
        if "test" in dyaml or dyaml.get("nc") != 73 or len(dyaml.get("names", [])) != 73:
            raise WorkspaceIntegrityError("YOLO data.yaml altered (test exposed or nc != 73).")
        control_files.add("data.yaml")

    # Enumerate ALL real files on disk and enforce exact 1-to-1 match + live SHA-256!
    actual_rel_files: set[str] = set()
    for p in workspace_dir.rglob("*"):
        _assert_not_link(p)
        if not p.is_file():
            continue
        rel = p.relative_to(workspace_dir).as_posix()
        if "test" in Path(rel).parts:
            raise WorkspaceIntegrityError(f"Disallowed 'test' file/folder inside training workspace: {rel}")
        actual_rel_files.add(rel)

    data_files_on_disk = actual_rel_files - control_files
    expected_set = set(expected_files.keys())

    extra_files = sorted(data_files_on_disk - expected_set)
    if extra_files:
        raise WorkspaceIntegrityError(
            f"Extra unexpected file(s) detected in workspace: {extra_files[:5]}"
        )
    missing_files = sorted(expected_set - data_files_on_disk)
    if missing_files:
        raise WorkspaceIntegrityError(
            f"Missing expected file(s) from workspace: {missing_files[:5]}"
        )

    # Recompute SHA-256 of EVERY copied image and label on disk
    for rel_path, expected_sha in expected_files.items():
        actual_sha = sha256_file(workspace_dir / rel_path)
        if actual_sha != expected_sha:
            raise WorkspaceIntegrityError(
                f"Post-materialization modification detected at '{rel_path}': "
                f"expected={expected_sha}, actual={actual_sha}"
            )

    return {
        "status": "WORKSPACE_FULL_REVALIDATION_PASS",
        "allowlist_key": allowlist_key,
        "verified_file_count": len(expected_files),
        "train_images": train_n,
        "cal_images": cal_n,
        "label_files": lbl_n,
    }
