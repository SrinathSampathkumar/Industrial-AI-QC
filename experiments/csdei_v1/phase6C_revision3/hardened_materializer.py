"""Hardened Allowlist-Only Materializer with Automatic Full-Disk Verification (Phase 6C Rev 3).

Strict production surface:
- Only accepts allowlist keys ("PATCHCORE_A1", "PATCHCORE_A2", "YOLO_PROTOCOL_B").
- Rejects any caller-supplied manifest_path, rows_limit, or rows_override_for_test_only.
- Uses real byte copies (no symlinks/hardlinks/junctions) inside atomic staging, then
  immediately runs full disk-level SHA-256 revalidation via verify_workspace_full().
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import yaml

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
    ApprovedMaterializationSpec,
    MaterializationV2Error,
    _execute_atomic_materialization,
    _verify_spec_and_load_manifest,
)
from experiments.csdei_v1.phase6C_revision3.workspace_integrity_verifier import verify_workspace_full
from scripts.registry.canonical_registry import RegistryIntegrityError, sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class HardenedMaterializerError(RegistryIntegrityError):
    """Raised when production allowlist checks or post-materialization verification fails."""


def _load_yolo_labels_for_spec(
    *,
    project_root: Path,
    class_mapping_relpath: str,
    audit_csv_relpath: str = "experiments/csdei_v1/phase6A_revision1/yolo_label_semantics_audit.csv",
) -> tuple[dict[str, dict[str, str]], list[str]]:
    cls_path = project_root / class_mapping_relpath
    ydoc = yaml.safe_load(cls_path.read_text(encoding="utf-8"))
    names_list = list(ydoc["names"])

    audit_path = project_root / audit_csv_relpath
    if not audit_path.is_file():
        raise HardenedMaterializerError(f"YOLO label semantics audit missing: {audit_path}")
    with audit_path.open("r", encoding="utf-8", newline="") as fh:
        label_lookup = {row["relative_path"]: row for row in csv.DictReader(fh)}
    return label_lookup, names_list


def materialize_hardened_dataset(
    allowlist_key: str,
    *,
    dest_root: Path | None = None,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Materialize ONLY an allowlisted Phase 6C experiment and verify every copied byte on disk."""
    if allowlist_key not in APPROVED_MATERIALIZATION_SPECS:
        raise HardenedMaterializerError(
            f"Rejected unapproved allowlist_key={allowlist_key!r}; "
            f"allowed={sorted(APPROVED_MATERIALIZATION_SPECS)}"
        )
    spec = APPROVED_MATERIALIZATION_SPECS[allowlist_key]
    target_root = (dest_root or (project_root / spec.default_dest_relpath)).resolve()

    _, rows, inv_fp = _verify_spec_and_load_manifest(spec, project_root)
    label_lookup = None
    names_list = None
    if allowlist_key == "YOLO_PROTOCOL_B":
        if not spec.expected_class_mapping_relpath:
            raise HardenedMaterializerError("YOLO_PROTOCOL_B missing class mapping path.")
        label_lookup, names_list = _load_yolo_labels_for_spec(
            project_root=project_root,
            class_mapping_relpath=spec.expected_class_mapping_relpath,
        )

    completion_summary = _execute_atomic_materialization(
        spec=spec,
        dest_root=target_root,
        project_root=project_root,
        rows=rows,
        inv_fingerprint=inv_fp,
        label_lookup=label_lookup,
        names_list=names_list,
    )
    full_verification = verify_workspace_full(allowlist_key=allowlist_key, workspace_dir=target_root)
    return {
        "completion_manifest": completion_summary,
        "full_disk_verification": full_verification,
    }


def verify_hardened_workspace(
    allowlist_key: str,
    workspace_dir: Path,
    *,
    spec_override: ApprovedMaterializationSpec | None = None,
) -> dict[str, Any]:
    """Perform unconditional full-workspace SHA-256 and link/tamper re-verification."""
    return verify_workspace_full(
        allowlist_key=allowlist_key,
        workspace_dir=workspace_dir,
        spec_override=spec_override,
    )
