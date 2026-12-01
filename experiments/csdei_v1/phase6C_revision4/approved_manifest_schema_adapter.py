"""Approved Phase 6A Revision 1 Manifest Schema Adapter (Phase 6C Revision 4).

Bridges real approved Phase 6A Revision 1 CSV manifest schemas:
  - A1 / A2: partition_role, relative_path, source_image_id, defect_class, ...
  - Protocol B: csdei_v1_split, relative_path, source_image_id, defect_class, ...
to canonical Revision 3 / Revision 4 internal fields:
  - split ("train" | "cal_val" | "test")
  - image_path
  - image_id
  - defect_label
  - category, sha256, protocol

Reads CSV headers and metadata ONLY — never opens dataset or test image files.
Fails closed on ambiguous dual-schema headers, missing mandatory columns, unknown
protocols, invalid hashes, contradictory split/eligibility flags, or count drift.
"""

from __future__ import annotations

import csv
import json
import sys
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
    ApprovedMaterializationSpec,
)
from scripts.registry.canonical_registry import RegistryIntegrityError, sha256_file, validate_sha256_hex

BASE_REQUIRED_FIELDS = frozenset(
    {
        "protocol",
        "source_image_id",
        "relative_path",
        "sha256",
        "category",
        "defect_class",
        "eligible_patchcore_normal_train",
        "eligible_patchcore_cal_val",
        "eligible_final_eval",
        "provenance_status",
    }
)

A1_A2_REQUIRED_FIELDS = BASE_REQUIRED_FIELDS | frozenset({"partition_role"})
YOLO_B_REQUIRED_FIELDS = BASE_REQUIRED_FIELDS | frozenset(
    {"csdei_v1_split", "eligible_yolo_train", "eligible_yolo_val"}
)

PROTOCOL_BY_KEY = {
    "PATCHCORE_A1": "PROTOCOL_A1_STANDARD_MVTEC_REFERENCE",
    "PATCHCORE_A2": "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
    "YOLO_PROTOCOL_B": "CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
}


class ManifestSchemaAdapterError(RegistryIntegrityError):
    """Raised when Phase 6A manifest headers, protocols, or split rows fail schema checks."""


@dataclass(frozen=True)
class AdaptedManifestSummary:
    allowlist_key: str
    protocol: str
    source_manifest_relpath: str
    source_manifest_sha256: str
    header_columns: tuple[str, ...]
    schema_variant: str
    total_rows: int
    train_count: int
    cal_val_count: int
    test_count: int
    categories: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_manifest_headers(fieldnames: list[str] | None, *, allowlist_key: str) -> str:
    """Validate raw CSV headers strictly for allowlist_key without inspecting image files."""
    if allowlist_key not in PROTOCOL_BY_KEY:
        raise ManifestSchemaAdapterError(
            f"Unknown/unapproved allowlist_key={allowlist_key!r}; allowed={sorted(PROTOCOL_BY_KEY)}"
        )
    if not fieldnames:
        raise ManifestSchemaAdapterError("CSV manifest has empty or missing header row.")
    if len(set(fieldnames)) != len(fieldnames):
        raise ManifestSchemaAdapterError("Duplicate column names detected in CSV header.")
    cols = set(fieldnames)

    has_partition_role = "partition_role" in cols
    has_csdei_split = "csdei_v1_split" in cols
    if has_partition_role and has_csdei_split:
        raise ManifestSchemaAdapterError(
            "Ambiguous manifest schema: both 'partition_role' and 'csdei_v1_split' exist in header."
        )

    if allowlist_key in {"PATCHCORE_A1", "PATCHCORE_A2"}:
        if not has_partition_role or has_csdei_split:
            raise ManifestSchemaAdapterError(
                f"{allowlist_key} requires 'partition_role' schema (and prohibits 'csdei_v1_split')."
            )
        missing = sorted(A1_A2_REQUIRED_FIELDS - cols)
        if missing:
            raise ManifestSchemaAdapterError(f"{allowlist_key} manifest missing mandatory columns: {missing}")
        return f"{allowlist_key}_PARTITION_ROLE_SCHEMA"

    # YOLO_PROTOCOL_B
    if not has_csdei_split or has_partition_role:
        raise ManifestSchemaAdapterError(
            "YOLO_PROTOCOL_B requires 'csdei_v1_split' schema (and prohibits 'partition_role')."
        )
    missing = sorted(YOLO_B_REQUIRED_FIELDS - cols)
    if missing:
        raise ManifestSchemaAdapterError(f"YOLO_PROTOCOL_B manifest missing mandatory columns: {missing}")
    return "YOLO_PROTOCOL_B_CSDEI_SPLIT_SCHEMA"


def _map_row_split(row: dict[str, str], *, allowlist_key: str, expected_protocol: str) -> str:
    row_proto = str(row.get("protocol", "")).strip()
    if row_proto != expected_protocol:
        raise ManifestSchemaAdapterError(
            f"Row protocol mismatch for {row.get('source_image_id')!r}: "
            f"got {row_proto!r}, expected {expected_protocol!r}."
        )
    prov = str(row.get("provenance_status", "")).strip()
    if prov != "VERIFIED":
        raise ManifestSchemaAdapterError(f"Row provenance_status not VERIFIED: {prov!r}")

    final_eval = str(row.get("eligible_final_eval", "")).strip()
    if final_eval not in {"True", "False"}:
        raise ManifestSchemaAdapterError(f"Invalid eligible_final_eval flag: {final_eval!r}")

    if allowlist_key == "PATCHCORE_A1":
        role = str(row["partition_role"]).strip()
        is_tr = str(row["eligible_patchcore_normal_train"]).strip() == "True"
        is_cal = str(row["eligible_patchcore_cal_val"]).strip() == "True"
        if role == "memory_bank_train" and is_tr and not is_cal and final_eval == "False":
            return "train"
        if role == "official_test_untouched" and final_eval == "True" and not is_tr and not is_cal:
            return "test"
        raise ManifestSchemaAdapterError(
            f"Invalid/ambiguous A1 row split combination: role={role!r}, tr={is_tr}, cal={is_cal}, final={final_eval}"
        )

    if allowlist_key == "PATCHCORE_A2":
        role = str(row["partition_role"]).strip()
        is_tr = str(row["eligible_patchcore_normal_train"]).strip() == "True"
        is_cal = str(row["eligible_patchcore_cal_val"]).strip() == "True"
        if role == "memory_bank_train" and is_tr and not is_cal and final_eval == "False":
            return "train"
        if role == "normal_only_cal_val" and is_cal and not is_tr and final_eval == "False":
            if str(row["defect_class"]).strip() != "good":
                raise ManifestSchemaAdapterError(f"Non-normal row in A2 cal_val: {row['source_image_id']!r}")
            return "cal_val"
        if role == "official_test_untouched" and final_eval == "True" and not is_tr and not is_cal:
            return "test"
        raise ManifestSchemaAdapterError(
            f"Invalid/ambiguous A2 row split combination: role={role!r}, tr={is_tr}, cal={is_cal}, final={final_eval}"
        )

    # YOLO_PROTOCOL_B
    sp = str(row["csdei_v1_split"]).strip()
    is_ytr = str(row["eligible_yolo_train"]).strip() == "True"
    is_yval = str(row["eligible_yolo_val"]).strip() == "True"
    if sp == "train" and is_ytr and not is_yval and final_eval == "False":
        return "train"
    if sp == "cal_val" and is_yval and not is_ytr and final_eval == "False":
        return "cal_val"
    if sp == "test" and final_eval == "True" and not is_ytr and not is_yval:
        return "test"
    raise ManifestSchemaAdapterError(
        f"Invalid/ambiguous Protocol B row split combination: split={sp!r}, ytr={is_ytr}, yval={is_yval}, final={final_eval}"
    )


def adapt_approved_manifest(
    allowlist_key: str,
    *,
    spec_override: ApprovedMaterializationSpec | None = None,
    project_root: Path = PROJECT_ROOT,
) -> tuple[AdaptedManifestSummary, list[dict[str, str]]]:
    """Validate and map an approved Phase 6A manifest without opening any image files."""
    if allowlist_key not in PROTOCOL_BY_KEY and spec_override is None:
        raise ManifestSchemaAdapterError(f"Unapproved allowlist_key: {allowlist_key!r}")
    spec = spec_override or APPROVED_MATERIALIZATION_SPECS[allowlist_key]
    root = project_root.resolve()
    manifest_p = (root / spec.manifest_relpath).resolve()
    if not manifest_p.is_file():
        raise ManifestSchemaAdapterError(f"Manifest file missing: {manifest_p}")
    actual_sha = sha256_file(manifest_p)
    if actual_sha != spec.expected_manifest_sha256:
        raise ManifestSchemaAdapterError(
            f"Manifest SHA-256 mismatch for {manifest_p}: actual={actual_sha} != expected={spec.expected_manifest_sha256}"
        )

    with manifest_p.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        schema_variant = validate_manifest_headers(
            list(reader.fieldnames) if reader.fieldnames else None,
            allowlist_key=spec.allowlist_key,
        )
        raw_rows = list(reader)
        header_cols = tuple(reader.fieldnames or [])

    if not raw_rows:
        raise ManifestSchemaAdapterError("Manifest contains zero data rows.")

    adapted_rows: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    counts = {"train": 0, "cal_val": 0, "test": 0}
    categories: set[str] = set()

    for row in raw_rows:
        img_id = str(row["source_image_id"]).strip()
        rel_path = str(row["relative_path"]).strip()
        cat = str(row["category"]).strip()
        defect_cls = str(row["defect_class"]).strip()
        row_sha = validate_sha256_hex(str(row["sha256"]).strip(), "sha256")
        if not img_id or not rel_path or not cat or not defect_cls:
            raise ManifestSchemaAdapterError(f"Missing required non-empty identifier/path in row: {row!r}")
        if img_id in seen_ids:
            raise ManifestSchemaAdapterError(f"Duplicate source_image_id {img_id!r} in manifest.")
        seen_ids.add(img_id)

        canonical_split = _map_row_split(row, allowlist_key=spec.allowlist_key, expected_protocol=spec.protocol)
        counts[canonical_split] += 1
        categories.add(cat)
        adapted_rows.append(
            {
                "image_id": img_id,
                "source_image_id": img_id,
                "image_path": rel_path,
                "relative_path": rel_path,
                "category": cat,
                "defect_label": defect_cls,
                "defect_class": defect_cls,
                "sha256": row_sha,
                "split": canonical_split,
                "protocol": spec.protocol,
                "eligible_final_eval": str(row["eligible_final_eval"]).strip(),
            }
        )

    if (
        counts["train"] != spec.expected_train_images
        or counts["cal_val"] != spec.expected_cal_images
        or counts["test"] != spec.expected_test_excluded
    ):
        raise ManifestSchemaAdapterError(
            f"Manifest split counts {counts} disagree with locked spec "
            f"(train={spec.expected_train_images}, cal={spec.expected_cal_images}, test={spec.expected_test_excluded})."
        )

    summary = AdaptedManifestSummary(
        allowlist_key=spec.allowlist_key,
        protocol=spec.protocol,
        source_manifest_relpath=spec.manifest_relpath,
        source_manifest_sha256=actual_sha,
        header_columns=header_cols,
        schema_variant=schema_variant,
        total_rows=len(adapted_rows),
        train_count=counts["train"],
        cal_val_count=counts["cal_val"],
        test_count=counts["test"],
        categories=tuple(sorted(categories)),
    )
    return summary, adapted_rows


def materialize_canonical_manifest_for_gate(
    allowlist_key: str,
    *,
    output_manifest_path: Path,
    spec_override: ApprovedMaterializationSpec | None = None,
    project_root: Path = PROJECT_ROOT,
) -> tuple[ApprovedMaterializationSpec, AdaptedManifestSummary, dict[str, Any]]:
    """Adapt an approved real Phase 6A manifest into a canonical CSV bound by SHA-256 to source."""
    root = project_root.resolve()
    spec = spec_override or APPROVED_MATERIALIZATION_SPECS[allowlist_key]
    summary, rows = adapt_approved_manifest(allowlist_key, spec_override=spec, project_root=root)

    out_abs = output_manifest_path.resolve()
    try:
        rel_out = out_abs.relative_to(root).as_posix()
    except ValueError as exc:
        raise ManifestSchemaAdapterError(f"Canonical manifest output escapes project root: {out_abs}") from exc

    out_abs.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_abs.with_suffix(f".tmp_{uuid.uuid4().hex[:8]}")
    fieldnames = list(rows[0].keys())
    with tmp_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    tmp_p.replace(out_abs)
    canon_sha = sha256_file(out_abs)

    bound_spec = ApprovedMaterializationSpec(
        allowlist_key=spec.allowlist_key,
        experiment_id=spec.experiment_id,
        protocol=spec.protocol,
        config_relpath=spec.config_relpath,
        expected_config_sha256=spec.expected_config_sha256,
        manifest_relpath=rel_out,
        expected_manifest_sha256=canon_sha,
        default_dest_relpath=spec.default_dest_relpath,
        expected_train_images=spec.expected_train_images,
        expected_cal_images=spec.expected_cal_images,
        expected_test_excluded=spec.expected_test_excluded,
        expected_label_files=spec.expected_label_files,
        expected_empty_labels=spec.expected_empty_labels,
        expected_non_empty_labels=spec.expected_non_empty_labels,
        expected_missing_labels=spec.expected_missing_labels,
        expected_class_mapping_relpath=spec.expected_class_mapping_relpath,
        expected_class_mapping_sha256=spec.expected_class_mapping_sha256,
        expected_num_classes=spec.expected_num_classes,
    )
    binding_doc = {
        "schema_version": "phase6c_revision4.manifest_binding.v1",
        "allowlist_key": allowlist_key,
        "protocol": spec.protocol,
        "source_manifest_relpath": spec.manifest_relpath,
        "source_manifest_sha256": summary.source_manifest_sha256,
        "canonical_manifest_relpath": rel_out,
        "canonical_manifest_sha256": canon_sha,
        "schema_variant": summary.schema_variant,
        "counts": {
            "train": summary.train_count,
            "cal_val": summary.cal_val_count,
            "test": summary.test_count,
        },
        "bound_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    }
    binding_path = out_abs.with_suffix(".binding.json")
    binding_path.write_text(json.dumps(binding_doc, indent=2), encoding="utf-8")
    return bound_spec, summary, binding_doc
