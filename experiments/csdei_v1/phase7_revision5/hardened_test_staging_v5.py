"""Phase 7 Revision 5 — Hardened Sealed Test Staging for YOLO Protocol B & PatchCore A1/A2.

Resolves all staging gaps identified in `test_evaluation_runner_v4.py` without modifying
Revision 3/4 files:
  1. YOLO Protocol B staging:
     - Copies all 484 test images with collision-free `{category}__{defect}__{image_id}{suffix}` names.
     - Copies all 253 anomalous + 156 empty `.txt` labels, materializes explicit 0-byte empty
       background `.txt` files for normal `LABEL_DOES_NOT_EXIST` rows (total: 253 anomalous +
       231 empty = 484 matched label files), strictly rejecting missing labels on anomalous rows.
     - Writes verified 73-class `data.yaml` pointing solely to the staged test directory.
  2. PatchCore A1 / A2 staging:
     - Copies all 1,725 official test images per category (`{cat}/test/{defect}/{image_id}_{name}`).
     - Resolves and copies paired binary ground-truth masks (`{cat}/ground_truth/{defect}/{image_id}_{mask}`)
       for all 1,258 anomalous images and enforces `mask=None` on normal `good` images.
  3. Multi-model ledger orchestration:
     - Re-verifies ALL 3 YOLO frozen selection records/registries OR ALL 15 PatchCore selection
       records (+ 14 A2 thresholds, keeping toothbrush blocked) before staging.
     - Verifies every staged image, label, `data.yaml`, and mask SHA-256 on disk in
       `start_evaluation()` before moving the ledger state to `EVALUATION_RUNNING`.
"""

from __future__ import annotations

import csv
import gc
import hashlib
import json
import os
import shutil
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
    ApprovedMaterializationSpec,
    _real_byte_copy,
)
from experiments.csdei_v1.phase6C_revision3.append_run_registry import AppendOnlyRunRegistry
from experiments.csdei_v1.phase6C_revision3.checkpoint_selection_evidence import verify_selection_record
from experiments.csdei_v1.phase6C_revision3.hardened_materializer import _load_yolo_labels_for_spec
from experiments.csdei_v1.phase6C_revision3.hardened_test_gate import (
    HardenedTestGate,
    HardenedTestGateError,
    _verify_no_links_in_ancestors,
)
from experiments.csdei_v1.phase6C_revision3.hardened_test_ledger import HardenedTestLedger
from experiments.csdei_v1.phase6C_revision3.workspace_integrity_verifier import _assert_not_link
from experiments.csdei_v1.phase6C_revision4.approved_manifest_schema_adapter import adapt_approved_manifest
from experiments.csdei_v1.phase6C_revision5.non_destructive_materializer_v5 import build_yolo_destination_stem
from scripts.registry.canonical_registry import sha256_file

EMPTY_FILE_SHA256 = hashlib.sha256(b"").hexdigest()


class TestStagingV5Error(HardenedTestGateError):
    """Raised when Revision 5 test staging, correspondence, path safety, or verification fails."""


def resolve_mvtec_mask_relpath(image_relpath: str, *, category: str, defect_label: str) -> str | None:
    """Resolve official MVTec AD ground-truth mask relpath for an anomalous test image."""
    if defect_label == "good":
        return None
    img_p = Path(image_relpath)
    parts = img_p.parts
    if len(parts) < 4:
        raise TestStagingV5Error(f"Cannot resolve MVTec ground_truth mask from image_relpath={image_relpath!r}")
    root_prefix = Path(*parts[:-3]) if len(parts) > 3 else Path(parts[0])
    # Official MVTec layout: <root>/<category>/test/<defect>/<stem>.png -> <root>/<category>/ground_truth/<defect>/<stem>_mask.png
    if parts[-3] == "test":
        base_cat_dir = Path(*parts[:-3])
        return (base_cat_dir / "ground_truth" / parts[-2] / f"{img_p.stem}_mask.png").as_posix()
    return (root_prefix / category / "ground_truth" / defect_label / f"{img_p.stem}_mask.png").as_posix()


def _safe_child_path(base_dir: Path, rel_path: Path) -> Path:
    """Resolve child path safely and forbid directory traversal outside `base_dir`."""
    resolved_base = base_dir.resolve()
    candidate = (resolved_base / rel_path).resolve()
    try:
        candidate.relative_to(resolved_base)
    except ValueError as exc:
        raise TestStagingV5Error(f"Path traversal blocked: {rel_path} escapes {base_dir}") from exc
    return candidate


def _resolve_and_verify_source_file(base_dir: Path, rel_path: str, *, kind: str) -> Path:
    """Enforce relative containment, reject symlinks, and confirm source file existence."""
    rel = Path(rel_path)
    if rel.is_absolute():
        raise TestStagingV5Error(f"Absolute source {kind} path forbidden: {rel_path!r}")
    candidate = base_dir / rel
    resolved_base = base_dir.resolve()
    resolved_cand = candidate.resolve()
    try:
        resolved_cand.relative_to(resolved_base)
    except ValueError as exc:
        raise TestStagingV5Error(
            f"Path traversal blocked for {kind}: {rel_path!r} escapes {base_dir}"
        ) from exc
    if candidate.is_symlink() or resolved_cand.is_symlink():
        raise TestStagingV5Error(f"Symlink detected in source {kind}: {candidate}")
    if not candidate.is_file():
        raise TestStagingV5Error(f"Source {kind} missing: {candidate}")
    _assert_not_link(candidate)
    return resolved_cand


def _promote_staging_dir_windows_safe(
    tmp_stage: Path,
    staging_dir: Path,
    *,
    max_attempts: int = 8,
    initial_delay_s: float = 0.25,
    backoff_factor: float = 1.75,
) -> int:
    """Atomically promote `tmp_stage` -> `staging_dir` with bounded exponential backoff for Windows transient locks.

    Never overwrites an existing staging destination or ignores persistent PermissionError;
    fails closed as `TestStagingV5Error` if safe promotion cannot be completed within retries.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")
    manifest_in_tmp = tmp_stage / "STAGING_MANIFEST.json"
    if not tmp_stage.is_dir() or not manifest_in_tmp.is_file():
        raise TestStagingV5Error(f"Incomplete temporary staging directory cannot be promoted: {tmp_stage}")

    delay = float(initial_delay_s)
    last_exc: Exception | None = None
    for attempt in range(1, int(max_attempts) + 1):
        if staging_dir.exists() or staging_dir.is_symlink():
            raise FileExistsError(f"Test staging directory already exists (duplicate staging forbidden): {staging_dir}")
        _assert_not_link(staging_dir.parent)
        try:
            os.replace(tmp_stage, staging_dir)
            if not staging_dir.is_dir() or not (staging_dir / "STAGING_MANIFEST.json").is_file() or tmp_stage.exists():
                raise TestStagingV5Error(
                    f"Post-promotion staging verification failed: staging_dir={staging_dir}, tmp_exists={tmp_stage.exists()}"
                )
            return attempt
        except FileExistsError:
            raise
        except PermissionError as exc:
            last_exc = exc
            winerr = getattr(exc, "winerror", None)
            if winerr not in (None, 5, 32, 33):
                raise TestStagingV5Error(
                    f"Non-transient PermissionError promoting staging dir {tmp_stage} -> {staging_dir}: {exc}"
                ) from exc
            if attempt >= max_attempts:
                break
            gc.collect()
            time.sleep(delay)
            delay *= float(backoff_factor)

    raise TestStagingV5Error(
        f"Windows staging promotion failed after {max_attempts} attempts ({tmp_stage} -> {staging_dir}): {last_exc}"
    ) from last_exc


def _write_empty_file_verified(dst: Path) -> str:
    """Create an explicit 0-byte empty background label file and verify its SHA-256."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f"Destination file already exists: {dst}")
    dst.write_bytes(b"")
    _assert_not_link(dst)
    dst_sha = sha256_file(dst)
    if dst_sha != EMPTY_FILE_SHA256:
        raise TestStagingV5Error(f"Empty background label hash mismatch at {dst}: {dst_sha}")
    return dst_sha


class Revision5HardenedTestGate(HardenedTestGate):
    """Hardened sealed test gate with complete YOLO (image+label+YAML) and PatchCore (image+mask) staging."""

    def __init__(
        self,
        *,
        ledger: HardenedTestLedger,
        run_registry: AppendOnlyRunRegistry,
        allowlist_specs: dict[str, ApprovedMaterializationSpec] | None = None,
        baseline_registry_path: Path | None = None,
        project_root: Path | None = None,
        yolo_audit_csv_relpath: str = "experiments/csdei_v1/phase6A_revision1/yolo_label_semantics_audit.csv",
        mask_relpath_resolver: Callable[[dict[str, str]], str | None] | None = None,
    ) -> None:
        super().__init__(
            ledger=ledger,
            run_registry=run_registry,
            allowlist_specs=allowlist_specs,
            baseline_registry_path=baseline_registry_path,
            project_root=project_root,
        )
        self.yolo_audit_csv_relpath = yolo_audit_csv_relpath
        self.mask_relpath_resolver = mask_relpath_resolver

    def verify_and_record_multi_selection(
        self,
        *,
        invocation_id: str,
        allowlist_key: str,
        selection_entries: list[tuple[Path, AppendOnlyRunRegistry]],
        calibration_summary_payload: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Verify all frozen selection records (3 seeds for YOLO or 15 categories for PatchCore) cleanly."""
        spec = self._get_spec(allowlist_key)
        if not selection_entries:
            raise TestStagingV5Error("selection_entries cannot be empty.")

        verified_records: list[dict[str, Any]] = []
        for sel_path, reg in selection_entries:
            sel_rec = verify_selection_record(
                selection_record_path=sel_path,
                run_registry=reg,
                spec=spec,
                baseline_registry_path=self.baseline_registry_path,
                project_root=self.project_root,
            )
            verified_records.append(sel_rec)

        self.ledger.append_event(
            invocation_id=invocation_id,
            experiment_id=spec.experiment_id,
            split_protocol=spec.protocol,
            state="CHECKPOINT_SELECTED",
            payload={
                "model_count": len(verified_records),
                "models": [
                    {
                        "record_id": r["record_id"],
                        "model_id": r["model_id"],
                        "checkpoint_sha256": r["checkpoint_sha256"],
                    }
                    for r in verified_records
                ],
            },
        )
        self.ledger.append_event(
            invocation_id=invocation_id,
            experiment_id=spec.experiment_id,
            split_protocol=spec.protocol,
            state="CALIBRATION_VERIFIED",
            payload=calibration_summary_payload
            or {
                "verified_selection_records": len(verified_records),
                "calibration_records": [
                    {
                        "model_id": r["model_id"],
                        "calibration_record_id": r.get("calibration_record_id"),
                        "calibration_record_sha256": r.get("calibration_record_sha256"),
                    }
                    for r in verified_records
                ],
            },
        )
        return verified_records

    def stage_protocol_test(
        self,
        *,
        invocation_id: str,
        allowlist_key: str,
        selection_entries: list[tuple[Path, AppendOnlyRunRegistry]],
        staging_dir: Path,
        expected_normal_test: int | None = None,
        expected_anomaly_test: int | None = None,
    ) -> dict[str, Any]:
        """Atomically stage approved test images + YOLO labels/YAML or MVTec ground-truth masks."""
        spec = self._get_spec(allowlist_key)
        verified_records = [
            verify_selection_record(
                selection_record_path=sel_p,
                run_registry=reg,
                spec=spec,
                baseline_registry_path=self.baseline_registry_path,
                project_root=self.project_root,
            )
            for sel_p, reg in selection_entries
        ]

        state = self.ledger.get_invocation_state(invocation_id)
        if state != "CALIBRATION_VERIFIED":
            raise TestStagingV5Error(
                f"Cannot stage final test in state {state!r}; expected 'CALIBRATION_VERIFIED'."
            )
        history = self.ledger.get_invocation_history(invocation_id)
        ckpt_evts = [e for e in history if e["body"]["state"] == "CHECKPOINT_SELECTED"]
        if not ckpt_evts:
            raise TestStagingV5Error("Missing CHECKPOINT_SELECTED ledger event.")
        expected_shas = [r["checkpoint_sha256"] for r in verified_records]
        logged_shas = [m["checkpoint_sha256"] for m in ckpt_evts[-1]["body"]["payload"].get("models", [])]
        if expected_shas != logged_shas:
            raise TestStagingV5Error("Selection record checkpoint hashes disagree with ledger CHECKPOINT_SELECTED.")

        if staging_dir.exists() or staging_dir.is_symlink():
            raise FileExistsError(f"Test staging directory already exists (duplicate staging forbidden): {staging_dir}")
        staging_dir.parent.mkdir(parents=True, exist_ok=True)
        _verify_no_links_in_ancestors(staging_dir.parent, self.project_root)

        _, adapted_rows = adapt_approved_manifest(
            allowlist_key,
            spec_override=spec,
            project_root=self.project_root,
        )
        test_rows = [r for r in adapted_rows if r.get("split") == "test"]
        if not test_rows or len(test_rows) != spec.expected_test_excluded:
            raise TestStagingV5Error(
                f"Test manifest count mismatch for {allowlist_key}: "
                f"found {len(test_rows)}, expected {spec.expected_test_excluded}"
            )
        normal_count = sum(1 for r in test_rows if r["defect_label"] == "good")
        anomaly_count = len(test_rows) - normal_count
        if expected_normal_test is not None and normal_count != expected_normal_test:
            raise TestStagingV5Error(f"Normal test count {normal_count} != expected {expected_normal_test}")
        if expected_anomaly_test is not None and anomaly_count != expected_anomaly_test:
            raise TestStagingV5Error(f"Anomalous test count {anomaly_count} != expected {expected_anomaly_test}")

        tmp_stage = staging_dir.parent / f".{staging_dir.name}.tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        tmp_stage.mkdir(parents=True, exist_ok=False)
        try:
            if allowlist_key == "YOLO_PROTOCOL_B":
                manifest_out = self._stage_yolo_into_tmp(
                    tmp_stage=tmp_stage,
                    final_staging_dir=staging_dir,
                    spec=spec,
                    test_rows=test_rows,
                    invocation_id=invocation_id,
                    verified_records=verified_records,
                )
            elif allowlist_key in {"PATCHCORE_A1", "PATCHCORE_A2"}:
                manifest_out = self._stage_patchcore_into_tmp(
                    tmp_stage=tmp_stage,
                    spec=spec,
                    test_rows=test_rows,
                    invocation_id=invocation_id,
                    verified_records=verified_records,
                )
            else:
                raise TestStagingV5Error(f"Unsupported allowlist_key for Revision 5 staging: {allowlist_key!r}")

            (tmp_stage / "STAGING_MANIFEST.json").write_text(
                json.dumps(manifest_out, indent=2), encoding="utf-8"
            )
            promotion_attempts = _promote_staging_dir_windows_safe(tmp_stage, staging_dir)
            manifest_out["promotion_attempts"] = promotion_attempts
        except Exception:
            if tmp_stage.exists():
                shutil.rmtree(tmp_stage, ignore_errors=True)
            raise

        self.ledger.append_event(
            invocation_id=invocation_id,
            experiment_id=spec.experiment_id,
            split_protocol=spec.protocol,
            state="TEST_STAGED",
            payload={
                "staging_dir": str(staging_dir),
                "staged_count": manifest_out["staged_count"],
                "staging_manifest_sha256": sha256_file(staging_dir / "STAGING_MANIFEST.json"),
            },
        )
        return manifest_out

    def _stage_yolo_into_tmp(
        self,
        *,
        tmp_stage: Path,
        final_staging_dir: Path,
        spec: ApprovedMaterializationSpec,
        test_rows: list[dict[str, str]],
        invocation_id: str,
        verified_records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if not spec.expected_class_mapping_relpath or not spec.expected_num_classes:
            raise TestStagingV5Error("YOLO_PROTOCOL_B spec missing class mapping configuration.")
        label_lookup, names_list = _load_yolo_labels_for_spec(
            project_root=self.project_root,
            class_mapping_relpath=spec.expected_class_mapping_relpath,
            audit_csv_relpath=self.yolo_audit_csv_relpath,
        )
        if len(names_list) != 73:
            raise TestStagingV5Error(f"Expected 73 class names in data.yaml, got {len(names_list)}")

        staged_files: list[dict[str, Any]] = []
        non_empty_labels = 0
        empty_labels = 0
        seen_stems: set[str] = set()

        for row in test_rows:
            rel_img = row["image_path"]
            src_img = _resolve_and_verify_source_file(
                self.project_root, rel_img, kind="YOLO test image"
            )

            stem = build_yolo_destination_stem(row)
            if stem in seen_stems:
                raise TestStagingV5Error(f"Collision detected in staged YOLO test stems: {stem!r}")
            seen_stems.add(stem)

            dst_img_rel = Path("images") / "test" / f"{stem}{src_img.suffix}"
            dst_img = _safe_child_path(tmp_stage, dst_img_rel)
            src_sha, dst_sha = _real_byte_copy(src_img, dst_img, expected_sha256=row["sha256"])

            lmeta = label_lookup.get(rel_img)
            if lmeta is None:
                raise TestStagingV5Error(f"YOLO label audit row missing for test image: {rel_img!r}")
            lstate = str(lmeta.get("label_file_state", "")).strip()
            lsrc_rel = str(lmeta.get("label_source_checked", "")).strip()
            is_good = row["defect_label"] == "good"

            dst_lbl_rel = Path("labels") / "test" / f"{stem}.txt"
            dst_lbl = _safe_child_path(tmp_stage, dst_lbl_rel)

            if is_good:
                if lstate == "LABEL_EXISTS_NON_EMPTY":
                    raise TestStagingV5Error(f"Normal test image has non-empty defect label: {rel_img!r}")
                if lstate == "LABEL_EXISTS_EMPTY" and lsrc_rel:
                    src_lbl = _resolve_and_verify_source_file(
                        self.project_root, lsrc_rel, kind="YOLO empty label"
                    )
                    _, dst_lbl_sha = _real_byte_copy(src_lbl, dst_lbl)
                elif lstate == "LABEL_DOES_NOT_EXIST":
                    dst_lbl_sha = _write_empty_file_verified(dst_lbl)
                else:
                    raise TestStagingV5Error(f"Unsupported normal test label state {lstate!r} for {rel_img!r}")
                empty_labels += 1
                lbl_origin = lsrc_rel or "SYNTHESIZED_EMPTY_BACKGROUND_0BYTE"
            else:
                if lstate != "LABEL_EXISTS_NON_EMPTY" or not lsrc_rel:
                    raise TestStagingV5Error(
                        f"Anomalous YOLO test image missing non-empty label (state={lstate!r}): {rel_img!r}"
                    )
                src_lbl = _resolve_and_verify_source_file(
                    self.project_root, lsrc_rel, kind="YOLO anomalous label"
                )
                _, dst_lbl_sha = _real_byte_copy(src_lbl, dst_lbl)
                non_empty_labels += 1
                lbl_origin = lsrc_rel

            staged_files.append(
                {
                    "image_id": row["image_id"],
                    "category": row["category"],
                    "defect_label": row["defect_label"],
                    "staged_relpath": dst_img_rel.as_posix(),
                    "source_sha256": src_sha,
                    "staged_sha256": dst_sha,
                    "staged_label_relpath": dst_lbl_rel.as_posix(),
                    "staged_label_sha256": dst_lbl_sha,
                    "label_state": lstate,
                    "label_origin": lbl_origin,
                }
            )

        data_yaml_doc = {
            "path": str(final_staging_dir.resolve()),
            "train": "images/test",
            "val": "images/test",
            "test": "images/test",
            "nc": 73,
            "names": names_list,
        }
        data_yaml_p = tmp_stage / "data.yaml"
        data_yaml_p.write_text(yaml.safe_dump(data_yaml_doc, sort_keys=False), encoding="utf-8")
        data_yaml_sha = sha256_file(data_yaml_p)

        return {
            "schema_version": "phase7_revision5.yolo_staging_manifest.v1",
            "invocation_id": invocation_id,
            "experiment_id": spec.experiment_id,
            "split_protocol": spec.protocol,
            "models": [
                {"model_id": r["model_id"], "checkpoint_sha256": r["checkpoint_sha256"]}
                for r in verified_records
            ],
            "staged_count": len(staged_files),
            "normal_background_count": empty_labels,
            "anomalous_label_count": non_empty_labels,
            "data_yaml_relpath": "data.yaml",
            "data_yaml_sha256": data_yaml_sha,
            "num_classes": 73,
            "staged_files": staged_files,
            "staged_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        }

    def _stage_patchcore_into_tmp(
        self,
        *,
        tmp_stage: Path,
        spec: ApprovedMaterializationSpec,
        test_rows: list[dict[str, str]],
        invocation_id: str,
        verified_records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        staged_files: list[dict[str, Any]] = []
        normal_count = 0
        anomaly_with_mask_count = 0
        seen_dst_paths: set[str] = set()

        for row in test_rows:
            cat = row["category"]
            defect = row["defect_label"]
            rel_img = row["image_path"]
            src_img = _resolve_and_verify_source_file(
                self.project_root, rel_img, kind="PatchCore test image"
            )

            dst_img_rel = Path(cat) / "test" / defect / f"{row['image_id']}_{src_img.name}"
            if dst_img_rel.as_posix() in seen_dst_paths:
                raise TestStagingV5Error(f"Duplicate staged PatchCore path: {dst_img_rel}")
            seen_dst_paths.add(dst_img_rel.as_posix())
            dst_img = _safe_child_path(tmp_stage, dst_img_rel)
            src_sha, dst_sha = _real_byte_copy(src_img, dst_img, expected_sha256=row["sha256"])

            if defect == "good":
                mask_rel_staged = None
                mask_sha = None
                normal_count += 1
            else:
                if self.mask_relpath_resolver is not None:
                    mask_src_rel = self.mask_relpath_resolver(row)
                else:
                    mask_src_rel = resolve_mvtec_mask_relpath(rel_img, category=cat, defect_label=defect)
                if not mask_src_rel:
                    raise TestStagingV5Error(f"Missing ground-truth mask resolution for anomalous image: {rel_img!r}")
                src_mask = _resolve_and_verify_source_file(
                    self.project_root, mask_src_rel, kind="PatchCore ground-truth mask"
                )
                dst_mask_rel = Path(cat) / "ground_truth" / defect / f"{row['image_id']}_{src_mask.name}"
                dst_mask = _safe_child_path(tmp_stage, dst_mask_rel)
                _, mask_sha = _real_byte_copy(src_mask, dst_mask)
                mask_rel_staged = dst_mask_rel.as_posix()
                anomaly_with_mask_count += 1

            staged_files.append(
                {
                    "image_id": row["image_id"],
                    "category": cat,
                    "defect_label": defect,
                    "is_anomaly": defect != "good",
                    "staged_relpath": dst_img_rel.as_posix(),
                    "source_sha256": src_sha,
                    "staged_sha256": dst_sha,
                    "staged_mask_relpath": mask_rel_staged,
                    "staged_mask_sha256": mask_sha,
                }
            )

        return {
            "schema_version": "phase7_revision5.patchcore_staging_manifest.v1",
            "invocation_id": invocation_id,
            "experiment_id": spec.experiment_id,
            "split_protocol": spec.protocol,
            "models": [
                {"model_id": r["model_id"], "checkpoint_sha256": r["checkpoint_sha256"]}
                for r in verified_records
            ],
            "staged_count": len(staged_files),
            "normal_count": normal_count,
            "anomalous_with_mask_count": anomaly_with_mask_count,
            "categories": sorted({r["category"] for r in staged_files}),
            "staged_files": staged_files,
            "staged_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        }

    def start_multi_model_evaluation(
        self,
        *,
        invocation_id: str,
        allowlist_key: str,
        selection_entries: list[tuple[Path, AppendOnlyRunRegistry]],
        staging_dir: Path,
    ) -> dict[str, Any]:
        """Re-verify every selection record, staged image, label, data.yaml, and mask before evaluation."""
        spec = self._get_spec(allowlist_key)
        verified_records = [
            verify_selection_record(
                selection_record_path=sel_p,
                run_registry=reg,
                spec=spec,
                baseline_registry_path=self.baseline_registry_path,
                project_root=self.project_root,
            )
            for sel_p, reg in selection_entries
        ]
        state = self.ledger.get_invocation_state(invocation_id)
        if state != "TEST_STAGED":
            raise TestStagingV5Error(f"Cannot start evaluation from state {state!r}; expected 'TEST_STAGED'.")

        manifest_p = staging_dir / "STAGING_MANIFEST.json"
        if not manifest_p.is_file():
            raise TestStagingV5Error(f"Missing STAGING_MANIFEST.json in {staging_dir}")
        st_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

        expected_pairs = [(r["model_id"], r["checkpoint_sha256"]) for r in verified_records]
        staged_pairs = [(m["model_id"], m["checkpoint_sha256"]) for m in st_manifest.get("models", [])]
        if expected_pairs != staged_pairs or st_manifest.get("staged_count", 0) <= 0:
            raise TestStagingV5Error("Staged manifest model provenance mismatch or zero staged count.")

        for item in st_manifest["staged_files"]:
            img_p = _safe_child_path(staging_dir, Path(item["staged_relpath"]))
            _assert_not_link(img_p)
            if not img_p.is_file() or sha256_file(img_p) != item["staged_sha256"]:
                raise TestStagingV5Error(f"Staged test image corrupted or tampered: {img_p}")

            lbl_rel = item.get("staged_label_relpath")
            if lbl_rel is not None:
                lbl_p = _safe_child_path(staging_dir, Path(lbl_rel))
                _assert_not_link(lbl_p)
                if not lbl_p.is_file() or sha256_file(lbl_p) != item["staged_label_sha256"]:
                    raise TestStagingV5Error(f"Staged test label corrupted or tampered: {lbl_p}")

            mask_rel = item.get("staged_mask_relpath")
            if mask_rel is not None:
                mask_p = _safe_child_path(staging_dir, Path(mask_rel))
                _assert_not_link(mask_p)
                if not mask_p.is_file() or sha256_file(mask_p) != item["staged_mask_sha256"]:
                    raise TestStagingV5Error(f"Staged ground-truth mask corrupted or tampered: {mask_p}")

        if "data_yaml_relpath" in st_manifest:
            dy_p = _safe_child_path(staging_dir, Path(st_manifest["data_yaml_relpath"]))
            _assert_not_link(dy_p)
            if not dy_p.is_file() or sha256_file(dy_p) != st_manifest["data_yaml_sha256"]:
                raise TestStagingV5Error(f"Staged data.yaml corrupted or tampered: {dy_p}")

        self.ledger.append_event(
            invocation_id=invocation_id,
            experiment_id=spec.experiment_id,
            split_protocol=spec.protocol,
            state="EVALUATION_RUNNING",
            payload={
                "models_count": len(verified_records),
                "verified_staged_count": len(st_manifest["staged_files"]),
            },
        )
        return st_manifest
