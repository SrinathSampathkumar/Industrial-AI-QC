"""Hardened Sealed Test Gate & Provenance Re-Verifier (Phase 6C Revision 3).

Production APIs NEVER accept rows_override_for_test_only.
Test manifests come strictly from allowlist specs (with synthetic test specs
injectable only via ApprovedMaterializationSpec in isolated pytest suites), and
empty test manifests (expected_test_excluded <= 0 or 0 staged files) are refused.

Re-verifies ALL baseline, run-registry, config, manifest, checkpoint, selection,
and calibration provenance IMMEDIATELY prior to staging AND prior to evaluation,
with per-invocation ledger synchronization across concurrent processes.
"""

from __future__ import annotations

import csv
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
    ApprovedMaterializationSpec,
    _real_byte_copy,
)
from experiments.csdei_v1.phase6C_revision3.append_run_registry import AppendOnlyRunRegistry
from experiments.csdei_v1.phase6C_revision3.checkpoint_selection_evidence import verify_selection_record
from experiments.csdei_v1.phase6C_revision3.hardened_test_ledger import (
    HardenedLedgerError,
    HardenedTestLedger,
)
from experiments.csdei_v1.phase6C_revision3.workspace_integrity_verifier import (
    WorkspaceIntegrityError,
    _assert_not_link,
)
from scripts.registry.canonical_registry import RegistryIntegrityError, sha256_file


def _verify_no_links_in_ancestors(target_dir: Path, stop_at: Path) -> None:
    cur = target_dir.resolve()
    stop_res = stop_at.resolve()
    while True:
        _assert_not_link(cur)
        if cur == stop_res or cur.parent == cur:
            break
        cur = cur.parent


class HardenedTestGateError(RegistryIntegrityError):
    """Raised on unauthorized evaluation, empty test manifests, or pre-stage/eval verification failure."""


class HardenedTestGate:
    """Authoritative sealed final-test authorization, staging, and execution gate."""

    def __init__(
        self,
        *,
        ledger: HardenedTestLedger,
        run_registry: AppendOnlyRunRegistry,
        allowlist_specs: dict[str, ApprovedMaterializationSpec] | None = None,
        baseline_registry_path: Path | None = None,
        project_root: Path | None = None,
    ) -> None:
        self.ledger = ledger
        self.run_registry = run_registry
        self.allowlist_specs = allowlist_specs if allowlist_specs is not None else APPROVED_MATERIALIZATION_SPECS
        self.baseline_registry_path = baseline_registry_path
        self.project_root = (project_root or run_registry.project_root).resolve()

    def _get_spec(self, allowlist_key: str) -> ApprovedMaterializationSpec:
        spec = self.allowlist_specs.get(allowlist_key)
        if spec is None:
            raise HardenedTestGateError(f"Unapproved allowlist_key: {allowlist_key!r}")
        if spec.expected_test_excluded <= 0:
            raise HardenedTestGateError(
                f"Invalid spec {allowlist_key!r}: expected_test_excluded must be > 0."
            )
        return spec

    def authorize_once(
        self,
        *,
        allowlist_key: str,
        human_authorized_by: str,
        authorization_reason: str,
        invocation_id: str | None = None,
    ) -> str:
        """Create and exclusively lock ONE evaluation invocation for (experiment_id, split_protocol)."""
        if not human_authorized_by.strip() or not authorization_reason.strip():
            raise HardenedTestGateError("human_authorized_by and authorization_reason are mandatory.")
        spec = self._get_spec(allowlist_key)
        inv_id = invocation_id or f"inv_{spec.experiment_id}_{uuid.uuid4().hex[:10]}"

        # Verify manifest integrity before creating invocation
        m_path = self.project_root / spec.manifest_relpath
        if not m_path.is_file() or sha256_file(m_path) != spec.expected_manifest_sha256:
            raise HardenedTestGateError(f"Manifest integrity check failed for {m_path}")

        self.ledger.append_event(
            invocation_id=inv_id,
            experiment_id=spec.experiment_id,
            split_protocol=spec.protocol,
            state="PENDING",
            payload={
                "allowlist_key": allowlist_key,
                "config_sha256": spec.expected_config_sha256,
                "manifest_sha256": spec.expected_manifest_sha256,
            },
        )
        self.ledger.append_event(
            invocation_id=inv_id,
            experiment_id=spec.experiment_id,
            split_protocol=spec.protocol,
            state="AUTHORIZED",
            payload={
                "human_authorized_by": human_authorized_by,
                "authorization_reason": authorization_reason,
            },
        )
        return inv_id

    def verify_and_record_checkpoint_and_calibration(
        self,
        *,
        invocation_id: str,
        allowlist_key: str,
        selection_record_path: Path,
    ) -> dict[str, Any]:
        """Re-verify selection record & calibration provenance and advance ledger to CALIBRATION_VERIFIED."""
        spec = self._get_spec(allowlist_key)
        sel_rec = verify_selection_record(
            selection_record_path=selection_record_path,
            run_registry=self.run_registry,
            spec=spec,
            baseline_registry_path=self.baseline_registry_path,
            project_root=self.project_root,
        )
        self.ledger.append_event(
            invocation_id=invocation_id,
            experiment_id=spec.experiment_id,
            split_protocol=spec.protocol,
            state="CHECKPOINT_SELECTED",
            payload={
                "record_id": sel_rec["record_id"],
                "model_id": sel_rec["model_id"],
                "checkpoint_sha256": sel_rec["checkpoint_sha256"],
                "selection_metric": sel_rec["selection_metric"],
                "selection_value": sel_rec["selection_value"],
            },
        )
        self.ledger.append_event(
            invocation_id=invocation_id,
            experiment_id=spec.experiment_id,
            split_protocol=spec.protocol,
            state="CALIBRATION_VERIFIED",
            payload={
                "calibration_record_id": sel_rec.get("calibration_record_id"),
                "calibration_record_sha256": sel_rec.get("calibration_record_sha256"),
                "cal_val_result_artifact_sha256": sel_rec.get("cal_val_result_artifact_sha256"),
            },
        )
        return sel_rec

    def stage_final_test(
        self,
        *,
        invocation_id: str,
        allowlist_key: str,
        selection_record_path: Path,
        staging_dir: Path,
    ) -> dict[str, Any]:
        """Re-verify full provenance and atomically stage ONLY real test split images/labels."""
        spec = self._get_spec(allowlist_key)

        # Mandatory pre-staging cryptographic & registry re-verification
        sel_rec = verify_selection_record(
            selection_record_path=selection_record_path,
            run_registry=self.run_registry,
            spec=spec,
            baseline_registry_path=self.baseline_registry_path,
            project_root=self.project_root,
        )

        # Must be in CALIBRATION_VERIFIED state and match exact model/checkpoint
        state = self.ledger.get_invocation_state(invocation_id)
        if state != "CALIBRATION_VERIFIED":
            raise HardenedTestGateError(
                f"Cannot stage final test in state {state!r}; expected 'CALIBRATION_VERIFIED'."
            )
        history = self.ledger.get_invocation_history(invocation_id)
        ckpt_evts = [e for e in history if e["body"]["state"] == "CHECKPOINT_SELECTED"]
        if not ckpt_evts or ckpt_evts[-1]["body"]["payload"]["checkpoint_sha256"] != sel_rec["checkpoint_sha256"]:
            raise HardenedTestGateError("Selection record checkpoint_sha256 disagrees with ledger CHECKPOINT_SELECTED.")

        if staging_dir.exists():
            raise FileExistsError(f"Test staging directory already exists: {staging_dir}")
        _verify_no_links_in_ancestors(staging_dir.parent, self.project_root)

        m_path = self.project_root / spec.manifest_relpath
        with m_path.open("r", encoding="utf-8", newline="") as fh:
            test_rows = [r for r in csv.DictReader(fh) if r.get("split") == "test"]

        if not test_rows or len(test_rows) != spec.expected_test_excluded:
            raise HardenedTestGateError(
                f"Refusing empty or mismatched test staging: found {len(test_rows)} test rows, "
                f"expected {spec.expected_test_excluded}."
            )

        tmp_stage = staging_dir.parent / f".{staging_dir.name}.tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        tmp_stage.mkdir(parents=True, exist_ok=False)
        staged_files: list[dict[str, str]] = []
        for row in test_rows:
            src_img = (self.project_root / row["image_path"]).resolve()
            _assert_not_link(src_img)
            if not src_img.is_file():
                raise HardenedTestGateError(f"Source test image missing: {src_img}")
            dst_img = tmp_stage / "images" / f"{row['image_id']}{src_img.suffix}"
            src_sha, dst_sha = _real_byte_copy(src_img, dst_img, expected_sha256=row["sha256"])
            staged_files.append(
                {
                    "image_id": row["image_id"],
                    "category": row["category"],
                    "defect_label": row["defect_label"],
                    "staged_relpath": dst_img.relative_to(tmp_stage).as_posix(),
                    "source_sha256": src_sha,
                    "staged_sha256": dst_sha,
                }
            )

        if not staged_files:
            raise HardenedTestGateError("Zero test images staged; aborting.")

        manifest_out = {
            "invocation_id": invocation_id,
            "experiment_id": spec.experiment_id,
            "split_protocol": spec.protocol,
            "model_id": sel_rec["model_id"],
            "checkpoint_sha256": sel_rec["checkpoint_sha256"],
            "staged_count": len(staged_files),
            "staged_files": staged_files,
            "staged_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        }
        (tmp_stage / "STAGING_MANIFEST.json").write_text(json.dumps(manifest_out, indent=2), encoding="utf-8")
        os.replace(tmp_stage, staging_dir)

        self.ledger.append_event(
            invocation_id=invocation_id,
            experiment_id=spec.experiment_id,
            split_protocol=spec.protocol,
            state="TEST_STAGED",
            payload={
                "staging_dir": str(staging_dir),
                "staged_count": len(staged_files),
                "staging_manifest_sha256": sha256_file(staging_dir / "STAGING_MANIFEST.json"),
            },
        )
        return manifest_out

    def start_evaluation(
        self,
        *,
        invocation_id: str,
        allowlist_key: str,
        selection_record_path: Path,
        staging_dir: Path,
    ) -> dict[str, Any]:
        """Re-verify ALL provenance and staged test hashes immediately before starting evaluation."""
        spec = self._get_spec(allowlist_key)
        sel_rec = verify_selection_record(
            selection_record_path=selection_record_path,
            run_registry=self.run_registry,
            spec=spec,
            baseline_registry_path=self.baseline_registry_path,
            project_root=self.project_root,
        )
        state = self.ledger.get_invocation_state(invocation_id)
        if state != "TEST_STAGED":
            raise HardenedTestGateError(f"Cannot start_evaluation from state {state!r}; expected 'TEST_STAGED'.")

        manifest_p = staging_dir / "STAGING_MANIFEST.json"
        if not manifest_p.is_file():
            raise HardenedTestGateError(f"Missing STAGING_MANIFEST.json in {staging_dir}")
        st_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        if st_manifest.get("staged_count", 0) <= 0 or st_manifest.get("checkpoint_sha256") != sel_rec["checkpoint_sha256"]:
            raise HardenedTestGateError("Staged manifest mismatch or zero staged count.")

        # Re-verify every staged test file SHA-256 on disk right before evaluation
        for item in st_manifest["staged_files"]:
            fp = staging_dir / item["staged_relpath"]
            _assert_not_link(fp)
            if not fp.is_file() or sha256_file(fp) != item["staged_sha256"]:
                raise HardenedTestGateError(f"Staged test image corrupted or tampered: {fp}")

        self.ledger.append_event(
            invocation_id=invocation_id,
            experiment_id=spec.experiment_id,
            split_protocol=spec.protocol,
            state="EVALUATION_RUNNING",
            payload={
                "model_id": sel_rec["model_id"],
                "checkpoint_sha256": sel_rec["checkpoint_sha256"],
                "verified_staged_count": len(st_manifest["staged_files"]),
            },
        )
        return st_manifest

    def complete_evaluation(
        self,
        *,
        invocation_id: str,
        allowlist_key: str,
        results_artifact_path: Path,
    ) -> dict[str, Any]:
        spec = self._get_spec(allowlist_key)
        if not results_artifact_path.is_file():
            raise HardenedTestGateError(f"Results artifact missing: {results_artifact_path}")
        res_sha = sha256_file(results_artifact_path)
        return self.ledger.append_event(
            invocation_id=invocation_id,
            experiment_id=spec.experiment_id,
            split_protocol=spec.protocol,
            state="COMPLETED",
            payload={
                "results_artifact_path": str(results_artifact_path),
                "results_artifact_sha256": res_sha,
            },
        )

    def fail_evaluation(
        self,
        *,
        invocation_id: str,
        allowlist_key: str,
        failure_reason: str,
    ) -> dict[str, Any]:
        spec = self._get_spec(allowlist_key)
        return self.ledger.append_event(
            invocation_id=invocation_id,
            experiment_id=spec.experiment_id,
            split_protocol=spec.protocol,
            state="FAILED_REQUIRES_REVIEW",
            payload={"failure_reason": failure_reason},
        )
