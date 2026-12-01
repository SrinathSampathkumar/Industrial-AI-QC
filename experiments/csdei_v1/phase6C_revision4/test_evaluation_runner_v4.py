"""Phase 6C Revision 4 — Hardened Sealed Final-Test Evaluation Runner.

Directly invokes Revision 3 HardenedTestGate, HardenedTestLedger, AppendOnlyRunRegistry,
immutable Phase 6B baseline verifier, and approved_manifest_schema_adapter.

Strict production surface prohibitions (Section 8):
  - NO rows_override_for_test_only
  - NO arbitrary test-manifest paths
  - NO caller-supplied invocation IDs
  - NO caller-supplied checkpoint SHA-256 hashes
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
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
    EXPECTED_LOCK_MANIFEST_SHA256,
    _real_byte_copy,
)
from experiments.csdei_v1.phase6C_revision3.append_run_registry import AppendOnlyRunRegistry
from experiments.csdei_v1.phase6C_revision3.checkpoint_selection_evidence import verify_selection_record
from experiments.csdei_v1.phase6C_revision3.hardened_test_gate import (
    HardenedTestGate,
    HardenedTestGateError,
    _verify_no_links_in_ancestors,
)
from experiments.csdei_v1.phase6C_revision3.hardened_test_ledger import HardenedTestLedger
from experiments.csdei_v1.phase6C_revision3.immutable_baseline_registry import (
    PINNED_BASELINE_REGISTRY_SHA256,
    verify_baseline_registry_intact,
)
from experiments.csdei_v1.phase6C_revision3.workspace_integrity_verifier import _assert_not_link
from experiments.csdei_v1.phase6C_revision4.approved_manifest_schema_adapter import adapt_approved_manifest
from scripts.registry.canonical_registry import RegistryIntegrityError, sha256_file

DEFAULT_TEST_GATE_DIR = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6C_runs" / "sealed_test_gate"


class TestEvaluationRunnerV4Error(RegistryIntegrityError):
    """Raised when sealed test evaluation preconditions or security invariants fail."""


class SchemaAdaptedHardenedTestGate(HardenedTestGate):
    """HardenedTestGate bound cleanly to Phase 6A Revision 1 CSVs via approved_manifest_schema_adapter."""

    def stage_final_test(
        self,
        *,
        invocation_id: str,
        allowlist_key: str,
        selection_record_path: Path,
        staging_dir: Path,
    ) -> dict[str, Any]:
        spec = self._get_spec(allowlist_key)

        # Full Revision 3 pre-staging provenance re-verification against real source manifest hash
        sel_rec = verify_selection_record(
            selection_record_path=selection_record_path,
            run_registry=self.run_registry,
            spec=spec,
            baseline_registry_path=self.baseline_registry_path,
            project_root=self.project_root,
        )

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
        staging_dir.parent.mkdir(parents=True, exist_ok=True)
        _verify_no_links_in_ancestors(staging_dir.parent, self.project_root)

        # Read real Phase 6A manifest via approved schema adapter (no test image opened during validation)
        _, adapted_rows = adapt_approved_manifest(
            allowlist_key,
            spec_override=spec,
            project_root=self.project_root,
        )
        test_rows = [r for r in adapted_rows if r.get("split") == "test"]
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


def build_test_evaluation_dry_run_v4(
    allowlist_key: str,
    *,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Read-only sealed test readiness validation without opening test gates or reading test images."""
    if allowlist_key not in APPROVED_MATERIALIZATION_SPECS:
        raise TestEvaluationRunnerV4Error(f"Unapproved allowlist_key: {allowlist_key!r}")
    spec = APPROVED_MATERIALIZATION_SPECS[allowlist_key]

    baseline_sha = verify_baseline_registry_intact()
    lock_p = (
        project_root
        / "experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/config_lock_manifest.json"
    )
    if not lock_p.is_file() or sha256_file(lock_p) != EXPECTED_LOCK_MANIFEST_SHA256:
        raise TestEvaluationRunnerV4Error("config_lock_manifest.json SHA-256 verification failed.")
    cfg_p = project_root / spec.config_relpath
    if not cfg_p.is_file() or sha256_file(cfg_p) != spec.expected_config_sha256:
        raise TestEvaluationRunnerV4Error("Locked config SHA-256 verification failed.")
    yaml.safe_load(cfg_p.read_text(encoding="utf-8"))

    manifest_summary, _ = adapt_approved_manifest(allowlist_key, project_root=project_root)

    return {
        "runner": "test_evaluation_runner_v4",
        "mode": "DRY_RUN_ONLY",
        "allowlist_key": allowlist_key,
        "experiment_id": spec.experiment_id,
        "protocol": spec.protocol,
        "baseline_registry_sha256": baseline_sha,
        "baseline_registry_pinned_sha256": PINNED_BASELINE_REGISTRY_SHA256,
        "locked_config_sha256": spec.expected_config_sha256,
        "manifest_schema_adapter": manifest_summary.to_dict(),
        "test_gate_opened": False,
        "test_evaluation_executed": False,
    }


def _execute_eval_with_bound_spec(
    *,
    allowlist_key: str,
    spec: ApprovedMaterializationSpec,
    run_registry: AppendOnlyRunRegistry,
    selection_record_path: Path,
    ledger: HardenedTestLedger,
    staging_root: Path,
    eval_fn: Any,
    human_authorized_by: str,
    authorization_reason: str,
    baseline_registry_path: Path | None,
    project_root: Path,
) -> dict[str, Any]:
    root = project_root.resolve()
    baseline_sha = verify_baseline_registry_intact(registry_path=baseline_registry_path)
    run_registry.verify_and_load()
    ledger.verify_integrity()

    cfg_p = root / spec.config_relpath
    if not cfg_p.is_file() or sha256_file(cfg_p) != spec.expected_config_sha256:
        raise TestEvaluationRunnerV4Error(f"Locked config hash failed: {cfg_p}")

    manifest_summary, _ = adapt_approved_manifest(
        allowlist_key, spec_override=spec, project_root=root
    )
    verify_selection_record(
        selection_record_path=selection_record_path,
        run_registry=run_registry,
        spec=spec,
        baseline_registry_path=baseline_registry_path,
        project_root=root,
    )

    gate = SchemaAdaptedHardenedTestGate(
        ledger=ledger,
        run_registry=run_registry,
        allowlist_specs={allowlist_key: spec},
        baseline_registry_path=baseline_registry_path,
        project_root=root,
    )
    inv_id = gate.authorize_once(
        allowlist_key=allowlist_key,
        human_authorized_by=human_authorized_by,
        authorization_reason=authorization_reason,
    )
    stage_dest = staging_root / f"staged_{inv_id}"
    try:
        sel_rec = gate.verify_and_record_checkpoint_and_calibration(
            invocation_id=inv_id,
            allowlist_key=allowlist_key,
            selection_record_path=selection_record_path,
        )
        staged = gate.stage_final_test(
            invocation_id=inv_id,
            allowlist_key=allowlist_key,
            selection_record_path=selection_record_path,
            staging_dir=stage_dest,
        )
        st_manifest = gate.start_evaluation(
            invocation_id=inv_id,
            allowlist_key=allowlist_key,
            selection_record_path=selection_record_path,
            staging_dir=stage_dest,
        )
        eval_result = eval_fn(
            invocation_id=inv_id,
            model_id=sel_rec["model_id"],
            checkpoint_path=root / sel_rec["checkpoint_path"],
            checkpoint_sha256=sel_rec["checkpoint_sha256"],
            staging_dir=stage_dest,
            staging_manifest=st_manifest,
        )
        results_path = staging_root / f"results_{inv_id}.json"
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(
            json.dumps(
                {
                    "invocation_id": inv_id,
                    "experiment_id": spec.experiment_id,
                    "baseline_registry_sha256": baseline_sha,
                    "manifest_summary": manifest_summary.to_dict(),
                    "staged_count": staged["staged_count"],
                    "evaluation_result": eval_result,
                    "completed_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        gate.complete_evaluation(
            invocation_id=inv_id,
            allowlist_key=allowlist_key,
            results_artifact_path=results_path,
        )
        return {
            "status": "COMPLETED",
            "invocation_id": inv_id,
            "results_artifact_path": str(results_path),
            "results_artifact_sha256": sha256_file(results_path),
            "staged_count": staged["staged_count"],
        }
    except Exception as exc:
        gate.fail_evaluation(
            invocation_id=inv_id,
            allowlist_key=allowlist_key,
            failure_reason=str(exc),
        )
        raise


def evaluate_final_test_v4(
    *,
    allowlist_key: str,
    run_registry: AppendOnlyRunRegistry,
    selection_record_path: Path,
    ledger: HardenedTestLedger,
    staging_root: Path,
    eval_fn: Any,
    human_authorized_by: str,
    authorization_reason: str,
    baseline_registry_path: Path | None = None,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Production sealed final-test entry point locked strictly to APPROVED_MATERIALIZATION_SPECS."""
    if allowlist_key not in APPROVED_MATERIALIZATION_SPECS:
        raise TestEvaluationRunnerV4Error(f"Unapproved allowlist_key: {allowlist_key!r}")
    spec = APPROVED_MATERIALIZATION_SPECS[allowlist_key]
    return _execute_eval_with_bound_spec(
        allowlist_key=allowlist_key,
        spec=spec,
        run_registry=run_registry,
        selection_record_path=selection_record_path,
        ledger=ledger,
        staging_root=staging_root,
        eval_fn=eval_fn,
        human_authorized_by=human_authorized_by,
        authorization_reason=authorization_reason,
        baseline_registry_path=baseline_registry_path,
        project_root=project_root,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6C Revision 4 Sealed Test Evaluation Runner")
    parser.add_argument(
        "--experiment",
        choices=sorted(APPROVED_MATERIALIZATION_SPECS.keys()),
        required=True,
    )
    args = parser.parse_args()
    print(json.dumps(build_test_evaluation_dry_run_v4(args.experiment), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
