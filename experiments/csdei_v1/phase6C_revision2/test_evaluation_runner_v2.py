"""Phase 6C Revision 2 — Sealed Final-Test Evaluation Runner v2.

Sole component permitted to invoke SealedTestGateV2 state transitions and execute
one-shot frozen test evaluations after selection and calibration records verify.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
)
from experiments.csdei_v1.phase6C_revision2.sealed_test_gate_v2 import (
    OperatorConfirmation,
    SealedTestGateV2,
)
from experiments.csdei_v1.phase6C_revision2.tamper_evident_test_ledger import (
    default_external_key_path,
)

DEFAULT_LEDGER_JSONL = PROJECT_ROOT / "experiments/csdei_v1/phase6C_runs/evaluation_events.jsonl"
DEFAULT_ANCHOR_JSON = PROJECT_ROOT / "experiments/csdei_v1/phase6C_runs/audit_anchor.json"


class DeprecatedExecutionPathError(RuntimeError):
    """Raised when an obsolete Revision 2 production execution path is called."""


def validate_test_eval_v2_dry_run(allowlist_key: str) -> dict[str, Any]:
    spec = APPROVED_MATERIALIZATION_SPECS[allowlist_key]
    return {
        "mode": "DRY_RUN_SEALED_GATE_V2_VERIFIED",
        "allowlist_key": allowlist_key,
        "experiment_id": spec.experiment_id,
        "protocol": spec.protocol,
        "expected_config_sha256": spec.expected_config_sha256,
        "expected_manifest_sha256": spec.expected_manifest_sha256,
        "ledger_jsonl_target": str(DEFAULT_LEDGER_JSONL),
        "anchor_json_target": str(DEFAULT_ANCHOR_JSON),
        "external_key_default": str(default_external_key_path()),
        "test_gate_opened": False,
        "test_evaluation_executed": False,
    }


def execute_test_evaluation_v2(
    *,
    gate: SealedTestGateV2,
    allowlist_key: str,
    confirmation: OperatorConfirmation,
    selection_record_paths: list[Path],
    calibration_record_paths: list[Path],
    staging_dest: Path,
    eval_fn: Any,
    prior_failed_invocation_id: str | None = None,
    review_justification: str | None = None,
    rows_override_for_test_only: list[dict[str, str]] | None = None,
    expected_preprocessing_config_id: str | None = None,
) -> dict[str, Any]:
    raise DeprecatedExecutionPathError(
        "DEPRECATED_EXECUTION_PATH: test_evaluation_runner_v2.execute_test_evaluation_v2 "
        "is permanently disabled because it uses Revision 2 gate/ledger and exposes rows_override_for_test_only. "
        "Use experiments/csdei_v1/phase6C_revision4/test_evaluation_runner_v4.py."
    )

    # Historical Revision 2 execution code preserved below for reproducibility auditability:
    spec = APPROVED_MATERIALIZATION_SPECS[allowlist_key]
    inv_id = gate.initiate_invocation(
        experiment_id=spec.experiment_id,
        split_protocol=spec.protocol,
        prior_failed_invocation_id=prior_failed_invocation_id,
        review_justification=review_justification,
    )
    try:
        gate.authorize_invocation(invocation_id=inv_id, confirmation=confirmation, allowlist_key=allowlist_key)
        gate.verify_checkpoint_selection(invocation_id=inv_id, selection_record_paths=selection_record_paths)
        gate.verify_calibration(
            invocation_id=inv_id,
            calibration_record_paths=calibration_record_paths,
            expected_preprocessing_config_id=expected_preprocessing_config_id,
        )
        staged = gate.stage_final_test(
            invocation_id=inv_id,
            staging_dest=staging_dest,
            rows_override_for_test_only=rows_override_for_test_only,
        )
        gate.start_evaluation(invocation_id=inv_id)
        metrics = eval_fn(invocation_id=inv_id, staging_info=staged)
        metrics_sha = hashlib.sha256(json.dumps(metrics, sort_keys=True).encode("utf-8")).hexdigest()
        gate.complete_evaluation(invocation_id=inv_id, result_metrics_sha256=metrics_sha)
        return {"status": "COMPLETED", "invocation_id": inv_id, "metrics": metrics, "metrics_sha256": metrics_sha}
    except Exception as exc:
        gate.fail_evaluation(invocation_id=inv_id, reason=str(exc))
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6C Revision 2 Sealed Test Evaluation Runner")
    parser.add_argument("--experiment", choices=list(APPROVED_MATERIALIZATION_SPECS.keys()), required=True)
    parser.add_argument("--dry-run", action="store_true", default=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    print(json.dumps(validate_test_eval_v2_dry_run(args.experiment), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
