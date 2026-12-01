"""Phase 6C Revision 1 — Sealed Final-Test Evaluation Runner.

Only authorized entrypoint permitted to open SealedTestEvaluationGate and
stage/read final test splits after all checkpoints and calibrations are frozen.
Supports --dry-run (default) and --validate-only without opening test gates.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision1.non_destructive_materializer import (
    materialize_sealed_test_staging,
)
from experiments.csdei_v1.phase6C_revision1.sealed_test_evaluation_gate import (
    DEFAULT_LEDGER_PATH,
    FinalCheckpointSpec,
    SealedTestEvaluationGate,
)
from experiments.csdei_v1.phase6C_revision1.training_preflight import APPROVED_EXPERIMENTS
from scripts.registry.canonical_registry import sha256_file

EXPERIMENT_KEY_TO_ID = {
    "A1": "phase6c_patchcore_a1_mvtec_ref_v1",
    "A2": "phase6c_patchcore_a2_normal_cal_v1",
    "YOLO_B": "phase6c_yolo11s_protocol_b_clean_v1",
}


def validate_test_evaluation_plan(experiment_key: str) -> dict[str, Any]:
    exp_id = EXPERIMENT_KEY_TO_ID[experiment_key]
    cfg_path = APPROVED_EXPERIMENTS[exp_id]
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    gate = SealedTestEvaluationGate()
    ledger = gate._read_ledger()

    return {
        "mode": "DRY_RUN_SEALED_GATE_VERIFIED",
        "experiment_id": exp_id,
        "protocol": cfg["governance"]["split_protocol"],
        "config_path": str(cfg_path),
        "config_sha256": sha256_file(cfg_path),
        "manifest_path": str(PROJECT_ROOT / cfg["dataset"]["manifest_path"]),
        "manifest_sha256": cfg["dataset"]["manifest_sha256"],
        "gate_required": bool(cfg["evaluation"]["sealed_test_gate_required"]),
        "ledger_path": str(gate.ledger_path),
        "existing_invocations_for_experiment": sum(
            1 for inv in ledger["invocations"] if inv["experiment_id"] == exp_id
        ),
        "test_gate_opened": False,
        "test_evaluation_executed": False,
        "historical_exposure_disclosure": cfg["dataset"].get("historical_test_exposure_disclosure"),
    }


def execute_sealed_test_evaluation(
    *,
    experiment_key: str,
    checkpoints: list[FinalCheckpointSpec],
    operator_authorization: str,
    evaluator_version: str,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    staging_root: Path | None = None,
    eval_fn: Any = None,
) -> dict[str, Any]:
    """Open sealed test gate once, stage final test split, execute eval_fn, and record outcome."""
    exp_id = EXPERIMENT_KEY_TO_ID[experiment_key]
    cfg_path = APPROVED_EXPERIMENTS[exp_id]
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    manifest_path = PROJECT_ROOT / cfg["dataset"]["manifest_path"]
    gate = SealedTestEvaluationGate(ledger_path=ledger_path)

    invocation = gate.open_gate(
        experiment_id=exp_id,
        split_protocol=cfg["governance"]["split_protocol"],
        config_path=cfg_path,
        expected_config_sha256=sha256_file(cfg_path),
        manifest_path=manifest_path,
        expected_manifest_sha256=cfg["dataset"]["manifest_sha256"],
        checkpoints=checkpoints,
        evaluator_version=evaluator_version,
        operator_authorization=operator_authorization,
        calibration_frozen=True,
    )
    inv_id = invocation["invocation_id"]
    try:
        staging_info = None
        if staging_root is not None:
            staging_info = materialize_sealed_test_staging(
                protocol_id=cfg["governance"]["split_protocol"],
                dest_root=staging_root,
                manifest_path=manifest_path,
                expected_manifest_sha256=cfg["dataset"]["manifest_sha256"],
                gate_invocation_id=inv_id,
            )
        if eval_fn is None:
            raise RuntimeError("No concrete eval_fn callback supplied to execute_sealed_test_evaluation.")
        metrics_result = eval_fn(invocation=invocation, cfg=cfg, staging_info=staging_info)
        metrics_sha = sha256_file_bytes(json.dumps(metrics_result, sort_keys=True).encode("utf-8"))
        gate.mark_completed(inv_id, result_metrics_sha256=metrics_sha)
        return {
            "status": "COMPLETED",
            "invocation_id": inv_id,
            "experiment_id": exp_id,
            "metrics": metrics_result,
            "metrics_sha256": metrics_sha,
        }
    except Exception as exc:
        gate.mark_failed(inv_id, reason=str(exc))
        raise


def sha256_file_bytes(payload: bytes) -> str:
    import hashlib

    return hashlib.sha256(payload).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6C Revision 1 Sealed Final-Test Runner")
    parser.add_argument("--experiment", choices=["A1", "A2", "YOLO_B"], required=True)
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", default=True)
    mode_grp.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    print(json.dumps(validate_test_evaluation_plan(args.experiment), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
