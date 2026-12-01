"""Sealed Final-Test Evaluation Gate and Immutable Access Ledger.

Enforces programmatic separation between training/cal_val selection and final test access:
- Training & cal_val validation tools can verify test exclusion via assert_no_test_paths_in_training_workspace().
- Final test access is blocked unless open_gate() is called with explicit protocol, explicit
  operator authorization, matching config & manifest SHA-256 hashes, finalized cal_val-selected
  checkpoint hashes, and no prior COMPLETED or unreviewed FAILED invocation for that experiment.
- Every attempt writes its ledger record BEFORE any test files are read.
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

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.registry.canonical_registry import APPROVED_PROTOCOLS, RegistryIntegrityError, sha256_file

DEFAULT_LEDGER_PATH = (
    PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6C_runs" / "evaluation_access_ledger.json"
)


class TestGateError(RuntimeError):
    """Raised when unauthorized, repeated, unreviewed, or contaminated test access is attempted."""

    __test__ = False


@dataclass(frozen=True)
class FinalCheckpointSpec:
    model_id: str
    checkpoint_path: str
    checkpoint_sha256: str
    selection_split: str = "cal_val"
    seed: int | None = None


def assert_no_test_paths_in_training_workspace(
    *,
    workspace_dir: Path,
    manifest_path: Path,
    data_yaml_path: Path | None = None,
    project_root: Path = PROJECT_ROOT,
) -> None:
    """Fail closed if any official/Protocol-B test image or YAML 'test' key leaks into training."""
    with manifest_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    test_shas = {r["sha256"] for r in rows if r.get("eligible_final_eval") == "True"}
    test_names = {Path(r["relative_path"]).name for r in rows if r.get("eligible_final_eval") == "True"}

    if data_yaml_path is not None:
        if not data_yaml_path.is_file():
            raise FileNotFoundError(f"Training data.yaml not found: {data_yaml_path}")
        ydoc = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
        if "test" in ydoc and ydoc["test"]:
            raise TestGateError(f"Training dataset YAML must NOT define a 'test' entry: {data_yaml_path}")
        for key in ("train", "val"):
            if key not in ydoc:
                raise TestGateError(f"Training YAML missing '{key}': {data_yaml_path}")
            val_str = str(ydoc[key]).replace("\\", "/").lower()
            if "test" in val_str.split("/"):
                raise TestGateError(f"Training YAML '{key}' points to test path '{ydoc[key]}'!")

    # Check materialized SHA-256s in workspace do NOT intersect test_shas (except true identical pixel/sha? wait:
    # Phase 6A Rev 1 verified 0 exact SHA overlap between test and train/cal_val!)
    for p in workspace_dir.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(workspace_dir).as_posix().lower()
        if any(seg == "test" for seg in Path(rel).parts):
            raise TestGateError(f"Test directory found inside training workspace: {p}")
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            file_sha = sha256_file(p)
            if file_sha in test_shas:
                raise TestGateError(
                    f"Test image SHA-256 ({file_sha[:12]}) leaked into training workspace at {p}!"
                )
    del test_names, project_root


class SealedTestEvaluationGate:
    """Persistent append-only access ledger gating final test evaluation."""

    def __init__(self, ledger_path: Path = DEFAULT_LEDGER_PATH) -> None:
        self.ledger_path = ledger_path.resolve()

    def _read_ledger(self) -> dict[str, Any]:
        if not self.ledger_path.is_file():
            return {"schema_version": "phase6c_revision1.test_ledger.v1", "invocations": []}
        data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("invocations"), list):
            raise TestGateError(f"Malformed test evaluation ledger: {self.ledger_path}")
        return data

    def _write_ledger(self, data: dict[str, Any]) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.ledger_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def open_gate(
        self,
        *,
        experiment_id: str,
        split_protocol: str,
        config_path: Path,
        expected_config_sha256: str,
        manifest_path: Path,
        expected_manifest_sha256: str,
        checkpoints: list[FinalCheckpointSpec],
        evaluator_version: str,
        operator_authorization: str,
        calibration_frozen: bool = True,
    ) -> dict[str, Any]:
        """Record an authorized final-test invocation BEFORE reading any test images."""
        if operator_authorization != "EXPLICIT_AUTHORIZED_FINAL_TEST_EVALUATION":
            raise TestGateError(
                "Unauthorized final-test invocation rejected: explicit operator_authorization token required."
            )
        if split_protocol not in APPROVED_PROTOCOLS:
            raise RegistryIntegrityError(f"Unapproved protocol for final test evaluation: '{split_protocol}'")
        if not calibration_frozen:
            raise TestGateError("Final test evaluation blocked: calibration/model decisions must be frozen first.")
        if not checkpoints:
            raise TestGateError("Final test evaluation requires at least one finalized checkpoint record.")

        actual_cfg_sha = sha256_file(config_path)
        if actual_cfg_sha != expected_config_sha256:
            raise RegistryIntegrityError(
                f"Config SHA-256 mismatch at test gate: expected={expected_config_sha256}, actual={actual_cfg_sha}"
            )
        actual_manifest_sha = sha256_file(manifest_path)
        if actual_manifest_sha != expected_manifest_sha256:
            raise RegistryIntegrityError(
                f"Manifest SHA-256 mismatch at test gate: expected={expected_manifest_sha256}, actual={actual_manifest_sha}"
            )

        for ckpt in checkpoints:
            if ckpt.selection_split not in {"cal_val", "train_only_a1"}:
                raise TestGateError(
                    f"Checkpoint '{ckpt.model_id}' selection_split='{ckpt.selection_split}' violates cal_val-only rule."
                )
            ckpt_p = Path(ckpt.checkpoint_path)
            if not ckpt_p.is_file():
                raise FileNotFoundError(f"Finalized checkpoint missing for test evaluation: {ckpt_p}")
            live_sha = sha256_file(ckpt_p)
            if live_sha != ckpt.checkpoint_sha256:
                raise RegistryIntegrityError(
                    f"Checkpoint SHA-256 mismatch at test gate for '{ckpt.model_id}': "
                    f"expected={ckpt.checkpoint_sha256}, actual={live_sha}"
                )

        ledger = self._read_ledger()
        prior = [
            inv
            for inv in ledger["invocations"]
            if inv["experiment_id"] == experiment_id and inv["split_protocol"] == split_protocol
        ]
        for inv in prior:
            status = inv["status"]
            if status == "COMPLETED":
                raise TestGateError(
                    f"Repeated test evaluation blocked for '{experiment_id}' under '{split_protocol}' "
                    f"(already COMPLETED at invocation_id={inv['invocation_id']})."
                )
            if status == "IN_PROGRESS":
                raise TestGateError(
                    f"Test evaluation already IN_PROGRESS for '{experiment_id}' ({inv['invocation_id']})."
                )
            if status == "FAILED_REQUIRES_REVIEW" and not inv.get("reviewed_for_retry"):
                raise TestGateError(
                    f"Prior failed evaluation '{inv['invocation_id']}' is FAILED_REQUIRES_REVIEW; "
                    "record explicit documented review via record_review() before retrying."
                )

        invocation = {
            "invocation_id": f"eval_{uuid.uuid4().hex[:12]}",
            "timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "experiment_id": experiment_id,
            "split_protocol": split_protocol,
            "config_path": str(config_path),
            "config_sha256": actual_cfg_sha,
            "manifest_path": str(manifest_path),
            "manifest_sha256": actual_manifest_sha,
            "checkpoints": [asdict(c) for c in checkpoints],
            "evaluator_version": evaluator_version,
            "status": "IN_PROGRESS",
            "reviewed_for_retry": False,
            "failure_reason": None,
            "result_metrics_sha256": None,
        }
        ledger["invocations"].append(invocation)
        self._write_ledger(ledger)
        return invocation

    def mark_completed(self, invocation_id: str, result_metrics_sha256: str) -> None:
        ledger = self._read_ledger()
        for inv in ledger["invocations"]:
            if inv["invocation_id"] == invocation_id:
                if inv["status"] != "IN_PROGRESS":
                    raise TestGateError(f"Cannot complete invocation '{invocation_id}' with status={inv['status']}.")
                inv["status"] = "COMPLETED"
                inv["completed_at_utc"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
                inv["result_metrics_sha256"] = result_metrics_sha256
                self._write_ledger(ledger)
                return
        raise KeyError(f"Invocation ID not found in ledger: {invocation_id}")

    def mark_failed(self, invocation_id: str, reason: str) -> None:
        ledger = self._read_ledger()
        for inv in ledger["invocations"]:
            if inv["invocation_id"] == invocation_id:
                inv["status"] = "FAILED_REQUIRES_REVIEW"
                inv["failed_at_utc"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
                inv["failure_reason"] = str(reason)
                self._write_ledger(ledger)
                return
        raise KeyError(f"Invocation ID not found in ledger: {invocation_id}")

    def record_review(self, invocation_id: str, reviewer: str, justification: str) -> None:
        if not reviewer.strip() or not justification.strip():
            raise ValueError("Explicit reviewer name and justification are mandatory.")
        ledger = self._read_ledger()
        for inv in ledger["invocations"]:
            if inv["invocation_id"] == invocation_id:
                if inv["status"] != "FAILED_REQUIRES_REVIEW":
                    raise TestGateError("Only FAILED_REQUIRES_REVIEW invocations can be marked reviewed.")
                inv["reviewed_for_retry"] = True
                inv["review_note"] = {
                    "reviewer": reviewer,
                    "justification": justification,
                    "reviewed_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                }
                self._write_ledger(ledger)
                return
        raise KeyError(f"Invocation ID not found in ledger: {invocation_id}")
