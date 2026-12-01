"""Sealed Final-Test Evaluation Gate v2 (Phase 6C Revision 2).

Enforces the strict 7-state machine backed by TamperEvidentTestLedger:
    PENDING -> AUTHORIZED -> CHECKPOINT_SELECTED -> CALIBRATION_VERIFIED
            -> TEST_STAGED -> EVALUATION_RUNNING -> COMPLETED
    (any stage -> FAILED_REQUIRES_REVIEW)

Zero state skips permitted; invocation IDs are generated internally; caller
assertions ('calibration_frozen=True', 'selection_split=cal_val') are ignored
in favor of cryptographic registered checkpoint-selection and calibration records.
"""

from __future__ import annotations

import csv
import json
import sys
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
    MaterializationV2Error,
    _real_byte_copy,
)
from experiments.csdei_v1.phase6C_revision2.registered_calibration_manager import (
    verify_calibration_for_test_gate,
)
from experiments.csdei_v1.phase6C_revision2.registered_checkpoint_selector import (
    verify_checkpoint_selection_record,
)
from experiments.csdei_v1.phase6C_revision2.tamper_evident_test_ledger import (
    LedgerTamperOrStateError,
    TamperEvidentTestLedger,
)
from scripts.registry.calibration import RuntimeMode
from scripts.registry.canonical_registry import (
    APPROVED_PROTOCOLS,
    CanonicalModelRegistry,
    RegistryIntegrityError,
    sha256_file,
)


class SealedTestGateV2Error(RuntimeError):
    """Raised when test-gate authorization, state transition, or provenance fails."""


@dataclass(frozen=True)
class OperatorConfirmation:
    operator_id: str
    experiment_id: str
    split_protocol: str
    frozen_config_hash: str
    dataset_manifest_hash: str
    selected_checkpoints: dict[str, str]  # model_id -> checkpoint_sha256
    calibration_artifacts: dict[str, str]  # artifact_id -> artifact_sha256 (empty only for A1)
    approved_evaluation_attempts: int
    confirmation_phrase: str


class SealedTestGateV2:
    """Cryptographically tamper-evident workflow gate protecting final test splits."""

    def __init__(
        self,
        *,
        ledger_path: Path,
        anchor_path: Path,
        key_path: Path | None = None,
        use_dpapi: bool = True,
        registry: CanonicalModelRegistry | None = None,
        project_root: Path = PROJECT_ROOT,
    ) -> None:
        self.project_root = project_root
        self.ledger = TamperEvidentTestLedger(
            ledger_path=ledger_path,
            anchor_path=anchor_path,
            key_path=key_path,
            use_dpapi=use_dpapi,
        )
        self._registry = registry

    def _get_registry(self) -> CanonicalModelRegistry:
        if self._registry is not None:
            return self._registry
        return CanonicalModelRegistry(
            self.project_root / "experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json",
            mode=RuntimeMode.CLEAN_RESEARCH,
            project_root=self.project_root,
        )

    def initiate_invocation(
        self,
        *,
        experiment_id: str,
        split_protocol: str,
        review_justification: str | None = None,
        prior_failed_invocation_id: str | None = None,
    ) -> str:
        """Generate a unique gate invocation_id in PENDING state."""
        if split_protocol not in APPROVED_PROTOCOLS:
            raise RegistryIntegrityError(f"Unapproved protocol for test gate: {split_protocol!r}")
        if not any(s.experiment_id == experiment_id for s in APPROVED_MATERIALIZATION_SPECS.values()):
            raise SealedTestGateV2Error(f"Unapproved experiment_id: {experiment_id!r}")

        if prior_failed_invocation_id:
            prev_state = self.ledger.get_invocation_state(prior_failed_invocation_id)
            if prev_state != "FAILED_REQUIRES_REVIEW":
                raise SealedTestGateV2Error(
                    f"Prior invocation {prior_failed_invocation_id} is {prev_state!r}, not FAILED_REQUIRES_REVIEW."
                )
            if not review_justification or not review_justification.strip():
                raise SealedTestGateV2Error("Explicit review_justification is required to retry failed invocation.")
            # Advance the reviewed prior failed ID back through PENDING or issue new ID linked to reviewed failure
            self.ledger.append_event(
                invocation_id=prior_failed_invocation_id,
                experiment_id=experiment_id,
                split_protocol=split_protocol,
                state="PENDING",
                payload={"review_justification": review_justification, "reopened_after_review": True},
            )
            return prior_failed_invocation_id

        invocation_id = f"inv_{uuid.uuid4().hex[:16]}"
        self.ledger.append_event(
            invocation_id=invocation_id,
            experiment_id=experiment_id,
            split_protocol=split_protocol,
            state="PENDING",
            payload={"created_by": "SealedTestGateV2"},
        )
        return invocation_id

    def authorize_invocation(
        self,
        *,
        invocation_id: str,
        confirmation: OperatorConfirmation,
        allowlist_key: str,
    ) -> dict[str, Any]:
        """Transition PENDING -> AUTHORIZED after verifying operator confirmation & locked hashes."""
        state = self.ledger.get_invocation_state(invocation_id)
        if state != "PENDING":
            raise SealedTestGateV2Error(f"Cannot authorize invocation {invocation_id}: current state={state!r}")

        if allowlist_key not in APPROVED_MATERIALIZATION_SPECS:
            raise SealedTestGateV2Error(f"Unapproved allowlist_key {allowlist_key!r}")
        spec = APPROVED_MATERIALIZATION_SPECS[allowlist_key]

        if confirmation.confirmation_phrase != "CONFIRM_FROZEN_FINAL_TEST_EVALUATION":
            raise SealedTestGateV2Error("Invalid confirmation_phrase; explicit human confirmation required.")
        if not confirmation.operator_id.strip():
            raise SealedTestGateV2Error("Explicit operator_id is required.")
        if confirmation.approved_evaluation_attempts != 1:
            raise SealedTestGateV2Error(
                f"approved_evaluation_attempts must be 1 for single-shot final test evaluation, got {confirmation.approved_evaluation_attempts}"
            )
        if confirmation.experiment_id != spec.experiment_id or confirmation.split_protocol != spec.protocol:
            raise SealedTestGateV2Error("Operator confirmation experiment_id/protocol disagrees with allowlist spec.")

        cfg_path = self.project_root / spec.config_relpath
        manifest_path = self.project_root / spec.manifest_relpath
        live_cfg_sha = sha256_file(cfg_path)
        live_manifest_sha = sha256_file(manifest_path)

        if live_cfg_sha != spec.expected_config_sha256 or confirmation.frozen_config_hash != live_cfg_sha:
            raise RegistryIntegrityError("Config hash mismatch between confirmation, locked spec, and disk.")
        if live_manifest_sha != spec.expected_manifest_sha256 or confirmation.dataset_manifest_hash != live_manifest_sha:
            raise RegistryIntegrityError("Manifest hash mismatch between confirmation, locked spec, and disk.")
        if not confirmation.selected_checkpoints:
            raise SealedTestGateV2Error("Operator confirmation must name selected_checkpoints with SHA-256 digests.")

        return self.ledger.append_event(
            invocation_id=invocation_id,
            experiment_id=spec.experiment_id,
            split_protocol=spec.protocol,
            state="AUTHORIZED",
            payload={
                "allowlist_key": allowlist_key,
                "confirmation": asdict(confirmation),
            },
        )

    def verify_checkpoint_selection(
        self,
        *,
        invocation_id: str,
        selection_record_paths: list[Path],
    ) -> dict[str, Any]:
        """Transition AUTHORIZED -> CHECKPOINT_SELECTED via registered selection records."""
        hist = self.ledger.get_invocation_history(invocation_id)
        if not hist or hist[-1]["body"]["state"] != "AUTHORIZED":
            raise SealedTestGateV2Error(
                f"verify_checkpoint_selection requires AUTHORIZED state, got {hist[-1]['body']['state'] if hist else None!r}"
            )
        auth_payload = hist[-1]["body"]["payload"]["confirmation"]
        exp_id = auth_payload["experiment_id"]
        proto = auth_payload["split_protocol"]
        cfg_hash = auth_payload["frozen_config_hash"]
        manifest_hash = auth_payload["dataset_manifest_hash"]
        expected_ckpts: dict[str, str] = dict(auth_payload["selected_checkpoints"])

        if len(selection_record_paths) != len(expected_ckpts):
            raise SealedTestGateV2Error(
                f"Expected {len(expected_ckpts)} checkpoint selection record(s), got {len(selection_record_paths)}."
            )

        creg = self._get_registry()
        verified_recs = []
        seen_ids: set[str] = set()
        for rp in selection_record_paths:
            raw = json.loads(rp.read_text(encoding="utf-8")) if rp.is_file() else {}
            mid = raw.get("model_id", "")
            if mid not in expected_ckpts:
                raise SealedTestGateV2Error(f"Selection record references unexpected model_id {mid!r}.")
            rec = verify_checkpoint_selection_record(
                record_path=rp,
                registry=creg,
                expected_experiment_id=exp_id,
                expected_protocol=proto,
                expected_config_hash=cfg_hash,
                expected_manifest_hash=manifest_hash,
                expected_model_id=mid,
                expected_checkpoint_sha256=expected_ckpts[mid],
            )
            seen_ids.add(mid)
            verified_recs.append({"model_id": mid, "record_hash": sha256_file(rp), "checkpoint_sha256": rec["checkpoint_sha256"]})

        if seen_ids != set(expected_ckpts.keys()):
            raise SealedTestGateV2Error("Missing checkpoint selection record for one or more authorized checkpoints.")

        return self.ledger.append_event(
            invocation_id=invocation_id,
            experiment_id=exp_id,
            split_protocol=proto,
            state="CHECKPOINT_SELECTED",
            payload={"verified_selections": verified_recs},
        )

    def verify_calibration(
        self,
        *,
        invocation_id: str,
        calibration_record_paths: list[Path],
        expected_preprocessing_config_id: str | None = None,
    ) -> dict[str, Any]:
        """Transition CHECKPOINT_SELECTED -> CALIBRATION_VERIFIED."""
        hist = self.ledger.get_invocation_history(invocation_id)
        if not hist or hist[-1]["body"]["state"] != "CHECKPOINT_SELECTED":
            raise SealedTestGateV2Error(
                f"verify_calibration requires CHECKPOINT_SELECTED state, got {hist[-1]['body']['state'] if hist else None!r}"
            )
        auth_evt = next(e for e in hist if e["body"]["state"] == "AUTHORIZED")
        conf = auth_evt["body"]["payload"]["confirmation"]
        exp_id = conf["experiment_id"]
        proto = conf["split_protocol"]
        manifest_hash = conf["dataset_manifest_hash"]
        expected_models = dict(conf["selected_checkpoints"])
        expected_cal_arts = dict(conf["calibration_artifacts"])

        creg = self._get_registry()
        if proto == "CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY" and not calibration_record_paths:
            # YOLO Protocol B object detector uses fixed eval conf/iou locked in config (no PatchCore threshold JSON)
            if expected_cal_arts:
                raise SealedTestGateV2Error("Expected calibration_artifacts paths missing for Protocol B.")
            verified = []
        else:
            verified = verify_calibration_for_test_gate(
                split_protocol=proto,
                calibration_record_paths=calibration_record_paths,
                registry=creg,
                expected_models=expected_models,
                expected_manifest_hash=manifest_hash,
                expected_preprocessing_config_id=expected_preprocessing_config_id,
            )
            found_arts = {v["calibration_result_artifact_id"]: v["calibration_result_artifact_hash"] for v in verified}
            if found_arts != expected_cal_arts:
                raise SealedTestGateV2Error("Verified calibration artifact hashes differ from authorized confirmation.")

        return self.ledger.append_event(
            invocation_id=invocation_id,
            experiment_id=exp_id,
            split_protocol=proto,
            state="CALIBRATION_VERIFIED",
            payload={"verified_calibration_count": len(verified)},
        )

    def stage_final_test(
        self,
        *,
        invocation_id: str,
        staging_dest: Path,
        rows_override_for_test_only: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Transition CALIBRATION_VERIFIED -> TEST_STAGED after full live ledger verification."""
        hist = self.ledger.get_invocation_history(invocation_id)
        if not hist:
            raise SealedTestGateV2Error(f"Forged or unknown invocation_id rejected: {invocation_id!r}")
        if hist[-1]["body"]["state"] != "CALIBRATION_VERIFIED":
            raise SealedTestGateV2Error(
                f"Cannot stage test split: invocation {invocation_id} state={hist[-1]['body']['state']!r} (expected CALIBRATION_VERIFIED)."
            )
        auth_evt = next(e for e in hist if e["body"]["state"] == "AUTHORIZED")
        allowlist_key = auth_evt["body"]["payload"]["allowlist_key"]
        spec = APPROVED_MATERIALIZATION_SPECS[allowlist_key]
        conf = auth_evt["body"]["payload"]["confirmation"]

        # Re-verify config & manifest SHA-256 right before touching test split
        cfg_sha = sha256_file(self.project_root / spec.config_relpath)
        manifest_p = self.project_root / spec.manifest_relpath
        man_sha = sha256_file(manifest_p)
        if cfg_sha != conf["frozen_config_hash"] or man_sha != conf["dataset_manifest_hash"]:
            raise RegistryIntegrityError("Config or manifest modified after authorization; test staging aborted.")

        if staging_dest.exists():
            raise FileExistsError(f"Refusing to overwrite test staging directory: {staging_dest}")
        staging_dest.mkdir(parents=True, exist_ok=False)

        if rows_override_for_test_only is not None:
            rows = rows_override_for_test_only
        else:
            with manifest_p.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))

        test_rows = [r for r in rows if r.get("eligible_final_eval") == "True"]
        copied = 0
        for r in test_rows:
            src = self.project_root / r["relative_path"]
            dst = staging_dest / r["category"] / r["defect_class"] / src.name
            _real_byte_copy(src, dst, expected_sha256=r["sha256"])
            copied += 1

        self.ledger.append_event(
            invocation_id=invocation_id,
            experiment_id=spec.experiment_id,
            split_protocol=spec.protocol,
            state="TEST_STAGED",
            payload={"staging_dest": str(staging_dest), "test_images_staged": copied},
        )
        return {"invocation_id": invocation_id, "test_images_staged": copied, "staging_dest": str(staging_dest)}

    def start_evaluation(self, *, invocation_id: str) -> dict[str, Any]:
        hist = self.ledger.get_invocation_history(invocation_id)
        if not hist or hist[-1]["body"]["state"] != "TEST_STAGED":
            raise SealedTestGateV2Error("start_evaluation requires TEST_STAGED state.")
        last = hist[-1]["body"]
        return self.ledger.append_event(
            invocation_id=invocation_id,
            experiment_id=last["experiment_id"],
            split_protocol=last["split_protocol"],
            state="EVALUATION_RUNNING",
            payload={},
        )

    def complete_evaluation(self, *, invocation_id: str, result_metrics_sha256: str) -> dict[str, Any]:
        hist = self.ledger.get_invocation_history(invocation_id)
        if not hist or hist[-1]["body"]["state"] != "EVALUATION_RUNNING":
            raise SealedTestGateV2Error("complete_evaluation requires EVALUATION_RUNNING state.")
        last = hist[-1]["body"]
        return self.ledger.append_event(
            invocation_id=invocation_id,
            experiment_id=last["experiment_id"],
            split_protocol=last["split_protocol"],
            state="COMPLETED",
            payload={"result_metrics_sha256": result_metrics_sha256},
        )

    def fail_evaluation(self, *, invocation_id: str, reason: str) -> dict[str, Any]:
        hist = self.ledger.get_invocation_history(invocation_id)
        if not hist:
            raise SealedTestGateV2Error(f"Unknown invocation_id: {invocation_id}")
        last = hist[-1]["body"]
        return self.ledger.append_event(
            invocation_id=invocation_id,
            experiment_id=last["experiment_id"],
            split_protocol=last["split_protocol"],
            state="FAILED_REQUIRES_REVIEW",
            payload={"reason": str(reason)},
        )
