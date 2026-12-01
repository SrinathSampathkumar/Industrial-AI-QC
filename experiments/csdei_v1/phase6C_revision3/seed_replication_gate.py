"""Seed 42 Complete Verification & Human-Approved Replication Gate (Phase 6C Revision 3).

Refuses seed 123 or seed 456 replication unless ALL 12 provenance items for seed 42
are verified from disk hashes, run registry, locked configs, cal_val artifacts,
selection record, and explicit human approval. File existence alone never passes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
    ApprovedMaterializationSpec,
)
from experiments.csdei_v1.phase6C_revision3.append_run_registry import AppendOnlyRunRegistry
from experiments.csdei_v1.phase6C_revision3.checkpoint_selection_evidence import verify_selection_record
from experiments.csdei_v1.phase6C_revision3.immutable_baseline_registry import (
    PINNED_BASELINE_REGISTRY_SHA256,
    verify_baseline_registry_intact,
)
from scripts.registry.canonical_registry import RegistryIntegrityError, sha256_file

APPROVED_REPLICATION_SEEDS = frozenset({123, 456})


class SeedReplicationGateError(RegistryIntegrityError):
    """Raised when seed-42 full provenance or explicit human replication approval is missing."""


@dataclass(frozen=True)
class HumanReplicationApproval:
    approved_by: str
    reason: str
    approved_at_utc: str
    target_seeds: tuple[int, ...]
    seed42_experiment_id: str
    seed42_selection_record_sha256: str


def verify_seed42_for_replication(
    *,
    target_seed: int,
    allowlist_key: str,
    seed42_run_registry: AppendOnlyRunRegistry,
    seed42_selection_record_path: Path,
    human_approval: HumanReplicationApproval | None,
    spec_override: ApprovedMaterializationSpec | None = None,
    baseline_registry_path: Path | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Verify all 12 mandatory seed-42 artifacts & human approval before authorizing seed 123/456."""
    if target_seed == 42:
        return {"gate": "SEED_42_PRIMARY", "status": "ALLOWED_PRIMARY"}
    if target_seed not in APPROVED_REPLICATION_SEEDS:
        raise SeedReplicationGateError(
            f"Unsupported replication seed={target_seed}; allowed={sorted(APPROVED_REPLICATION_SEEDS)}"
        )

    spec = spec_override or APPROVED_MATERIALIZATION_SPECS.get(allowlist_key)
    if spec is None:
        raise SeedReplicationGateError(f"Unapproved allowlist_key: {allowlist_key!r}")

    # 1-9: Full cryptographic & schema verification of baseline registry, run registry,
    # config, manifest, checkpoint on disk, cal_val artifact, calibration record, and selection record.
    base_sha = verify_baseline_registry_intact(registry_path=baseline_registry_path)
    if base_sha != PINNED_BASELINE_REGISTRY_SHA256:
        raise SeedReplicationGateError("Baseline registry SHA-256 verification failed.")

    try:
        sel_rec = verify_selection_record(
            selection_record_path=seed42_selection_record_path,
            run_registry=seed42_run_registry,
            spec=spec,
            baseline_registry_path=baseline_registry_path,
            project_root=project_root,
        )
    except RegistryIntegrityError as exc:
        raise SeedReplicationGateError(f"Seed-42 provenance verification failed: {exc}") from exc

    # 10: Verify seed 42 training_seed in run_registry model entry really is 42
    model_entry = seed42_run_registry.get_model(sel_rec["model_id"])
    if int(model_entry.get("training_seed", -1)) != 42:
        raise SeedReplicationGateError(
            f"Seed-42 model entry training_seed={model_entry.get('training_seed')!r} != 42."
        )

    # 11: Verify explicit cal_val completion status (for A1 cal_images==0, verify baseline complete)
    if spec.expected_cal_images > 0 and sel_rec.get("cal_val_status") != "COMPLETED_CAL_VAL":
        raise SeedReplicationGateError("Seed-42 cal_val_status is not COMPLETED_CAL_VAL.")

    # 12: Explicit HumanReplicationApproval bound to the exact seed-42 selection record SHA-256
    if human_approval is None:
        raise SeedReplicationGateError(
            f"Seed {target_seed} replication blocked: HumanReplicationApproval is mandatory."
        )
    if not human_approval.approved_by.strip() or not human_approval.reason.strip():
        raise SeedReplicationGateError("HumanReplicationApproval requires non-empty approved_by and reason.")
    if target_seed not in human_approval.target_seeds:
        raise SeedReplicationGateError(
            f"Target seed {target_seed} not authorized in approval target_seeds={human_approval.target_seeds!r}."
        )
    if human_approval.seed42_experiment_id != spec.experiment_id:
        raise SeedReplicationGateError("HumanReplicationApproval experiment_id mismatch.")

    actual_sel_disk_sha = sha256_file(seed42_selection_record_path)
    if human_approval.seed42_selection_record_sha256 != actual_sel_disk_sha:
        raise SeedReplicationGateError(
            "HumanReplicationApproval seed42_selection_record_sha256 does not match disk selection record!"
        )

    return {
        "gate": "SEED_REPLICATION_GATE",
        "status": "AUTHORIZED",
        "target_seed": target_seed,
        "seed42_experiment_id": spec.experiment_id,
        "seed42_model_id": sel_rec["model_id"],
        "seed42_checkpoint_sha256": sel_rec["checkpoint_sha256"],
        "seed42_selection_record_sha256": actual_sel_disk_sha,
        "approved_by": human_approval.approved_by,
        "approved_at_utc": human_approval.approved_at_utc,
    }
