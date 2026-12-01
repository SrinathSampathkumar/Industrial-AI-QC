"""Hardened Training Preflight v3 (Phase 6C Revision 3).

Combines Revision 2 RAM/VRAM/disk/version checks with Revision 3 guarantees:
- Mandatory 4.0 GB available system RAM gate (explicit logged override only).
- Pinned read-only verification of Phase 6B Revision 1 canonical baseline registry.
- Verification of per-experiment AppendOnlyRunRegistry + clean incomplete update check.
- Unconditional full-disk workspace SHA-256 & file-inventory verification via
  verify_workspace_full() prior to training.
- Complete 12-item seed-42 verification & HumanReplicationApproval gate for seeds 123/456.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
    ApprovedMaterializationSpec,
)
from experiments.csdei_v1.phase6C_revision2.training_preflight_v2 import (
    DEFAULT_GPU_LOCK_PATH,
    PreflightV2Error,
    PreflightV2Limits,
    RamOverrideAuthorization,
    SingleGPULock,
    get_system_ram_gb,
)
from experiments.csdei_v1.phase6C_revision3.append_run_registry import AppendOnlyRunRegistry
from experiments.csdei_v1.phase6C_revision3.immutable_baseline_registry import (
    load_immutable_baseline_registry,
    verify_baseline_registry_intact,
)
from experiments.csdei_v1.phase6C_revision3.seed_replication_gate import (
    HumanReplicationApproval,
    verify_seed42_for_replication,
)
from experiments.csdei_v1.phase6C_revision3.workspace_integrity_verifier import verify_workspace_full
from scripts.registry.canonical_registry import RegistryIntegrityError, resolve_runtime_device, sha256_file
from scripts.registry.preprocessing import get_preprocessing_config

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def run_hardened_training_preflight(
    *,
    allowlist_key: str,
    output_dir: Path,
    workspace_dir: Path,
    seed: int = 42,
    limits: PreflightV2Limits = PreflightV2Limits(),
    ram_override: RamOverrideAuthorization | None = None,
    override_log_path: Path | None = None,
    gpu_lock_path: Path = DEFAULT_GPU_LOCK_PATH,
    run_registry: AppendOnlyRunRegistry | None = None,
    seed42_run_registry: AppendOnlyRunRegistry | None = None,
    seed42_selection_record_path: Path | None = None,
    human_replication_approval: HumanReplicationApproval | None = None,
    spec_override: ApprovedMaterializationSpec | None = None,
    baseline_registry_path: Path | None = None,
    yolo_config_dir: Path | None = None,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Execute fail-closed Revision 3 preflight checks before starting any training job."""
    spec = spec_override or APPROVED_MATERIALIZATION_SPECS.get(allowlist_key)
    if spec is None:
        raise PreflightV2Error(f"Unapproved allowlist_key: {allowlist_key!r}")

    cfg_path = project_root / spec.config_relpath
    if not cfg_path.is_file() or sha256_file(cfg_path) != spec.expected_config_sha256:
        raise RegistryIntegrityError("Locked config SHA-256 verification failed.")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists (overwrite forbidden): {output_dir}")
    if gpu_lock_path.exists():
        raise PreflightV2Error(f"Active GPU lock detected: {gpu_lock_path}")

    # Mandatory 4.0 GB available RAM gate
    avail_ram_gb, total_ram_gb = get_system_ram_gb()
    if total_ram_gb < limits.min_total_ram_gb:
        raise PreflightV2Error(f"Total RAM {total_ram_gb:.2f} GB < {limits.min_total_ram_gb:.2f} GB.")

    effective_min_ram = limits.min_avail_ram_gb
    override_record = None
    if avail_ram_gb < limits.min_avail_ram_gb:
        if ram_override is None:
            raise PreflightV2Error(
                f"Insufficient available RAM: {avail_ram_gb:.2f} GB < {limits.min_avail_ram_gb:.2f} GB. "
                "Close background applications or provide explicit RamOverrideAuthorization."
            )
        if not ram_override.authorized_by.strip() or not ram_override.reason.strip():
            raise PreflightV2Error("RamOverrideAuthorization requires authorized_by and reason.")
        if ram_override.approved_min_avail_ram_gb <= 0.0:
            raise PreflightV2Error("approved_min_avail_ram_gb must be positive.")
        effective_min_ram = ram_override.approved_min_avail_ram_gb
        if avail_ram_gb < effective_min_ram:
            raise PreflightV2Error(
                f"Available RAM {avail_ram_gb:.2f} GB < override limit {effective_min_ram:.2f} GB."
            )
        override_record = {
            "timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "experiment_id": spec.experiment_id,
            "measured_avail_ram_gb": round(avail_ram_gb, 2),
            "default_min_avail_ram_gb": limits.min_avail_ram_gb,
            **asdict(ram_override),
        }
        if override_log_path is not None:
            override_log_path.parent.mkdir(parents=True, exist_ok=True)
            with override_log_path.open("a", encoding="utf-8") as oh:
                oh.write(json.dumps(override_record) + "\n")

    # GPU / CUDA / VRAM / Disk
    resolve_runtime_device(cfg["resources"]["device_policy"])
    if not torch.cuda.is_available():
        raise PreflightV2Error("CUDA required; silent CPU fallback prohibited.")
    free_vram_bytes, _ = torch.cuda.mem_get_info(0)
    free_vram_mb = free_vram_bytes / (1024**2)
    if free_vram_mb < limits.min_free_vram_mb:
        raise PreflightV2Error(f"Insufficient free VRAM: {free_vram_mb:.1f} MB < {limits.min_free_vram_mb:.1f} MB.")
    free_disk_gb = shutil.disk_usage(project_root).free / (1024**3)
    if free_disk_gb < limits.min_free_disk_gb:
        raise PreflightV2Error(f"Insufficient free disk: {free_disk_gb:.2f} GB < {limits.min_free_disk_gb:.2f} GB.")

    # Pinned versions
    if yolo_config_dir is not None:
        yolo_config_dir.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(yolo_config_dir)
        tmp_ctx = None
    elif "YOLO_CONFIG_DIR" not in os.environ:
        tmp_ctx = tempfile.TemporaryDirectory()
        os.environ["YOLO_CONFIG_DIR"] = tmp_ctx.name
    else:
        tmp_ctx = None
    try:
        import anomalib
        import ultralytics
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    if anomalib.__version__ != limits.expected_anomalib_version:
        raise PreflightV2Error(f"Anomalib version {anomalib.__version__} != {limits.expected_anomalib_version}")
    if ultralytics.__version__ != limits.expected_ultralytics_version:
        raise PreflightV2Error(f"Ultralytics version {ultralytics.__version__} != {limits.expected_ultralytics_version}")

    # Immutable Phase 6B baseline registry & per-experiment AppendOnlyRunRegistry
    baseline_sha = verify_baseline_registry_intact(registry_path=baseline_registry_path)
    creg = load_immutable_baseline_registry(registry_path=baseline_registry_path, project_root=project_root)

    if run_registry is not None:
        leftovers = run_registry.detect_incomplete_updates()
        if leftovers:
            raise PreflightV2Error(
                f"Incomplete AppendOnlyRunRegistry temp files detected: {[p.name for p in leftovers]}"
            )
        run_registry.verify_and_load()

    if sha256_file(project_root / spec.manifest_relpath) != spec.expected_manifest_sha256:
        raise RegistryIntegrityError("Dataset manifest SHA-256 mismatch.")

    if allowlist_key == "YOLO_PROTOCOL_B":
        if cfg["training"]["cache"] is not False or int(cfg["training"]["workers"]) != 0:
            raise PreflightV2Error("cache=False and workers=0 required.")
        if bool(cfg["training"]["multi_scale"]) is not False:
            raise PreflightV2Error("multi_scale=False required.")
        init_p = creg.resolve_checkpoint(
            cfg["initialization"]["primary_initializer_id"],
            split_protocol=spec.protocol,
            expected_model_family="yolo",
            use_case="generic_pretrained_initializer",
        )
        if sha256_file(init_p) != cfg["initialization"]["primary_initializer_sha256"]:
            raise RegistryIntegrityError("COCO initializer SHA-256 mismatch.")
        if spec.expected_class_mapping_relpath:
            cls_p = project_root / spec.expected_class_mapping_relpath
            if sha256_file(cls_p) != spec.expected_class_mapping_sha256:
                raise RegistryIntegrityError("YOLO class mapping SHA-256 mismatch.")
    else:
        get_preprocessing_config(cfg["model"]["preprocessing_configuration_id"])
        if int(cfg["resources"]["num_workers"]) != 0:
            raise PreflightV2Error("num_workers=0 required for PatchCore.")

    # Seed 123/456 replication gate requires complete 12-item verification + human approval
    seed_gate = {"gate": "SEED_42_PRIMARY", "status": "ALLOWED_PRIMARY"}
    if seed in (123, 456):
        if seed42_run_registry is None or seed42_selection_record_path is None:
            raise PreflightV2Error(
                f"Seed {seed} replication requires seed42_run_registry and seed42_selection_record_path."
            )
        seed_gate = verify_seed42_for_replication(
            target_seed=seed,
            allowlist_key=allowlist_key,
            seed42_run_registry=seed42_run_registry,
            seed42_selection_record_path=seed42_selection_record_path,
            human_approval=human_replication_approval,
            spec_override=spec_override,
            baseline_registry_path=baseline_registry_path,
            project_root=project_root,
        )

    # Full disk-level workspace SHA-256 & inventory revalidation (never trust flags alone!)
    ws_verification = verify_workspace_full(
        allowlist_key=allowlist_key,
        workspace_dir=workspace_dir,
        spec_override=spec_override,
    )

    return {
        "status": "HARDENED_PREFLIGHT_V3_PASS",
        "allowlist_key": allowlist_key,
        "experiment_id": spec.experiment_id,
        "protocol": spec.protocol,
        "seed": seed,
        "baseline_registry_sha256": baseline_sha,
        "seed_gate": seed_gate,
        "workspace_verification": ws_verification,
        "gpu_name": torch.cuda.get_device_name(0),
        "free_vram_mb": round(free_vram_mb, 1),
        "avail_ram_gb": round(avail_ram_gb, 2),
        "effective_min_avail_ram_gb": effective_min_ram,
        "ram_override_applied": override_record is not None,
        "ram_override_record": override_record,
        "free_disk_gb": round(free_disk_gb, 2),
    }


__all__ = [
    "DEFAULT_GPU_LOCK_PATH",
    "PreflightV2Error",
    "PreflightV2Limits",
    "RamOverrideAuthorization",
    "SingleGPULock",
    "run_hardened_training_preflight",
]
