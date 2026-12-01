"""Training Preflight v2 (Phase 6C Revision 2).

Enforces:
- Minimum 4.0 GB available system RAM by default (explicit written override required below 4 GB;
  never silently lowered).
- Completed non-destructive workspace verification via COMPLETION_MANIFEST.json and exact
  per-file copy ledger counts (NOT config text).
- Exact locked config SHA-256, manifest SHA-256, initializer SHA-256, class mapping hash,
  CUDA availability, free VRAM/disk thresholds, pinned package versions, workers=0, cache=False,
  single-GPU concurrency lock, and non-existing output directory.
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
    verify_completed_workspace,
)
from scripts.registry.calibration import RuntimeMode
from scripts.registry.canonical_registry import (
    CanonicalModelRegistry,
    RegistryIntegrityError,
    resolve_runtime_device,
    sha256_file,
)
from scripts.registry.preprocessing import get_preprocessing_config

DEFAULT_GPU_LOCK_PATH = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6C_runs" / "gpu_training.lock"


class PreflightV2Error(RuntimeError):
    """Raised when Phase 6C Revision 2 preflight or resource safety gates fail."""


@dataclass(frozen=True)
class PreflightV2Limits:
    min_free_disk_gb: float = 20.0
    min_total_ram_gb: float = 14.0
    min_avail_ram_gb: float = 4.0  # Mandatory default >= 4.0 GB
    min_free_vram_mb: float = 2500.0
    expected_ultralytics_version: str = "8.4.84"
    expected_anomalib_version: str = "2.5.0"


@dataclass(frozen=True)
class RamOverrideAuthorization:
    authorized_by: str
    reason: str
    approved_min_avail_ram_gb: float


def get_system_ram_gb() -> tuple[float, float]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    mem = MEMORYSTATUSEX(dwLength=ctypes.sizeof(MEMORYSTATUSEX))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
    return mem.ullAvailPhys / (1024**3), mem.ullTotalPhys / (1024**3)


class SingleGPULock:
    def __init__(self, lock_path: Path = DEFAULT_GPU_LOCK_PATH) -> None:
        self.lock_path = lock_path
        self._acquired = False

    def acquire(self, holder_id: str) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            existing = self.lock_path.read_text(encoding="utf-8", errors="ignore")
            raise PreflightV2Error(f"Another GPU job holds lock {self.lock_path}: {existing}") from exc
        with os.fdopen(fd, "w", encoding="utf-8") as h:
            h.write(json.dumps({"holder_id": holder_id, "pid": os.getpid()}))
        self._acquired = True

    def release(self) -> None:
        if self._acquired and self.lock_path.exists():
            self.lock_path.unlink(missing_ok=True)
            self._acquired = False


def run_training_preflight_v2(
    *,
    allowlist_key: str,
    output_dir: Path,
    workspace_dir: Path | None = None,
    require_completed_workspace: bool = True,
    seed: int = 42,
    limits: PreflightV2Limits = PreflightV2Limits(),
    ram_override: RamOverrideAuthorization | None = None,
    override_log_path: Path | None = None,
    gpu_lock_path: Path = DEFAULT_GPU_LOCK_PATH,
    seed42_selection_record: Path | None = None,
    yolo_config_dir: Path | None = None,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    if allowlist_key not in APPROVED_MATERIALIZATION_SPECS:
        raise PreflightV2Error(f"Unapproved allowlist_key: {allowlist_key!r}")
    spec = APPROVED_MATERIALIZATION_SPECS[allowlist_key]

    cfg_path = project_root / spec.config_relpath
    if not cfg_path.is_file() or sha256_file(cfg_path) != spec.expected_config_sha256:
        raise RegistryIntegrityError("Locked config SHA-256 verification failed.")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists (overwrite forbidden): {output_dir}")
    if gpu_lock_path.exists():
        raise PreflightV2Error(f"Active GPU lock detected: {gpu_lock_path}")

    # RAM & VRAM & Disk checks
    avail_ram_gb, total_ram_gb = get_system_ram_gb()
    if total_ram_gb < limits.min_total_ram_gb:
        raise PreflightV2Error(f"Total system RAM {total_ram_gb:.2f} GB < {limits.min_total_ram_gb:.2f} GB.")

    effective_min_ram = limits.min_avail_ram_gb
    override_record = None
    if avail_ram_gb < limits.min_avail_ram_gb:
        if ram_override is None:
            raise PreflightV2Error(
                f"Insufficient available system RAM: {avail_ram_gb:.2f} GB < {limits.min_avail_ram_gb:.2f} GB. "
                "Close unnecessary background applications and recheck RAM/VRAM before starting training, "
                "or provide explicit RamOverrideAuthorization with written reason."
            )
        if not ram_override.authorized_by.strip() or not ram_override.reason.strip():
            raise PreflightV2Error("RamOverrideAuthorization requires non-empty authorized_by and reason.")
        if ram_override.approved_min_avail_ram_gb <= 0.0:
            raise PreflightV2Error("Invalid approved_min_avail_ram_gb in RamOverrideAuthorization.")
        effective_min_ram = ram_override.approved_min_avail_ram_gb
        if avail_ram_gb < effective_min_ram:
            raise PreflightV2Error(
                f"Available RAM {avail_ram_gb:.2f} GB is still below explicit override limit {effective_min_ram:.2f} GB."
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

    resolve_runtime_device(cfg["resources"]["device_policy"])
    if not torch.cuda.is_available():
        raise PreflightV2Error("CUDA required; silent CPU fallback prohibited.")
    free_vram_bytes, total_vram_bytes = torch.cuda.mem_get_info(0)
    free_vram_mb = free_vram_bytes / (1024**2)
    if free_vram_mb < limits.min_free_vram_mb:
        raise PreflightV2Error(f"Insufficient free GPU VRAM: {free_vram_mb:.1f} MB < {limits.min_free_vram_mb:.1f} MB.")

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

    # Registry, manifest & completed workspace checks
    reg_p = project_root / cfg["governance"]["canonical_registry_path"]
    if sha256_file(reg_p) != cfg["governance"]["canonical_registry_sha256"]:
        raise RegistryIntegrityError("Canonical registry SHA-256 mismatch.")
    creg = CanonicalModelRegistry(reg_p, mode=RuntimeMode.CLEAN_RESEARCH, project_root=project_root)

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
        if sha256_file(project_root / str(spec.expected_class_mapping_relpath)) != spec.expected_class_mapping_sha256:
            raise RegistryIntegrityError("YOLO class mapping SHA-256 mismatch.")
        if seed in (123, 456):
            if seed42_selection_record is None or not seed42_selection_record.is_file():
                raise PreflightV2Error(f"Seed {seed} blocked until validated seed-42 selection record exists.")
    else:
        get_preprocessing_config(cfg["model"]["preprocessing_configuration_id"])
        if int(cfg["resources"]["num_workers"]) != 0:
            raise PreflightV2Error("num_workers=0 required for PatchCore.")

    workspace_verified = False
    if require_completed_workspace:
        if workspace_dir is None:
            raise PreflightV2Error("Completed materialized workspace_dir is required.")
        verify_completed_workspace(allowlist_key, workspace_dir)
        workspace_verified = True

    return {
        "status": "PREFLIGHT_V2_PASS",
        "allowlist_key": allowlist_key,
        "experiment_id": spec.experiment_id,
        "protocol": spec.protocol,
        "seed": seed,
        "workspace_verified_from_completion_ledger": workspace_verified,
        "gpu_name": torch.cuda.get_device_name(0),
        "free_vram_mb": round(free_vram_mb, 1),
        "avail_ram_gb": round(avail_ram_gb, 2),
        "effective_min_avail_ram_gb": effective_min_ram,
        "ram_override_applied": override_record is not None,
        "ram_override_record": override_record,
        "free_disk_gb": round(free_disk_gb, 2),
    }
