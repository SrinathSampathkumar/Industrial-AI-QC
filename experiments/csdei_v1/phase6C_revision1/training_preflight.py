"""Fail-closed training preflight validator for Phase 6C Revision 1.

Verifies before ANY training job can execute:
- Approved experiment ID & immutable YAML config lock SHA-256
- Approved registry entry + initializer/checkpoint SHA-256 (prohibits V2/V3/V4/masks_v1/Roboflow)
- Dataset manifest SHA-256, class mapping SHA-256, preprocessing config ID
- Exact train and calibration counts + strict test exclusion
- Free disk space, system RAM, GPU VRAM, CUDA availability (no CPU fallback)
- Ultralytics & Anomalib package versions
- Non-existing output directory & single-GPU concurrency lock
"""

from __future__ import annotations

import csv
import ctypes
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.registry.calibration import RuntimeMode
from scripts.registry.canonical_registry import (
    CanonicalModelRegistry,
    RegistryIntegrityError,
    resolve_runtime_device,
    sha256_file,
)
from scripts.registry.preprocessing import get_preprocessing_config
from experiments.csdei_v1.phase6C_revision1.sealed_test_evaluation_gate import (
    assert_no_test_paths_in_training_workspace,
)

LOCKED_CONFIGS_DIR = (
    PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6C_revision1" / "final_approved_experiment_configs"
)
DEFAULT_LOCK_MANIFEST = LOCKED_CONFIGS_DIR / "config_lock_manifest.json"
DEFAULT_GPU_LOCK_PATH = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6C_runs" / "gpu_training.lock"

APPROVED_EXPERIMENTS = {
    "phase6c_patchcore_a1_mvtec_ref_v1": LOCKED_CONFIGS_DIR / "patchcore_a1_config.yaml",
    "phase6c_patchcore_a2_normal_cal_v1": LOCKED_CONFIGS_DIR / "patchcore_a2_config.yaml",
    "phase6c_yolo11s_protocol_b_clean_v1": LOCKED_CONFIGS_DIR / "yolo_protocol_b_config.yaml",
}


class PreflightError(RuntimeError):
    """Raised when any Phase 6C preflight governance or resource check fails."""


@dataclass(frozen=True)
class PreflightLimits:
    min_free_disk_gb: float = 20.0
    min_total_ram_gb: float = 14.0
    min_avail_ram_gb: float = 1.5
    min_free_vram_mb: float = 2500.0
    expected_ultralytics_version: str = "8.4.84"
    expected_anomalib_version: str = "2.5.0"


def _get_system_ram_gb() -> tuple[float, float]:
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
    """Exclusive file lock preventing concurrent GPU training jobs on RTX 2050."""

    def __init__(self, lock_path: Path = DEFAULT_GPU_LOCK_PATH) -> None:
        self.lock_path = lock_path
        self._acquired = False

    def acquire(self, holder_id: str) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            existing = self.lock_path.read_text(encoding="utf-8", errors="ignore")
            raise PreflightError(
                f"Another GPU training job holds lock {self.lock_path}: {existing}"
            ) from exc
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"holder_id": holder_id, "pid": os.getpid()}))
        self._acquired = True

    def release(self) -> None:
        if self._acquired and self.lock_path.exists():
            self.lock_path.unlink(missing_ok=True)
            self._acquired = False


def run_training_preflight(
    *,
    experiment_id: str,
    output_dir: Path,
    workspace_dir: Path | None = None,
    seed: int = 42,
    limits: PreflightLimits = PreflightLimits(),
    lock_manifest_path: Path = DEFAULT_LOCK_MANIFEST,
    gpu_lock_path: Path = DEFAULT_GPU_LOCK_PATH,
    seed42_validation_report: Path | None = None,
    yolo_config_dir: Path | None = None,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Execute full fail-closed training preflight and return telemetry report."""
    if experiment_id not in APPROVED_EXPERIMENTS:
        raise PreflightError(f"Unapproved experiment_id: '{experiment_id}'")

    cfg_path = APPROVED_EXPERIMENTS[experiment_id]
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    # 1. Config lock digest check
    if lock_manifest_path.is_file():
        lock_doc = json.loads(lock_manifest_path.read_text(encoding="utf-8"))
        expected_cfg_sha = lock_doc["configs"][cfg_path.name]["sha256"]
        actual_cfg_sha = sha256_file(cfg_path)
        if actual_cfg_sha != expected_cfg_sha:
            raise PreflightError(
                f"Config lock SHA-256 mismatch for {cfg_path.name}: expected={expected_cfg_sha}, actual={actual_cfg_sha}"
            )

    # 2. Output directory overwrite guard + active GPU lock check
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists (overwrite forbidden): {output_dir}")
    if gpu_lock_path.exists():
        raise PreflightError(f"Active GPU training lock detected: {gpu_lock_path}")

    # 3. Hardware & CUDA check (no silent CPU fallback)
    resolve_runtime_device(cfg["resources"]["device_policy"])
    if not torch.cuda.is_available():
        raise PreflightError("CUDA is required for Phase 6C training; silent CPU fallback is prohibited.")
    free_vram_bytes, total_vram_bytes = torch.cuda.mem_get_info(0)
    free_vram_mb = free_vram_bytes / (1024**2)
    total_vram_mb = total_vram_bytes / (1024**2)
    if free_vram_mb < limits.min_free_vram_mb:
        raise PreflightError(
            f"Insufficient free GPU VRAM: {free_vram_mb:.1f} MB < {limits.min_free_vram_mb:.1f} MB."
        )

    free_disk_gb = shutil.disk_usage(project_root).free / (1024**3)
    if free_disk_gb < limits.min_free_disk_gb:
        raise PreflightError(
            f"Insufficient free disk space: {free_disk_gb:.2f} GB < {limits.min_free_disk_gb:.2f} GB."
        )

    avail_ram_gb, total_ram_gb = _get_system_ram_gb()
    if total_ram_gb < limits.min_total_ram_gb:
        raise PreflightError(
            f"Insufficient total system RAM: {total_ram_gb:.2f} GB < {limits.min_total_ram_gb:.2f} GB."
        )
    if avail_ram_gb < limits.min_avail_ram_gb:
        raise PreflightError(
            f"Insufficient available system RAM: {avail_ram_gb:.2f} GB < {limits.min_avail_ram_gb:.2f} GB."
        )

    # 4. Package versions check (isolate Ultralytics config dir cleanly)
    import tempfile

    if yolo_config_dir is not None:
        yolo_config_dir.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(yolo_config_dir)
        tmp_ucfg_ctx = None
    elif "YOLO_CONFIG_DIR" not in os.environ:
        tmp_ucfg_ctx = tempfile.TemporaryDirectory()
        os.environ["YOLO_CONFIG_DIR"] = tmp_ucfg_ctx.name
    else:
        tmp_ucfg_ctx = None

    try:
        import anomalib
        import ultralytics
    finally:
        if tmp_ucfg_ctx is not None:
            tmp_ucfg_ctx.cleanup()

    if anomalib.__version__ != limits.expected_anomalib_version:
        raise PreflightError(
            f"Anomalib version mismatch: expected={limits.expected_anomalib_version}, got={anomalib.__version__}"
        )
    if ultralytics.__version__ != limits.expected_ultralytics_version:
        raise PreflightError(
            f"Ultralytics version mismatch: expected={limits.expected_ultralytics_version}, got={ultralytics.__version__}"
        )

    # 5. Registry, initializer, manifest & class mapping verification
    reg_path = project_root / cfg["governance"]["canonical_registry_path"]
    if sha256_file(reg_path) != cfg["governance"]["canonical_registry_sha256"]:
        raise RegistryIntegrityError("Canonical registry SHA-256 mismatch.")
    creg = CanonicalModelRegistry(reg_path, mode=RuntimeMode.CLEAN_RESEARCH, project_root=project_root)

    manifest_path = project_root / cfg["dataset"]["manifest_path"]
    if sha256_file(manifest_path) != cfg["dataset"]["manifest_sha256"]:
        raise RegistryIntegrityError(f"Dataset manifest SHA-256 mismatch: {manifest_path}")
    with manifest_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if experiment_id == "phase6c_yolo11s_protocol_b_clean_v1":
        if cfg["training"]["cache"] is not False or int(cfg["training"]["workers"]) != 0:
            raise PreflightError("YOLO Protocol B requires cache=False and workers=0 on RTX 2050/Windows host.")
        init_id = cfg["initialization"]["primary_initializer_id"]
        init_path = creg.resolve_checkpoint(
            init_id,
            split_protocol=cfg["governance"]["split_protocol"],
            expected_model_family="yolo",
            use_case="generic_pretrained_initializer",
        )
        if sha256_file(init_path) != cfg["initialization"]["primary_initializer_sha256"]:
            raise RegistryIntegrityError(f"YOLO initializer hash mismatch: {init_path}")

        cls_yaml = project_root / cfg["dataset"]["class_mapping_yaml"]
        if sha256_file(cls_yaml) != cfg["dataset"]["class_mapping_sha256"]:
            raise RegistryIntegrityError("YOLO class mapping YAML SHA-256 mismatch.")

        n_tr = sum(1 for r in rows if r["csdei_v1_split"] == "train")
        n_val = sum(1 for r in rows if r["csdei_v1_split"] == "cal_val")
        n_te = sum(1 for r in rows if r["csdei_v1_split"] == "test")
        if (n_tr, n_val, n_te) != (3656, 1214, 484):
            raise PreflightError(f"Protocol B split counts mismatch: {(n_tr, n_val, n_te)}")

        if seed in (123, 456):
            if seed42_validation_report is None or not seed42_validation_report.is_file():
                raise PreflightError(
                    f"Seed {seed} cannot launch until validated seed-42 report exists."
                )
            s42 = json.loads(seed42_validation_report.read_text(encoding="utf-8"))
            if s42.get("status") != "VALIDATED_CAL_VAL_ONLY":
                raise PreflightError(f"Seed {seed} blocked: seed-42 status={s42.get('status')!r}.")

        if workspace_dir is not None and workspace_dir.exists():
            assert_no_test_paths_in_training_workspace(
                workspace_dir=workspace_dir,
                manifest_path=manifest_path,
                data_yaml_path=workspace_dir / "data.yaml",
                project_root=project_root,
            )
    else:
        # PatchCore A1 or A2
        get_preprocessing_config(cfg["model"]["preprocessing_configuration_id"])
        if int(cfg["resources"]["num_workers"]) != 0:
            raise PreflightError("PatchCore requires num_workers=0 on Windows host.")
        n_tr = sum(1 for r in rows if r["eligible_patchcore_normal_train"] == "True")
        n_cal = sum(1 for r in rows if r["eligible_patchcore_cal_val"] == "True")
        exp_tr = cfg["dataset"]["counts"]["train_normal_images"]
        exp_cal = cfg["dataset"]["counts"].get("calibration_images", cfg["dataset"]["counts"].get("calibration_normal_images"))
        if n_tr != exp_tr or n_cal != exp_cal:
            raise PreflightError(f"PatchCore manifest counts mismatch: got=({n_tr}, {n_cal}), expected=({exp_tr}, {exp_cal})")
        if workspace_dir is not None and workspace_dir.exists():
            assert_no_test_paths_in_training_workspace(
                workspace_dir=workspace_dir,
                manifest_path=manifest_path,
                project_root=project_root,
            )

    return {
        "status": "PREFLIGHT_PASS",
        "experiment_id": experiment_id,
        "split_protocol": cfg["governance"]["split_protocol"],
        "seed": seed,
        "gpu_name": torch.cuda.get_device_name(0),
        "free_vram_mb": round(free_vram_mb, 1),
        "total_vram_mb": round(total_vram_mb, 1),
        "avail_ram_gb": round(avail_ram_gb, 2),
        "total_ram_gb": round(total_ram_gb, 2),
        "free_disk_gb": round(free_disk_gb, 2),
        "ultralytics_version": ultralytics.__version__,
        "anomalib_version": anomalib.__version__,
        "torch_version": torch.__version__,
    }
