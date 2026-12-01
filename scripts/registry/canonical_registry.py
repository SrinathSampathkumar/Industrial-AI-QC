"""Canonical Model Registry with strict schema, SHA-256 verification,
protocol-specific eligibility, registered threshold/scaler validation,
and RTX 2050 (4 GB VRAM) single-residency GPU lifecycle control.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import joblib
import numpy as np
import torch

from scripts.registry.calibration import (
    RuntimeMode,
    parse_runtime_mode,
    validate_finite_number,
)
from scripts.registry.preprocessing import get_preprocessing_config

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CANONICAL_REGISTRY_PATH = (
    PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6B_revision1" / "canonical_model_registry.json"
)
APPLICATION_REGISTRY_PATH = PROJECT_ROOT / "configs" / "application_model_registry.json"
LEGACY_PHASE6B_REGISTRY_PATH = (
    PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6B" / "canonical_model_registry.json"
)

SUPPORTED_SCHEMA_VERSIONS = frozenset(
    {
        "phase6b_revision1.canonical_model_registry.v1",
        "phase6b.canonical_model_registry.v1",
        "application.model_registry.v1",
    }
)

BACKUP_PATH_TOKENS = ("_backup_", "backup", ".old")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

MVTEC_CATEGORIES = frozenset(
    {
        "bottle",
        "cable",
        "capsule",
        "carpet",
        "grid",
        "hazelnut",
        "leather",
        "metal_nut",
        "pill",
        "screw",
        "tile",
        "toothbrush",
        "transistor",
        "wood",
        "zipper",
    }
)
YOLO_CATEGORIES = frozenset({"mvtec_73", "roboflow_10", "coco_80"})
VALID_CATEGORIES = MVTEC_CATEGORIES | YOLO_CATEGORIES

VALID_MODEL_FAMILIES = frozenset({"patchcore", "yolo"})
FAMILY_ALLOWED_EXTENSIONS = {
    "patchcore": frozenset({".pt", ".ckpt"}),
    "yolo": frozenset({".pt", ".onnx"}),
}
ARTIFACT_ALLOWED_EXTENSIONS = {
    "threshold": frozenset({".json"}),
    "scaler": frozenset({".pkl", ".joblib", ".json"}),
}

APPROVED_PROTOCOLS = {
    "PROTOCOL_A1_STANDARD_MVTEC_REFERENCE": {
        "train_images": 3629,
        "cal_images": 0,
        "test_images": 1725,
        "threshold_free_only": True,
    },
    "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE": {
        "train_images": 2903,
        "cal_images": 726,
        "test_images": 1725,
        "threshold_free_only": False,
        "alpha": 0.05,
    },
    "CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY": {
        "train_images": 3656,
        "cal_images": 1214,
        "test_images": 484,
        "threshold_free_only": False,
        "requires_fresh_initialization": True,
    },
}

VALID_PROTOCOL_ENUMS = frozenset(APPROVED_PROTOCOLS.keys()) | frozenset(
    {
        "LEGACY_PRE_CSDEI_SPLIT",
        "GENERIC_COCO_PRETRAINED",
    }
)

QUARANTINED_ELIGIBILITIES = frozenset(
    {
        "LEGACY_TEST_TUNED_NOT_ELIGIBLE_FOR_CLEAN_EVALUATION",
        "LEGACY_TEST_DERIVED_METRICS_CONTAMINATED",
        "LEGACY_CONTAMINATED_SPLIT_70PCT_VAL_LEAKAGE",
        "LEGACY_ROBOFLOW_10CLASS_MISMATCH_WITH_73CLASS_CONFIG",
        "EXCLUDED_BACKUP_ARTIFACT",
        "UNCERTAIN_ARTIFACT_TOOTHBRUSH_K5_VS_K9_DRIFT",
        "NOT_ELIGIBLE_PENDING_REVIEW",
    }
)

VALID_ELIGIBILITY_ENUMS = QUARANTINED_ELIGIBILITIES | frozenset(
    {
        "VALID_MEMORY_BANK_CHECKPOINT",
        "VALID_CHECKPOINT_HISTORICAL_BASELINE",
        "VALID_CHECKPOINT_HISTORICAL_EXPERIMENT",
        "VALID_PRETRAINED_BACKBONE_COCO",
        "CLEAN_TRAINED_CHECKPOINT",
    }
)

HISTORICAL_YOLO_PROHIBITED_FOR_CLEAN = frozenset(
    {
        "VALID_CHECKPOINT_HISTORICAL_BASELINE",
        "VALID_CHECKPOINT_HISTORICAL_EXPERIMENT",
        "LEGACY_CONTAMINATED_SPLIT_70PCT_VAL_LEAKAGE",
        "LEGACY_ROBOFLOW_10CLASS_MISMATCH_WITH_73CLASS_CONFIG",
        "EXCLUDED_BACKUP_ARTIFACT",
    }
)

REQUIRED_ENTRY_FIELDS = (
    "model_id",
    "model_family",
    "architecture",
    "model_version",
    "checkpoint_path",
    "checkpoint_sha256",
    "category",
    "dataset_id",
    "dataset_manifest_hash",
    "split_protocol",
    "training_split",
    "calibration_split",
    "evaluation_split",
    "training_seed",
    "input_resolution",
    "preprocessing_configuration",
    "class_mapping_hash",
    "scaler_reference",
    "threshold_reference",
    "calibration_method",
    "training_provenance",
    "artifact_eligibility",
    "creation_timestamp",
    "software_versions",
)

REQUIRED_CALIBRATION_ARTIFACT_FIELDS = (
    "artifact_id",
    "artifact_path",
    "artifact_sha256",
    "category",
    "model_id",
    "split_protocol",
    "calibration_manifest_hash",
    "calibration_method",
    "target_normal_false_reject_rate",
    "training_model_sha256",
    "preprocessing_configuration",
    "creation_metadata",
)


class RegistryIntegrityError(RuntimeError):
    """Raised when schema, hash, path safety, residency, or protocol contracts fail."""


class QuarantinedArtifactError(RegistryIntegrityError):
    """Raised when a quarantined, legacy, or protocol-ineligible artifact is requested in CLEAN_RESEARCH."""


@dataclass(frozen=True)
class LoadedArtifactHandle:
    model: Any
    model_id: str
    model_family: str
    checkpoint_path: Path
    checkpoint_sha256: str
    category: str
    split_protocol: str
    runtime_mode: str
    preprocessing_configuration: str
    class_mapping_hash: str
    num_classes: int | None
    device: str
    device_policy: str


@dataclass(frozen=True)
class AppRuntimeConfig:
    """Application-boundary runtime configuration with fail-closed research defaults."""

    mode: RuntimeMode
    protocol: str | None
    device_policy: str
    yolo_model_id: str | None
    patchcore_models: dict[str, str]
    threshold_artifacts: dict[str, str]
    scaler_artifacts: dict[str, str]
    allow_threshold_free: bool = False

    @classmethod
    def from_env(cls, default_mode: RuntimeMode = RuntimeMode.CLEAN_RESEARCH) -> "AppRuntimeConfig":
        raw_mode = os.environ.get("INDUSTRIAL_QC_RUNTIME_MODE")
        mode = parse_runtime_mode(raw_mode) if raw_mode is not None else default_mode
        protocol = os.environ.get("INDUSTRIAL_QC_PROTOCOL") or None
        device_policy = (os.environ.get("INDUSTRIAL_QC_DEVICE") or "auto").strip()
        yolo_model_id = os.environ.get("INDUSTRIAL_QC_YOLO_MODEL_ID") or None
        allow_tf = os.environ.get("INDUSTRIAL_QC_ALLOW_THRESHOLD_FREE", "").strip().lower() in {"1", "true", "yes"}

        def _load_map(var_name: str) -> dict[str, str]:
            raw = os.environ.get(var_name, "").strip()
            if not raw:
                return {}
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise RegistryIntegrityError(f"Environment variable {var_name} must be a JSON object.")
            return {str(k): str(v) for k, v in parsed.items()}

        return cls(
            mode=mode,
            protocol=protocol,
            device_policy=device_policy,
            yolo_model_id=yolo_model_id,
            patchcore_models=_load_map("INDUSTRIAL_QC_PATCHCORE_MODELS_JSON"),
            threshold_artifacts=_load_map("INDUSTRIAL_QC_THRESHOLD_ARTIFACTS_JSON"),
            scaler_artifacts=_load_map("INDUSTRIAL_QC_SCALER_ARTIFACTS_JSON"),
            allow_threshold_free=allow_tf,
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_backup_artifact_path(path_str: str) -> bool:
    lowered = path_str.replace("\\", "/").lower()
    return any(token in lowered for token in BACKUP_PATH_TOKENS)


def validate_sha256_hex(value: Any, field_name: str = "checkpoint_sha256") -> str:
    if not isinstance(value, str) or not SHA256_HEX_RE.fullmatch(value):
        raise RegistryIntegrityError(
            f"Invalid SHA-256 format for {field_name}: expected 64 lowercase hex characters, got {value!r}."
        )
    return value


def validate_safe_relative_path(
    path_str: Any,
    *,
    allowed_extensions: frozenset[str] | None = None,
    field_name: str = "checkpoint_path",
) -> str:
    if not isinstance(path_str, str) or not path_str.strip():
        raise RegistryIntegrityError(f"Invalid empty or non-string {field_name}: {path_str!r}.")
    if path_str != path_str.strip():
        raise RegistryIntegrityError(f"{field_name} has leading/trailing whitespace: {path_str!r}.")
    normalized = path_str.replace("\\", "/")
    if normalized.startswith("/") or re.match(r"^[A-Za-z]:", normalized):
        raise RegistryIntegrityError(f"{field_name} must be relative to project root, got {path_str!r}.")
    posix = PurePosixPath(normalized)
    if posix.is_absolute() or ".." in posix.parts:
        raise RegistryIntegrityError(f"Path traversal rejected for {field_name}: {path_str!r}.")
    if any(part in {"", "."} for part in posix.parts):
        raise RegistryIntegrityError(f"Malformed relative segments in {field_name}: {path_str!r}.")
    if allowed_extensions is not None and posix.suffix.lower() not in allowed_extensions:
        raise RegistryIntegrityError(
            f"Unsupported extension '{posix.suffix}' for {field_name}; allowed={sorted(allowed_extensions)}."
        )
    return normalized


def resolve_safe_project_path(
    project_root: Path,
    rel_path: str,
    *,
    allowed_extensions: frozenset[str] | None = None,
    field_name: str = "checkpoint_path",
) -> Path:
    normalized = validate_safe_relative_path(
        rel_path,
        allowed_extensions=allowed_extensions,
        field_name=field_name,
    )
    root_resolved = project_root.resolve()
    current = root_resolved
    for part in PurePosixPath(normalized).parts:
        current = current / part
        if current.is_symlink():
            raise RegistryIntegrityError(
                f"Symlink escape rejected at segment '{current}' while resolving {field_name}."
            )
    resolved = current.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise RegistryIntegrityError(
            f"Resolved path escapes approved project root: {resolved} not within {root_resolved}."
        )
    return resolved


def validate_registry_entry(entry: dict[str, Any]) -> None:
    if not isinstance(entry, dict):
        raise RegistryIntegrityError(f"Registry entry must be a dict, got {type(entry).__name__}.")
    missing = [field for field in REQUIRED_ENTRY_FIELDS if field not in entry]
    if missing:
        raise RegistryIntegrityError(f"Registry entry missing required fields: {missing}")

    model_id = entry["model_id"]
    if not isinstance(model_id, str) or not model_id.strip() or model_id != model_id.strip():
        raise RegistryIntegrityError(f"Registry entry has invalid model_id: {model_id!r}")

    family = entry["model_family"]
    if family not in VALID_MODEL_FAMILIES:
        raise RegistryIntegrityError(
            f"Invalid model_family {family!r} for '{model_id}'; allowed={sorted(VALID_MODEL_FAMILIES)}."
        )

    category = entry["category"]
    if category not in VALID_CATEGORIES:
        raise RegistryIntegrityError(
            f"Invalid category {category!r} for '{model_id}'; allowed={sorted(VALID_CATEGORIES)}."
        )
    if family == "patchcore" and category not in MVTEC_CATEGORIES:
        raise RegistryIntegrityError(
            f"PatchCore entry '{model_id}' must use a valid MVTec category, got {category!r}."
        )
    if family == "yolo" and category not in YOLO_CATEGORIES:
        raise RegistryIntegrityError(
            f"YOLO entry '{model_id}' must use a valid YOLO taxonomy category, got {category!r}."
        )

    split_proto = entry["split_protocol"]
    if split_proto not in VALID_PROTOCOL_ENUMS:
        raise RegistryIntegrityError(
            f"Invalid split_protocol {split_proto!r} for '{model_id}'."
        )

    elig = entry["artifact_eligibility"]
    if elig not in VALID_ELIGIBILITY_ENUMS:
        raise RegistryIntegrityError(
            f"Invalid artifact_eligibility {elig!r} for '{model_id}'."
        )

    validate_sha256_hex(entry["checkpoint_sha256"], field_name=f"{model_id}.checkpoint_sha256")
    rel_path = validate_safe_relative_path(
        entry["checkpoint_path"],
        allowed_extensions=FAMILY_ALLOWED_EXTENSIONS[family],
        field_name=f"{model_id}.checkpoint_path",
    )

    if is_backup_artifact_path(rel_path) and elig != "EXCLUDED_BACKUP_ARTIFACT":
        raise RegistryIntegrityError(
            f"Backup path must be marked EXCLUDED_BACKUP_ARTIFACT: {entry['checkpoint_path']}"
        )

    if "num_classes" in entry and entry["num_classes"] is not None:
        nc = entry["num_classes"]
        if not isinstance(nc, int) or isinstance(nc, bool) or nc <= 0:
            raise RegistryIntegrityError(f"Invalid num_classes {nc!r} for '{model_id}'.")
        expected_nc = {"mvtec_73": 73, "roboflow_10": 10, "coco_80": 80}.get(category)
        if expected_nc is not None and nc != expected_nc:
            raise RegistryIntegrityError(
                f"num_classes mismatch for '{model_id}': category={category} expects {expected_nc}, got {nc}."
            )

    if "protocol_eligibility" in entry:
        pe = entry["protocol_eligibility"]
        if not isinstance(pe, dict):
            raise RegistryIntegrityError(f"protocol_eligibility must be a dict for '{model_id}'.")


def validate_calibration_artifact_entry(
    entry: dict[str, Any],
    *,
    kind: str,
) -> None:
    if not isinstance(entry, dict):
        raise RegistryIntegrityError(f"{kind} artifact entry must be a dict.")
    missing = [f for f in REQUIRED_CALIBRATION_ARTIFACT_FIELDS if f not in entry]
    if missing:
        raise RegistryIntegrityError(f"{kind} artifact missing required provenance fields: {missing}")

    art_id = entry["artifact_id"]
    if not isinstance(art_id, str) or not art_id.strip():
        raise RegistryIntegrityError(f"Empty {kind} artifact_id: {art_id!r}")
    if entry["category"] not in MVTEC_CATEGORIES:
        raise RegistryIntegrityError(f"Invalid category for {kind} '{art_id}': {entry['category']!r}")
    if entry["split_protocol"] not in APPROVED_PROTOCOLS:
        raise RegistryIntegrityError(
            f"Clean {kind} '{art_id}' must reference an approved protocol, got {entry['split_protocol']!r}."
        )
    if APPROVED_PROTOCOLS[entry["split_protocol"]].get("threshold_free_only"):
        raise RegistryIntegrityError(
            f"Threshold-free protocol '{entry['split_protocol']}' cannot register {kind} '{art_id}'."
        )
    validate_sha256_hex(entry["artifact_sha256"], field_name=f"{art_id}.artifact_sha256")
    validate_sha256_hex(entry["training_model_sha256"], field_name=f"{art_id}.training_model_sha256")
    validate_sha256_hex(entry["calibration_manifest_hash"], field_name=f"{art_id}.calibration_manifest_hash")
    validate_safe_relative_path(
        entry["artifact_path"],
        allowed_extensions=ARTIFACT_ALLOWED_EXTENSIONS[kind],
        field_name=f"{art_id}.artifact_path",
    )
    alpha = validate_finite_number(
        entry["target_normal_false_reject_rate"],
        name=f"{art_id}.target_normal_false_reject_rate",
    )
    if not (0.0 < alpha < 1.0):
        raise RegistryIntegrityError(f"Invalid target_normal_false_reject_rate={alpha} for '{art_id}'.")
    get_preprocessing_config(str(entry["preprocessing_configuration"]))
    if not isinstance(entry["creation_metadata"], dict) or not entry["creation_metadata"]:
        raise RegistryIntegrityError(f"creation_metadata must be a non-empty dict for '{art_id}'.")


def validate_loaded_scaler_object(scaler_obj: Any, source_desc: str) -> None:
    """Validate deserialized joblib MinMaxScaler schema and finite numerical bounds."""
    from sklearn.preprocessing import MinMaxScaler

    if not isinstance(scaler_obj, MinMaxScaler):
        raise RegistryIntegrityError(
            f"Loaded scaler '{source_desc}' has invalid type {type(scaler_obj).__name__}; expected MinMaxScaler."
        )
    if getattr(scaler_obj, "n_features_in_", None) != 1:
        raise RegistryIntegrityError(
            f"Loaded scaler '{source_desc}' must have n_features_in_ == 1, got {getattr(scaler_obj, 'n_features_in_', None)!r}."
        )
    for attr in ("data_min_", "data_max_", "data_range_", "scale_", "min_"):
        arr = getattr(scaler_obj, attr, None)
        if arr is None:
            raise RegistryIntegrityError(f"Loaded scaler '{source_desc}' is unfitted (missing {attr}).")
        np_arr = np.asarray(arr, dtype=np.float64)
        if np_arr.shape != (1,) or not np.all(np.isfinite(np_arr)):
            raise RegistryIntegrityError(
                f"Loaded scaler '{source_desc}' has non-finite or malformed {attr}: {np_arr!r}."
            )
    if float(np.asarray(scaler_obj.data_range_)[0]) <= 0.0:
        raise RegistryIntegrityError(f"Loaded scaler '{source_desc}' has non-positive data_range_.")


def resolve_runtime_device(device_policy: str = "auto") -> str:
    """Resolve CPU/CUDA device explicitly without silent CUDA->CPU fallback."""
    policy = (device_policy or "").strip().lower()
    if policy not in {"auto", "cuda", "cpu"}:
        raise RegistryIntegrityError(f"Unsupported device_policy {device_policy!r}; use 'auto', 'cuda', or 'cpu'.")
    cuda_available = torch.cuda.is_available()
    if policy == "cuda":
        if not cuda_available:
            raise RegistryIntegrityError(
                "Requested CUDA execution (device_policy='cuda'), but CUDA is unavailable; "
                "silent CPU fallback is prohibited."
            )
        return "cuda:0"
    if policy == "cpu":
        return "cpu"
    return "cuda:0" if cuda_available else "cpu"


class CanonicalModelRegistry:
    """Authoritative governance registry enforcing SHA-256 verification, schema, protocol/mode rules, and GPU residency."""

    def __init__(
        self,
        registry_path: Path | None = None,
        mode: RuntimeMode | str | None = None,
        project_root: Path | None = None,
        max_resident_models: int = 1,
        device_policy: str = "auto",
    ) -> None:
        self.mode = parse_runtime_mode(mode)
        if max_resident_models < 1:
            raise RegistryIntegrityError(f"max_resident_models must be >= 1, got {max_resident_models}.")
        self.project_root = (project_root or PROJECT_ROOT).resolve()
        if registry_path is not None:
            self.registry_path = registry_path.resolve()
        elif self.mode == RuntimeMode.APPLICATION_DEMO:
            self.registry_path = (self.project_root / "configs" / "application_model_registry.json").resolve()
        else:
            self.registry_path = DEFAULT_CANONICAL_REGISTRY_PATH.resolve()
        self.max_resident_models = max_resident_models
        self.device_policy = device_policy

        self._lock = threading.RLock()
        self._schema_version: str = ""
        self._class_mappings: dict[str, Any] = {}
        self._entries: dict[str, dict[str, Any]] = {}
        self._thresholds: dict[str, dict[str, Any]] = {}
        self._scalers: dict[str, dict[str, Any]] = {}
        self._legacy_thresholds_quarantined: dict[str, Any] = {}
        self._legacy_scalers_quarantined: dict[str, Any] = {}
        self._loaded_models: dict[str, LoadedArtifactHandle] = {}
        self._load_order: list[str] = []
        self._loaded_scalers: dict[str, Any] = {}
        self._load_count: int = 0
        self._eviction_count: int = 0

        self._load_manifest()

    def _load_manifest(self) -> None:
        if not self.registry_path.is_file():
            raise FileNotFoundError(f"Canonical registry manifest not found: {self.registry_path}")
        raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise RegistryIntegrityError("Canonical registry root JSON must be an object.")

        schema_version = raw.get("schema_version")
        if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise RegistryIntegrityError(
                f"Invalid or missing schema_version {schema_version!r}; expected one of {sorted(SUPPORTED_SCHEMA_VERSIONS)}."
            )
        self._schema_version = str(schema_version)
        self._class_mappings = dict(raw.get("class_mappings") or {})
        self._legacy_thresholds_quarantined = dict(raw.get("legacy_thresholds_quarantined") or {})
        self._legacy_scalers_quarantined = dict(raw.get("legacy_scalers_quarantined") or {})

        models = raw.get("models")
        if not isinstance(models, list):
            raise RegistryIntegrityError("Canonical registry 'models' must be a list.")

        entries: dict[str, dict[str, Any]] = {}
        for entry in models:
            validate_registry_entry(entry)
            mid = str(entry["model_id"])
            if mid in entries:
                raise RegistryIntegrityError(f"Duplicate model_id '{mid}' rejected in {self.registry_path}.")
            entries[mid] = entry

        thresholds: dict[str, dict[str, Any]] = {}
        raw_thresholds = raw.get("thresholds", [])
        if not isinstance(raw_thresholds, list):
            raise RegistryIntegrityError("Canonical registry 'thresholds' must be a list.")
        for t_entry in raw_thresholds:
            validate_calibration_artifact_entry(t_entry, kind="threshold")
            tid = str(t_entry["artifact_id"])
            if tid in thresholds:
                raise RegistryIntegrityError(f"Duplicate threshold artifact_id '{tid}' rejected.")
            thresholds[tid] = t_entry

        scalers: dict[str, dict[str, Any]] = {}
        raw_scalers = raw.get("scalers", [])
        if not isinstance(raw_scalers, list):
            raise RegistryIntegrityError("Canonical registry 'scalers' must be a list.")
        for s_entry in raw_scalers:
            validate_calibration_artifact_entry(s_entry, kind="scaler")
            sid = str(s_entry["artifact_id"])
            if sid in scalers:
                raise RegistryIntegrityError(f"Duplicate scaler artifact_id '{sid}' rejected.")
            scalers[sid] = s_entry

        # Atomic swap only after entire manifest validates cleanly (no partial load)
        self._entries = entries
        self._thresholds = thresholds
        self._scalers = scalers

    @property
    def schema_version(self) -> str:
        return self._schema_version

    def list_model_ids(self, include_excluded: bool = False) -> list[str]:
        ids = []
        for mid, entry in sorted(self._entries.items()):
            if not include_excluded and (
                is_backup_artifact_path(str(entry["checkpoint_path"]))
                or entry["artifact_eligibility"] == "EXCLUDED_BACKUP_ARTIFACT"
            ):
                continue
            ids.append(mid)
        return ids

    def get_entry(self, model_id: str) -> dict[str, Any]:
        if model_id not in self._entries:
            raise KeyError(f"Model ID '{model_id}' not registered in {self.registry_path}")
        return dict(self._entries[model_id])

    def find_legacy_patchcore_model_id(self, category: str) -> str:
        """Return canonical model_id for legacy MVTec PatchCore model in LEGACY_DEMO only."""
        if self.mode != RuntimeMode.LEGACY_DEMO:
            raise QuarantinedArtifactError(
                "Implicit category->legacy checkpoint lookup is prohibited in CLEAN_RESEARCH mode."
            )
        cat = category.lower().strip()
        if cat not in MVTEC_CATEGORIES or is_backup_artifact_path(cat):
            raise KeyError(f"Unsupported PatchCore category '{category}'.")
        ckpt_id = (
            f"models__patchcore__{cat}__Patchcore__MVTecAD__{cat}__latest__weights__lightning__model.ckpt"
        )
        if ckpt_id in self._entries:
            return ckpt_id
        pt_id = f"models__patchcore__{cat}__model.pt"
        if pt_id in self._entries:
            return pt_id
        raise KeyError(f"Canonical legacy PatchCore entry not found for category '{category}'.")

    def get_class_mapping_info(self, taxonomy_name: str) -> dict[str, Any]:
        if taxonomy_name not in self._class_mappings:
            raise KeyError(f"Class mapping '{taxonomy_name}' not defined in canonical registry.")
        return dict(self._class_mappings[taxonomy_name])

    def _validate_clean_constraints(
        self,
        entry: dict[str, Any],
        *,
        split_protocol: str | None,
        expected_model_family: str | None,
        expected_category: str | None,
        expected_class_mapping_hash: str | None,
        expected_num_classes: int | None,
        expected_preprocessing_config_id: str | None,
        require_threshold_calibration: bool,
        use_case: str,
    ) -> None:
        mid = str(entry["model_id"])
        if split_protocol is None or not str(split_protocol).strip():
            raise RegistryIntegrityError(
                f"Explicit approved split_protocol is mandatory when resolving '{mid}' in CLEAN_RESEARCH mode."
            )
        if split_protocol not in APPROVED_PROTOCOLS:
            raise RegistryIntegrityError(f"Unapproved split protocol: '{split_protocol}'")

        if expected_model_family is not None and entry["model_family"] != expected_model_family:
            raise RegistryIntegrityError(
                f"Model family mismatch for '{mid}': expected='{expected_model_family}', actual='{entry['model_family']}'."
            )
        if expected_category is not None and entry["category"] != expected_category:
            raise RegistryIntegrityError(
                f"Category mismatch for '{mid}': expected='{expected_category}', actual='{entry['category']}'."
            )
        if expected_class_mapping_hash is not None and entry["class_mapping_hash"] != expected_class_mapping_hash:
            raise RegistryIntegrityError(
                f"Class mapping mismatch for '{mid}': expected_hash='{expected_class_mapping_hash}', actual='{entry['class_mapping_hash']}'."
            )
        if expected_num_classes is not None and entry.get("num_classes") is not None:
            if int(entry["num_classes"]) != int(expected_num_classes):
                raise RegistryIntegrityError(
                    f"Class count mismatch for '{mid}': expected={expected_num_classes}, actual={entry['num_classes']}."
                )
        if (
            expected_preprocessing_config_id is not None
            and entry["preprocessing_configuration"] != expected_preprocessing_config_id
        ):
            raise RegistryIntegrityError(
                f"Preprocessing config mismatch for '{mid}': expected='{expected_preprocessing_config_id}', "
                f"actual='{entry['preprocessing_configuration']}'."
            )

        elig = str(entry["artifact_eligibility"])
        if elig in QUARANTINED_ELIGIBILITIES:
            raise QuarantinedArtifactError(
                f"Artifact '{mid}' ({elig}) is quarantined and rejected in CLEAN_RESEARCH mode."
            )

        # Explicitly reject all historical YOLO artifacts in clean research
        if entry["model_family"] == "yolo":
            if elig in HISTORICAL_YOLO_PROHIBITED_FOR_CLEAN:
                raise QuarantinedArtifactError(
                    f"Historical/incompatible YOLO artifact '{mid}' ({elig}) is rejected in CLEAN_RESEARCH mode."
                )
            if elig == "VALID_PRETRAINED_BACKBONE_COCO":
                if use_case != "generic_pretrained_initializer" or split_protocol != "CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY":
                    raise QuarantinedArtifactError(
                        f"Generic COCO pretrained checkpoint '{mid}' cannot be used as a defect detector/evaluator "
                        f"(only allowed explicitly as documented generic_pretrained_initializer under Protocol B)."
                    )

        self.validate_protocol_compatibility(
            entry,
            split_protocol=split_protocol,
            require_threshold_calibration=require_threshold_calibration,
            use_case=use_case,
        )

        # Protocol-specific matrix enforcement if present on entry
        pe = entry.get("protocol_eligibility") or {}
        if isinstance(pe, dict) and split_protocol in pe:
            status = str(pe[split_protocol])
            allowed_matrix_statuses = {
                "ELIGIBLE",
                "ELIGIBLE_THRESHOLD_FREE_ONLY",
                "ELIGIBLE_GENERIC_INITIALIZER_ONLY",
            }
            if status not in allowed_matrix_statuses:
                raise QuarantinedArtifactError(
                    f"Artifact '{mid}' has status '{status}' under protocol '{split_protocol}' and is not eligible."
                )
            if status == "ELIGIBLE_THRESHOLD_FREE_ONLY" and require_threshold_calibration:
                raise RegistryIntegrityError(
                    f"Artifact '{mid}' is restricted to threshold-free evaluation under '{split_protocol}'."
                )
            if status == "ELIGIBLE_GENERIC_INITIALIZER_ONLY" and use_case != "generic_pretrained_initializer":
                raise QuarantinedArtifactError(
                    f"Artifact '{mid}' is an initializer only under '{split_protocol}', not eligible for '{use_case}'."
                )

        # Preprocessing config must exist for PatchCore
        prep_id = str(entry["preprocessing_configuration"])
        if prep_id not in {"yolo_ultralytics_letterbox", "N/A"}:
            get_preprocessing_config(prep_id)

        if require_threshold_calibration:
            for ref_key in ("threshold_reference", "scaler_reference"):
                ref = entry.get(ref_key) or {}
                if isinstance(ref, dict):
                    ref_elig = str(ref.get("eligibility", ""))
                    if ref_elig in QUARANTINED_ELIGIBILITIES:
                        raise QuarantinedArtifactError(
                            f"'{mid}' references quarantined {ref_key} ({ref_elig}) in CLEAN_RESEARCH mode."
                        )
                    if ref_key == "threshold_reference" and ref_elig == "NOT_CALIBRATABLE_AT_TARGET_ALPHA":
                        raise RegistryIntegrityError(
                            f"'{mid}' is NOT_CALIBRATABLE_AT_TARGET_ALPHA and cannot run threshold-dependent inference."
                        )

    def validate_protocol_compatibility(
        self,
        entry: dict[str, Any],
        *,
        split_protocol: str,
        require_threshold_calibration: bool = False,
        use_case: str = "inference",
    ) -> None:
        if split_protocol not in APPROVED_PROTOCOLS:
            raise RegistryIntegrityError(f"Unapproved split protocol: '{split_protocol}'")
        proto_cfg = APPROVED_PROTOCOLS[split_protocol]
        if proto_cfg.get("threshold_free_only") and require_threshold_calibration:
            raise RegistryIntegrityError(
                f"Protocol '{split_protocol}' is threshold-free only (0 calibration images)."
            )
        if entry["model_family"] == "yolo" and entry["artifact_eligibility"] == "VALID_PRETRAINED_BACKBONE_COCO":
            if use_case == "generic_pretrained_initializer" and split_protocol == "CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY":
                return
        if entry["split_protocol"] != split_protocol:
            raise RegistryIntegrityError(
                f"Model '{entry['model_id']}' was built under protocol '{entry['split_protocol']}', "
                f"cannot evaluate cleanly under '{split_protocol}'."
            )

    def resolve_checkpoint(
        self,
        model_id: str,
        *,
        split_protocol: str | None = None,
        expected_model_family: str | None = None,
        expected_category: str | None = None,
        expected_class_mapping_hash: str | None = None,
        expected_num_classes: int | None = None,
        expected_preprocessing_config_id: str | None = None,
        require_threshold_calibration: bool = False,
        use_case: str = "inference",
        verify_hash: bool = True,
    ) -> Path:
        """Resolve and verify an exact checkpoint path without silent fallback."""
        entry = self.get_entry(model_id)
        rel_path = str(entry["checkpoint_path"])

        if is_backup_artifact_path(rel_path) or entry["artifact_eligibility"] == "EXCLUDED_BACKUP_ARTIFACT":
            raise RegistryIntegrityError(f"Refusing to load excluded backup artifact: {rel_path}")

        if self.mode in {RuntimeMode.CLEAN_RESEARCH, RuntimeMode.APPLICATION_DEMO}:
            self._validate_clean_constraints(
                entry,
                split_protocol=split_protocol,
                expected_model_family=expected_model_family,
                expected_category=expected_category,
                expected_class_mapping_hash=expected_class_mapping_hash,
                expected_num_classes=expected_num_classes,
                expected_preprocessing_config_id=expected_preprocessing_config_id,
                require_threshold_calibration=require_threshold_calibration,
                use_case=use_case,
            )
        else:
            # LEGACY_DEMO still blocks backup artifacts and mismatched family/category/class mappings!
            if expected_model_family is not None and entry["model_family"] != expected_model_family:
                raise RegistryIntegrityError(
                    f"Model family mismatch for '{model_id}': expected='{expected_model_family}', actual='{entry['model_family']}'."
                )
            if expected_category is not None and entry["category"] != expected_category:
                raise RegistryIntegrityError(
                    f"Category mismatch for '{model_id}': expected='{expected_category}', actual='{entry['category']}'."
                )
            if expected_class_mapping_hash is not None and entry["class_mapping_hash"] != expected_class_mapping_hash:
                raise RegistryIntegrityError(
                    f"Class mapping mismatch for '{model_id}': expected_hash='{expected_class_mapping_hash}', actual='{entry['class_mapping_hash']}'."
                )
            if expected_num_classes is not None and entry.get("num_classes") is not None:
                if int(entry["num_classes"]) != int(expected_num_classes):
                    raise RegistryIntegrityError(
                        f"Class count mismatch for '{model_id}': expected={expected_num_classes}, actual={entry['num_classes']}."
                    )
            if entry["model_family"] == "yolo" and entry["artifact_eligibility"] == "VALID_PRETRAINED_BACKBONE_COCO":
                raise RegistryIntegrityError(
                    f"Generic COCO checkpoint '{model_id}' is not a defect detector checkpoint."
                )
            logger.warning(
                "LEGACY_DEMO mode explicitly active for model_id='%s' (eligibility=%s, sha256=%s).",
                model_id,
                entry["artifact_eligibility"],
                entry["checkpoint_sha256"][:12],
            )

        ckpt_path = resolve_safe_project_path(
            self.project_root,
            rel_path,
            allowed_extensions=FAMILY_ALLOWED_EXTENSIONS[str(entry["model_family"])],
            field_name=f"{model_id}.checkpoint_path",
        )
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Registered checkpoint missing on disk (no fallback allowed): {ckpt_path}"
            )

        if verify_hash:
            actual_sha = sha256_file(ckpt_path)
            expected_sha = str(entry["checkpoint_sha256"])
            if actual_sha != expected_sha:
                raise RegistryIntegrityError(
                    f"SHA-256 mismatch for '{model_id}' ({rel_path}): "
                    f"expected={expected_sha}, actual={actual_sha}"
                )

        return ckpt_path

    def resolve_threshold_artifact(
        self,
        threshold_artifact_id: str,
        *,
        expected_category: str,
        expected_model_id: str,
        expected_protocol: str,
        expected_model_sha256: str,
        expected_preprocessing_config_id: str,
    ) -> dict[str, Any]:
        """Resolve, verify SHA-256 & provenance, and read a registered clean threshold JSON."""
        if self.mode not in {RuntimeMode.CLEAN_RESEARCH, RuntimeMode.APPLICATION_DEMO}:
            raise RegistryIntegrityError("resolve_threshold_artifact is for clean registered threshold bundles.")
        if threshold_artifact_id not in self._thresholds:
            raise RegistryIntegrityError(
                f"Unregistered clean threshold artifact '{threshold_artifact_id}' rejected (arbitrary threshold injection prohibited)."
            )
        t_entry = dict(self._thresholds[threshold_artifact_id])
        if t_entry["category"] != expected_category:
            raise RegistryIntegrityError(f"Threshold category mismatch for '{threshold_artifact_id}'.")
        if t_entry["model_id"] != expected_model_id:
            raise RegistryIntegrityError(f"Threshold model_id mismatch for '{threshold_artifact_id}'.")
        if t_entry["split_protocol"] != expected_protocol:
            raise RegistryIntegrityError(f"Threshold protocol mismatch for '{threshold_artifact_id}'.")
        if t_entry["training_model_sha256"] != expected_model_sha256:
            raise RegistryIntegrityError(f"Threshold training_model_sha256 mismatch for '{threshold_artifact_id}'.")
        if t_entry["preprocessing_configuration"] != expected_preprocessing_config_id:
            raise RegistryIntegrityError(f"Threshold preprocessing mismatch for '{threshold_artifact_id}'.")

        art_path = resolve_safe_project_path(
            self.project_root,
            str(t_entry["artifact_path"]),
            allowed_extensions=ARTIFACT_ALLOWED_EXTENSIONS["threshold"],
            field_name=f"{threshold_artifact_id}.artifact_path",
        )
        if not art_path.is_file():
            raise FileNotFoundError(f"Registered threshold file missing: {art_path}")
        actual_sha = sha256_file(art_path)
        if actual_sha != t_entry["artifact_sha256"]:
            raise RegistryIntegrityError(
                f"SHA-256 mismatch for threshold '{threshold_artifact_id}': expected={t_entry['artifact_sha256']}, actual={actual_sha}"
            )
        payload = json.loads(art_path.read_text(encoding="utf-8"))
        if payload.get("status") == "NOT_CALIBRATABLE_AT_TARGET_ALPHA":
            raise RegistryIntegrityError(
                f"Threshold '{threshold_artifact_id}' is NOT_CALIBRATABLE_AT_TARGET_ALPHA."
            )
        raw_thresh = payload["threshold"] if "threshold" in payload else payload.get("threshold_value")
        threshold_val = validate_finite_number(raw_thresh, name=f"{threshold_artifact_id}.threshold")
        return {
            "artifact_id": threshold_artifact_id,
            "artifact_sha256": actual_sha,
            "threshold": threshold_val,
            "calibration_method": t_entry["calibration_method"],
            "target_normal_false_reject_rate": t_entry["target_normal_false_reject_rate"],
            "calibration_manifest_hash": t_entry["calibration_manifest_hash"],
        }

    def resolve_and_load_scaler_artifact(
        self,
        scaler_artifact_id: str,
        *,
        expected_category: str,
        expected_model_id: str,
        expected_protocol: str,
        expected_model_sha256: str,
        expected_preprocessing_config_id: str,
    ) -> tuple[Any, dict[str, Any]]:
        """Resolve, verify SHA-256 & approved path, load, and schema-validate a clean registered scaler."""
        if self.mode not in {RuntimeMode.CLEAN_RESEARCH, RuntimeMode.APPLICATION_DEMO}:
            raise RegistryIntegrityError("resolve_and_load_scaler_artifact is for clean registered scaler bundles.")
        if scaler_artifact_id not in self._scalers:
            raise RegistryIntegrityError(
                f"Unregistered clean scaler artifact '{scaler_artifact_id}' rejected."
            )
        s_entry = dict(self._scalers[scaler_artifact_id])
        rel = str(s_entry["artifact_path"]).replace("\\", "/")
        if rel.startswith("models/scalers/"):
            raise QuarantinedArtifactError(
                f"Legacy scaler path '{rel}' is prohibited for clean scaler '{scaler_artifact_id}'."
            )
        if s_entry["category"] != expected_category:
            raise RegistryIntegrityError(f"Scaler category mismatch for '{scaler_artifact_id}'.")
        if s_entry["model_id"] != expected_model_id:
            raise RegistryIntegrityError(f"Scaler model_id mismatch for '{scaler_artifact_id}'.")
        if s_entry["split_protocol"] != expected_protocol:
            raise RegistryIntegrityError(f"Scaler protocol mismatch for '{scaler_artifact_id}'.")
        if s_entry["training_model_sha256"] != expected_model_sha256:
            raise RegistryIntegrityError(f"Scaler training_model_sha256 mismatch for '{scaler_artifact_id}'.")
        if s_entry["preprocessing_configuration"] != expected_preprocessing_config_id:
            raise RegistryIntegrityError(f"Scaler preprocessing mismatch for '{scaler_artifact_id}'.")

        art_path = resolve_safe_project_path(
            self.project_root,
            rel,
            allowed_extensions=ARTIFACT_ALLOWED_EXTENSIONS["scaler"],
            field_name=f"{scaler_artifact_id}.artifact_path",
        )
        if not art_path.is_file():
            raise FileNotFoundError(f"Registered scaler file missing: {art_path}")
        actual_sha = sha256_file(art_path)
        if actual_sha != s_entry["artifact_sha256"]:
            raise RegistryIntegrityError(
                f"SHA-256 mismatch for scaler '{scaler_artifact_id}': expected={s_entry['artifact_sha256']}, actual={actual_sha}"
            )
        if scaler_artifact_id not in self._loaded_scalers:
            scaler_obj = joblib.load(art_path)
            validate_loaded_scaler_object(scaler_obj, scaler_artifact_id)
            self._loaded_scalers[scaler_artifact_id] = scaler_obj
        return self._loaded_scalers[scaler_artifact_id], {
            "artifact_id": scaler_artifact_id,
            "artifact_sha256": actual_sha,
            "artifact_path": rel,
        }

    def get_legacy_threshold(self, category: str) -> tuple[float, dict[str, Any]]:
        """Explicitly read legacy test-tuned threshold ONLY in LEGACY_DEMO mode with SHA-256 check."""
        if self.mode != RuntimeMode.LEGACY_DEMO:
            raise QuarantinedArtifactError(
                f"Legacy threshold for '{category}' in models/thresholds/thresholds.json is quarantined "
                "(LEGACY_TEST_TUNED_NOT_ELIGIBLE_FOR_CLEAN_EVALUATION) in CLEAN_RESEARCH mode."
            )
        cat = category.lower().strip()
        thresh_rel = "models/thresholds/thresholds.json"
        thresh_path = resolve_safe_project_path(
            self.project_root,
            thresh_rel,
            allowed_extensions=frozenset({".json"}),
            field_name="legacy_thresholds",
        )
        if not thresh_path.is_file():
            raise FileNotFoundError(f"Legacy thresholds file missing: {thresh_path}")
        actual_sha = sha256_file(thresh_path)
        expected_sha = self._legacy_thresholds_quarantined.get("thresholds_json_sha256")
        if expected_sha and actual_sha != expected_sha:
            raise RegistryIntegrityError(
                f"SHA-256 mismatch on legacy thresholds.json: expected={expected_sha}, actual={actual_sha}"
            )
        data = json.loads(thresh_path.read_text(encoding="utf-8"))
        if cat not in data or "threshold" not in data[cat]:
            raise KeyError(f"Category '{cat}' not found in {thresh_rel}")
        val = validate_finite_number(data[cat]["threshold"], name=f"legacy_threshold[{cat}]")
        logger.warning(
            "LEGACY_DEMO: using test-tuned threshold for '%s' (threshold=%.4f, sha256=%s).",
            cat,
            val,
            actual_sha[:12],
        )
        return val, {
            "artifact_id": f"legacy_threshold::{cat}",
            "artifact_path": thresh_rel,
            "artifact_sha256": actual_sha,
            "eligibility": "LEGACY_TEST_TUNED_NOT_ELIGIBLE_FOR_CLEAN_EVALUATION",
        }

    def get_legacy_scaler_metadata(self, category: str) -> dict[str, Any]:
        if self.mode != RuntimeMode.LEGACY_DEMO:
            raise QuarantinedArtifactError(
                f"Legacy scaler for '{category}' in models/scalers/ is quarantined in CLEAN_RESEARCH mode."
            )
        cat = category.lower().strip()
        meta = dict(self._legacy_scalers_quarantined.get(cat) or {})
        rel = meta.get("artifact_path") or f"models/scalers/{cat}_scaler.pkl"
        expected_sha = meta.get("artifact_sha256")
        return {"artifact_id": f"legacy_scaler::{cat}", "artifact_path": rel, "artifact_sha256": expected_sha}

    def load_model_on_demand(
        self,
        model_id: str,
        *,
        device_policy: str | None = None,
        **resolve_kwargs: Any,
    ) -> LoadedArtifactHandle:
        """Load a single verified model on demand (thread-safe, max_resident_models=1 for 4GB RTX 2050)."""
        with self._lock:
            eff_policy = device_policy or self.device_policy
            target_device = resolve_runtime_device(eff_policy)

            if model_id in self._loaded_models:
                handle = self._loaded_models[model_id]
                if handle.device == target_device or (
                    target_device.startswith("cuda") and handle.device.startswith("cuda")
                ):
                    if model_id in self._load_order:
                        self._load_order.remove(model_id)
                        self._load_order.append(model_id)
                    return handle
                self.unload_model(model_id)

            ckpt_path = self.resolve_checkpoint(model_id, **resolve_kwargs)
            entry = self.get_entry(model_id)
            family = str(entry["model_family"])

            # Enforce GPU residency budget BEFORE loading a new heavy checkpoint
            while len(self._loaded_models) >= self.max_resident_models and self._load_order:
                evict_id = self._load_order.pop(0)
                if evict_id in self._loaded_models:
                    self._loaded_models.pop(evict_id, None)
                    self._eviction_count += 1
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            def _load_for_device(dev: str) -> tuple[Any, str]:
                if family == "patchcore":
                    from anomalib.models import Patchcore

                    if ckpt_path.suffix.lower() == ".pt":
                        raw_pt = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
                        if not isinstance(raw_pt, dict) or "model_state_dict" not in raw_pt:
                            raise RegistryIntegrityError(
                                f"Invalid PatchCore .pt checkpoint format for '{model_id}': missing model_state_dict."
                            )
                        loaded_model = Patchcore(
                            backbone=raw_pt["backbone"],
                            layers=raw_pt["layers"],
                            num_neighbors=raw_pt.get("num_neighbors", 9),
                            coreset_sampling_ratio=raw_pt.get("coreset_sampling_ratio", 0.1),
                            pre_processor=False,
                        )
                        loaded_model.model.load_state_dict(raw_pt["model_state_dict"])
                        if "memory_bank" in raw_pt:
                            loaded_model.model.memory_bank = raw_pt["memory_bank"].to(dev)
                    else:
                        loaded_model = Patchcore.load_from_checkpoint(checkpoint_path=str(ckpt_path), map_location=dev)
                    loaded_model.to(dev)
                    loaded_model.eval()
                    return loaded_model, str(next(loaded_model.parameters()).device)
                if family == "yolo":
                    cfg_dir = self.project_root / "backend" / "app_data" / "_ultralytics_cfg"
                    cfg_dir.mkdir(parents=True, exist_ok=True)
                    os.environ.setdefault("YOLO_CONFIG_DIR", str(cfg_dir))
                    from ultralytics import YOLO

                    if str(ckpt_path).lower().endswith(".onnx"):
                        raise RegistryIntegrityError(
                            f"ONNX artifact '{model_id}' cannot be loaded cleanly via PyTorch YOLO loader."
                        )
                    loaded_model = YOLO(str(ckpt_path))
                    exp_nc = entry.get("num_classes")
                    actual_nc = getattr(getattr(loaded_model, "model", None), "nc", None)
                    actual_names = getattr(loaded_model, "names", None)
                    if exp_nc is not None and actual_nc is not None and int(actual_nc) != int(exp_nc):
                        raise RegistryIntegrityError(
                            f"YOLO nc mismatch for '{model_id}': expected={exp_nc}, actual={actual_nc}."
                        )
                    if exp_nc is not None and isinstance(actual_names, (dict, list)) and len(actual_names) != int(exp_nc):
                        raise RegistryIntegrityError(
                            f"YOLO class names count mismatch for '{model_id}': expected={exp_nc}, actual={len(actual_names)}."
                        )
                    if dev.startswith("cuda"):
                        loaded_model.to(dev)
                        return loaded_model, "cuda:0"
                    return loaded_model, "cpu"
                raise RegistryIntegrityError(f"Unsupported model_family for loading: '{family}'")

            try:
                model, actual_device = _load_for_device(target_device)
            except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
                if eff_policy.strip().lower() == "auto" and target_device.startswith("cuda"):
                    logger.warning(
                        "CUDA load failed for '%s' (%s); clearing VRAM and falling back to CPU.",
                        model_id,
                        exc,
                    )
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    model, actual_device = _load_for_device("cpu")
                else:
                    raise RegistryIntegrityError(
                        f"Failed to load model '{model_id}' on device '{target_device}': {exc}"
                    ) from exc

            handle = LoadedArtifactHandle(
                model=model,
                model_id=model_id,
                model_family=family,
                checkpoint_path=ckpt_path,
                checkpoint_sha256=str(entry["checkpoint_sha256"]),
                category=str(entry["category"]),
                split_protocol=str(entry["split_protocol"]),
                runtime_mode=self.mode.value,
                preprocessing_configuration=str(entry["preprocessing_configuration"]),
                class_mapping_hash=str(entry["class_mapping_hash"]),
                num_classes=entry.get("num_classes"),
                device=actual_device,
                device_policy=eff_policy,
            )
            self._loaded_models[model_id] = handle
            self._load_order.append(model_id)
            self._load_count += 1
            return handle

    def unload_model(self, model_id: str) -> None:
        """Release a loaded model from memory and clear CUDA cache if available."""
        with self._lock:
            if model_id in self._loaded_models:
                self._loaded_models.pop(model_id, None)
                if model_id in self._load_order:
                    self._load_order.remove(model_id)
                self._eviction_count += 1
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def clear_cache(self) -> None:
        with self._lock:
            self._eviction_count += len(self._loaded_models)
            self._loaded_models.clear()
            self._load_order.clear()
            self._loaded_scalers.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def get_residency_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "runtime_mode": self.mode.value,
                "max_resident_models": self.max_resident_models,
                "resident_count": len(self._loaded_models),
                "resident_model_ids": list(self._loaded_models.keys()),
                "devices": {mid: h.device for mid, h in self._loaded_models.items()},
                "device_policy": self.device_policy,
                "total_loads": self._load_count,
                "total_evictions": self._eviction_count,
                "cuda_available": torch.cuda.is_available(),
            }
