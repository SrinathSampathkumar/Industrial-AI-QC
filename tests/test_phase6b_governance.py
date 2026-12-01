"""Unit, security, calibration & FastAPI route integration tests for Phase 6B Revision 1."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from sklearn.preprocessing import MinMaxScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend import app as backend_app
from backend import app_patchcore as backend_patchcore_app
from backend import live as backend_live
from scripts.api import category_router, predict as api_predict
from scripts.inference import inference_patchcore
from scripts.inference.yolo_detector import YOLODetector
from scripts.inference.yolo_patchcore_pipeline import HybridInspectionPipeline
from scripts.registry.calibration import (
    DEFAULT_NORMAL_CALIBRATION_POLICY,
    RuntimeMode,
    classify_anomaly_score,
    compute_normal_quantile_threshold,
)
from scripts.registry.canonical_registry import (
    AppRuntimeConfig,
    CanonicalModelRegistry,
    QuarantinedArtifactError,
    RegistryIntegrityError,
    is_backup_artifact_path,
    resolve_runtime_device,
    sha256_file,
    validate_registry_entry,
)
from scripts.registry.model_registry import ModelRegistry
from scripts.registry.preprocessing import build_patchcore_transform, get_preprocessing_config
from scripts.utils.scaler import ScoreScaler

PHASE6B_DIR = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6B"
REV1_DIR = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6B_revision1"
REGISTRY_JSON = REV1_DIR / "canonical_model_registry.json"


def _sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _make_mini_registry(
    tmp_path: Path,
    entry_overrides: dict | None = None,
    *,
    with_clean_calibration: bool = False,
    schema_version: str | None = "phase6b_revision1.canonical_model_registry.v1",
) -> tuple[Path, Path, dict]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    ckpt = tmp_path / "dummy_model.pt"
    torch.save(
        {
            "model_state_dict": {},
            "backbone": "wide_resnet50_2",
            "layers": ["layer2", "layer3"],
            "num_neighbors": 9,
            "coreset_sampling_ratio": 0.1,
            "category": "bottle",
            "memory_bank": torch.zeros((2, 1024), dtype=torch.float32),
        },
        ckpt,
    )
    ckpt_sha = sha256_file(ckpt)
    manifest_hash = _sha_text("protocol_a2_manifest")
    binary_hash = _sha_text("binary_2class_normal_vs_anomaly")

    entry = {
        "model_id": "test_clean_patchcore_bottle",
        "model_family": "patchcore",
        "architecture": "Patchcore(wide_resnet50_2)",
        "model_version": "v1_clean",
        "checkpoint_path": "dummy_model.pt",
        "checkpoint_sha256": ckpt_sha,
        "category": "bottle",
        "num_classes": 2,
        "dataset_id": "mvtec_ad_raw:bottle",
        "dataset_manifest_hash": manifest_hash,
        "split_protocol": "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
        "training_split": "train",
        "calibration_split": "cal_val",
        "evaluation_split": "test",
        "training_seed": "42",
        "input_resolution": "256x256",
        "preprocessing_configuration": "patchcore_mvtec_256_rgb_v1",
        "class_mapping_hash": binary_hash,
        "scaler_reference": {"path": None, "eligibility": "CLEAN_NONE"},
        "threshold_reference": {"path": "clean_thresh.json", "eligibility": "CALIBRATED_NORMAL_ONLY"},
        "calibration_method": "NORMAL_ONLY_ORDER_STATISTIC_CONFORMAL_QUANTILE",
        "training_provenance": "unit_test",
        "artifact_eligibility": "CLEAN_TRAINED_CHECKPOINT",
        "creation_timestamp": "2026-11-25T00:00:00+00:00",
        "software_versions": {"python": "3.12.0"},
    }
    if entry_overrides:
        entry.update(entry_overrides)

    thresholds = []
    scalers = []
    extra = {"threshold_artifact_id": None, "scaler_artifact_id": None}
    if with_clean_calibration:
        thresh_file = tmp_path / "clean_thresh.json"
        thresh_file.write_text(
            json.dumps({"status": "CALIBRATED_NORMAL_ONLY", "threshold": 0.45}),
            encoding="utf-8",
        )
        t_sha = sha256_file(thresh_file)
        thresholds.append(
            {
                "artifact_id": "clean_thresh_bottle_a2",
                "artifact_path": "clean_thresh.json",
                "artifact_sha256": t_sha,
                "category": "bottle",
                "model_id": entry["model_id"],
                "split_protocol": entry["split_protocol"],
                "calibration_manifest_hash": manifest_hash,
                "calibration_method": "NORMAL_ONLY_ORDER_STATISTIC_CONFORMAL_QUANTILE",
                "target_normal_false_reject_rate": 0.05,
                "training_model_sha256": entry["checkpoint_sha256"],
                "preprocessing_configuration": "patchcore_mvtec_256_rgb_v1",
                "creation_metadata": {"source": "unit_test"},
            }
        )
        scaler = MinMaxScaler(feature_range=(0, 100))
        scaler.fit(np.array([[0.1], [0.9]], dtype=np.float64))
        scaler_file = tmp_path / "clean_bottle_scaler.pkl"
        joblib.dump(scaler, scaler_file)
        s_sha = sha256_file(scaler_file)
        scalers.append(
            {
                "artifact_id": "clean_scaler_bottle_a2",
                "artifact_path": "clean_bottle_scaler.pkl",
                "artifact_sha256": s_sha,
                "artifact_format": "joblib_minmax_scaler",
                "category": "bottle",
                "model_id": entry["model_id"],
                "split_protocol": entry["split_protocol"],
                "calibration_manifest_hash": manifest_hash,
                "calibration_method": "NORMAL_ONLY_MINMAX_BOUNDS",
                "target_normal_false_reject_rate": 0.05,
                "training_model_sha256": entry["checkpoint_sha256"],
                "preprocessing_configuration": "patchcore_mvtec_256_rgb_v1",
                "creation_metadata": {"source": "unit_test"},
            }
        )
        extra["threshold_artifact_id"] = "clean_thresh_bottle_a2"
        extra["scaler_artifact_id"] = "clean_scaler_bottle_a2"

    doc: dict = {"models": [entry], "thresholds": thresholds, "scalers": scalers}
    if schema_version is not None:
        doc["schema_version"] = schema_version
    reg_file = tmp_path / "reg.json"
    reg_file.write_text(json.dumps(doc), encoding="utf-8")
    return reg_file, ckpt, extra


# ---------------------------------------------------------------------------
# Existing core tests (preserved / schema-aligned) + new Rev 1 security checks
# ---------------------------------------------------------------------------


def test_sha256_correctness_against_live_registry() -> None:
    reg = CanonicalModelRegistry(REGISTRY_JSON, mode=RuntimeMode.CLEAN_RESEARCH)
    entry = reg.get_entry("runs__detect__runs__mvtec__yolo11s_mvtec73_v2-6__weights__best.pt")
    live_sha = sha256_file(PROJECT_ROOT / entry["checkpoint_path"])
    assert live_sha == entry["checkpoint_sha256"]
    assert len(live_sha) == 64


def test_missing_checkpoint_rejected_no_fallback(tmp_path: Path) -> None:
    reg_file, ckpt, _ = _make_mini_registry(tmp_path)
    ckpt.unlink()
    reg = CanonicalModelRegistry(reg_file, mode=RuntimeMode.CLEAN_RESEARCH, project_root=tmp_path)
    with pytest.raises(FileNotFoundError, match="no fallback allowed"):
        reg.resolve_checkpoint(
            "test_clean_patchcore_bottle",
            split_protocol="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
        )


def test_checkpoint_hash_mismatch_rejected(tmp_path: Path) -> None:
    reg_file, ckpt, _ = _make_mini_registry(tmp_path)
    ckpt.write_bytes(b"tampered-weights")
    reg = CanonicalModelRegistry(reg_file, mode=RuntimeMode.CLEAN_RESEARCH, project_root=tmp_path)
    with pytest.raises(RegistryIntegrityError, match="SHA-256 mismatch"):
        reg.resolve_checkpoint(
            "test_clean_patchcore_bottle",
            split_protocol="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
        )


def test_backup_checkpoint_excluded_everywhere() -> None:
    assert is_backup_artifact_path("models/patchcore/toothbrush_backup_k5/model.pt")
    assert is_backup_artifact_path("models/checkpoints/best_epoch9_backup.pt")
    assert is_backup_artifact_path("models/old_model.old")

    mr = ModelRegistry(mode=RuntimeMode.LEGACY_DEMO)
    assert "toothbrush_backup_k5" not in mr.list_available()

    creg = CanonicalModelRegistry(REGISTRY_JSON, mode=RuntimeMode.CLEAN_RESEARCH)
    assert all("backup" not in mid.lower() for mid in creg.list_model_ids(include_excluded=False))
    with pytest.raises(RegistryIntegrityError, match="excluded backup artifact"):
        creg.resolve_checkpoint(
            "models__checkpoints__best_epoch9_backup.pt",
            split_protocol="CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
        )


def test_invalid_registry_entry_and_schema_rejected(tmp_path: Path) -> None:
    with pytest.raises(RegistryIntegrityError, match="missing required fields"):
        validate_registry_entry({"model_id": "incomplete"})

    # Missing schema_version rejected
    bad_schema, _, _ = _make_mini_registry(tmp_path / "m1", schema_version=None)
    with pytest.raises(RegistryIntegrityError, match="schema_version"):
        CanonicalModelRegistry(bad_schema, mode=RuntimeMode.CLEAN_RESEARCH, project_root=tmp_path)

    # Duplicate model_id rejected atomically (no partial load)
    (tmp_path / "m2").mkdir(parents=True, exist_ok=True)
    dup_reg, _, _ = _make_mini_registry(tmp_path / "m2")
    doc = json.loads(dup_reg.read_text(encoding="utf-8"))
    doc["models"].append(dict(doc["models"][0]))
    dup_reg.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(RegistryIntegrityError, match="Duplicate model_id"):
        CanonicalModelRegistry(dup_reg, mode=RuntimeMode.CLEAN_RESEARCH, project_root=tmp_path / "m2")

    # Bad SHA-256 hex, traversal '..', absolute path, bad extension, bad enums
    for field, val, pattern in [
        ("checkpoint_sha256", "not-hex", "SHA-256"),
        ("checkpoint_path", "../escape.pt", "traversal"),
        ("checkpoint_path", "/abs/model.pt", "relative"),
        ("checkpoint_path", "C:/abs/model.pt", "relative"),
        ("checkpoint_path", "bad_ext.txt", "Unsupported extension"),
        ("model_family", "resnet", "model_family"),
        ("split_protocol", "UNKNOWN_PROTO", "split_protocol"),
        ("category", "mvtec_73", "PatchCore entry"),
    ]:
        bad_dir = tmp_path / f"bad_{field}_{abs(hash(val))}"
        bad_dir.mkdir(parents=True, exist_ok=True)
        rf, _, _ = _make_mini_registry(bad_dir)
        d = json.loads(rf.read_text(encoding="utf-8"))
        d["models"][0][field] = val
        rf.write_text(json.dumps(d), encoding="utf-8")
        with pytest.raises(RegistryIntegrityError, match=pattern):
            CanonicalModelRegistry(rf, mode=RuntimeMode.CLEAN_RESEARCH, project_root=bad_dir)


def test_symlink_escape_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reg_file, ckpt, _ = _make_mini_registry(tmp_path)
    creg = CanonicalModelRegistry(reg_file, mode=RuntimeMode.CLEAN_RESEARCH, project_root=tmp_path)
    original_is_symlink = Path.is_symlink

    def fake_symlink(self: Path) -> bool:
        if self.name == ckpt.name:
            return True
        return original_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", fake_symlink)
    with pytest.raises(RegistryIntegrityError, match="Symlink escape"):
        creg.resolve_checkpoint(
            "test_clean_patchcore_bottle",
            split_protocol="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
        )


def test_mandatory_mode_and_protocol_fail_closed(tmp_path: Path) -> None:
    # Low-level constructors must not silently default mode
    with pytest.raises(ValueError, match="Explicit runtime mode"):
        CanonicalModelRegistry(REGISTRY_JSON)
    with pytest.raises(ValueError, match="Explicit runtime mode"):
        ModelRegistry()
    with pytest.raises(ValueError, match="Explicit runtime mode"):
        ScoreScaler()
    with pytest.raises(ValueError, match="Explicit runtime mode"):
        YOLODetector(model_id="x")
    with pytest.raises(ValueError, match="Explicit runtime mode"):
        HybridInspectionPipeline()

    sample = PROJECT_ROOT / "datasets" / "bottle" / "test" / "good" / "000.png"
    with pytest.raises(ValueError, match="Explicit runtime mode"):
        inference_patchcore.predict_image(category="bottle", image_path=str(sample), output_dir=str(tmp_path))

    # Missing split_protocol in CLEAN_RESEARCH fails closed
    reg_file, _, _ = _make_mini_registry(tmp_path)
    creg = CanonicalModelRegistry(reg_file, mode=RuntimeMode.CLEAN_RESEARCH, project_root=tmp_path)
    with pytest.raises(RegistryIntegrityError, match="split_protocol is mandatory"):
        creg.resolve_checkpoint("test_clean_patchcore_bottle")

    # Application config safe default is CLEAN_RESEARCH when env unset
    assert AppRuntimeConfig.from_env().mode == RuntimeMode.CLEAN_RESEARCH


def test_legacy_threshold_and_scaler_rejected_in_clean_research(tmp_path: Path) -> None:
    mr = ModelRegistry(mode=RuntimeMode.CLEAN_RESEARCH)
    with pytest.raises(QuarantinedArtifactError, match="LEGACY_TEST_TUNED_NOT_ELIGIBLE_FOR_CLEAN_EVALUATION"):
        mr.get_threshold("bottle", mode=RuntimeMode.CLEAN_RESEARCH)
    with pytest.raises(QuarantinedArtifactError, match="LEGACY_TEST_TUNED_NOT_ELIGIBLE_FOR_CLEAN_EVALUATION"):
        mr.get_all_thresholds(mode=RuntimeMode.CLEAN_RESEARCH)
    with pytest.raises(RegistryIntegrityError, match="prohibited in CLEAN_RESEARCH"):
        mr.load("bottle")

    scaler = ScoreScaler(mode=RuntimeMode.CLEAN_RESEARCH)
    with pytest.raises(QuarantinedArtifactError, match="LEGACY_TEST_TUNED_NOT_ELIGIBLE_FOR_CLEAN_EVALUATION"):
        scaler.load("bottle")

    # Arbitrary custom scaler_dir rejected everywhere
    with pytest.raises(RegistryIntegrityError, match="scaler_dir"):
        ScoreScaler(mode=RuntimeMode.CLEAN_RESEARCH, scaler_dir=tmp_path)


def test_secondary_threshold_and_contaminated_artifacts_quarantined() -> None:
    creg = CanonicalModelRegistry(REGISTRY_JSON, mode=RuntimeMode.CLEAN_RESEARCH)
    with pytest.raises(QuarantinedArtifactError):
        creg.resolve_checkpoint(
            "models__checkpoints__best_masks_v1.pt",
            split_protocol="CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
        )
    with pytest.raises(RegistryIntegrityError):
        creg.resolve_checkpoint(
            "models__patchcore__bottle__model.pt",
            split_protocol="PROTOCOL_A1_STANDARD_MVTEC_REFERENCE",
            require_threshold_calibration=True,
        )
    with pytest.raises(QuarantinedArtifactError):
        creg.resolve_checkpoint(
            "models__patchcore__toothbrush__model.pt",
            split_protocol="PROTOCOL_A1_STANDARD_MVTEC_REFERENCE",
        )
    # Non-toothbrush A1 memory bank allowed threshold-free under A1 ONLY, rejected under A2
    resolved_a1 = creg.resolve_checkpoint(
        "models__patchcore__bottle__model.pt",
        split_protocol="PROTOCOL_A1_STANDARD_MVTEC_REFERENCE",
        require_threshold_calibration=False,
    )
    assert resolved_a1.is_file()
    with pytest.raises(RegistryIntegrityError):
        creg.resolve_checkpoint(
            "models__patchcore__bottle__model.pt",
            split_protocol="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
            require_threshold_calibration=False,
        )


def test_historical_yolo_roboflow_coco_and_v2_rejected_before_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "ucfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(cfg_dir))
    import ultralytics

    yolo_load_calls = {"count": 0}

    def forbidden_yolo(*args, **kwargs):
        yolo_load_calls["count"] += 1
        raise AssertionError("YOLO constructor must NEVER be called for rejected checkpoints")

    monkeypatch.setattr(ultralytics, "YOLO", forbidden_yolo)

    # Reject best_masks_v1, best_v1, protected V2, Roboflow 10-class, and COCO 80-class in CLEAN_RESEARCH Protocol B
    for mid in [
        "models__checkpoints__best_masks_v1.pt",
        "models__checkpoints__best_v1.pt",
        "runs__detect__runs__mvtec__yolo11s_mvtec73_v2-6__weights__best.pt",
        "runs__detect__runs__msme_defect_detection-3__weights__best.pt",
        "yolo11n.pt",
    ]:
        with pytest.raises((QuarantinedArtifactError, RegistryIntegrityError)):
            YOLODetector(
                mode=RuntimeMode.CLEAN_RESEARCH,
                protocol="CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
                model_id=mid,
            )

    # Even in LEGACY_DEMO, 10-class Roboflow & 80-class COCO cannot impersonate 73-class MVTec
    for incompatible_id in [
        "runs__detect__runs__msme_defect_detection-3__weights__best.pt",
        "yolo11n.pt",
    ]:
        with pytest.raises(RegistryIntegrityError):
            YOLODetector(mode=RuntimeMode.LEGACY_DEMO, model_id=incompatible_id, expected_category="mvtec_73")

    assert yolo_load_calls["count"] == 0

    # COCO pretrained allowed ONLY explicitly as generic_pretrained_initializer under Protocol B
    creg = CanonicalModelRegistry(REGISTRY_JSON, mode=RuntimeMode.CLEAN_RESEARCH)
    coco_path = creg.resolve_checkpoint(
        "yolo11n.pt",
        split_protocol="CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
        use_case="generic_pretrained_initializer",
    )
    assert coco_path.name == "yolo11n.pt"


def test_clean_research_vs_legacy_demo_and_registered_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sample = PROJECT_ROOT / "datasets" / "bottle" / "test" / "good" / "000.png"
    # Arbitrary threshold or scaler injection rejected in CLEAN_RESEARCH
    with pytest.raises(RegistryIntegrityError, match="Arbitrary calibration_threshold"):
        inference_patchcore.predict_image(
            category="bottle",
            image_path=str(sample),
            output_dir=str(tmp_path),
            mode=RuntimeMode.CLEAN_RESEARCH,
            protocol="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
            model_id="test_clean_patchcore_bottle",
            calibration_threshold=0.5,
        )

    # Build clean temp bundle + verify happy path + tampered artifact rejection
    reg_file, _, extra = _make_mini_registry(tmp_path, with_clean_calibration=True)
    creg = CanonicalModelRegistry(reg_file, mode=RuntimeMode.CLEAN_RESEARCH, project_root=tmp_path)

    class _StubPC(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.pre_processor = None
            self.dummy_p = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return SimpleNamespace(
                pred_score=torch.tensor([0.55], dtype=torch.float32),
                anomaly_map=torch.zeros((1, 1, x.shape[2], x.shape[3]), dtype=torch.float32),
            )

    from anomalib.models import Patchcore

    monkeypatch.setattr(Patchcore, "load_from_checkpoint", staticmethod(lambda **kw: _StubPC()))
    # Patch torch.load for .pt clean stub reconstruction
    orig_patchcore = Patchcore

    class _FakePC(torch.nn.Module):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__()
            self.pre_processor = None
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.model = SimpleNamespace(load_state_dict=lambda sd: None, memory_bank=None)

        def forward(self, x):
            return SimpleNamespace(
                pred_score=torch.tensor([0.55], dtype=torch.float32),
                anomaly_map=torch.zeros((1, 1, x.shape[2], x.shape[3]), dtype=torch.float32),
            )

    import anomalib.models as amodels

    monkeypatch.setattr(amodels, "Patchcore", _FakePC)

    res = inference_patchcore.predict_image(
        category="bottle",
        image_path=str(sample),
        output_dir=str(tmp_path / "hm"),
        mode=RuntimeMode.CLEAN_RESEARCH,
        protocol="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
        model_id="test_clean_patchcore_bottle",
        threshold_artifact_id=extra["threshold_artifact_id"],
        scaler_artifact_id=extra["scaler_artifact_id"],
        registry=creg,
    )
    assert res["prediction"] == "Anomaly"
    assert res["runtime_mode"] == "CLEAN_RESEARCH"
    assert res["protocol"] == "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE"
    assert res["calibration_artifact_id"] == extra["threshold_artifact_id"]
    assert res["scaler_artifact_id"] == extra["scaler_artifact_id"]
    assert res["checkpoint_sha256"]
    assert res["device"] in {"cpu", "cuda:0"}

    # Unregistered threshold fails
    with pytest.raises(RegistryIntegrityError, match="Unregistered clean threshold"):
        creg.resolve_threshold_artifact(
            "nonexistent",
            expected_category="bottle",
            expected_model_id="test_clean_patchcore_bottle",
            expected_protocol="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
            expected_model_sha256=res["checkpoint_sha256"],
            expected_preprocessing_config_id="patchcore_mvtec_256_rgb_v1",
        )

    # Corrupted scaler object (NaN data_min_) rejected even if hash matches
    bad_scaler = MinMaxScaler(feature_range=(0, 100))
    bad_scaler.fit(np.array([[0.1], [0.9]], dtype=np.float64))
    bad_scaler.data_min_ = np.array([float("nan")])
    scaler_file = tmp_path / "clean_bottle_scaler.pkl"
    joblib.dump(bad_scaler, scaler_file)
    doc = json.loads(reg_file.read_text(encoding="utf-8"))
    doc["scalers"][0]["artifact_sha256"] = sha256_file(scaler_file)
    reg_file.write_text(json.dumps(doc), encoding="utf-8")
    creg_bad = CanonicalModelRegistry(reg_file, mode=RuntimeMode.CLEAN_RESEARCH, project_root=tmp_path)
    with pytest.raises(RegistryIntegrityError, match="non-finite"):
        creg_bad.resolve_and_load_scaler_artifact(
            extra["scaler_artifact_id"],
            expected_category="bottle",
            expected_model_id="test_clean_patchcore_bottle",
            expected_protocol="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
            expected_model_sha256=res["checkpoint_sha256"],
            expected_preprocessing_config_id="patchcore_mvtec_256_rgb_v1",
        )

    # LEGACY_DEMO explicitly allowed
    mr_legacy = ModelRegistry(mode=RuntimeMode.LEGACY_DEMO)
    assert isinstance(mr_legacy.get_threshold("bottle"), float)


def test_protocol_compatibility_enforcement(tmp_path: Path) -> None:
    reg_file_a1, _, _ = _make_mini_registry(
        tmp_path,
        {
            "split_protocol": "PROTOCOL_A1_STANDARD_MVTEC_REFERENCE",
            "artifact_eligibility": "VALID_MEMORY_BANK_CHECKPOINT",
            "threshold_reference": {"path": None, "eligibility": "NONE"},
        },
    )
    creg = CanonicalModelRegistry(reg_file_a1, mode=RuntimeMode.CLEAN_RESEARCH, project_root=tmp_path)
    creg.resolve_checkpoint(
        "test_clean_patchcore_bottle",
        split_protocol="PROTOCOL_A1_STANDARD_MVTEC_REFERENCE",
        require_threshold_calibration=False,
    )
    with pytest.raises(RegistryIntegrityError, match="threshold-free only"):
        creg.resolve_checkpoint(
            "test_clean_patchcore_bottle",
            split_protocol="PROTOCOL_A1_STANDARD_MVTEC_REFERENCE",
            require_threshold_calibration=True,
        )
    with pytest.raises(RegistryIntegrityError, match="cannot evaluate cleanly"):
        creg.resolve_checkpoint(
            "test_clean_patchcore_bottle",
            split_protocol="CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
        )


def test_calibration_boundaries_non_finite_and_toothbrush_limitation() -> None:
    assert DEFAULT_NORMAL_CALIBRATION_POLICY.metric_name == "normal_false_reject_rate"

    # Reject NaN, +inf, -inf, empty, bad alpha, bool
    for bad_scores in [[], [0.1, float("nan")], [0.1, float("inf")], [0.1, float("-inf")], [True]]:
        with pytest.raises(ValueError):
            compute_normal_quantile_threshold(bad_scores, alpha=0.05)

    for bad_alpha in [0.0, 1.0, -0.1, 1.5, float("nan"), float("inf"), True]:
        with pytest.raises(ValueError):
            compute_normal_quantile_threshold([0.1] * 20, alpha=bad_alpha)

    for s, t in [
        (float("nan"), 0.5),
        (float("inf"), 0.5),
        (float("-inf"), 0.5),
        (0.5, float("nan")),
        (0.5, float("inf")),
        (0.5, float("-inf")),
    ]:
        with pytest.raises(ValueError):
            classify_anomaly_score(s, t)

    res_18 = compute_normal_quantile_threshold([0.1 * i for i in range(18)], alpha=0.05)
    assert res_18.status == "NOT_CALIBRATABLE_AT_TARGET_ALPHA"
    assert res_18.threshold is None

    res_tb = compute_normal_quantile_threshold([0.1 * i for i in range(12)], alpha=0.05)
    assert res_tb.status == "NOT_CALIBRATABLE_AT_TARGET_ALPHA"
    assert res_tb.order_statistic_k == 13

    res_19 = compute_normal_quantile_threshold([float(i) for i in range(1, 20)], alpha=0.05)
    assert res_19.status == "CALIBRATED_NORMAL_ONLY"
    assert res_19.threshold == 19.0

    tied = [0.25] * 38 + [0.50]
    res_tied = compute_normal_quantile_threshold(tied, alpha=0.05)
    assert res_tied.order_statistic_k == 38
    assert res_tied.threshold == 0.25
    assert classify_anomaly_score(0.25, res_tied.threshold) == "Normal"
    assert classify_anomaly_score(0.250001, res_tied.threshold) == "Anomaly"


def test_gpu_residency_unload_concurrency_and_no_cpu_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RegistryIntegrityError, match="silent CPU fallback is prohibited"):
        resolve_runtime_device("cuda")

    reg_file, _, _ = _make_mini_registry(tmp_path, with_clean_calibration=True)
    doc = json.loads(reg_file.read_text(encoding="utf-8"))
    e2 = dict(doc["models"][0])
    e2["model_id"] = "test_clean_patchcore_bottle_2"
    doc["models"].append(e2)
    reg_file.write_text(json.dumps(doc), encoding="utf-8")

    import anomalib.models as amodels

    class _LitePC(torch.nn.Module):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__()
            self.pre_processor = None
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.model = SimpleNamespace(load_state_dict=lambda sd: None, memory_bank=None)

    monkeypatch.setattr(amodels, "Patchcore", _LitePC)

    creg = CanonicalModelRegistry(
        reg_file, mode=RuntimeMode.CLEAN_RESEARCH, project_root=tmp_path, max_resident_models=1
    )
    creg.load_model_on_demand(
        "test_clean_patchcore_bottle",
        split_protocol="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
    )
    assert creg.get_residency_status()["resident_count"] == 1
    creg.load_model_on_demand(
        "test_clean_patchcore_bottle_2",
        split_protocol="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
    )
    status = creg.get_residency_status()
    assert status["resident_count"] == 1
    assert status["resident_model_ids"] == ["test_clean_patchcore_bottle_2"]
    assert status["total_evictions"] >= 1

    # Concurrency safety check
    def _worker(mid: str) -> int:
        creg.load_model_on_demand(mid, split_protocol="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE")
        return creg.get_residency_status()["resident_count"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = list(
            pool.map(
                _worker,
                ["test_clean_patchcore_bottle", "test_clean_patchcore_bottle_2"] * 4,
            )
        )
    assert all(c <= 1 for c in counts)

    creg.unload_model("test_clean_patchcore_bottle")
    creg.unload_model("test_clean_patchcore_bottle_2")
    assert creg.get_residency_status()["resident_count"] == 0


def test_fastapi_routes_and_live_enforcement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend import yolo_api as backend_yolo_api
    from scripts.inference.report_generator import ReportGenerator

    (tmp_path / "uploads").mkdir(parents=True, exist_ok=True)
    (tmp_path / "results" / "heatmaps").mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(backend_app, "UPLOADS_DIR", tmp_path / "uploads")
    monkeypatch.setattr(backend_app, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(backend_app, "ReportGenerator", lambda: ReportGenerator(output_dir=str(tmp_path / "inspections")))
    monkeypatch.setattr(backend_patchcore_app, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(backend_yolo_api, "_UPLOAD_DIR", tmp_path / "uploads")

    sample_bytes = (PROJECT_ROOT / "datasets" / "bottle" / "test" / "good" / "000.png").read_bytes()

    # 1. Default unconfigured CLEAN_RESEARCH fails closed on FastAPI backend & app_patchcore & yolo_api
    monkeypatch.delenv("INDUSTRIAL_QC_RUNTIME_MODE", raising=False)
    monkeypatch.delenv("INDUSTRIAL_QC_PROTOCOL", raising=False)
    monkeypatch.delenv("INDUSTRIAL_QC_YOLO_MODEL_ID", raising=False)
    monkeypatch.delenv("INDUSTRIAL_QC_REGISTRY_PATH", raising=False)

    with TestClient(backend_app.app) as client:
        h = client.get("/health").json()
        assert h["runtime_mode"] == "CLEAN_RESEARCH"
        assert h["status"] == "fail_closed_unconfigured"

        resp_inspect = client.post(
            "/inspect?category=bottle",
            files={"file": ("000.png", io.BytesIO(sample_bytes), "image/png")},
        )
        assert resp_inspect.status_code == 403

        # /yolo/inspect must reject legacy shortcuts, Roboflow 10-class, & missing protocol
        for query in [
            "/yolo/inspect?category=bottle&model=pretrained",
            "/yolo/inspect?category=bottle&model=finetuned",
            "/yolo/inspect?category=bottle&model_id=models__checkpoints__best_masks_v1.pt&protocol=CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
            "/yolo/inspect?category=bottle&model_id=runs__detect__runs__msme_defect_detection-3__weights__best.pt&protocol=CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
        ]:
            yr = client.post(query, files={"file": ("000.png", io.BytesIO(sample_bytes), "image/png")})
            assert yr.status_code == 403

    with TestClient(backend_patchcore_app.app) as pc_client:
        r_pc = pc_client.post(
            "/inspect?category=bottle",
            files={"file": ("000.png", io.BytesIO(sample_bytes), "image/png")},
        )
        assert r_pc.status_code == 403

    # 2. Category router & predict wrapper fail closed cleanly without protocol in CLEAN_RESEARCH
    assert api_predict.run_prediction("bottle", str(PROJECT_ROOT / "datasets/bottle/test/good/000.png"))["status"] == "error"
    with pytest.raises(RegistryIntegrityError, match="requires explicit approved protocol"):
        category_router.route_inspection(str(PROJECT_ROOT / "datasets/bottle/test/good/000.png"), "bottle")

    # 3. Live webcam loader rejects unconfigured CLEAN_RESEARCH & missing protocol
    with pytest.raises(RegistryIntegrityError, match="requires explicit approved --protocol"):
        backend_live.initialize_live_models(category="bottle", mode=RuntimeMode.CLEAN_RESEARCH)

    # HybridInspectionPipeline rejects missing protocol, Roboflow 10-class & V2 under Protocol B BEFORE loading YOLO
    for bad_yolo_id in [
        "runs__detect__runs__msme_defect_detection-3__weights__best.pt",
        "runs__detect__runs__mvtec__yolo11s_mvtec73_v2-6__weights__best.pt",
        "models__checkpoints__best_masks_v1.pt",
    ]:
        with pytest.raises((QuarantinedArtifactError, RegistryIntegrityError)):
            HybridInspectionPipeline(
                mode=RuntimeMode.CLEAN_RESEARCH,
                protocol="CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
                yolo_model_id=bad_yolo_id,
            )

    # 4. Clean synthetic bundle end-to-end through FastAPI backend/app.py proves full provenance emission
    reg_file, _, extra = _make_mini_registry(tmp_path, with_clean_calibration=True)
    yolo_ckpt = tmp_path / "clean_yolo.pt"
    yolo_ckpt.write_bytes(b"clean-yolo-weights")
    doc = json.loads(reg_file.read_text(encoding="utf-8"))
    mvtec_73_sha = sha256_file(PROJECT_ROOT / "datasets_yolo" / "data.yaml")
    doc["class_mappings"] = {"mvtec_73": {"num_classes": 73, "hash": mvtec_73_sha}}
    doc["models"].append(
        {
            "model_id": "clean_yolo_proto_b_v1",
            "model_family": "yolo",
            "architecture": "YOLO11s",
            "model_version": "clean_b_v1",
            "checkpoint_path": "clean_yolo.pt",
            "checkpoint_sha256": sha256_file(yolo_ckpt),
            "category": "mvtec_73",
            "num_classes": 73,
            "dataset_id": "protocol_b_manifest",
            "dataset_manifest_hash": _sha_text("proto_b"),
            "split_protocol": "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
            "training_split": "train",
            "calibration_split": "cal_val",
            "evaluation_split": "test",
            "training_seed": "42",
            "input_resolution": "640x640",
            "preprocessing_configuration": "yolo_ultralytics_letterbox",
            "class_mapping_hash": mvtec_73_sha,
            "scaler_reference": {"path": None, "eligibility": "N/A"},
            "threshold_reference": {"path": None, "eligibility": "N/A"},
            "calibration_method": "N/A",
            "training_provenance": "unit_test",
            "artifact_eligibility": "CLEAN_TRAINED_CHECKPOINT",
            "creation_timestamp": "2026-11-25T00:00:00+00:00",
            "software_versions": {"python": "3.12.0"},
        }
    )
    reg_file.write_text(json.dumps(doc), encoding="utf-8")

    # Point CanonicalModelRegistry default & project root for this clean temp test bundle
    import anomalib.models as amodels

    class _CleanStubPC(torch.nn.Module):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__()
            self.pre_processor = None
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.model = SimpleNamespace(load_state_dict=lambda sd: None, memory_bank=None)

        def forward(self, x):
            return SimpleNamespace(
                pred_score=torch.tensor([0.12], dtype=torch.float32),
                anomaly_map=torch.zeros((1, 1, x.shape[2], x.shape[3]), dtype=torch.float32),
            )

    monkeypatch.setattr(amodels, "Patchcore", _CleanStubPC)
    orig_creg_init = CanonicalModelRegistry.__init__

    def _patched_creg_init(self, registry_path=None, mode=None, project_root=None, **kw):
        orig_creg_init(self, registry_path=reg_file, mode=mode, project_root=tmp_path, **kw)

    monkeypatch.setattr(CanonicalModelRegistry, "__init__", _patched_creg_init)
    monkeypatch.setenv("INDUSTRIAL_QC_RUNTIME_MODE", "CLEAN_RESEARCH")
    monkeypatch.setenv("INDUSTRIAL_QC_PROTOCOL", "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE")
    monkeypatch.setenv("INDUSTRIAL_QC_YOLO_MODEL_ID", "clean_yolo_proto_b_v1")
    monkeypatch.setenv("INDUSTRIAL_QC_PATCHCORE_MODELS_JSON", json.dumps({"bottle": "test_clean_patchcore_bottle"}))
    monkeypatch.setenv("INDUSTRIAL_QC_THRESHOLD_ARTIFACTS_JSON", json.dumps({"bottle": extra["threshold_artifact_id"]}))
    monkeypatch.setenv("INDUSTRIAL_QC_SCALER_ARTIFACTS_JSON", json.dumps({"bottle": extra["scaler_artifact_id"]}))

    with TestClient(backend_app.app) as clean_client:
        clean_resp = clean_client.post(
            "/inspect?category=bottle",
            files={"file": ("000.png", io.BytesIO(sample_bytes), "image/png")},
        )
        assert clean_resp.status_code == 200
        payload = clean_resp.json()
        assert payload["status"] == "PASS"
        assert payload["runtime_mode"] == "CLEAN_RESEARCH"
        assert payload["protocol"] == "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE"
        assert payload["model_id"] == "test_clean_patchcore_bottle"
        assert payload["calibration_artifact_id"] == extra["threshold_artifact_id"]
        assert payload["preprocessing_configuration_id"] == "patchcore_mvtec_256_rgb_v1"
        assert payload["checkpoint_sha256"]
        assert payload["device"] in {"cpu", "cuda:0"}
        assert payload["legacy_research_prohibited"] is False


def test_preprocessing_configuration_consistency() -> None:
    from anomalib.models import Patchcore
    from torchvision.transforms.v2 import ToDtype, ToImage

    cfg = get_preprocessing_config("patchcore_mvtec_256_rgb_v1")
    inf_transform = build_patchcore_transform(cfg.config_id)
    anomalib_pp = Patchcore.configure_pre_processor(
        image_size=(cfg.resize_height, cfg.resize_width),
        center_crop_size=cfg.center_crop_size,
    )

    sample = Image.open(PROJECT_ROOT / "datasets" / "bottle" / "test" / "good" / "000.png").convert("RGB")
    t_inf = inf_transform(sample).unsqueeze(0)
    t_raw = ToDtype(torch.float32, scale=True)(ToImage()(sample)).unsqueeze(0)
    t_anom = anomalib_pp.transform(t_raw)
    assert torch.allclose(t_inf, t_anom, atol=1e-6)


def test_yolo_dataset_loader_smoke_test_isolated(tmp_path: Path) -> None:
    smoke_json = PHASE6B_DIR / "yolo_loader_smoke_test_result.json"
    assert smoke_json.is_file()
    data = json.loads(smoke_json.read_text(encoding="utf-8"))
    assert data["status"] == "PASS"
    assert data["normal_empty_ok"] is True
    assert data["normal_missing_ok"] is True
    assert data["anom_valid_ok"] is True

    cfg_dir = tmp_path / "yolo_cfg"
    cfg_dir.mkdir()
    os.environ["YOLO_CONFIG_DIR"] = str(cfg_dir)
    from ultralytics.data.dataset import YOLODataset

    img_dir = tmp_path / "ds" / "images" / "train"
    lbl_dir = tmp_path / "ds" / "labels" / "train"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    shutil.copy2(PROJECT_ROOT / "datasets/bottle/train/good/000.png", img_dir / "n_empty.png")
    (lbl_dir / "n_empty.txt").write_text("", encoding="utf-8")
    shutil.copy2(PROJECT_ROOT / "datasets/bottle/train/good/001.png", img_dir / "n_missing.png")
    shutil.copy2(PROJECT_ROOT / "datasets/bottle/test/broken_large/000.png", img_dir / "a_valid.png")
    src_lbl = PROJECT_ROOT / "datasets_yolo/labels/train/bottle__broken_large__000.txt"
    if not src_lbl.is_file():
        src_lbl = PROJECT_ROOT / "datasets_yolo/labels/val/bottle__broken_large__000.txt"
    shutil.copy2(src_lbl, lbl_dir / "a_valid.txt")

    ds = YOLODataset(
        img_path=str(img_dir),
        imgsz=640,
        augment=False,
        data={"path": str(tmp_path / "ds"), "train": "images/train", "val": "images/train", "names": {i: f"c{i}" for i in range(73)}},
        task="detect",
    )
    assert len(ds) == 3
    by_name = {Path(lb["im_file"]).name: len(lb["bboxes"]) for lb in ds.labels}
    assert by_name == {"n_empty.png": 0, "n_missing.png": 0, "a_valid.png": 1}
