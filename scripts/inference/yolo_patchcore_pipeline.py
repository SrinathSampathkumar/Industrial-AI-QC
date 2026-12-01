"""
Hybrid Inspection Pipeline
==========================
Orchestrates PatchCore anomaly detection + YOLO11 defect localization exclusively
through CanonicalModelRegistry with RTX 2050 (4 GB VRAM) on-demand model residency,
protocol enforcement, and full provenance emission.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.inference.inference_patchcore import predict_image
from scripts.inference.yolo_detector import resolve_canonical_class_names
from scripts.registry.calibration import RuntimeMode, parse_runtime_mode
from scripts.registry.canonical_registry import (
    CanonicalModelRegistry,
    RegistryIntegrityError,
    resolve_runtime_device,
)

logger = logging.getLogger(__name__)


class HybridInspectionPipeline:
    """Governance-enforced hybrid pipeline: PatchCore + YOLO via CanonicalModelRegistry."""

    LEGACY_DEMO_DEFAULT_YOLO_ID = "models__checkpoints__best_masks_v1.pt"

    def __init__(
        self,
        *,
        mode: RuntimeMode | str | None = None,
        protocol: str | None = None,
        yolo_model_id: str | None = None,
        patchcore_models: dict[str, str] | None = None,
        threshold_artifacts: dict[str, str] | None = None,
        scaler_artifacts: dict[str, str] | None = None,
        registry: CanonicalModelRegistry | None = None,
        device_policy: str = "auto",
        expected_yolo_category: str = "mvtec_73",
    ) -> None:
        self.mode = parse_runtime_mode(mode)
        self.protocol = protocol
        self.device_policy = device_policy
        self.expected_yolo_category = expected_yolo_category
        self.patchcore_models = dict(patchcore_models or {})
        self.threshold_artifacts = dict(threshold_artifacts or {})
        self.scaler_artifacts = dict(scaler_artifacts or {})

        self.registry = registry or CanonicalModelRegistry(
            mode=self.mode,
            project_root=_PROJECT_ROOT,
            max_resident_models=1,
            device_policy=device_policy,
        )
        resolve_runtime_device(device_policy)

        if self.mode == RuntimeMode.CLEAN_RESEARCH:
            if not self.protocol:
                raise RegistryIntegrityError(
                    "Explicit approved protocol is mandatory for HybridInspectionPipeline in CLEAN_RESEARCH mode."
                )
            if not yolo_model_id:
                raise RegistryIntegrityError(
                    "Exact registered yolo_model_id is mandatory for HybridInspectionPipeline in CLEAN_RESEARCH mode."
                )
            self.yolo_model_id = yolo_model_id
        else:
            self.yolo_model_id = yolo_model_id or self.LEGACY_DEMO_DEFAULT_YOLO_ID
            logger.warning(
                "HybridInspectionPipeline initialized in LEGACY_DEMO mode (yolo_model_id=%s).",
                self.yolo_model_id,
            )

        # Verify YOLO entry, taxonomy (73-class MVTec), and SHA-256 upfront without keeping 2 heavy models resident
        info = (
            self.registry.get_class_mapping_info(expected_yolo_category)
            if expected_yolo_category in {"mvtec_73", "roboflow_10"}
            else {}
        )
        self._yolo_expected_class_hash = info.get("hash")
        self._yolo_expected_num_classes = info.get("num_classes")
        self._canonical_class_names = (
            resolve_canonical_class_names(self.registry, _PROJECT_ROOT, "mvtec_73")
            if expected_yolo_category == "mvtec_73"
            else {}
        )
        self.registry.resolve_checkpoint(
            self.yolo_model_id,
            split_protocol=self.protocol if self.mode == RuntimeMode.CLEAN_RESEARCH else None,
            expected_model_family="yolo",
            expected_category=self.expected_yolo_category,
            expected_class_mapping_hash=self._yolo_expected_class_hash,
            expected_num_classes=self._yolo_expected_num_classes,
            require_threshold_calibration=False,
        )

    def inspect(
        self,
        image_path: str,
        category: str,
        output_dir: str = "reports/heatmaps",
    ) -> Dict[str, Any]:
        start_time = time.time()
        cat = category.lower().strip()

        pc_model_id = self.patchcore_models.get(cat)
        pc_thresh_id = self.threshold_artifacts.get(cat)
        pc_scaler_id = self.scaler_artifacts.get(cat)

        if self.mode == RuntimeMode.CLEAN_RESEARCH:
            if not pc_model_id or not pc_thresh_id:
                raise RegistryIntegrityError(
                    f"Missing clean PatchCore model_id or threshold_artifact_id for category '{cat}' "
                    f"under protocol '{self.protocol}'."
                )

        pc_result = predict_image(
            category=cat,
            image_path=image_path,
            output_dir=output_dir,
            mode=self.mode,
            protocol=self.protocol,
            model_id=pc_model_id,
            threshold_artifact_id=pc_thresh_id,
            scaler_artifact_id=pc_scaler_id,
            registry=self.registry,
            device_policy=self.device_policy,
        )

        if pc_result["prediction"] == "Normal":
            return {
                "status": "PASS",
                "category": cat,
                "defect_classification": "None",
                "confidence_score": 1.0,
                "patchcore": pc_result,
                "yolo_detections": [],
                "processing_time_s": round(time.time() - start_time, 3),
                "runtime_mode": pc_result["runtime_mode"],
                "protocol": pc_result["protocol"],
                "model_id": pc_result["model_id"],
                "model_family": pc_result["model_family"],
                "checkpoint_sha256": pc_result["checkpoint_sha256"],
                "preprocessing_configuration_id": pc_result["preprocessing_configuration_id"],
                "calibration_artifact_id": pc_result["calibration_artifact_id"],
                "device": pc_result["device"],
                "yolo_provenance": None,
            }

        # Load YOLO on demand (automatically evicts PatchCore if max_resident_models=1)
        yolo_handle = self.registry.load_model_on_demand(
            self.yolo_model_id,
            split_protocol=self.protocol if self.mode == RuntimeMode.CLEAN_RESEARCH else None,
            expected_model_family="yolo",
            expected_category=self.expected_yolo_category,
            expected_class_mapping_hash=self._yolo_expected_class_hash,
            expected_num_classes=self._yolo_expected_num_classes,
            device_policy=self.device_policy,
        )

        yolo_results = yolo_handle.model.predict(
            source=image_path,
            conf=0.20,
            verbose=False,
        )[0]

        detections: List[Dict[str, Any]] = []
        best_defect = "Unknown Anomaly"
        highest_conf = 0.0

        if yolo_results is not None and yolo_results.boxes is not None:
            for box in yolo_results.boxes:
                cls_id = int(box.cls[0])
                raw_name = str(yolo_results.names[cls_id])
                if raw_name.isdigit() and cls_id in self._canonical_class_names:
                    class_name = self._canonical_class_names[cls_id]
                else:
                    class_name = raw_name
                conf = float(box.conf[0])
                if not class_name.startswith(f"{cat}__"):
                    continue
                defect_name = class_name.split("__", 1)[-1]
                bbox = [round(v, 2) for v in box.xyxy[0].tolist()]
                detections.append(
                    {
                        "class": defect_name,
                        "class_full": class_name,
                        "confidence": round(conf, 4),
                        "bbox": bbox,
                        "bbox_area": round((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]), 1),
                    }
                )
                if conf > highest_conf:
                    highest_conf = conf
                    best_defect = defect_name

            if not detections:
                best_defect = "None"

        if detections:
            confidence = highest_conf
        elif pc_result.get("normalized_score") is not None:
            confidence = round(float(pc_result["normalized_score"]) / 100.0, 4)
        else:
            confidence = 0.0

        if detections and Path(image_path).parent.name in {"uploads", "temp", "tmp"}:
            pc_result["defect_type"] = best_defect

        return {
            "status": "FAIL",
            "category": cat,
            "defect_classification": best_defect if detections else "None",
            "confidence_score": round(confidence, 4),
            "patchcore": pc_result,
            "yolo_detections": detections,
            "processing_time_s": round(time.time() - start_time, 3),
            "runtime_mode": pc_result["runtime_mode"],
            "protocol": pc_result["protocol"],
            "model_id": pc_result["model_id"],
            "model_family": "patchcore+yolo",
            "checkpoint_sha256": pc_result["checkpoint_sha256"],
            "preprocessing_configuration_id": pc_result["preprocessing_configuration_id"],
            "calibration_artifact_id": pc_result["calibration_artifact_id"],
            "device": yolo_handle.device,
            "yolo_provenance": {
                "model_id": yolo_handle.model_id,
                "model_family": yolo_handle.model_family,
                "checkpoint_sha256": yolo_handle.checkpoint_sha256,
                "protocol": yolo_handle.split_protocol,
                "category": yolo_handle.category,
                "preprocessing_configuration_id": yolo_handle.preprocessing_configuration,
                "device": yolo_handle.device,
            },
        }
