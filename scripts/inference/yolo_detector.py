"""
YOLO Detector
=============

Governance-enforced YOLO object detector backed by CanonicalModelRegistry.
Prohibits unverified filesystem weight paths and silent COCO fallbacks.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.registry.calibration import RuntimeMode, parse_runtime_mode
from scripts.registry.canonical_registry import (
    CanonicalModelRegistry,
    LoadedArtifactHandle,
    RegistryIntegrityError,
    sha256_file,
)


def resolve_canonical_class_names(
    registry: CanonicalModelRegistry,
    project_root: Path,
    taxonomy_name: str = "mvtec_73",
) -> dict[int, str]:
    """Load and hash-verify the canonical 73-class mapping table."""
    info = registry.get_class_mapping_info(taxonomy_name)
    raw_inline = info.get("names")
    if isinstance(raw_inline, dict) and len(raw_inline) == int(info["num_classes"]):
        return {int(k): str(v) for k, v in raw_inline.items()}
    src_yaml = info.get("source_yaml")
    if src_yaml:
        yaml_path = (project_root / str(src_yaml)).resolve()
        if yaml_path.is_file():
            actual_sha = sha256_file(yaml_path)
            if actual_sha != info["hash"]:
                raise RegistryIntegrityError(
                    f"Class mapping hash mismatch for '{taxonomy_name}': expected={info['hash']}, actual={actual_sha}"
                )
            parsed = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
            names = parsed.get("names") or {}
            if isinstance(names, list):
                return {idx: str(val) for idx, val in enumerate(names)}
            return {int(k): str(v) for k, v in names.items()}
    return {}


class YOLODetector:
    """YOLO detector resolved strictly through CanonicalModelRegistry."""

    def __init__(
        self,
        *,
        mode: RuntimeMode | str | None = None,
        protocol: str | None = None,
        model_id: str | None = None,
        expected_category: str = "mvtec_73",
        expected_num_classes: int | None = None,
        expected_class_mapping_hash: str | None = None,
        registry: CanonicalModelRegistry | None = None,
        device_policy: str = "auto",
    ) -> None:
        self.mode = parse_runtime_mode(mode)
        self.project_root = _PROJECT_ROOT
        self.config_dir = self.project_root / "yolo_configs"
        self.device_policy = device_policy

        if model_id is None or not str(model_id).strip():
            raise RegistryIntegrityError(
                "Exact registered YOLO model_id is required; silent weight defaulting is prohibited."
            )
        if self.mode in {RuntimeMode.CLEAN_RESEARCH, RuntimeMode.APPLICATION_DEMO} and (
            protocol is None or not str(protocol).strip()
        ):
            raise RegistryIntegrityError(
                f"Explicit approved split protocol is mandatory for YOLODetector in {self.mode.value} mode."
            )

        self._canonical = registry or CanonicalModelRegistry(
            mode=self.mode,
            project_root=self.project_root,
            device_policy=device_policy,
        )

        # Enforce MVTec 73-class compatibility unless an explicit override mapping is verified
        eff_class_hash = expected_class_mapping_hash
        eff_num_classes = expected_num_classes
        self._canonical_class_names: dict[int, str] = {}
        if expected_category == "mvtec_73":
            info = self._canonical.get_class_mapping_info("mvtec_73")
            eff_class_hash = eff_class_hash or info["hash"]
            eff_num_classes = eff_num_classes or info["num_classes"]
            self._canonical_class_names = resolve_canonical_class_names(self._canonical, self.project_root, "mvtec_73")

        self.handle: LoadedArtifactHandle = self._canonical.load_model_on_demand(
            model_id,
            split_protocol=protocol,
            expected_model_family="yolo",
            expected_category=expected_category,
            expected_class_mapping_hash=eff_class_hash,
            expected_num_classes=eff_num_classes,
            device_policy=device_policy,
        )
        self.model = self.handle.model
        self.entry = self._canonical.get_entry(model_id)

    def load_config(self, category: str) -> dict[str, Any]:
        config_path = self.config_dir / f"{category}.yaml"
        if not config_path.exists():
            raise FileNotFoundError(f"No configuration found for '{category}'.")
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def detect(self, image_path: str, category: str) -> dict[str, Any]:
        config = self.load_config(category)
        expected_classes = config["expected_classes"]
        min_area = config["min_defect_size"]

        start_time = time.time()
        results = self.model.predict(
            source=image_path,
            conf=config["confidence_threshold"],
            iou=config["iou_threshold"],
            imgsz=config["input_size"],
            verbose=False,
        )
        processing_time = time.time() - start_time

        result = results[0]
        detections = []
        filtered_small_boxes = 0

        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                raw_name = str(result.names[cls_id])
                if raw_name.isdigit() and cls_id in self._canonical_class_names:
                    class_name = self._canonical_class_names[cls_id]
                else:
                    class_name = raw_name
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                area = (x2 - x1) * (y2 - y1)
                bbox = [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
                if class_name not in expected_classes:
                    continue
                if area < min_area:
                    filtered_small_boxes += 1
                    continue
                detections.append(
                    {
                        "class_id": cls_id,
                        "class": class_name,
                        "defect": class_name.split("__", 1)[-1],
                        "confidence": round(confidence, 4),
                        "area": round(area, 2),
                        "bbox": bbox,
                    }
                )

        return {
            "category": category,
            "image_name": Path(image_path).name,
            "processing_time": round(processing_time, 4),
            "min_area": min_area,
            "detection_count": len(detections),
            "filtered_small_boxes": filtered_small_boxes,
            "detections": detections,
            "runtime_mode": self.handle.runtime_mode,
            "model_id": self.handle.model_id,
            "model_family": self.handle.model_family,
            "training_seed": self.entry.get("training_seed"),
            "checkpoint_sha256": self.handle.checkpoint_sha256,
            "protocol": self.handle.split_protocol,
            "preprocessing_configuration_id": self.handle.preprocessing_configuration,
            "device": self.handle.device,
        }
