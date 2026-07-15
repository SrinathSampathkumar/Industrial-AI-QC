"""
Hybrid Inspection Pipeline
==========================
Orchestrates the full industrial visual inspection pipeline:

    Image → PatchCore → [PASS return] or [YOLO → defect classification → FAIL return]

Pipeline contract
-----------------
* PatchCore runs on every image.
* If anomaly_score < threshold → return PASS immediately (YOLO never runs).
* If anomaly_score >= threshold → run YOLO11 (73-class MVTec defect model).
* YOLO detections are filtered to the current category using
  ``class_name.startswith(f"{category}__")``.
* Returns a structured dict with all intermediate results.

Phase 3 design note
-------------------
``inspect()`` accepts ``category: str`` as a required parameter.
When Phase 3 (auto-category detection) is implemented:
    1. Add ``CategoryClassifier`` to the constructor.
    2. Change the signature to ``category: Optional[str] = None``.
    3. Auto-detect if None, otherwise use the provided value.
    No other code in this file needs to change.

YOLO weight selection
---------------------
The pipeline loads ``models/checkpoints/best_masks_v1.pt`` (73-class MVTec
defect model produced by train_yolo_masks_v1.py).  If that file is not found
it warns loudly and falls back to ``yolo11n.pt`` (COCO pretrained — produces
wrong class names for industrial inspection).

Author: Srinath Sampathkumar
"""

import logging
import time
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from ultralytics import YOLO

# ── Project root ───────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.inference.inference_patchcore import predict_image

logger = logging.getLogger(__name__)

# ── Canonical YOLO model path ──────────────────────────────────────────────────
_DEFAULT_YOLO_WEIGHTS = _PROJECT_ROOT / "models" / "checkpoints" / "best_masks_v1.pt"
_FALLBACK_YOLO_WEIGHTS = _PROJECT_ROOT / "yolo11n.pt"


class HybridInspectionPipeline:
    """
    Production-ready hybrid pipeline: PatchCore + YOLO11.

    YOLO is loaded once at construction time (heavy model, ~6 MB weights).
    PatchCore is loaded on demand via ModelRegistry (singleton cache).

    Phase 3 hook: call CategoryClassifier.predict(image_path) here when
    category is None.  The rest of the pipeline is already Optional-ready.
    """

    def __init__(self, yolo_weights_path: Optional[str] = None):
        """
        Args:
            yolo_weights_path: Path to YOLO model weights. Defaults to
                ``models/checkpoints/best_masks_v1.pt`` (73-class MVTec model).
                May be relative (resolved from project root) or absolute.
        """
        # Resolve weights path
        if yolo_weights_path is None:
            weights = _DEFAULT_YOLO_WEIGHTS
        else:
            weights = Path(yolo_weights_path)
            if not weights.is_absolute():
                weights = _PROJECT_ROOT / weights

        if not weights.exists():
            # ── EXPLICIT FALLBACK WARNING ──────────────────────────────────
            # This situation means best_masks_v1.pt has not been trained yet.
            # The pipeline will use COCO pretrained weights which produce class
            # names like "person", "car" — completely wrong for industrial
            # defect classification. Train the model with:
            #   python scripts/training/train_yolo_masks_v1.py
            logger.warning(
                "═" * 60
            )
            logger.warning(
                "⚠  73-CLASS YOLO MODEL NOT FOUND: %s", weights
            )
            logger.warning(
                "   Falling back to COCO pretrained yolo11n.pt."
            )
            logger.warning(
                "   DEFECT CLASSIFICATION WILL BE INCORRECT."
            )
            logger.warning(
                "   Fix: python scripts/training/train_yolo_masks_v1.py"
            )
            logger.warning(
                "═" * 60
            )
            weights = _FALLBACK_YOLO_WEIGHTS

        logger.info("Loading YOLO model from: %s", weights)
        self.yolo_model = YOLO(str(weights))
        self._yolo_weights_path = weights
        logger.info("YOLO model ready. Classes: %d", len(self.yolo_model.names))

    def inspect(
        self,
        image_path: str,
        category: str,
        output_dir: str = "reports/heatmaps",
    ) -> Dict[str, Any]:
        """
        Run the complete hybrid inspection pipeline on a single image.

        Args:
            image_path: Absolute or relative path to the input image.
            category:   MVTec product category (e.g., 'bottle', 'leather').
                        Phase 3: will become Optional[str] when auto-detection
                        is implemented.
            output_dir: Directory where PatchCore saves the anomaly heatmap.

        Returns:
            Dictionary with keys:
                status              : "PASS" | "FAIL" | "ERROR"
                category            : category name
                defect_classification: best YOLO defect class (or "None")
                confidence_score    : float 0–1
                patchcore           : PatchCore result dict
                yolo_detections     : list of detection dicts (may be empty)
                processing_time_s   : total wall-clock time in seconds
        """
        start_time = time.time()

        # ── 1. PatchCore — Anomaly Detection ──────────────────────────────
        logger.info("PatchCore inference | category=%s | image=%s", category, image_path)
        try:
            pc_result = predict_image(
                category=category,
                image_path=image_path,
                output_dir=output_dir,
            )
        except Exception as exc:
            logger.error("PatchCore failed: %s", exc, exc_info=True)
            return {"status": "ERROR", "message": f"PatchCore execution failed: {exc}"}

        # ── 2. Early exit: PASS ───────────────────────────────────────────
        if pc_result["prediction"] == "Normal":
            logger.info(
                "PASS | score=%.4f < threshold=%.4f",
                pc_result.get("raw_score", 0.0),
                pc_result.get("threshold", 0.0),
            )
            return {
                "status": "PASS",
                "category": category,
                "defect_classification": "None",
                "confidence_score": 1.0,
                "patchcore": pc_result,
                "yolo_detections": [],
                "processing_time_s": round(time.time() - start_time, 3),
            }

        # ── 3. YOLO — Defect Localization & Classification ────────────────
        logger.info(
            "Anomaly confirmed (score=%.4f). Running YOLO localization ...",
            pc_result.get("raw_score", 0.0),
        )
        try:
            yolo_results = self.yolo_model.predict(
                source=image_path,
                conf=0.20,   # Low confidence floor; PatchCore already confirmed anomaly
                verbose=False,
            )[0]
        except Exception as exc:
            logger.error("YOLO inference failed: %s", exc, exc_info=True)
            yolo_results = None

        detections: List[Dict[str, Any]] = []
        best_defect = "Unknown Anomaly"
        highest_conf = 0.0

        if yolo_results is not None and yolo_results.boxes is not None:
            for box in yolo_results.boxes:
                cls_id = int(box.cls[0])
                class_name = yolo_results.names[cls_id]
                conf = float(box.conf[0])

                # ── Category filter ───────────────────────────────────────
                # Accept only detections belonging to this category.
                # The 73-class model names classes as "bottle__broken_large".
                # Detections like "cable__*" or COCO classes are silently
                # discarded here.
                if not class_name.startswith(f"{category}__"):
                    continue

                defect_name = class_name.split("__", 1)[-1]
                bbox = [round(v, 2) for v in box.xyxy[0].tolist()]

                detections.append({
                    "class": defect_name,
                    "class_full": class_name,
                    "confidence": round(conf, 4),
                    "bbox": bbox,           # [x1, y1, x2, y2] in pixels
                    "bbox_area": round((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]), 1),
                })

                if conf > highest_conf:
                    highest_conf = conf
                    best_defect = defect_name

            logger.info(
                "YOLO found %d valid detection(s) for category '%s'. Best: %s (%.2f)",
                len(detections), category, best_defect, highest_conf,
            )

            if not detections:
                # YOLO ran but produced no category-matching detections.
                # PatchCore confirmed anomaly — report as unknown anomaly.
                logger.info(
                    "No category-matching YOLO detections. "
                    "Reporting as 'Unknown Anomaly' (PatchCore confirmed)."
                )

        # ── 4. Build final result ─────────────────────────────────────────
        confidence = highest_conf if detections else round(
            pc_result.get("normalized_score", 0.0) / 100.0, 4
        )

        return {
            "status": "FAIL",
            "category": category,
            "defect_classification": best_defect,
            "confidence_score": round(confidence, 4),
            "patchcore": pc_result,
            "yolo_detections": detections,
            "processing_time_s": round(time.time() - start_time, 3),
        }


# ── Smoke test ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json
    logging.basicConfig(level=logging.INFO, format="%(levelname)s — %(message)s")

    pipeline = HybridInspectionPipeline()

    # PASS path: known-good bottle image
    test_good = _PROJECT_ROOT / "datasets" / "bottle" / "test" / "good" / "000.png"
    if test_good.exists():
        result = pipeline.inspect(str(test_good), category="bottle")
        print("\n─── PASS path result ───")
        print(json.dumps(result, indent=2, default=str))

    # FAIL path: known-defect bottle image
    test_bad = _PROJECT_ROOT / "datasets" / "bottle" / "test" / "broken_large" / "000.png"
    if test_bad.exists():
        result = pipeline.inspect(str(test_bad), category="bottle")
        print("\n─── FAIL path result ───")
        print(json.dumps(result, indent=2, default=str))
