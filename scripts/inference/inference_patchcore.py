"""
PatchCore Inference Script
==========================

Run inference on single images using trained PatchCore models.

Features
--------
- ModelRegistry integration
- Category-specific threshold
- Category-specific score normalization (0-100)
- Heatmap generation
- Python 3.12
- Anomalib 2.5
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.v2 import Compose, Normalize, Resize, ToImage, ToDtype

# ---------------------------------------------------------
# Project path
# ---------------------------------------------------------

project_root = str(Path(__file__).resolve().parent.parent.parent)

if project_root not in sys.path:
    sys.path.append(project_root)

# ---------------------------------------------------------
# Project imports
# ---------------------------------------------------------

from scripts.registry.model_registry import ModelRegistry
from scripts.utils.scaler import ScoreScaler

logger = logging.getLogger(__name__)

# Module-level singleton — per-category scaler .pkl files are loaded from
# disk only once per process, regardless of how many inference calls arrive.
_scaler = ScoreScaler()

# ---------------------------------------------------------
# Heatmap Generator
# ---------------------------------------------------------


def generate_heatmap(
    image_bgr: np.ndarray,
    anomaly_map_tensor: torch.Tensor,
    output_path: str,
) -> str:

    anomaly_map = anomaly_map_tensor.squeeze().cpu().numpy()

    minimum = anomaly_map.min()
    maximum = anomaly_map.max()

    if maximum > minimum:
        anomaly_map = (anomaly_map - minimum) / (maximum - minimum)

    heatmap = (anomaly_map * 255).astype(np.uint8)

    h, w = image_bgr.shape[:2]

    heatmap = cv2.resize(
        heatmap,
        (w, h),
        interpolation=cv2.INTER_LINEAR,
    )

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET,
    )

    overlay = cv2.addWeighted(
        image_bgr,
        0.6,
        heatmap,
        0.4,
        0,
    )

    cv2.imwrite(output_path, overlay)

    return output_path


# ---------------------------------------------------------
# Inference
# ---------------------------------------------------------


def predict_image(
    category: str,
    image_path: str,
    output_dir: str = "reports/heatmaps",
) -> Dict[str, Any]:

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    # -----------------------------------
    # Load model
    # -----------------------------------

    registry = ModelRegistry()

    model = registry.load(category)

    threshold = registry.get_threshold(category)

    # Resolve the device from the loaded model so the input tensor
    # always lives on the same device (CPU or CUDA) as the model weights.
    device = next(model.parameters()).device

    # -----------------------------------
    # Load image
    # -----------------------------------

    image_bgr = cv2.imread(str(image_path))

    if image_bgr is None:
        raise ValueError(image_path)

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB,
    )

    pil_image = Image.fromarray(image_rgb)

    transform = Compose(
        [
            ToImage(),
            ToDtype(torch.float32, scale=True),
            Resize((256, 256), antialias=True),
            Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    image_tensor = transform(pil_image).unsqueeze(0).to(device)

    # -----------------------------------
    # Run inference
    # -----------------------------------

    logger.debug("Running inference for category='%s'", category)

    # Temporarily disable the model's built-in pre-processor; we apply our
    # own calibrated transform pipeline above. Restored in the finally block
    # to avoid permanently mutating the cached singleton in ModelRegistry.
    original_pre_processor = model.pre_processor
    model.pre_processor = None
    try:
        with torch.no_grad():
            output = model(image_tensor)
    finally:
        model.pre_processor = original_pre_processor

    # -----------------------------------
    # Raw Score
    # -----------------------------------

    raw_score = 0.0

    if (
        hasattr(output, "pred_score")
        and output.pred_score is not None
    ):
        raw_score = float(output.pred_score.item())

    # -----------------------------------
    # Normalize Score
    # -----------------------------------

    normalized_score = _scaler.normalize(
        raw_score,
        category,
    )

    # -----------------------------------
    # Prediction
    # -----------------------------------

    if raw_score >= threshold:
        prediction = "Anomaly"
    else:
        prediction = "Normal"

    logger.debug(
        "PatchCore raw | category=%s | score=%.4f | threshold=%.4f | prediction=%s",
        category, raw_score, threshold, prediction,
    )

    # -----------------------------------
    # Defect Type
    # -----------------------------------

    if prediction == "Normal":
        defect_type = "good"
    elif image_path.parent.name in {"uploads", "temp", "tmp"}:
        # Uploaded images have no ground-truth subdir.
        # Default to "anomaly" — the YOLO pipeline layer will override this
        # with the model-predicted defect class when YOLO finds a detection.
        defect_type = "anomaly"
    else:
        defect_type = image_path.parent.name

    # -----------------------------------
    # Heatmap
    # -----------------------------------

    heatmap_path = None

    if (
        hasattr(output, "anomaly_map")
        and output.anomaly_map is not None
    ):

        save_dir = (
            Path(output_dir)
            / category
        )

        save_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        filename = (
            f"{category}_{defect_type}_{image_path.name}"
        )

        heatmap_path = generate_heatmap(
            image_bgr=image_bgr,
            anomaly_map_tensor=output.anomaly_map,
            output_path=str(
                save_dir / filename
            ),
        )

    # -----------------------------------
    # Console Log
    # -----------------------------------

    logger.debug(
        "PatchCore result | category=%s | prediction=%s | raw_score=%.4f"
        " | normalized_score=%.2f | threshold=%.4f",
        category, prediction, raw_score, normalized_score, threshold,
    )

    # -----------------------------------
    # Return
    # -----------------------------------

    return {
        "category": category,
        "defect_type": defect_type,
        "prediction": prediction,
        "raw_score": raw_score,
        "normalized_score": normalized_score,
        "threshold": threshold,
        "heatmap_path": heatmap_path,
    }


# ---------------------------------------------------------
# Test
# ---------------------------------------------------------

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    result = predict_image(
    category="bottle",
    image_path="datasets/bottle/test/good/000.png",
    )

    print("\nReturned Dictionary\n")

    for key, value in result.items():
        print(f"{key:<20}: {value}")