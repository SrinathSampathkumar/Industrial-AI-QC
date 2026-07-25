"""
Model Registry
==============
Singleton registry to manage and cache trained PatchCore models.
Compatible with Python 3.12 and Anomalib 2.5.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
import json

import torch
from anomalib.models import Patchcore

# ============================================================
# Project root — resolved relative to this file so the registry
# works correctly regardless of the process working directory.
# ============================================================

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_THRESHOLD_FILE = _PROJECT_ROOT / "models" / "thresholds" / "thresholds.json"

logger = logging.getLogger(__name__)


class ModelRegistry:
    """
    Singleton registry that loads and caches PatchCore models.

    Absolute paths are derived from this file's location so the registry
    works correctly regardless of the current working directory.

    Phase 3 note: add a `detect_category(image_path)` method here that
    calls the CategoryClassifier. The `/inspect` endpoint already accepts
    Optional[str] for category — this is where the auto-detection will hook in.
    """

    _instance = None
    _models: Dict[str, Patchcore] = {}
    _threshold_data: Optional[Dict[str, Any]] = None

    # Absolute path — never depends on cwd
    _base_dir = _PROJECT_ROOT / "models" / "patchcore"

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(ModelRegistry, cls).__new__(cls)
        return cls._instance

    def __init__(self):
        if not hasattr(self, "_initialized"):
            self._initialized = True

            if not logger.handlers:
                handler = logging.StreamHandler()
                handler.setFormatter(
                    logging.Formatter(
                        "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
                    )
                )
                logger.addHandler(handler)
                logger.setLevel(logging.INFO)

    # ============================================================
    # Category Utilities
    # ============================================================

    def list_available(self) -> List[str]:
        """
        Return all trained categories.
        """

        if not self._base_dir.exists():
            return []

        categories = []

        for folder in self._base_dir.iterdir():
            if folder.is_dir():
                categories.append(folder.name)

        return sorted(categories)

    def _get_threshold_data(self) -> dict:
        """Lazily load threshold data from disk on first access."""
        if self._threshold_data is None:
            if _THRESHOLD_FILE.exists():
                with open(_THRESHOLD_FILE, "r", encoding="utf-8") as _f:
                    self._threshold_data = json.load(_f)
            else:
                self._threshold_data = {}
        return self._threshold_data

    def _resolve_latest_checkpoint(self, category: str) -> Optional[Path]:
        """
        Helper to find the most recent model.ckpt for a category.
        Returns the Path to the checkpoint, or None if not found.
        """
        checkpoint_root = (
            self._base_dir
            / category
            / "Patchcore"
            / "MVTecAD"
            / category
        )

        if not checkpoint_root.exists():
            return None

        versions = sorted(
            checkpoint_root.glob("v*"),
            key=lambda p: int(p.name[1:])
        )

        if not versions:
            return None

        checkpoint = (
            versions[-1]
            / "weights"
            / "lightning"
            / "model.ckpt"
        )

        if checkpoint.exists():
            return checkpoint
        return None

    def is_trained(self, category: str) -> bool:
        """
        Check whether at least one trained checkpoint exists.
        Automatically finds the latest version.
        """
        return self._resolve_latest_checkpoint(category) is not None

    def get_all_thresholds(self):
        t_data = self._get_threshold_data()
        return {
            category: data["threshold"]
            for category, data in t_data.items()
        }

    def get_threshold(self, category: str) -> float:
        t_data = self._get_threshold_data()
        if category in t_data:
            return float(t_data[category]["threshold"])

        model = self.load(category)
        threshold = model.post_processor.image_threshold

        if isinstance(threshold, torch.Tensor):
            return float(threshold.item())

        return float(threshold)

    # ============================================================
    # Model Loading
    # ============================================================

    def load(self, category: str) -> Patchcore:
        """
        Load a trained PatchCore checkpoint for the given category.

        Results are cached in-process — the heavy checkpoint is read
        only on the first call for each category.
        """

        if category in self._models:
            logger.info("Using cached model for '%s'.", category)
            return self._models[category]

        checkpoint_path = self._resolve_latest_checkpoint(category)

        if checkpoint_path is None:
            raise FileNotFoundError(
                f"No valid checkpoint found for '{category}'."
            )

        logger.info("Loading checkpoint:\n%s", checkpoint_path)

        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Note: weights_only=True fails here because Anomalib Lightning checkpoints
            # pickle custom objects (e.g., anomalib.PrecisionType). We must use the
            # PyTorch default (weights_only=False) to successfully load the model.
            model = Patchcore.load_from_checkpoint(
                checkpoint_path=str(checkpoint_path),
                map_location=device,
            )

            model.eval()

            self._models[category] = model

            logger.info("Successfully loaded '%s'.", category)

            return model

        except Exception as e:
            logger.exception("Failed to load checkpoint.")

            raise RuntimeError(
                f"Failed to load checkpoint for '{category}'.\n{e}"
            )