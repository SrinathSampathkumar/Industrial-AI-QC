"""Canonical PatchCore preprocessing configuration and transform factory.

Ensures training and inference execute the exact same image resize, interpolation,
antialiasing, channel ordering, tensor dtype, scaling, and normalization steps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torchvision.transforms.v2 import Compose, InterpolationMode, Normalize, Resize, ToDtype, ToImage


@dataclass(frozen=True)
class PreprocessingConfig:
    config_id: str
    resize_height: int
    resize_width: int
    interpolation: str
    antialias: bool
    channel_order: str
    tensor_dtype: str
    input_range: tuple[float, float]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    crop_or_padding: str
    center_crop_size: tuple[int, int] | None
    matches_anomalib_default: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CANONICAL_PREPROCESSING_CONFIGS: dict[str, PreprocessingConfig] = {
    "patchcore_mvtec_256_rgb_v1": PreprocessingConfig(
        config_id="patchcore_mvtec_256_rgb_v1",
        resize_height=256,
        resize_width=256,
        interpolation="BILINEAR",
        antialias=True,
        channel_order="RGB",
        tensor_dtype="float32",
        input_range=(0.0, 1.0),
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        crop_or_padding="none",
        center_crop_size=None,
        matches_anomalib_default=True,
    )
}


def get_preprocessing_config(config_id: str = "patchcore_mvtec_256_rgb_v1") -> PreprocessingConfig:
    if config_id not in CANONICAL_PREPROCESSING_CONFIGS:
        raise KeyError(f"Unknown preprocessing configuration: '{config_id}'")
    return CANONICAL_PREPROCESSING_CONFIGS[config_id]


def build_patchcore_transform(config_id: str = "patchcore_mvtec_256_rgb_v1") -> Compose:
    """Build the canonical torchvision.transforms.v2 pipeline shared by train and inference."""
    cfg = get_preprocessing_config(config_id)
    interp = getattr(InterpolationMode, cfg.interpolation)
    return Compose(
        [
            ToImage(),
            ToDtype(torch.float32, scale=True),
            Resize((cfg.resize_height, cfg.resize_width), interpolation=interp, antialias=cfg.antialias),
            Normalize(mean=list(cfg.mean), std=list(cfg.std)),
        ]
    )
