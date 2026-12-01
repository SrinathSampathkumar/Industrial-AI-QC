"""Canonical calibration policy and normal-only conformal quantile logic.

Uses strictly corrected industrial QC terminology:
    normal_false_reject_rate (alpha): fraction of normal (good) samples falsely rejected.
Never uses the misleading term 'normal_FAR'.
All numerical inputs (scores, alpha, thresholds) are strictly validated to be finite.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Sequence


class RuntimeMode(str, Enum):
    CLEAN_RESEARCH = "CLEAN_RESEARCH"
    APPLICATION_DEMO = "APPLICATION_DEMO"
    LEGACY_DEMO = "LEGACY_DEMO"


def parse_runtime_mode(mode: RuntimeMode | str | None) -> RuntimeMode:
    """Parse RuntimeMode strictly; missing (None) or invalid values fail closed."""
    if mode is None:
        raise ValueError(
            "Explicit runtime mode is required ('CLEAN_RESEARCH', 'APPLICATION_DEMO', or 'LEGACY_DEMO'); "
            "silent defaulting is prohibited."
        )
    if isinstance(mode, RuntimeMode):
        return mode
    if not isinstance(mode, str) or not mode.strip():
        raise ValueError(
            f"Invalid runtime mode {mode!r}; must be 'CLEAN_RESEARCH', 'APPLICATION_DEMO', or 'LEGACY_DEMO'."
        )
    try:
        return RuntimeMode(mode.strip())
    except ValueError as exc:
        raise ValueError(
            f"Unsupported runtime mode {mode!r}; must be 'CLEAN_RESEARCH', 'APPLICATION_DEMO', or 'LEGACY_DEMO'."
        ) from exc


def validate_finite_number(value: Any, name: str = "value") -> float:
    """Convert value to float and reject booleans, non-numeric types, NaN, and +/-Inf."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real number, got bool ({value!r}).")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number, got {value!r}.") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite (non-NaN, non-Inf); got {value!r}.")
    return numeric


@dataclass(frozen=True)
class CalibrationPolicy:
    policy_id: str
    calibration_method: str
    metric_name: str
    alpha: float
    order_statistic_rule: str
    comparison_rule: str
    tie_handling: str
    insufficient_sample_status: str
    no_silent_pooling: bool
    no_fallback_quantile_method: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_NORMAL_CALIBRATION_POLICY = CalibrationPolicy(
    policy_id="normal_only_conformal_quantile_alpha05_v1",
    calibration_method="NORMAL_ONLY_ORDER_STATISTIC_CONFORMAL_QUANTILE",
    metric_name="normal_false_reject_rate",
    alpha=0.05,
    order_statistic_rule="k = ceil((n + 1) * (1 - alpha)) over ascending normal calibration scores",
    comparison_rule="Anomaly iff score > threshold (strict inequality)",
    tie_handling="Boundary ties (score == threshold) are classified as Normal to preserve finite-sample <= alpha false-reject coverage.",
    insufficient_sample_status="NOT_CALIBRATABLE_AT_TARGET_ALPHA",
    no_silent_pooling=True,
    no_fallback_quantile_method=True,
)


@dataclass(frozen=True)
class CalibrationDecision:
    status: str
    threshold: float | None
    n_samples: int
    order_statistic_k: int
    alpha: float
    metric_name: str
    comparison_rule: str
    note: str


def compute_normal_quantile_threshold(
    normal_scores: Sequence[float],
    alpha: float = 0.05,
) -> CalibrationDecision:
    """Compute the exact finite-sample normal-only conformal threshold.

    Rejects empty calibration sets, non-finite scores (NaN, +/-Inf), booleans,
    and invalid or non-finite alpha. Does NOT fall back to linear interpolation
    or category pooling when k > n.
    """
    alpha_val = validate_finite_number(alpha, name="alpha")
    if not (0.0 < alpha_val < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1); got {alpha_val}")

    if isinstance(normal_scores, (str, bytes)):
        raise ValueError("normal_scores must be a sequence of numeric scores, not a string/bytes.")

    raw_list = list(normal_scores)
    if not raw_list:
        raise ValueError("Calibration normal_scores cannot be empty.")

    cleaned = [validate_finite_number(x, name=f"normal_scores[{idx}]") for idx, x in enumerate(raw_list)]
    n = len(cleaned)
    k = math.ceil((n + 1) * (1.0 - alpha_val))

    if k > n:
        return CalibrationDecision(
            status="NOT_CALIBRATABLE_AT_TARGET_ALPHA",
            threshold=None,
            n_samples=n,
            order_statistic_k=k,
            alpha=alpha_val,
            metric_name="normal_false_reject_rate",
            comparison_rule="score > threshold",
            note=(
                f"Insufficient normal calibration samples (n={n}) for target normal_false_reject_rate="
                f"{alpha_val}: requires k={k} <= n (minimum n={math.ceil((1.0 - alpha_val) / alpha_val)})."
            ),
        )

    ordered = sorted(cleaned)
    threshold = ordered[k - 1]
    return CalibrationDecision(
        status="CALIBRATED_NORMAL_ONLY",
        threshold=float(threshold),
        n_samples=n,
        order_statistic_k=k,
        alpha=alpha_val,
        metric_name="normal_false_reject_rate",
        comparison_rule="score > threshold",
        note=(
            f"Selected {k}-th ascending order statistic out of n={n} normal scores; "
            "strict '>' preserves ties as Normal."
        ),
    )


def classify_anomaly_score(score: float, threshold: float) -> str:
    """Classify using strict inequality (> threshold) after rejecting non-finite inputs."""
    score_val = validate_finite_number(score, name="inference score")
    threshold_val = validate_finite_number(threshold, name="threshold")
    return "Anomaly" if score_val > threshold_val else "Normal"
