"""Immutable Phase 6B Baseline Registry Reader (Phase 6C Revision 3).

Provides strictly read-only access to the pinned Phase 6B Revision 1
canonical_model_registry.json. Enforces exact SHA-256 digest verification
before every read and exposes NO mutation APIs.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.registry.calibration import RuntimeMode
from scripts.registry.canonical_registry import (
    CanonicalModelRegistry,
    RegistryIntegrityError,
    sha256_file,
)

BASELINE_REGISTRY_RELPATH = "experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json"
PINNED_BASELINE_REGISTRY_SHA256 = "9d9c94f50e03536a9a0b69308a00cf2ee1a67a5a9d8f9db0f268e0af5ccc920d"


class ImmutableBaselineRegistryError(RegistryIntegrityError):
    """Raised if the pinned baseline registry is missing or modified."""


def verify_baseline_registry_intact(
    *,
    registry_path: Path | None = None,
    expected_sha256: str = PINNED_BASELINE_REGISTRY_SHA256,
) -> str:
    path = (registry_path or (PROJECT_ROOT / BASELINE_REGISTRY_RELPATH)).resolve()
    if not path.is_file():
        raise ImmutableBaselineRegistryError(f"Pinned baseline registry missing: {path}")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ImmutableBaselineRegistryError(
            f"Baseline registry SHA-256 modified! expected={expected_sha256}, actual={actual}"
        )
    return actual


def load_immutable_baseline_registry(
    *,
    registry_path: Path | None = None,
    expected_sha256: str = PINNED_BASELINE_REGISTRY_SHA256,
    project_root: Path = PROJECT_ROOT,
) -> CanonicalModelRegistry:
    path = (registry_path or (project_root / BASELINE_REGISTRY_RELPATH)).resolve()
    verify_baseline_registry_intact(registry_path=path, expected_sha256=expected_sha256)
    return CanonicalModelRegistry(
        registry_path=path,
        mode=RuntimeMode.CLEAN_RESEARCH,
        project_root=project_root,
    )
