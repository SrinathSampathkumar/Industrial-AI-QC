"""Explicit APPLICATION_DEMO ASGI entrypoint for Industrial AI QC.

Use this entrypoint (`uvicorn backend.demo_app:app --host 127.0.0.1 --port 8000`)
to explicitly opt into benchmark model demonstration backed by
`configs/application_model_registry.json`, while keeping `backend.app:app`
fail-closed (`CLEAN_RESEARCH`) by default.
"""

from __future__ import annotations

import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("INDUSTRIAL_QC_RUNTIME_MODE", "APPLICATION_DEMO")
os.environ.setdefault("INDUSTRIAL_QC_REGISTRY_PATH", str(_ROOT / "configs" / "application_model_registry.json"))

from backend.app import app  # noqa: E402,F401
