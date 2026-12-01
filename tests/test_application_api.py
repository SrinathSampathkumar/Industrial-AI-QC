"""Automated regression tests for application runtime registry, security,
upload validation, SQLite persistence, frozen YOLO/PatchCore endpoints,
and Toothbrush A2 calibration boundaries.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend import app as backend_app
from backend.app_runtime import PROTOCOL_A1, PROTOCOL_A2, PROTOCOL_B
from scripts.registry.calibration import RuntimeMode
from scripts.registry.canonical_registry import (
    APPLICATION_REGISTRY_PATH,
    CanonicalModelRegistry,
    RegistryIntegrityError,
    sha256_file,
)


def _make_png_bytes(width: int = 128, height: int = 128, color: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg_bytes(width: int = 128, height: int = 128) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (190, 90, 60)).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    uploads = tmp_path / "uploads"
    results = tmp_path / "results"
    uploads.mkdir()
    (results / "heatmaps").mkdir(parents=True)
    monkeypatch.setattr(backend_app, "UPLOADS_DIR", uploads)
    monkeypatch.setattr(backend_app, "RESULTS_DIR", results)
    monkeypatch.setenv("INDUSTRIAL_QC_DB_PATH", str(tmp_path / "qc_app.db"))
    from backend import yolo_api
    monkeypatch.setattr(yolo_api, "_UPLOAD_DIR", uploads)
    return tmp_path


def test_default_startup_fails_closed(isolated_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INDUSTRIAL_QC_RUNTIME_MODE", raising=False)
    monkeypatch.delenv("INDUSTRIAL_QC_REGISTRY_PATH", raising=False)
    monkeypatch.delenv("INDUSTRIAL_QC_PROTOCOL", raising=False)
    monkeypatch.delenv("INDUSTRIAL_QC_YOLO_MODEL_ID", raising=False)

    with TestClient(backend_app.app) as client:
        h = client.get("/health").json()
        assert h["backend_reachable"] is True
        assert h["status"] == "fail_closed_unconfigured"
        assert h["pipeline_ready"] is False
        assert h["yolo_ready"] is False
        assert h["patchcore_ready"] is False

        cats = client.get("/categories").json()
        assert cats["total"] == 15
        assert cats["available_count"] == 0
        assert cats["categories"]["bottle"]["available"] is False
        assert cats["categories"]["bottle"]["trained"] is False

        r = client.post("/inspect?category=bottle", files={"file": ("s.png", _make_png_bytes(), "image/png")})
        assert r.status_code == 403


def test_application_registry_integrity_and_hash_mismatch(tmp_path: Path) -> None:
    assert APPLICATION_REGISTRY_PATH.is_file()
    reg_doc = json.loads(APPLICATION_REGISTRY_PATH.read_text(encoding="utf-8"))
    assert reg_doc["schema_version"] == "application.model_registry.v1"
    assert len(reg_doc["models"]) == 33
    assert len(reg_doc["thresholds"]) == 14
    assert all(t["category"] != "toothbrush" for t in reg_doc["thresholds"])

    yolo_ids = [m["model_id"] for m in reg_doc["models"] if m["model_family"] == "yolo"]
    assert yolo_ids == [
        "phase6c_rev1__yolo11s_proto_b__seed42__v1",
        "phase6c_rev1__yolo11s_proto_b__seed123__v1",
        "phase6c_rev1__yolo11s_proto_b__seed456__v1",
    ]

    # Tampered SHA-256 must fail closed before loading checkpoint
    tampered = dict(reg_doc)
    tampered_models = [dict(m) for m in reg_doc["models"]]
    tampered_models[0]["checkpoint_sha256"] = "0" * 64
    tampered["models"] = tampered_models
    tampered_path = tmp_path / "tampered_reg.json"
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")

    creg = CanonicalModelRegistry(registry_path=tampered_path, mode=RuntimeMode.APPLICATION_DEMO, project_root=PROJECT_ROOT)
    with pytest.raises(RegistryIntegrityError, match="SHA-256 mismatch"):
        creg.resolve_checkpoint(
            tampered_models[0]["model_id"],
            split_protocol=PROTOCOL_B,
            expected_model_family="yolo",
        )


def test_demo_health_categories_cors_and_upload_validation(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INDUSTRIAL_QC_RUNTIME_MODE", "APPLICATION_DEMO")
    monkeypatch.setenv("INDUSTRIAL_QC_REGISTRY_PATH", str(APPLICATION_REGISTRY_PATH))
    monkeypatch.setenv("INDUSTRIAL_QC_MAX_UPLOAD_BYTES", str(2048))  # tight limit for fast below/above test

    with TestClient(backend_app.app) as client:
        h = client.get("/health").json()
        assert h["status"] == "healthy"
        assert h["pipeline_ready"] is True
        assert h["yolo_ready"] is True
        assert h["patchcore_ready"] is True
        assert h["benchmark_demo_mode"] is True
        assert h["max_upload_bytes"] == 2048

        c = client.get("/categories").json()
        assert c["total"] == 15
        assert c["available_count"] == 15
        assert c["categories"]["bottle"]["available"] is True
        assert c["categories"]["bottle"]["trained"] is True
        assert c["categories"]["bottle"]["calibration_status"] == "CALIBRATED_NORMAL_ONLY"
        assert c["categories"]["bottle"]["threshold"] == pytest.approx(31.559677124023438)
        assert c["categories"]["toothbrush"]["calibration_status"] == "NOT_CALIBRATABLE_AT_TARGET_ALPHA"
        assert c["categories"]["toothbrush"]["threshold"] is None

        # CORS rejects untrusted origins and allows local Vite
        bad_cors = client.options(
            "/inspect",
            headers={"Origin": "https://untrusted.example.com", "Access-Control-Request-Method": "POST"},
        )
        assert "access-control-allow-origin" not in bad_cors.headers
        assert "access-control-allow-credentials" not in bad_cors.headers

        good_cors = client.options(
            "/inspect",
            headers={"Origin": "http://127.0.0.1:5173", "Access-Control-Request-Method": "POST"},
        )
        assert good_cors.headers.get("access-control-allow-origin") == "http://127.0.0.1:5173"

        # Invalid category -> 422
        bad_cat = client.post("/inspect?category=not_a_category", files={"file": ("s.png", _make_png_bytes(), "image/png")})
        assert bad_cat.status_code == 422

        # Empty file -> 400
        empty_r = client.post("/inspect?category=bottle", files={"file": ("empty.png", b"", "image/png")})
        assert empty_r.status_code == 400

        # Text disguised as .png -> 415 (signature validation)
        txt_r = client.post("/inspect?category=bottle", files={"file": ("evil.png", b"hello world", "image/png")})
        assert txt_r.status_code == 415

        # Truncated/corrupt PNG -> 422
        corrupt_r = client.post(
            "/inspect?category=bottle",
            files={"file": ("corrupt.png", b"\x89PNG\r\n\x1a\nCORRUPT", "image/png")},
        )
        assert corrupt_r.status_code == 422

        # Oversized upload (>2048 bytes) rejected on both /inspect and /yolo/inspect with 413
        big_png = _make_png_bytes(600, 600)
        if len(big_png) <= 2048:
            big_png = _make_png_bytes(16, 16) + b"\x00" * 2100
        over_inspect = client.post("/inspect?category=bottle", files={"file": ("big.png", big_png, "image/png")})
        assert over_inspect.status_code == 413

        over_yolo = client.post(
            "/yolo/inspect?category=bottle&model_id=phase6c_rev1__yolo11s_proto_b__seed42__v1",
            files={"file": ("big.png", big_png, "image/png")},
        )
        assert over_yolo.status_code == 413

        # Error sanitization: no C:\ host paths in 404 from /yolo/inspect
        unknown_mid = client.post(
            "/yolo/inspect?category=bottle&model_id=missing_id",
            files={"file": ("ok.png", _make_png_bytes(32, 32), "image/png")},
        )
        assert unknown_mid.status_code == 404
        assert "C:\\" not in unknown_mid.text and "C:/" not in unknown_mid.text

        # Empty SQLite persistence initially
        hist_empty = client.get("/history").json()
        assert hist_empty["total"] == 0
        an_empty = client.get("/analytics").json()
        assert an_empty["empty"] is True
        assert an_empty["kpis"]["total_inspections"] == 0


def test_real_frozen_models_and_toothbrush_and_persistence(
    isolated_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise actual frozen PatchCore A2, A1, Toothbrush A2, and YOLO Seed 42 on synthetic images."""
    monkeypatch.setenv("INDUSTRIAL_QC_RUNTIME_MODE", "APPLICATION_DEMO")
    monkeypatch.setenv("INDUSTRIAL_QC_REGISTRY_PATH", str(APPLICATION_REGISTRY_PATH))

    png_bytes = _make_png_bytes(256, 256)
    jpg_bytes = _make_jpeg_bytes(256, 256)

    with TestClient(backend_app.app) as client:
        # 1. Frozen YOLO11s Seed 42 via /yolo/inspect with path traversal filename
        yr = client.post(
            "/yolo/inspect?category=bottle&model_id=phase6c_rev1__yolo11s_proto_b__seed42__v1",
            files={"file": ("../../evil_name.png", png_bytes, "image/png")},
        )
        assert yr.status_code == 200
        yd = yr.json()
        assert yd["status"] == "success"
        assert yd["training_seed"] == 42
        assert yd["model_id"] == "phase6c_rev1__yolo11s_proto_b__seed42__v1"
        assert yd["benchmark_demo_mode"] is True

        # 2. Frozen PatchCore A2 calibrated bottle on JPEG
        p_a2 = client.post(
            f"/inspect?category=bottle&patchcore_protocol={PROTOCOL_A2}",
            files={"file": ("synth.jpg", jpg_bytes, "image/jpeg")},
        )
        assert p_a2.status_code == 200
        a2_body = p_a2.json()
        assert a2_body["category"] == "bottle"
        assert a2_body["calibration_status"] == "CALIBRATED_NORMAL_ONLY"
        assert a2_body["threshold"] == pytest.approx(31.559677124023438)
        assert a2_body["raw_anomaly_score"] is not None
        expected_status = "FAIL" if a2_body["raw_anomaly_score"] > a2_body["threshold"] else "PASS"
        assert a2_body["status"] == expected_status
        assert a2_body["heatmap_base64"]

        # 3. Frozen PatchCore A1 threshold-free bottle
        p_a1 = client.post(
            f"/inspect?category=bottle&patchcore_protocol={PROTOCOL_A1}",
            files={"file": ("synth_a1.png", png_bytes, "image/png")},
        )
        assert p_a1.status_code == 200
        a1_body = p_a1.json()
        assert a1_body["status"] == "UNTHRESHOLDED"
        assert a1_body["threshold"] is None
        assert a1_body["calibration_status"] == "THRESHOLD_FREE_ONLY"
        assert a1_body["raw_anomaly_score"] is not None

        # 4. Frozen Toothbrush under A2 must refuse binary PASS/FAIL and report NOT_CALIBRATABLE_AT_TARGET_ALPHA
        tb = client.post(
            f"/inspect?category=toothbrush&patchcore_protocol={PROTOCOL_A2}",
            files={"file": ("tb.png", png_bytes, "image/png")},
        )
        assert tb.status_code == 200
        tb_body = tb.json()
        assert tb_body["status"] == "UNTHRESHOLDED"
        assert tb_body["threshold"] is None
        assert tb_body["calibration_status"] == "NOT_CALIBRATABLE_AT_TARGET_ALPHA"
        assert tb_body["raw_anomaly_score"] is not None

        # 5. History, Reports, Markdown, Analytics populated cleanly from SQLite
        hist = client.get("/history").json()
        assert hist["total"] == 4
        assert len(client.get("/history?category=toothbrush").json()["items"]) == 1

        rep = client.get(f"/reports/{a2_body['id']}").json()
        assert rep["id"] == a2_body["id"]
        md = client.get(f"/reports/{a2_body['id']}/markdown")
        assert md.status_code == 200
        assert "CALIBRATED_NORMAL_ONLY" in md.text

        analytics = client.get("/analytics?days=30").json()
        assert analytics["empty"] is False
        assert analytics["kpis"]["total_inspections"] == 4
        assert analytics["kpis"]["unthresholded_count"] == 2

    # Ensure zero temporary staged uploads remain in isolated dir
    assert list((isolated_env / "uploads").iterdir()) == []
