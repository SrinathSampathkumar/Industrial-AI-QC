"""Application Runtime, Upload Security, SQLite Persistence, and Model Orchestration.

Keeps all application-owned data strictly inside `backend/app_data/` and loads
frozen benchmark models solely from `configs/application_model_registry.json`
when running in explicit APPLICATION_DEMO mode. Never modifies research artifacts.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps, UnidentifiedImageError

from scripts.inference.inference_patchcore import predict_image as patchcore_predict_image
from scripts.inference.yolo_detector import YOLODetector, resolve_canonical_class_names
from scripts.registry.calibration import RuntimeMode
from scripts.registry.canonical_registry import (
    APPROVED_PROTOCOLS,
    CanonicalModelRegistry,
    MVTEC_CATEGORIES,
    QuarantinedArtifactError,
    RegistryIntegrityError,
    resolve_runtime_device,
)

log = logging.getLogger("api.runtime")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DATA_DIR = PROJECT_ROOT / "backend" / "app_data"
APP_HEATMAPS_DIR = APP_DATA_DIR / "heatmaps"
APP_UPLOADS_DIR = APP_DATA_DIR / "tmp_uploads"
DEFAULT_DB_PATH = APP_DATA_DIR / "qc_app.db"

DEFAULT_MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB conservative upload cap
ALLOWED_UPLOAD_MIME_TYPES = frozenset({"image/png", "image/jpeg"})
FORMAT_TO_EXT = {"PNG": ".png", "JPEG": ".jpg"}
FORMAT_TO_MIME = {"PNG": "image/png", "JPEG": "image/jpeg"}

PROTOCOL_A1 = "PROTOCOL_A1_STANDARD_MVTEC_REFERENCE"
PROTOCOL_A2 = "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE"
PROTOCOL_B = "CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY"

_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"',;]+")
_POSIX_ROOT_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])/(?:home|Users|var|etc|tmp|opt|mnt|app|workspaces)/[^\s\"',;]+")


def get_max_upload_bytes() -> int:
    raw = os.environ.get("INDUSTRIAL_QC_MAX_UPLOAD_BYTES", "").strip()
    if raw:
        try:
            val = int(raw)
            if val > 0:
                return val
        except ValueError:
            pass
    return DEFAULT_MAX_UPLOAD_BYTES


def sanitize_error_message(message: Any) -> str:
    """Strip host filesystem paths from public error messages while preserving diagnostics."""
    text = str(message or "Request failed.")
    text = _WIN_PATH_RE.sub("<restricted_path>", text)
    text = _POSIX_ROOT_PATH_RE.sub("<restricted_path>", text)
    return text


def sanitize_filename(raw_name: str | None) -> str:
    name = Path(raw_name or "upload.png").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return cleaned[:120] or "upload.png"


def check_gpu_operational() -> dict[str, Any]:
    """Probe whether CUDA is actually usable for tensor operations (not just compiled)."""
    cuda_avail = torch.cuda.is_available()
    operational = False
    device_name: str | None = None
    free_vram_mb: float | None = None
    error_detail: str | None = None
    if cuda_avail:
        try:
            device_name = torch.cuda.get_device_name(0)
            probe = torch.zeros((1,), dtype=torch.float32, device="cuda:0")
            _ = float((probe + 1.0).item())
            free_bytes, _total_bytes = torch.cuda.mem_get_info(0)
            free_vram_mb = round(free_bytes / (1024 * 1024), 1)
            del probe
            operational = True
        except Exception as exc:  # pragma: no cover - hardware dependent
            error_detail = str(exc)
    return {
        "gpu_available": cuda_avail,
        "gpu_inference_operational": operational,
        "gpu_device_name": device_name,
        "free_vram_mb": free_vram_mb,
        "gpu_error": error_detail,
    }


class UploadValidationError(ValueError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


async def validate_and_stage_upload(
    upload_file: Any,
    *,
    stage_dir: Path = APP_UPLOADS_DIR,
    max_bytes: int | None = None,
) -> tuple[Path, str, str, tuple[int, int]]:
    """Stream-cap, signature-check, fully decode, and safely stage an uploaded PNG/JPEG image."""
    limit = max_bytes if max_bytes is not None else get_max_upload_bytes()
    stage_dir.mkdir(parents=True, exist_ok=True)
    display_name = sanitize_filename(getattr(upload_file, "filename", None))

    # Reject explicitly invalid non-image Content-Type headers when provided (allow empty/octet-stream to rely on bytes)
    raw_content_type = (getattr(upload_file, "content_type", None) or "").split(";")[0].strip().lower()
    if raw_content_type and raw_content_type not in {"image/png", "image/jpeg", "image/jpg", "application/octet-stream"}:
        raise UploadValidationError(
            415,
            f"Unsupported media type '{raw_content_type}'. Only PNG and JPEG images are accepted.",
        )

    chunks: list[bytes] = []
    total = 0
    chunk_size = 256 * 1024
    while True:
        chunk = await upload_file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            raise UploadValidationError(
                413,
                f"Uploaded file exceeds maximum allowed size ({limit // (1024 * 1024)} MiB / {limit} bytes).",
            )
        chunks.append(chunk)

    if total == 0:
        raise UploadValidationError(400, "Uploaded file is empty (0 bytes).")

    payload = b"".join(chunks)

    # Magic-header signature check (never rely on extension alone)
    is_png_sig = payload.startswith(b"\x89PNG\r\n\x1a\n")
    is_jpeg_sig = payload.startswith(b"\xff\xd8\xff")
    if not (is_png_sig or is_jpeg_sig):
        raise UploadValidationError(
            415,
            "Invalid image signature. File header does not match PNG or JPEG.",
        )

    try:
        with Image.open(io.BytesIO(payload)) as img:
            img.verify()
        with Image.open(io.BytesIO(payload)) as img2:
            img_format = (img2.format or "").upper()
            if img_format not in FORMAT_TO_EXT:
                raise UploadValidationError(
                    415,
                    f"Unsupported image format '{img_format}'. Only PNG and JPEG are allowed.",
                )
            rgb = ImageOps.exif_transpose(img2).convert("RGB")
            rgb.load()
            width, height = rgb.size
            if width <= 0 or height <= 0:
                raise UploadValidationError(422, "Decoded image has invalid dimensions.")
    except UploadValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, ModuleNotFoundError) as exc:
        raise UploadValidationError(
            422,
            f"Corrupt or undecodable image payload: {type(exc.__context__ or exc).__name__}.",
        ) from exc

    verified_ext = FORMAT_TO_EXT[img_format]
    safe_stage_path = stage_dir / f"{uuid.uuid4().hex}{verified_ext}"
    safe_stage_path.write_bytes(payload)
    return safe_stage_path, display_name, FORMAT_TO_MIME[img_format], (width, height)


class AppDatabase:
    """Thread-safe SQLite store for real application inspections, reports, and analytics."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inspections (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    category TEXT NOT NULL,
                    status TEXT NOT NULL,
                    runtime_mode TEXT NOT NULL,
                    protocol TEXT,
                    patchcore_protocol TEXT,
                    patchcore_model_id TEXT,
                    yolo_model_id TEXT,
                    yolo_seed INTEGER,
                    defect_type TEXT,
                    confidence REAL,
                    raw_anomaly_score REAL,
                    threshold REAL,
                    calibration_status TEXT,
                    calibration_artifact_id TEXT,
                    processing_time_s REAL NOT NULL,
                    device TEXT,
                    benchmark_demo_mode INTEGER NOT NULL DEFAULT 0,
                    yolo_detections_json TEXT NOT NULL DEFAULT '[]',
                    decision_note TEXT,
                    heatmap_relpath TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_inspections_created_at ON inspections(created_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_inspections_category ON inspections(category)"
            )
            conn.commit()

    def insert_inspection(self, record: dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO inspections (
                    id, created_at, filename, category, status, runtime_mode, protocol,
                    patchcore_protocol, patchcore_model_id, yolo_model_id, yolo_seed,
                    defect_type, confidence, raw_anomaly_score, threshold, calibration_status,
                    calibration_artifact_id, processing_time_s, device, benchmark_demo_mode,
                    yolo_detections_json, decision_note, heatmap_relpath
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["id"],
                    record["timestamp"],
                    record["filename"],
                    record["category"],
                    record["status"],
                    record["runtime_mode"],
                    record.get("protocol"),
                    record.get("patchcore_protocol"),
                    record.get("patchcore_model_id"),
                    record.get("yolo_model_id"),
                    record.get("yolo_seed"),
                    record.get("defect_type"),
                    record.get("confidence"),
                    record.get("raw_anomaly_score"),
                    record.get("threshold"),
                    record.get("calibration_status"),
                    record.get("calibration_artifact_id"),
                    float(record.get("processing_time_s") or 0.0),
                    record.get("device"),
                    1 if record.get("benchmark_demo_mode") else 0,
                    json.dumps(record.get("yolo_detections") or []),
                    record.get("decision_note"),
                    record.get("heatmap_relpath"),
                ),
            )
            conn.commit()

    def _row_to_dict(self, row: sqlite3.Row, *, include_heatmap: bool = False) -> dict[str, Any]:
        detections = json.loads(row["yolo_detections_json"] or "[]")
        heatmap_b64 = None
        if include_heatmap and row["heatmap_relpath"]:
            hp = (APP_HEATMAPS_DIR / row["heatmap_relpath"]).resolve()
            if hp.is_relative_to(APP_HEATMAPS_DIR.resolve()) and hp.is_file():
                heatmap_b64 = base64.b64encode(hp.read_bytes()).decode("utf-8")
        return {
            "id": row["id"],
            "timestamp": row["created_at"],
            "filename": row["filename"],
            "category": row["category"],
            "status": row["status"],
            "runtime_mode": row["runtime_mode"],
            "protocol": row["protocol"],
            "patchcore_protocol": row["patchcore_protocol"],
            "patchcore_model_id": row["patchcore_model_id"],
            "yolo_model_id": row["yolo_model_id"],
            "yolo_seed": row["yolo_seed"],
            "defect_type": row["defect_type"],
            "confidence": row["confidence"],
            "raw_anomaly_score": row["raw_anomaly_score"],
            "threshold": row["threshold"],
            "calibration_status": row["calibration_status"],
            "calibration_artifact_id": row["calibration_artifact_id"],
            "processing_time_s": row["processing_time_s"],
            "device": row["device"],
            "benchmark_demo_mode": bool(row["benchmark_demo_mode"]),
            "yolo_detections": detections,
            "decision_note": row["decision_note"],
            "has_heatmap": bool(row["heatmap_relpath"]),
            "heatmap_base64": heatmap_b64,
        }

    def list_inspections(
        self,
        *,
        search: str | None = None,
        category: str | None = None,
        status: str | None = None,
        days: int | None = None,
        page: int = 1,
        page_size: int = 50,
        include_heatmap: bool = False,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []

        if category and category != "all":
            clauses.append("category = ?")
            params.append(category.lower().strip())
        if status and status != "all":
            clauses.append("status = ?")
            params.append(status.upper().strip())
        if days is not None and days > 0:
            cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
            clauses.append("created_at >= ?")
            params.append(cutoff)
        if search and search.strip():
            like = f"%{search.strip().lower()}%"
            clauses.append(
                "(LOWER(id) LIKE ? OR LOWER(category) LIKE ? OR LOWER(COALESCE(defect_type, '')) LIKE ? OR LOWER(filename) LIKE ?)"
            )
            params.extend([like, like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        offset = max(0, (page - 1) * page_size)

        with self._lock, self._connect() as conn:
            total = conn.execute(
                f"SELECT COUNT(*) FROM inspections {where_sql}",
                params,
            ).fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM inspections {where_sql} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                [*params, page_size, offset],
            ).fetchall()

        return {
            "total": int(total),
            "page": page,
            "page_size": page_size,
            "items": [self._row_to_dict(r, include_heatmap=include_heatmap) for r in rows],
        }

    def get_inspection(self, inspection_id: str, *, include_heatmap: bool = True) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
        if row is None:
            return None
        return self._row_to_dict(row, include_heatmap=include_heatmap)

    def render_markdown_report(self, record: dict[str, Any]) -> str:
        lines = [
            f"# Inspection Report: {record['id']}",
            f"- **Timestamp (UTC):** {record['timestamp']}",
            f"- **Filename:** {record['filename']}",
            f"- **Category:** {record['category']}",
            f"- **Status:** {record['status']}",
            f"- **Runtime Mode:** {record['runtime_mode']}",
            f"- **Benchmark Demo Disclosure:** {'Yes' if record['benchmark_demo_mode'] else 'No'}",
            "",
            "## Model Provenance & Calibration",
            f"- **PatchCore Model ID:** {record.get('patchcore_model_id') or 'None'}",
            f"- **PatchCore Protocol:** {record.get('patchcore_protocol') or 'None'}",
            f"- **Calibration Status:** {record.get('calibration_status') or 'N/A'}",
            f"- **Raw Anomaly Score:** {record['raw_anomaly_score']:.4f}" if record.get("raw_anomaly_score") is not None else "- **Raw Anomaly Score:** N/A",
            f"- **Registered A2 Threshold:** {record['threshold']:.4f}" if record.get("threshold") is not None else "- **Registered A2 Threshold:** None",
            f"- **Calibration Artifact ID:** {record.get('calibration_artifact_id') or 'None'}",
            f"- **YOLO Model ID:** {record.get('yolo_model_id') or 'None (Not Run)'}",
            f"- **YOLO Seed:** {record.get('yolo_seed') if record.get('yolo_seed') is not None else 'N/A'}",
            f"- **Device:** {record.get('device') or 'Unknown'}",
            f"- **Processing Time:** {record['processing_time_s']:.3f}s",
            "",
            "## Detection Summary",
            f"- **Detected Defect:** {record.get('defect_type') or 'None'}",
            f"- **Confidence:** {record['confidence'] * 100:.1f}%" if record.get("confidence") is not None else "- **Confidence:** N/A",
            f"- **Decision Note:** {record.get('decision_note') or 'Standard execution'}",
        ]
        if record.get("yolo_detections"):
            lines.append("")
            lines.append("### YOLO Detections")
            for idx, det in enumerate(record["yolo_detections"], start=1):
                lines.append(
                    f"{idx}. `{det.get('class')}` conf={det.get('confidence')} bbox={det.get('bbox')}"
                )
        return "\n".join(lines) + "\n"

    def compute_analytics(self, *, days: int = 30, category: str | None = None) -> dict[str, Any]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, days))).isoformat()
        clauses = ["created_at >= ?"]
        params: list[Any] = [cutoff]
        if category and category != "all":
            clauses.append("category = ?")
            params.append(category.lower().strip())
        where_sql = f"WHERE {' AND '.join(clauses)}"

        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM inspections {where_sql} ORDER BY created_at ASC",
                params,
            ).fetchall()

        total = len(rows)
        if total == 0:
            return {
                "empty": True,
                "kpis": {
                    "total_inspections": 0,
                    "pass_count": 0,
                    "fail_count": 0,
                    "unthresholded_count": 0,
                    "pass_rate": None,
                    "fail_rate": None,
                    "avg_confidence": None,
                    "avg_processing_time_s": None,
                    "active_categories": 0,
                },
                "daily_trend": [],
                "defect_distribution": [],
                "category_distribution": [],
                "confidence_trend": [],
                "processing_time_trend": [],
                "top_defective_categories": [],
                "recent_defects": [],
            }

        pass_count = sum(1 for r in rows if r["status"] == "PASS")
        fail_count = sum(1 for r in rows if r["status"] == "FAIL")
        unthresholded_count = sum(1 for r in rows if r["status"] == "UNTHRESHOLDED")
        decided = pass_count + fail_count

        confs = [float(r["confidence"]) for r in rows if r["confidence"] is not None]
        times = [float(r["processing_time_s"]) for r in rows if r["processing_time_s"] is not None]
        cat_counts: dict[str, int] = {}
        cat_fails: dict[str, int] = {}
        cat_confs: dict[str, list[float]] = {}
        defect_counts: dict[str, int] = {}
        defect_cats: dict[str, set[str]] = {}
        daily: dict[str, dict[str, Any]] = {}

        for r in rows:
            c = str(r["category"])
            cat_counts[c] = cat_counts.get(c, 0) + 1
            if r["status"] == "FAIL":
                cat_fails[c] = cat_fails.get(c, 0) + 1
            if r["confidence"] is not None:
                cat_confs.setdefault(c, []).append(float(r["confidence"]))

            day_key = str(r["created_at"])[:10]
            d_bucket = daily.setdefault(
                day_key,
                {"date": day_key, "pass": 0, "fail": 0, "unthresholded": 0, "confs": [], "times": []},
            )
            if r["status"] == "PASS":
                d_bucket["pass"] += 1
            elif r["status"] == "FAIL":
                d_bucket["fail"] += 1
            else:
                d_bucket["unthresholded"] += 1
            if r["confidence"] is not None:
                d_bucket["confs"].append(float(r["confidence"]))
            if r["processing_time_s"] is not None:
                d_bucket["times"].append(float(r["processing_time_s"]))

            dtype = r["defect_type"]
            if dtype and str(dtype).lower() not in {"none", "good", "unthresholded"}:
                d_str = str(dtype)
                defect_counts[d_str] = defect_counts.get(d_str, 0) + 1
                defect_cats.setdefault(d_str, set()).add(c)

        defect_total = sum(defect_counts.values()) or 1
        defect_dist = [
            {
                "defect": d,
                "count": cnt,
                "percentage": round(cnt * 100.0 / defect_total, 1),
            }
            for d, cnt in sorted(defect_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        category_dist = [
            {
                "category": c,
                "count": cnt,
                "percentage": round(cnt * 100.0 / total, 1),
            }
            for c, cnt in sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        top_defective = [
            {
                "category": c,
                "fail_count": cat_fails.get(c, 0),
                "total_count": cat_counts[c],
                "failure_percent": round(cat_fails.get(c, 0) * 100.0 / cat_counts[c], 1),
                "avg_confidence": round(sum(cat_confs[c]) / len(cat_confs[c]), 4) if cat_confs.get(c) else None,
            }
            for c in sorted(cat_fails.keys(), key=lambda k: (-cat_fails[k], k))
        ]
        recent_defects = [
            {
                "id": r["id"],
                "category": r["category"],
                "defect_type": r["defect_type"] or r["status"],
                "status": r["status"],
                "timestamp": r["created_at"],
            }
            for r in reversed(rows)
            if r["status"] in {"FAIL", "UNTHRESHOLDED"}
        ][:5]

        return {
            "empty": False,
            "kpis": {
                "total_inspections": total,
                "pass_count": pass_count,
                "fail_count": fail_count,
                "unthresholded_count": unthresholded_count,
                "pass_rate": round(pass_count * 100.0 / decided, 1) if decided > 0 else None,
                "fail_rate": round(fail_count * 100.0 / decided, 1) if decided > 0 else None,
                "avg_confidence": round(sum(confs) / len(confs), 4) if confs else None,
                "avg_processing_time_s": round(sum(times) / len(times), 3) if times else None,
                "active_categories": len(cat_counts),
            },
            "daily_trend": [
                {"date": b["date"], "pass": b["pass"], "fail": b["fail"], "unthresholded": b["unthresholded"]}
                for b in daily.values()
            ],
            "defect_distribution": defect_dist,
            "category_distribution": category_dist,
            "confidence_trend": [
                {
                    "date": b["date"],
                    "avg": round(sum(b["confs"]) / len(b["confs"]), 4),
                }
                for b in daily.values()
                if b["confs"]
            ],
            "processing_time_trend": [
                {
                    "date": b["date"],
                    "avg": round(sum(b["times"]) / len(b["times"]), 3),
                }
                for b in daily.values()
                if b["times"]
            ],
            "top_defective_categories": top_defective,
            "recent_defects": recent_defects,
        }


def list_application_categories(
    creg: CanonicalModelRegistry,
    *,
    mode: RuntimeMode,
    patchcore_models_cfg: dict[str, str] | None = None,
    threshold_artifacts_cfg: dict[str, str] | None = None,
    allow_threshold_free: bool = False,
    protocol: str | None = None,
) -> dict[str, Any]:
    """Build canonical /categories response for all runtime modes."""
    all_entries = [creg.get_entry(mid) for mid in creg.list_model_ids(include_excluded=False)]
    categories_out: dict[str, dict[str, Any]] = {}

    if mode == RuntimeMode.APPLICATION_DEMO:
        # Index thresholds and models from configs/application_model_registry.json
        thresh_by_model = {
            t["model_id"]: t for t in creg._thresholds.values()
        }
        for cat in sorted(MVTEC_CATEGORIES):
            pc_entries = [e for e in all_entries if e["model_family"] == "patchcore" and e["category"] == cat]
            a2_entry = next((e for e in pc_entries if e["split_protocol"] == PROTOCOL_A2), None)
            a1_entry = next((e for e in pc_entries if e["split_protocol"] == PROTOCOL_A1), None)
            primary = a2_entry or a1_entry
            if primary is None:
                categories_out[cat] = {
                    "available": False,
                    "trained": False,
                    "calibration_status": "UNAVAILABLE",
                    "threshold": None,
                    "threshold_artifact_id": None,
                    "model_id": None,
                    "protocol": None,
                    "protocols_available": [],
                }
                continue

            t_entry = thresh_by_model.get(primary["model_id"])
            t_ref = primary.get("threshold_reference") or {}
            cal_status = str(
                primary.get("calibration_status")
                or (t_ref.get("eligibility") if isinstance(t_ref, dict) else None)
                or "CALIBRATED_NORMAL_ONLY"
            )
            thresh_val = (
                float(t_ref["threshold_value"])
                if isinstance(t_ref, dict) and t_ref.get("threshold_value") is not None
                else None
            )
            t_id = str(t_entry["artifact_id"]) if t_entry is not None else None
            avail_protos = [e["split_protocol"] for e in pc_entries]
            categories_out[cat] = {
                "available": True,
                "trained": True,
                "calibration_status": cal_status,
                "threshold": thresh_val,
                "threshold_artifact_id": t_id,
                "model_id": primary["model_id"],
                "protocol": primary["split_protocol"],
                "protocols_available": avail_protos,
            }
    elif mode == RuntimeMode.CLEAN_RESEARCH:
        pm_cfg = patchcore_models_cfg or {}
        tm_cfg = threshold_artifacts_cfg or {}
        for cat in sorted(MVTEC_CATEGORIES):
            mid = pm_cfg.get(cat)
            tid = tm_cfg.get(cat)
            configured = bool(mid and (tid or allow_threshold_free))
            thresh_val = None
            cal_status = "UNCONFIGURED"
            if configured and tid:
                cal_status = "CALIBRATED_NORMAL_ONLY"
                t_raw = creg._thresholds.get(tid) or {}
                t_meta = t_raw.get("creation_metadata") or {}
                if t_meta.get("threshold_value") is not None:
                    thresh_val = float(t_meta["threshold_value"])
            elif configured and allow_threshold_free:
                cal_status = "THRESHOLD_FREE_ONLY"
            categories_out[cat] = {
                "available": configured,
                "trained": configured,
                "calibration_status": cal_status,
                "threshold": thresh_val,
                "threshold_artifact_id": tid,
                "model_id": mid,
                "protocol": protocol,
                "protocols_available": [protocol] if configured and protocol else [],
            }
    else:
        # LEGACY_DEMO
        for cat in sorted(MVTEC_CATEGORIES):
            try:
                mid = creg.find_legacy_patchcore_model_id(cat)
                thresh_val, _ = creg.get_legacy_threshold(cat)
                categories_out[cat] = {
                    "available": True,
                    "trained": True,
                    "calibration_status": "LEGACY_TEST_TUNED_DEMO_ONLY",
                    "threshold": float(thresh_val),
                    "threshold_artifact_id": f"legacy_threshold::{cat}",
                    "model_id": mid,
                    "protocol": "LEGACY_PRE_CSDEI_SPLIT",
                    "protocols_available": ["LEGACY_PRE_CSDEI_SPLIT"],
                }
            except Exception:
                categories_out[cat] = {
                    "available": False,
                    "trained": False,
                    "calibration_status": "UNAVAILABLE",
                    "threshold": None,
                    "threshold_artifact_id": None,
                    "model_id": None,
                    "protocol": None,
                    "protocols_available": [],
                }

    avail_count = sum(1 for v in categories_out.values() if v["available"])
    return {
        "total": len(categories_out),
        "available_count": avail_count,
        "categories": categories_out,
    }


def list_application_yolo_models(creg: CanonicalModelRegistry, *, mode: RuntimeMode, protocol: str | None) -> list[dict[str, Any]]:
    yolos = []
    for mid in creg.list_model_ids(include_excluded=False):
        entry = creg.get_entry(mid)
        if entry["model_family"] != "yolo":
            continue
        pe = entry.get("protocol_eligibility") or {}
        if mode == RuntimeMode.APPLICATION_DEMO:
            eligible = str(pe.get(PROTOCOL_B, "")) == "ELIGIBLE"
        elif protocol:
            eligible = str(pe.get(protocol, "")) == "ELIGIBLE"
        else:
            eligible = False
        yolos.append(
            {
                "model_id": mid,
                "category": entry["category"],
                "num_classes": entry.get("num_classes"),
                "training_seed": entry.get("training_seed"),
                "split_protocol": entry["split_protocol"],
                "artifact_eligibility": entry["artifact_eligibility"],
                "clean_research_eligible": eligible,
                "available_for_demo": mode == RuntimeMode.APPLICATION_DEMO and eligible,
            }
        )
    return yolos


def run_application_demo_inspection(
    *,
    image_path: Path,
    original_filename: str,
    category: str,
    patchcore_protocol: str,
    yolo_model_id: str | None,
    creg: CanonicalModelRegistry,
    device_policy: str = "auto",
) -> dict[str, Any]:
    """Run lazy, hash-verified PatchCore (A1 or A2) and optional explicit YOLO seed inference."""
    start = time.time()
    cat = category.lower().strip()
    if cat not in MVTEC_CATEGORIES:
        raise ValueError(f"Unknown category '{category}'.")

    pc_proto = (patchcore_protocol or PROTOCOL_A2).strip()
    if pc_proto not in {PROTOCOL_A1, PROTOCOL_A2, "NONE"}:
        raise RegistryIntegrityError(
            f"Unsupported PatchCore protocol '{pc_proto}'. Choose A1, A2, or NONE."
        )

    APP_HEATMAPS_DIR.mkdir(parents=True, exist_ok=True)
    inspection_id = f"ins-{uuid.uuid4().hex[:12]}"

    pc_result: dict[str, Any] | None = None
    cal_status = "NOT_RUN"
    raw_score: float | None = None
    threshold_val: float | None = None
    cal_artifact_id: str | None = None
    pc_model_id: str | None = None
    pc_sha: str | None = None
    decision_note: str | None = None
    device_used: str | None = None

    if pc_proto != "NONE":
        # Find registered PatchCore entry for (cat, pc_proto)
        pc_entry = next(
            (
                creg.get_entry(mid)
                for mid in creg.list_model_ids(include_excluded=False)
                if creg.get_entry(mid)["model_family"] == "patchcore"
                and creg.get_entry(mid)["category"] == cat
                and creg.get_entry(mid)["split_protocol"] == pc_proto
            ),
            None,
        )
        if pc_entry is None:
            raise FileNotFoundError(
                f"No frozen PatchCore model registered for category '{cat}' under protocol '{pc_proto}'."
            )

        pc_model_id = str(pc_entry["model_id"])
        t_ref = pc_entry.get("threshold_reference") or {}
        t_elig = str(t_ref.get("eligibility") or "") if isinstance(t_ref, dict) else ""
        t_art_id = t_ref.get("artifact_id") if isinstance(t_ref, dict) else None

        # Protocol A1 is threshold-free; Protocol A2 Toothbrush is NOT_CALIBRATABLE_AT_TARGET_ALPHA -> threshold-free only!
        allow_tf = (pc_proto == PROTOCOL_A1) or (t_elig == "NOT_CALIBRATABLE_AT_TARGET_ALPHA")

        pc_result = patchcore_predict_image(
            category=cat,
            image_path=str(image_path),
            output_dir=str(APP_HEATMAPS_DIR / "_scratch"),
            mode=RuntimeMode.APPLICATION_DEMO,
            protocol=pc_proto,
            model_id=pc_model_id,
            threshold_artifact_id=None if allow_tf else str(t_art_id),
            scaler_artifact_id=None,
            allow_threshold_free=allow_tf,
            registry=creg,
            device_policy=device_policy,
        )
        raw_score = float(pc_result["raw_score"])
        threshold_val = pc_result["threshold"]
        cal_artifact_id = pc_result["calibration_artifact_id"]
        cal_status = str(pc_result.get("calibration_status") or t_elig or "THRESHOLD_FREE_ONLY")
        pc_sha = pc_result.get("checkpoint_sha256")
        device_used = pc_result.get("device")

        if pc_proto == PROTOCOL_A1:
            decision_note = (
                "Protocol A1 is threshold-free by design: raw PatchCore anomaly score and anomaly map are reported "
                "without an invented binary PASS/FAIL threshold."
            )
        elif cal_status == "NOT_CALIBRATABLE_AT_TARGET_ALPHA":
            decision_note = (
                f"Category '{cat}' has NOT_CALIBRATABLE_AT_TARGET_ALPHA at alpha=0.05 (insufficient normal calibration samples): "
                "threshold-free raw score reported only; binary PASS/FAIL classification is withheld."
            )

    #Persist single clean heatmap file under backend/app_data/heatmaps/<id>.png if generated
    heatmap_b64: str | None = None
    heatmap_relpath: str | None = None
    if pc_result and pc_result.get("heatmap_path"):
        src_hp = Path(pc_result["heatmap_path"])
        if src_hp.is_file():
            raw_hp_bytes = src_hp.read_bytes()
            heatmap_b64 = base64.b64encode(raw_hp_bytes).decode("utf-8")
            heatmap_relpath = f"{inspection_id}.png"
            (APP_HEATMAPS_DIR / heatmap_relpath).write_bytes(raw_hp_bytes)
            src_hp.unlink(missing_ok=True)

    # Optional explicit YOLO11s detection (strictly requires explicit model_id, no silent winner selection)
    yolo_detections: list[dict[str, Any]] = []
    yolo_prov: dict[str, Any] | None = None
    yolo_seed: int | None = None
    best_defect: str | None = None
    highest_yolo_conf: float | None = None

    if yolo_model_id and str(yolo_model_id).strip():
        detector = YOLODetector(
            mode=RuntimeMode.APPLICATION_DEMO,
            protocol=PROTOCOL_B,
            model_id=yolo_model_id.strip(),
            expected_category="mvtec_73",
            registry=creg,
            device_policy=device_policy,
        )
        y_out = detector.detect(image_path=str(image_path), category=cat)
        yolo_detections = list(y_out.get("detections") or [])
        yolo_seed = y_out.get("training_seed")
        device_used = y_out.get("device") or device_used
        yolo_prov = {
            "model_id": y_out["model_id"],
            "training_seed": yolo_seed,
            "checkpoint_sha256": y_out["checkpoint_sha256"],
            "protocol": y_out["protocol"],
            "device": y_out["device"],
            "detection_count": y_out["detection_count"],
            "processing_time_s": y_out["processing_time"],
            "inference_status": "COMPLETED",
        }
        if yolo_detections:
            top = max(yolo_detections, key=lambda d: float(d.get("confidence", 0.0)))
            best_defect = str(top.get("defect") or top.get("class"))
            highest_yolo_conf = float(top["confidence"])

    # Determine overall status faithfully (NEVER invent PASS/FAIL for A1 or A2 Toothbrush)
    if pc_result is None:
        # YOLO-only
        status = "FAIL" if yolo_detections else "PASS"
        defect_type = best_defect if yolo_detections else None
        confidence = highest_yolo_conf
    elif pc_result["prediction"] == "UNTHRESHOLDED_SCORE_ONLY":
        status = "UNTHRESHOLDED"
        defect_type = best_defect
        confidence = highest_yolo_conf
    elif pc_result["prediction"] == "Anomaly":
        status = "FAIL"
        defect_type = best_defect or "anomaly"
        confidence = highest_yolo_conf
    else:
        status = "PASS"
        defect_type = best_defect
        confidence = highest_yolo_conf

    elapsed_s = round(time.time() - start, 3)
    return {
        "id": inspection_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "filename": original_filename,
        "category": cat,
        "status": status,
        "defect_type": defect_type,
        "confidence": confidence,
        "anomaly_score": None,  # No unapproved normalization
        "raw_anomaly_score": raw_score,
        "threshold": threshold_val,
        "calibration_status": cal_status,
        "decision_note": decision_note,
        "processing_time_s": elapsed_s,
        "yolo_detections": yolo_detections,
        "heatmap_base64": heatmap_b64,
        "heatmap_relpath": heatmap_relpath,
        "runtime_mode": RuntimeMode.APPLICATION_DEMO.value,
        "benchmark_demo_mode": True,
        "benchmark_disclosure": creg._manifest_meta.get("benchmark_demo_disclosure")
        if hasattr(creg, "_manifest_meta")
        else "Benchmark models loaded from separate application registry for demonstration only.",
        "protocol": pc_proto if pc_proto != "NONE" else PROTOCOL_B,
        "patchcore_protocol": pc_proto if pc_proto != "NONE" else None,
        "patchcore_model_id": pc_model_id,
        "model_id": pc_model_id or yolo_model_id,
        "model_family": "patchcore+yolo" if (pc_model_id and yolo_model_id) else ("patchcore" if pc_model_id else "yolo"),
        "checkpoint_sha256": pc_sha or (yolo_prov["checkpoint_sha256"] if yolo_prov else None),
        "preprocessing_configuration_id": "patchcore_mvtec_256_rgb_v1" if pc_model_id else "yolo_ultralytics_letterbox",
        "calibration_artifact_id": cal_artifact_id,
        "yolo_model_id": yolo_model_id,
        "yolo_seed": yolo_seed,
        "device": device_used or resolve_runtime_device(device_policy),
        "yolo_provenance": yolo_prov,
        "legacy_research_prohibited": False,
    }
