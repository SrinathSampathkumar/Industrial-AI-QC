"""
Live Webcam Inspection Mode
============================
Governance-enforced real-time inspection backed exclusively by
CanonicalModelRegistry and unified PatchCore preprocessing.

Usage:
    python backend/live.py --category bottle --mode LEGACY_DEMO
    python backend/live.py --category bottle --mode CLEAN_RESEARCH --protocol PROTOCOL_A2_... --patchcore-model-id ... --threshold-artifact-id ... --yolo-model-id ...
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.gradcam import YOLOGradCAM, overlay_heatmap
from scripts.registry.calibration import (
    RuntimeMode,
    classify_anomaly_score,
    parse_runtime_mode,
    validate_finite_number,
)
from scripts.registry.canonical_registry import (
    CanonicalModelRegistry,
    RegistryIntegrityError,
    resolve_runtime_device,
)
from scripts.registry.preprocessing import build_patchcore_transform

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("live_inspection")

GRADCAM_OUT = PROJECT_ROOT / "results" / "gradcam"


def initialize_live_models(
    *,
    category: str,
    mode: RuntimeMode | str | None,
    protocol: str | None = None,
    yolo_model_id: str | None = None,
    patchcore_model_id: str | None = None,
    threshold_artifact_id: str | None = None,
    preprocessing_config_id: str = "patchcore_mvtec_256_rgb_v1",
    device_policy: str = "auto",
    registry: CanonicalModelRegistry | None = None,
) -> dict[str, Any]:
    """Resolve and load verified live-camera PatchCore & YOLO artifacts through CanonicalModelRegistry.

    Allows max_resident_models=2 strictly for live concurrent webcam stream only when explicitly needed,
    after enforcing protocol, SHA-256, class-mapping, and mode checks before any weight deserialization.
    """
    eff_mode = parse_runtime_mode(mode)
    cat = category.lower().strip()
    resolve_runtime_device(device_policy)

    creg = registry or CanonicalModelRegistry(
        mode=eff_mode,
        project_root=PROJECT_ROOT,
        max_resident_models=2,
        device_policy=device_policy,
    )
    info = creg.get_class_mapping_info("mvtec_73")

    if eff_mode == RuntimeMode.CLEAN_RESEARCH:
        if not protocol:
            raise RegistryIntegrityError("CLEAN_RESEARCH live mode requires explicit approved --protocol.")
        if not yolo_model_id:
            raise RegistryIntegrityError("CLEAN_RESEARCH live mode requires explicit registered --yolo-model-id.")
        if not patchcore_model_id:
            raise RegistryIntegrityError("CLEAN_RESEARCH live mode requires explicit registered --patchcore-model-id.")
        if not threshold_artifact_id:
            raise RegistryIntegrityError("CLEAN_RESEARCH live mode requires explicit registered --threshold-artifact-id.")

        yolo_handle = creg.load_model_on_demand(
            yolo_model_id,
            split_protocol=protocol,
            expected_model_family="yolo",
            expected_category="mvtec_73",
            expected_class_mapping_hash=info["hash"],
            expected_num_classes=info["num_classes"],
            device_policy=device_policy,
        )
        pc_handle = creg.load_model_on_demand(
            patchcore_model_id,
            split_protocol=protocol,
            expected_model_family="patchcore",
            expected_category=cat,
            expected_preprocessing_config_id=preprocessing_config_id,
            require_threshold_calibration=True,
            device_policy=device_policy,
        )
        t_prov = creg.resolve_threshold_artifact(
            threshold_artifact_id,
            expected_category=cat,
            expected_model_id=pc_handle.model_id,
            expected_protocol=protocol,
            expected_model_sha256=pc_handle.checkpoint_sha256,
            expected_preprocessing_config_id=preprocessing_config_id,
        )
        threshold = float(t_prov["threshold"])
        calibration_id = t_prov["artifact_id"]
    else:
        resolved_yolo_id = yolo_model_id or "models__checkpoints__best_masks_v1.pt"
        resolved_pc_id = patchcore_model_id or creg.find_legacy_patchcore_model_id(cat)
        yolo_handle = creg.load_model_on_demand(
            resolved_yolo_id,
            expected_model_family="yolo",
            expected_category="mvtec_73",
            expected_class_mapping_hash=info["hash"],
            expected_num_classes=info["num_classes"],
            device_policy=device_policy,
        )
        pc_handle = creg.load_model_on_demand(
            resolved_pc_id,
            expected_model_family="patchcore",
            expected_category=cat,
            device_policy=device_policy,
        )
        threshold, t_meta = creg.get_legacy_threshold(cat)
        calibration_id = t_meta["artifact_id"]

    transform = build_patchcore_transform(preprocessing_config_id)
    return {
        "registry": creg,
        "yolo_handle": yolo_handle,
        "patchcore_handle": pc_handle,
        "threshold": threshold,
        "calibration_artifact_id": calibration_id,
        "transform": transform,
        "preprocessing_configuration_id": preprocessing_config_id,
        "runtime_mode": eff_mode.value,
    }


def run_patchcore_on_frame(frame_bgr, torch_model, threshold: float, transform, device):
    """Run PatchCore on a single BGR frame using canonical transform & strict finite classification."""
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    tensor = transform(pil_img).unsqueeze(0).to(device)

    original_pp = getattr(torch_model, "pre_processor", None)
    torch_model.pre_processor = None
    try:
        with torch.no_grad():
            output = torch_model(tensor)
    finally:
        torch_model.pre_processor = original_pp

    score = validate_finite_number(float(output.pred_score[0]), name="live_patchcore_score")
    verdict = "ANOMALOUS" if classify_anomaly_score(score, threshold) == "Anomaly" else "NORMAL"

    anomaly_map_bgr = None
    if getattr(output, "anomaly_map", None) is not None:
        amap = output.anomaly_map[0, 0].cpu().numpy()
        amap_norm = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)
        heatmap = cv2.applyColorMap((amap_norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        img_resized = cv2.resize(frame_bgr, (256, 256))
        anomaly_map_bgr = cv2.addWeighted(img_resized, 0.5, heatmap, 0.5, 0)

    return score, verdict, anomaly_map_bgr


def draw_overlay(frame, detected, class_name, confidence, score, verdict, has_gradcam=False):
    h, w = frame.shape[:2]
    is_fail = verdict == "ANOMALOUS"
    status_text = "FAIL" if is_fail else "PASS"
    status_color = (0, 0, 255) if is_fail else (0, 220, 0)
    accent = (0, 180, 255)

    banner = frame.copy()
    cv2.rectangle(banner, (0, 0), (w, 70), (20, 20, 20), -1)
    frame = cv2.addWeighted(banner, 0.65, frame, 0.35, 0)

    pill_x = w - 140
    cv2.rectangle(frame, (pill_x, 8), (w - 10, 58), status_color, -1, cv2.LINE_AA)
    cv2.putText(frame, status_text, (pill_x + 18, 45), cv2.FONT_HERSHEY_DUPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)

    det_text = f"Class: {class_name}  Conf: {confidence:.2f}" if detected else "No detection — full image used"
    cv2.putText(frame, det_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, accent, 2, cv2.LINE_AA)
    cv2.putText(frame, f"Anomaly Score: {score:.3f}", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 2, cv2.LINE_AA)

    if has_gradcam:
        cv2.putText(frame, "GradCAM ON", (w - 140, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 255, 100), 1, cv2.LINE_AA)
    cv2.putText(frame, "Q=Quit  S=Snapshot", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1, cv2.LINE_AA)
    return frame


def main():
    parser = argparse.ArgumentParser(description="Industrial AI QC — Live Webcam Inspection")
    parser.add_argument("--category", type=str, required=True, help="MVTec product category.")
    parser.add_argument(
        "--mode",
        type=str,
        default=RuntimeMode.CLEAN_RESEARCH.value,
        choices=[RuntimeMode.CLEAN_RESEARCH.value, RuntimeMode.LEGACY_DEMO.value],
        help="Runtime governance mode (defaults to fail-closed CLEAN_RESEARCH).",
    )
    parser.add_argument("--protocol", type=str, default=None, help="Approved split protocol for CLEAN_RESEARCH.")
    parser.add_argument("--yolo-model-id", type=str, default=None, help="Canonical YOLO model_id.")
    parser.add_argument("--patchcore-model-id", type=str, default=None, help="Canonical PatchCore model_id.")
    parser.add_argument("--threshold-artifact-id", type=str, default=None, help="Registered clean threshold artifact_id.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Execution device policy.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--skip-frames", type=int, default=3, help="Run PatchCore every N frames")
    parser.add_argument("--gradcam", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    bundle = initialize_live_models(
        category=args.category,
        mode=args.mode,
        protocol=args.protocol,
        yolo_model_id=args.yolo_model_id,
        patchcore_model_id=args.patchcore_model_id,
        threshold_artifact_id=args.threshold_artifact_id,
        device_policy=args.device,
    )
    yolo_handle = bundle["yolo_handle"]
    pc_handle = bundle["patchcore_handle"]
    yolo_model = yolo_handle.model
    pc_model = pc_handle.model
    pc_threshold = bundle["threshold"]
    pc_transform = bundle["transform"]
    pc_device = torch.device(pc_handle.device)

    log.info(
        "Live bundle active | mode=%s | yolo=%s (%s) | patchcore=%s (%s)",
        bundle["runtime_mode"],
        yolo_handle.model_id,
        yolo_handle.checkpoint_sha256[:12],
        pc_handle.model_id,
        pc_handle.checkpoint_sha256[:12],
    )

    gradcam_engine = YOLOGradCAM(yolo_model)
    GRADCAM_OUT.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        log.error("Cannot open camera %d", args.camera)
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    frame_count = 0
    last_score = 0.0
    last_verdict = "NORMAL"
    last_class = "object"
    last_conf = 0.0
    last_detected = False
    display_frame = None
    snapshot_count = 0
    fps_timer = time.time()
    fps_value = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue

            frame_count += 1
            show_gradcam_overlay = False
            elapsed = time.time() - fps_timer
            if elapsed >= 1.0:
                fps_value = frame_count / elapsed
                frame_count = 0
                fps_timer = time.time()

            yolo_results = yolo_model(frame, verbose=False)
            detected = False
            confidence = 0.0
            class_name = "object"
            x1, y1, x2, y2 = 0, 0, frame.shape[1], frame.shape[0]

            if len(yolo_results) > 0 and len(yolo_results[0].boxes) > 0:
                boxes = yolo_results[0].boxes
                best_idx = torch.argmax(boxes.conf).item()
                best_box = boxes[best_idx]
                confidence = float(best_box.conf.item())
                x1, y1, x2, y2 = map(int, best_box.xyxy[0].tolist())
                detected = True
                cls_id = int(best_box.cls.item())
                names = yolo_model.names
                class_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)

            last_detected = detected
            last_conf = confidence
            last_class = class_name

            if frame_count % args.skip_frames == 0 or display_frame is None:
                roi = frame[y1:y2, x1:x2] if detected else frame.copy()
                if roi.size > 0:
                    last_score, last_verdict, _ = run_patchcore_on_frame(
                        roi, pc_model, pc_threshold, pc_transform, pc_device
                    )

            work_frame = frame.copy()
            if detected and args.gradcam and frame_count % args.skip_frames == 0:
                try:
                    cam = gradcam_engine.generate(frame)
                    if cam is not None:
                        work_frame = overlay_heatmap(frame, cam)
                        show_gradcam_overlay = True
                except Exception as exc:
                    log.debug("GradCAM error: %s", exc)

            if detected:
                box_color = (0, 0, 220) if last_verdict == "ANOMALOUS" else (0, 220, 0)
                cv2.rectangle(work_frame, (x1, y1), (x2, y2), box_color, 2)

            display_frame = draw_overlay(
                work_frame, last_detected, last_class, last_conf,
                last_score, last_verdict, has_gradcam=show_gradcam_overlay,
            )
            cv2.putText(
                display_frame,
                f"FPS: {fps_value:.1f}",
                (display_frame.shape[1] - 130, display_frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (100, 100, 100),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow("Industrial AI QC — Live Inspection (Q=Quit)", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("s"), ord("S")):
                snapshot_count += 1
                snap_path = GRADCAM_OUT / f"snapshot_{snapshot_count:04d}.png"
                cv2.imwrite(str(snap_path), display_frame)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        bundle["registry"].clear_cache()


if __name__ == "__main__":
    main()
