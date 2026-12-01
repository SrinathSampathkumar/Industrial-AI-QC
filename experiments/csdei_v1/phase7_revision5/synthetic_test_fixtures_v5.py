"""Isolated synthetic fixtures for Phase 7 Revision 5 regression and integration tests.

Every fixture operates strictly inside pytest's ``tmp_path`` with generated
synthetic PNG images, synthetic labels, synthetic binary masks, offline
synthetic PatchCore/YOLO checkpoints, temporary registries, and temporary
tamper-evident test ledgers. Real dataset images, sealed test labels, and real
sealed test gates are never opened or touched.
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    ApprovedMaterializationSpec,
)
from experiments.csdei_v1.phase6C_revision3.append_run_registry import AppendOnlyRunRegistry
from experiments.csdei_v1.phase6C_revision3.checkpoint_selection_evidence import (
    create_and_register_selection_record,
)
from experiments.csdei_v1.phase6C_revision3.hardened_test_ledger import HardenedTestLedger
from experiments.csdei_v1.phase6C_revision3.immutable_baseline_registry import (
    PINNED_BASELINE_REGISTRY_SHA256,
)
from experiments.csdei_v1.phase6C_revision4.patchcore_a2_runner_v4 import (
    calibrate_category_conformal_a2,
)

NUM_YOLO_CLASSES = 73
PROJECT_ROOT = Path(__file__).resolve().parents[3]
BASELINE_REG_PATH = (
    PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6B_revision1" / "canonical_model_registry.json"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_synthetic_png(path: Path, *, size: tuple[int, int] = (256, 256), anomalous: bool = False, seed_val: int = 0) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed_val)
    arr = rng.integers(90, 140, size=(size[1], size[0], 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    if anomalous:
        draw = ImageDraw.Draw(img)
        cx, cy = size[0] // 2, size[1] // 2
        r = max(8, min(size) // 8)
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=(245, 30, 30))
    img.save(path, format="PNG")
    return sha256_file(path)


def write_synthetic_mask_png(path: Path, *, size: tuple[int, int] = (256, 256)) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask = Image.new("L", size, color=0)
    draw = ImageDraw.Draw(mask)
    cx, cy = size[0] // 2, size[1] // 2
    r = max(8, min(size) // 8)
    draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=255)
    mask.save(path, format="PNG")
    return sha256_file(path)


def create_synthetic_yolo11_checkpoint(
    ckpt_path: Path,
    *,
    num_classes: int = NUM_YOLO_CLASSES,
    seed: int = 42,
    yolo_config_dir: Path,
) -> str:
    os.environ["YOLO_CONFIG_DIR"] = str(yolo_config_dir)
    yolo_config_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics.nn.tasks import DetectionModel

    torch.manual_seed(int(seed))
    model = DetectionModel(cfg="yolo11n.yaml", nc=int(num_classes), verbose=False)
    model.float()
    model.eval()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_payload = {
        "epoch": -1,
        "best_fitness": None,
        "model": model,
        "ema": None,
        "updates": None,
        "optimizer": None,
        "train_args": {
            "task": "detect",
            "model": "yolo11s.pt",
            "imgsz": 64,
            "single_cls": False,
        },
        "date": datetime.now(timezone.utc).isoformat(),
        "version": "8.4.84",
    }
    torch.save(ckpt_payload, ckpt_path)
    return sha256_file(ckpt_path)


def create_synthetic_patchcore_checkpoint(
    ckpt_path: Path,
    *,
    category: str,
    protocol: str,
    seed: int = 42,
) -> str:
    from anomalib.models.image.patchcore.torch_model import PatchcoreModel

    torch.manual_seed(int(seed))
    model = PatchcoreModel(
        backbone="resnet18",
        layers=["layer2", "layer3"],
        pre_trained=False,
        num_neighbors=3,
    )
    model.eval()
    # Extract deterministic embedding matrix with exact backbone feature dimension
    with torch.no_grad():
        dummy_batch = torch.rand(2, 3, 224, 224)
        model.train()
        _ = model(dummy_batch)
        # In PatchcoreModel, train forward populates feature embeddings or we embed directly
        emb = model.generate_embedding(model.feature_extractor(dummy_batch))
        emb_flat = model.reshape_embedding(emb)
        # Subsample to deterministic small coreset memory bank
        memory_bank = emb_flat[:24].detach().cpu().contiguous()

    model.memory_bank = memory_bank
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": model.state_dict(),
        "memory_bank": memory_bank,
        "backbone": "resnet18",
        "layers": ["layer2", "layer3"],
        "num_neighbors": 3,
        "coreset_sampling_ratio": 0.1,
        "category": category,
        "preprocessing_configuration": "patchcore_mvtec_256_rgb_v1",
        "protocol": protocol,
    }
    torch.save(payload, ckpt_path)
    return sha256_file(ckpt_path)


def make_synthetic_ledger(root: Path) -> HardenedTestLedger:
    return HardenedTestLedger(
        ledger_path=root / "sealed_test_gate" / "test_eval_ledger.jsonl",
        anchor_path=root / "sealed_test_gate" / "test_eval_anchor.json",
        key_path=root / "sealed_test_gate" / "test_eval_hmac.key",
        incident_path=root / "sealed_test_gate" / "SECURITY_INCIDENT.json",
        locks_dir=root / "locks",
    )


def build_synthetic_yolo_project(
    root: Path,
    *,
    seeds: tuple[int, ...] = (42, 123),
    create_real_checkpoints: bool = True,
    corrupt_missing_anomalous_label: bool = False,
) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    names = [f"cls_{i:02d}" for i in range(NUM_YOLO_CLASSES)]
    cls_map_rel = "experiments/csdei_v1/phase7_synth/yolo_73_class_mapping.yaml"
    cls_map_p = root / cls_map_rel
    cls_map_p.parent.mkdir(parents=True, exist_ok=True)
    cls_map_p.write_text(
        yaml.safe_dump({"nc": NUM_YOLO_CLASSES, "names": names}, sort_keys=False),
        encoding="utf-8",
    )
    cls_map_sha = sha256_file(cls_map_p)

    src_base = root / "data" / "mvtec_yolo_src"
    manifest_rows: list[dict[str, str]] = []
    audit_rows: list[dict[str, str]] = []

    def _add_yolo_row(
        *,
        rel_img: str,
        rel_lbl: str | None,
        lbl_content: str | None,
        split_name: str,
        category: str,
        defect_class: str,
        eligible_final: bool,
        seed_val: int,
        label_file_state: str,
    ) -> str:
        img_p = root / rel_img
        img_sha = write_synthetic_png(
            img_p,
            size=(64, 64),
            anomalous=(defect_class != "good"),
            seed_val=seed_val,
        )
        if rel_lbl is not None and lbl_content is not None:
            lbl_p = root / rel_lbl
            lbl_p.parent.mkdir(parents=True, exist_ok=True)
            lbl_p.write_text(lbl_content, encoding="utf-8")

        manifest_rows.append({
            "protocol": "CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
            "source_image_id": f"src_{split_name}_{category}_{defect_class}_{seed_val}",
            "relative_path": rel_img,
            "sha256": img_sha,
            "category": category,
            "defect_class": defect_class,
            "csdei_v1_split": split_name,
            "eligible_patchcore_normal_train": "False",
            "eligible_patchcore_cal_val": "False",
            "eligible_yolo_train": "True" if split_name == "train" else "False",
            "eligible_yolo_val": "True" if split_name == "cal_val" else "False",
            "eligible_final_eval": "True" if eligible_final else "False",
            "provenance_status": "VERIFIED",
        })
        audit_rows.append({
            "relative_path": rel_img,
            "category": category,
            "defect_class": defect_class,
            "is_normal_good": "True" if defect_class == "good" else "False",
            "original_mvtec_split": "test" if eligible_final else "train",
            "label_source_checked": rel_lbl or "",
            "label_file_state": label_file_state,
            "box_count": str(len([ln for ln in (lbl_content or "").splitlines() if ln.strip()])),
            "bbox_valid_within_tol": "True",
            "bbox_float_tolerance": "1e-6",
            "semantic_role": "background" if defect_class == "good" else "defect",
            "yolo_training_ready": "True",
            "ultralytics_version": "8.4.84",
            "issue_note": "",
        })
        return img_sha

    # 2 train + 2 cal_val rows
    _add_yolo_row(
        rel_img="data/mvtec_yolo_src/train/bottle/broken_large/img_000.png",
        rel_lbl="data/mvtec_yolo_src/train/bottle/broken_large/img_000.txt",
        lbl_content="0 0.5 0.5 0.3 0.3\n",
        split_name="train",
        category="bottle",
        defect_class="broken_large",
        eligible_final=False,
        seed_val=10,
        label_file_state="LABEL_EXISTS_NON_EMPTY",
    )
    _add_yolo_row(
        rel_img="data/mvtec_yolo_src/train/bottle/good/img_001.png",
        rel_lbl="data/mvtec_yolo_src/train/bottle/good/img_001.txt",
        lbl_content="",
        split_name="train",
        category="bottle",
        defect_class="good",
        eligible_final=False,
        seed_val=11,
        label_file_state="LABEL_EXISTS_EMPTY",
    )
    _add_yolo_row(
        rel_img="data/mvtec_yolo_src/cal_val/bottle/broken_large/img_002.png",
        rel_lbl="data/mvtec_yolo_src/cal_val/bottle/broken_large/img_002.txt",
        lbl_content="0 0.5 0.5 0.3 0.3\n",
        split_name="cal_val",
        category="bottle",
        defect_class="broken_large",
        eligible_final=False,
        seed_val=12,
        label_file_state="LABEL_EXISTS_NON_EMPTY",
    )
    _add_yolo_row(
        rel_img="data/mvtec_yolo_src/cal_val/bottle/good/img_003.png",
        rel_lbl="data/mvtec_yolo_src/cal_val/bottle/good/img_003.txt",
        lbl_content="",
        split_name="cal_val",
        category="bottle",
        defect_class="good",
        eligible_final=False,
        seed_val=13,
        label_file_state="LABEL_EXISTS_EMPTY",
    )

    # 6 test rows: 3 anomalous + 2 normal empty txt + 1 normal label does not exist
    test_specs = [
        ("bottle", "broken_large", "0 0.5 0.5 0.25 0.25\n", "LABEL_EXISTS_NON_EMPTY", 101),
        ("cable", "bent_wire", "5 0.5 0.5 0.25 0.25\n", "LABEL_EXISTS_NON_EMPTY", 102),
        ("toothbrush", "defective", "72 0.5 0.5 0.25 0.25\n", "LABEL_EXISTS_NON_EMPTY", 103),
        ("bottle", "good", "", "LABEL_EXISTS_EMPTY", 104),
        ("cable", "good", "", "LABEL_EXISTS_EMPTY", 105),
        ("toothbrush", "good", None, "LABEL_DOES_NOT_EXIST", 106),
    ]
    for idx, (cat, def_cls, lbl_txt, lstate, sv) in enumerate(test_specs):
        rel_i = f"data/mvtec_yolo_src/test/{cat}/{def_cls}/t_{idx:03d}.png"
        if corrupt_missing_anomalous_label and idx == 0:
            rel_l = f"data/mvtec_yolo_src/test/{cat}/{def_cls}/missing_{idx:03d}.txt"
            actual_txt = None
            lstate_eff = "LABEL_DOES_NOT_EXIST"
        else:
            rel_l = f"data/mvtec_yolo_src/test/{cat}/{def_cls}/t_{idx:03d}.txt"
            actual_txt = lbl_txt
            lstate_eff = lstate
        _add_yolo_row(
            rel_img=rel_i,
            rel_lbl=rel_l,
            lbl_content=actual_txt,
            split_name="test",
            category=cat,
            defect_class=def_cls,
            eligible_final=True,
            seed_val=sv,
            label_file_state=lstate_eff,
        )

    audit_rel = "experiments/csdei_v1/phase6A_revision1/yolo_label_semantics_audit.csv"
    audit_p = root / audit_rel
    audit_p.parent.mkdir(parents=True, exist_ok=True)
    with audit_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)

    manifest_rel = "protocol_b_synth.csv"
    manifest_p = root / manifest_rel
    with manifest_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)
    manifest_sha = sha256_file(manifest_p)

    cfg_rel = "yolo_protocol_b_config.yaml"
    cfg_p = root / cfg_rel
    cfg_p.write_text(
        yaml.safe_dump({"experiment_id": "synth_yolo_b", "num_classes": NUM_YOLO_CLASSES}),
        encoding="utf-8",
    )
    cfg_sha = sha256_file(cfg_p)

    spec = ApprovedMaterializationSpec(
        allowlist_key="YOLO_PROTOCOL_B",
        experiment_id="synth_yolo_b",
        protocol="CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
        config_relpath=cfg_rel,
        expected_config_sha256=cfg_sha,
        manifest_relpath=manifest_rel,
        expected_manifest_sha256=manifest_sha,
        default_dest_relpath="ws_yolo_b",
        expected_train_images=2,
        expected_cal_images=2,
        expected_test_excluded=6,
        expected_class_mapping_relpath=cls_map_rel,
        expected_class_mapping_sha256=cls_map_sha,
        expected_num_classes=NUM_YOLO_CLASSES,
    )

    yolo_cfg_dir = root / "yolo_cfg"
    selection_entries: list[tuple[Path, AppendOnlyRunRegistry]] = []
    frozen_models: list[dict[str, Any]] = []
    run_registries: dict[int, AppendOnlyRunRegistry] = {}

    for seed in seeds:
        ckpt_rel = f"checkpoints/yolo_seed{seed}/weights/best.pt"
        ckpt_p = root / ckpt_rel
        if create_real_checkpoints:
            ckpt_sha = create_synthetic_yolo11_checkpoint(
                ckpt_p, num_classes=NUM_YOLO_CLASSES, seed=seed, yolo_config_dir=yolo_cfg_dir
            )
        else:
            ckpt_p.parent.mkdir(parents=True, exist_ok=True)
            ckpt_p.write_bytes(f"SYNTH_YOLO_SEED_{seed}".encode("utf-8"))
            ckpt_sha = sha256_file(ckpt_p)

        reg = AppendOnlyRunRegistry(
            registry_path=root / "registries" / f"yolo_seed{seed}_reg.json",
            experiment_id="synth_yolo_b",
            split_protocol=spec.protocol,
            parent_baseline_registry_hash=PINNED_BASELINE_REGISTRY_SHA256,
            experiment_config_hash=cfg_sha,
            project_root=root,
        )
        model_id = f"synth_yolo_seed{seed}"
        cal_art = root / f"cal_summary_seed{seed}.json"
        cal_art.write_text('{"metrics/mAP50(B)": 0.5}', encoding="utf-8")

        reg.register_entries(
            models=[
                {
                    "model_id": model_id,
                    "model_family": "yolo",
                    "architecture": "YOLO11s",
                    "model_version": "rev5_synth",
                    "checkpoint_path": ckpt_rel,
                    "checkpoint_sha256": ckpt_sha,
                    "category": "mvtec_73",
                    "dataset_id": "synth",
                    "dataset_manifest_hash": manifest_sha,
                    "split_protocol": spec.protocol,
                    "training_split": "train",
                    "calibration_split": "cal_val",
                    "evaluation_split": "test",
                    "training_seed": seed,
                    "input_resolution": "640x640",
                    "preprocessing_configuration": "yolo_default_letterbox_640",
                    "class_mapping_hash": cls_map_sha,
                    "scaler_reference": None,
                    "threshold_reference": None,
                    "calibration_method": None,
                    "training_provenance": {"seed": seed},
                    "artifact_eligibility": "CLEAN_TRAINED_CHECKPOINT",
                    "creation_timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                    "software_versions": {"python": "3.12.0"},
                }
            ]
        )
        sel_p = root / f"sel_seed{seed}.json"
        sel_rec = create_and_register_selection_record(
            run_registry=reg,
            allowlist_key="YOLO_PROTOCOL_B",
            model_id=model_id,
            selection_metric="cal_val/metrics/mAP50-95(B)",
            selection_value=0.5,
            best_epoch=1,
            cal_val_result_artifact_path=cal_art,
            selection_record_path=sel_p,
            cal_val_status="COMPLETED_CAL_VAL",
            spec_override=spec,
            baseline_registry_path=BASELINE_REG_PATH,
            project_root=root,
        )
        selection_entries.append((sel_p, reg))
        run_registries[seed] = reg
        frozen_models.append({
            "seed": seed,
            "model_id": model_id,
            "frozen_checkpoint_role": "best_pt_selected_on_cal_val_ONLY",
            "best_checkpoint_path": ckpt_rel,
            "best_checkpoint_sha256": ckpt_sha,
            "best_epoch": 1,
            "verified_num_classes": NUM_YOLO_CLASSES,
            "selection_record_id": sel_rec["record_id"],
            "selection_record_path": sel_p.relative_to(root).as_posix(),
            "selection_record_internal_sha256": sel_rec["record_sha256"],
            "selection_record_file_sha256": sha256_file(sel_p),
            "run_registry_path": reg.registry_path.relative_to(root).as_posix(),
            "run_registry_sha256": sha256_file(reg.registry_path),
        })

    return {
        "root": root,
        "spec": spec,
        "audit_csv_relpath": audit_rel,
        "selection_entries": selection_entries,
        "run_registries": run_registries,
        "primary_registry": selection_entries[0][1],
        "frozen_models": frozen_models,
        "locked_evaluation_settings": {
            "eval_imgsz": 64,
            "eval_conf": 0.001,
            "eval_iou": 0.6,
            "eval_rect": True,
            "eval_augment": False,
            "evaluate_each_seed_independently": True,
            "ensemble_authorized": False,
            "use_last_pt_prohibited": True,
        },
        "ledger": make_synthetic_ledger(root),
        "yolo_config_dir": yolo_cfg_dir,
        "expected_normal_test": 3,
        "expected_anomaly_test": 3,
    }


def build_synthetic_patchcore_project(
    root: Path,
    *,
    allowlist_key: str = "PATCHCORE_A2",
    categories: tuple[str, ...] = ("bottle", "cable", "toothbrush"),
    create_real_checkpoints: bool = True,
    missing_mask_category: str | None = None,
) -> dict[str, Any]:
    if allowlist_key not in {"PATCHCORE_A1", "PATCHCORE_A2"}:
        raise ValueError(f"Unsupported synthetic allowlist_key: {allowlist_key}")

    is_a2 = allowlist_key == "PATCHCORE_A2"
    protocol = (
        "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE"
        if is_a2
        else "PROTOCOL_A1_STANDARD_MVTEC_REFERENCE"
    )
    experiment_id = "synth_pc_a2" if is_a2 else "synth_pc_a1"
    root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    cal_entries_by_cat: dict[str, list[dict[str, Any]]] = {}
    defect_by_cat = {
        "bottle": "broken_large",
        "cable": "bent_wire",
        "toothbrush": "defective",
    }

    expected_train = 0
    expected_cal = 0
    expected_test = 0
    expected_normal_test = 0
    expected_anomaly_test = 0
    seed_counter = 1

    for cat in categories:
        defect_name = defect_by_cat.get(cat, "defect")
        # 2 normal train images
        for i in range(2):
            rel = f"synth_mvtec/{cat}/train/good/tr_{i:03d}.png"
            sh = write_synthetic_png(root / rel, size=(256, 256), anomalous=False, seed_val=seed_counter)
            seed_counter += 1
            expected_train += 1
            rows.append({
                "protocol": protocol,
                "source_image_id": f"{cat}_tr_{i}",
                "relative_path": rel,
                "sha256": sh,
                "category": cat,
                "defect_class": "good",
                "partition_role": "memory_bank_train",
                "eligible_patchcore_normal_train": "True",
                "eligible_patchcore_cal_val": "False",
                "eligible_final_eval": "False",
                "provenance_status": "VERIFIED",
            })

        # cal_val normal images for A2 only (toothbrush=12 -> uncalibratable; others=20 -> calibratable)
        if is_a2:
            n_cal = 12 if cat == "toothbrush" else 20
            cal_entries_by_cat[cat] = []
            for i in range(n_cal):
                rel = f"synth_mvtec/{cat}/cal_val/good/cal_{i:03d}.png"
                sh = write_synthetic_png(root / rel, size=(256, 256), anomalous=False, seed_val=seed_counter)
                seed_counter += 1
                expected_cal += 1
                iid = f"{cat}_cal_{i}"
                rows.append({
                    "protocol": protocol,
                    "source_image_id": iid,
                    "relative_path": rel,
                    "sha256": sh,
                    "category": cat,
                    "defect_class": "good",
                    "partition_role": "normal_only_cal_val",
                    "eligible_patchcore_normal_train": "False",
                    "eligible_patchcore_cal_val": "True",
                    "eligible_final_eval": "False",
                    "provenance_status": "VERIFIED",
                })
                cal_entries_by_cat[cat].append({
                    "image_id": iid,
                    "source_sha256": sh,
                    "score": 0.10 + 0.05 * i,
                })

        # 2 normal test + 2 anomalous test with real binary ground-truth masks
        for i in range(2):
            rel = f"synth_mvtec/{cat}/test/good/ng_{i:03d}.png"
            sh = write_synthetic_png(root / rel, size=(256, 256), anomalous=False, seed_val=seed_counter)
            seed_counter += 1
            expected_test += 1
            expected_normal_test += 1
            rows.append({
                "protocol": protocol,
                "source_image_id": f"{cat}_te_good_{i}",
                "relative_path": rel,
                "sha256": sh,
                "category": cat,
                "defect_class": "good",
                "partition_role": "official_test_untouched",
                "eligible_patchcore_normal_train": "False",
                "eligible_patchcore_cal_val": "False",
                "eligible_final_eval": "True",
                "provenance_status": "VERIFIED",
            })

        for i in range(2):
            rel = f"synth_mvtec/{cat}/test/{defect_name}/an_{i:03d}.png"
            sh = write_synthetic_png(root / rel, size=(256, 256), anomalous=True, seed_val=seed_counter)
            seed_counter += 1
            if missing_mask_category != cat:
                mask_rel = f"synth_mvtec/{cat}/ground_truth/{defect_name}/an_{i:03d}_mask.png"
                write_synthetic_mask_png(root / mask_rel, size=(256, 256))
            expected_test += 1
            expected_anomaly_test += 1
            rows.append({
                "protocol": protocol,
                "source_image_id": f"{cat}_te_anom_{i}",
                "relative_path": rel,
                "sha256": sh,
                "category": cat,
                "defect_class": defect_name,
                "partition_role": "official_test_untouched",
                "eligible_patchcore_normal_train": "False",
                "eligible_patchcore_cal_val": "False",
                "eligible_final_eval": "True",
                "provenance_status": "VERIFIED",
            })

    manifest_rel = f"protocol_{allowlist_key.lower()}_synth.csv"
    manifest_p = root / manifest_rel
    with manifest_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    manifest_sha = sha256_file(manifest_p)

    cfg_rel = f"{allowlist_key.lower()}_cfg.yaml"
    cfg_p = root / cfg_rel
    cfg_p.write_text(
        yaml.safe_dump({"experiment_id": experiment_id, "calibration": {"enabled": is_a2}}),
        encoding="utf-8",
    )
    cfg_sha = sha256_file(cfg_p)

    spec = ApprovedMaterializationSpec(
        allowlist_key=allowlist_key,
        experiment_id=experiment_id,
        protocol=protocol,
        config_relpath=cfg_rel,
        expected_config_sha256=cfg_sha,
        manifest_relpath=manifest_rel,
        expected_manifest_sha256=manifest_sha,
        default_dest_relpath=f"ws_{allowlist_key.lower()}",
        expected_train_images=expected_train,
        expected_cal_images=expected_cal,
        expected_test_excluded=expected_test,
    )

    run_reg = AppendOnlyRunRegistry(
        registry_path=root / "registries" / f"{allowlist_key.lower()}_run_reg.json",
        experiment_id=experiment_id,
        split_protocol=protocol,
        parent_baseline_registry_hash=PINNED_BASELINE_REGISTRY_SHA256,
        experiment_config_hash=cfg_sha,
        project_root=root,
    )

    selection_entries: list[tuple[Path, AppendOnlyRunRegistry]] = []
    freeze_models: list[dict[str, Any]] = []
    thresholds_count = 0

    for idx, cat in enumerate(categories):
        model_id = f"synth_{allowlist_key.lower()}_{cat}"
        ckpt_rel = f"checkpoints/{allowlist_key.lower()}/{cat}/model.pt"
        ckpt_p = root / ckpt_rel
        if create_real_checkpoints:
            ckpt_sha = create_synthetic_patchcore_checkpoint(
                ckpt_p, category=cat, protocol=protocol, seed=42 + idx
            )
        else:
            ckpt_p.parent.mkdir(parents=True, exist_ok=True)
            ckpt_p.write_bytes(f"SYNTH_PC_{cat}".encode("utf-8"))
            ckpt_sha = sha256_file(ckpt_p)

        run_reg.register_entries(
            models=[
                {
                    "model_id": model_id,
                    "model_family": "patchcore",
                    "architecture": "Patchcore",
                    "model_version": "rev5_synth",
                    "checkpoint_path": ckpt_rel,
                    "checkpoint_sha256": ckpt_sha,
                    "category": cat,
                    "dataset_id": "synth",
                    "dataset_manifest_hash": manifest_sha,
                    "split_protocol": protocol,
                    "training_split": "train",
                    "calibration_split": "cal_val" if is_a2 else None,
                    "evaluation_split": "test",
                    "training_seed": 42,
                    "input_resolution": "256x256_centercrop_224",
                    "preprocessing_configuration": "patchcore_mvtec_256_rgb_v1",
                    "class_mapping_hash": "0" * 64,
                    "scaler_reference": None,
                    "threshold_reference": None,
                    "calibration_method": (
                        "NORMAL_ONLY_ORDER_STATISTIC_CONFORMAL_QUANTILE" if is_a2 else None
                    ),
                    "training_provenance": {"seed": 42},
                    "artifact_eligibility": "CLEAN_TRAINED_CHECKPOINT",
                    "creation_timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                    "software_versions": {"python": "3.12.0"},
                }
            ]
        )

        sel_p = root / f"sel_{cat}.json"
        if is_a2:
            scores_p = root / f"scores_{cat}.json"
            thresh_p = root / "thresholds" / f"{cat}_threshold.json"
            cal_rec_p = root / "thresholds" / f"{cat}_cal_rec.json"
            cal_rec = calibrate_category_conformal_a2(
                run_registry=run_reg,
                spec_protocol=protocol,
                spec_experiment_id=experiment_id,
                spec_manifest_sha256=manifest_sha,
                baseline_sha256=PINNED_BASELINE_REGISTRY_SHA256,
                preprocessing_config_id="patchcore_mvtec_256_rgb_v1",
                category=cat,
                model_id=model_id,
                checkpoint_sha256=ckpt_sha,
                scored_cal_entries=cal_entries_by_cat[cat],
                scores_artifact_path=scores_p,
                threshold_file_path=thresh_p,
                calibration_record_path=cal_rec_p,
                project_root=root,
            )
            sel_rec = create_and_register_selection_record(
                run_registry=run_reg,
                allowlist_key="PATCHCORE_A2",
                model_id=model_id,
                selection_metric="cal_val/normal_only_conformal_alpha_0.05",
                selection_value=float(cal_rec.get("observed_cal_val_false_reject_rate") or 0.0),
                best_epoch=0,
                cal_val_result_artifact_path=scores_p,
                selection_record_path=sel_p,
                calibration_record_id=cal_rec["record_id"],
                calibration_record_sha256=cal_rec["record_sha256"],
                cal_val_status="COMPLETED_CAL_VAL",
                spec_override=spec,
                baseline_registry_path=BASELINE_REG_PATH,
                project_root=root,
            )
            thresh_artifact = None
            if cal_rec["status"] == "CALIBRATED_NORMAL_ONLY":
                thresholds_count += 1
                thresh_artifact = {
                    "artifact_id": cal_rec["threshold_artifact_id"],
                    "artifact_path": thresh_p.relative_to(root).as_posix(),
                    "artifact_sha256": sha256_file(thresh_p),
                    "status": "CALIBRATED_NORMAL_ONLY",
                    "threshold_value": float(cal_rec["threshold_value"]),
                    "alpha": 0.05,
                    "n_cal_normal": int(cal_rec["n_cal_normal"]),
                    "order_statistic_k": int(cal_rec["order_statistic_k"]),
                    "decision_rule": "score > threshold",
                    "observed_cal_val_false_reject_rate": cal_rec["observed_cal_val_false_reject_rate"],
                }
            freeze_models.append({
                "category": cat,
                "model_id": model_id,
                "checkpoint_path": ckpt_rel,
                "checkpoint_sha256": ckpt_sha,
                "selection_record_id": sel_rec["record_id"],
                "selection_record_path": sel_p.relative_to(root).as_posix(),
                "selection_record_internal_sha256": sel_rec["record_sha256"],
                "selection_record_file_sha256": sha256_file(sel_p),
                "calibration_record_id": cal_rec["record_id"],
                "calibration_record_sha256": cal_rec["record_sha256"],
                "calibration_status": cal_rec["status"],
                "operating_point_evaluation_policy": (
                    "APPROVED_NORMAL_ONLY_CONFORMAL_THRESHOLD"
                    if cal_rec["status"] == "CALIBRATED_NORMAL_ONLY"
                    else "BLOCKED_NOT_CALIBRATABLE_AT_TARGET_ALPHA"
                ),
                "cal_val_scores_path": scores_p.relative_to(root).as_posix(),
                "cal_val_scores_sha256": sha256_file(scores_p),
                "threshold_artifact": thresh_artifact,
            })
        else:
            ref_art = root / f"train_summary_{cat}.json"
            ref_art.write_text('{"mode": "THRESHOLD_FREE_ONLY"}', encoding="utf-8")
            sel_rec = create_and_register_selection_record(
                run_registry=run_reg,
                allowlist_key="PATCHCORE_A1",
                model_id=model_id,
                selection_metric="memory_bank/train_only_no_cal_val",
                selection_value=0.0,
                best_epoch=0,
                cal_val_result_artifact_path=ref_art,
                selection_record_path=sel_p,
                cal_val_status="NOT_APPLICABLE_A1_NO_CAL_VAL",
                spec_override=spec,
                baseline_registry_path=BASELINE_REG_PATH,
                project_root=root,
            )
            freeze_models.append({
                "category": cat,
                "model_id": model_id,
                "checkpoint_path": ckpt_rel,
                "checkpoint_sha256": ckpt_sha,
                "selection_record_id": sel_rec["record_id"],
                "selection_record_path": sel_p.relative_to(root).as_posix(),
                "selection_record_internal_sha256": sel_rec["record_sha256"],
                "selection_record_file_sha256": sha256_file(sel_p),
                "calibration_policy": "THRESHOLD_FREE_ONLY",
            })
        selection_entries.append((sel_p, run_reg))

    protocol_freeze_block = {
        "experiment_id": experiment_id,
        "split_protocol": protocol,
        "locked_config_path": cfg_rel,
        "locked_config_sha256": cfg_sha,
        "manifest_path": manifest_rel,
        "manifest_sha256": manifest_sha,
        "run_registry_path": run_reg.registry_path.relative_to(root).as_posix(),
        "run_registry_sha256": sha256_file(run_reg.registry_path),
        "evaluation_mode": (
            "THRESHOLD_FREE_PLUS_CONFORMAL_THRESHOLD" if is_a2 else "THRESHOLD_FREE_ONLY"
        ),
        "models_count": len(freeze_models),
        "thresholds_count": thresholds_count,
        "models": freeze_models,
    }

    return {
        "root": root,
        "spec": spec,
        "run_registry": run_reg,
        "selection_entries": selection_entries,
        "protocol_freeze_block": protocol_freeze_block,
        "ledger": make_synthetic_ledger(root),
        "expected_normal_test": expected_normal_test,
        "expected_anomaly_test": expected_anomaly_test,
    }
