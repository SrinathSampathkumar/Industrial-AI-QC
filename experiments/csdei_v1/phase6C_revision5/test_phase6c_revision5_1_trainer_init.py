"""Phase 6C Revision 5.1 — Ultralytics 8.4.84 DetectionTrainer Initialization Regression Tests.

Verifies `build_fresh_yolo11s_73_model_v5` with real `DetectionTrainer` construction
against a temporary synthetic 73-class data.yaml without starting training or accessing
any real/test dataset files, and confirms Revision 2 / 4 / 5 remain untouched.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault(
    "YOLO_CONFIG_DIR",
    str(PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6C_runs" / "_ultralytics_cfg"),
)
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import APPROVED_MATERIALIZATION_SPECS
from experiments.csdei_v1.phase6C_revision4.yolo_protocol_b_runner_v4 import YoloProtocolBRunnerError
from experiments.csdei_v1.phase6C_revision5.non_destructive_materializer_v5 import (
    EXPECTED_REV2_MATERIALIZER_SHA256,
    REV2_MATERIALIZER_RELPATH,
)
from experiments.csdei_v1.phase6C_revision5.yolo_protocol_b_runner_v5 import EXPECTED_REV4_RUNNER_SHA256
from experiments.csdei_v1.phase6C_revision5.yolo_protocol_b_runner_v5_1 import (
    EXPECTED_REV5_RUNNER_SHA256,
    REV5_RUNNER_RELPATH,
    build_fresh_yolo11s_73_model_v5,
    build_yolo_protocol_b_dry_run_v5_1,
    run_yolo_protocol_b_v5_1,
)
from scripts.registry.canonical_registry import sha256_file


def test_01_preserved_hashes_and_dry_run_v5_1() -> None:
    """Revision 2, 4, and 5 runners/materializers remain byte-identical."""
    assert sha256_file(PROJECT_ROOT / REV2_MATERIALIZER_RELPATH) == EXPECTED_REV2_MATERIALIZER_SHA256
    assert (
        sha256_file(PROJECT_ROOT / "experiments/csdei_v1/phase6C_revision4/yolo_protocol_b_runner_v4.py")
        == EXPECTED_REV4_RUNNER_SHA256
    )
    assert sha256_file(PROJECT_ROOT / REV5_RUNNER_RELPATH) == EXPECTED_REV5_RUNNER_SHA256

    dry = build_yolo_protocol_b_dry_run_v5_1(seed=42, project_root=PROJECT_ROOT)
    assert dry["runner"] == "phase6c_revision5_1.yolo_protocol_b_runner_v5_1"
    assert dry["model_builder"] == "build_fresh_yolo11s_73_model_v5"
    assert dry["training_executed"] is False
    assert dry["test_gate_opened"] is False

    dry_123 = build_yolo_protocol_b_dry_run_v5_1(seed=123, project_root=PROJECT_ROOT)
    assert dry_123["seed"] == 123 and dry_123["seed_replication_gate_required"] is True

    with pytest.raises(YoloProtocolBRunnerError, match="Unsupported seed=999"):
        run_yolo_protocol_b_v5_1(seed=999, execute=False, project_root=PROJECT_ROOT)


def test_02_rejects_non_coco_or_wrong_hash_initializer(tmp_path: Path) -> None:
    """Rejects any non-COCO or hash-mismatched checkpoint before constructing model."""
    spec = APPROVED_MATERIALIZATION_SPECS["YOLO_PROTOCOL_B"]
    names_73 = list(yaml.safe_load((PROJECT_ROOT / str(spec.expected_class_mapping_relpath)).read_text(encoding="utf-8"))["names"])
    fake_ckpt = tmp_path / "task_trained_best.pt"
    fake_ckpt.write_bytes(b"NOT_COCO_INITIALIZER")
    cfg = yaml.safe_load((PROJECT_ROOT / spec.config_relpath).read_text(encoding="utf-8"))

    with pytest.raises(YoloProtocolBRunnerError, match="SHA-256 mismatch"):
        build_fresh_yolo11s_73_model_v5(
            initializer_ckpt_path=fake_ckpt,
            expected_initializer_sha256=cfg["initialization"]["primary_initializer_sha256"],
            names_73=names_73,
            seed=42,
        )


def test_03_build_model_and_ultralytics_8484_detection_trainer_init() -> None:
    """Verify overrides lack 'nc', DetectionTrainer initializes, COCO weights transfer, and head stays nc=73."""
    from ultralytics.models.yolo.detect import DetectionTrainer

    spec = APPROVED_MATERIALIZATION_SPECS["YOLO_PROTOCOL_B"]
    cfg = yaml.safe_load((PROJECT_ROOT / spec.config_relpath).read_text(encoding="utf-8"))
    names_73 = list(yaml.safe_load((PROJECT_ROOT / str(spec.expected_class_mapping_relpath)).read_text(encoding="utf-8"))["names"])
    init_p = PROJECT_ROOT / "yolo11s.pt"
    expected_init_sha = cfg["initialization"]["primary_initializer_sha256"]

    model = build_fresh_yolo11s_73_model_v5(
        initializer_ckpt_path=init_p,
        expected_initializer_sha256=expected_init_sha,
        names_73=names_73,
        seed=42,
    )

    assert int(model.model.yaml["nc"]) == 73
    assert int(model.model.model[-1].nc) == 73
    assert len(model.names) == 73
    assert "nc" not in model.overrides
    assert model.overrides["model"] == "yolo11s.yaml"
    assert model.overrides["task"] == "detect"
    assert bool(model.ckpt) is True

    coco_ckpt = torch.load(str(init_p), map_location="cpu", weights_only=False)
    coco_sd = coco_ckpt["model"].float().state_dict()
    model_sd = model.model.state_dict()
    matched_keys = [k for k in coco_sd if k in model_sd and coco_sd[k].shape == model_sd[k].shape]
    unmatched_keys = sorted(set(model_sd.keys()) - set(matched_keys))
    assert len(matched_keys) == 493
    assert len(unmatched_keys) == 6
    assert all(torch.equal(model_sd[k].cpu(), coco_sd[k].cpu()) for k in matched_keys)

    # Synthetic tmp_path data.yaml (zero real images or test images accessed)
    tmp_dir = Path(tempfile.mkdtemp(prefix="rev5_1_trainer_init_"))
    try:
        (tmp_dir / "images" / "train").mkdir(parents=True)
        (tmp_dir / "images" / "cal_val").mkdir(parents=True)
        synth_data_yaml = tmp_dir / "data.yaml"
        synth_data_yaml.write_text(
            yaml.safe_dump(
                {
                    "path": str(tmp_dir),
                    "train": "images/train",
                    "val": "images/cal_val",
                    "nc": 73,
                    "names": names_73,
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        # Mirror exact overrides assembly inside ultralytics.engine.model.Model.train()
        args = {
            **model.overrides,
            "data": str(synth_data_yaml),
            "epochs": 120,
            "imgsz": 640,
            "batch": 4,
            "nbs": 64,
            "workers": 0,
            "cache": False,
            "amp": True,
            "multi_scale": False,
            "patience": 30,
            "close_mosaic": 20,
            "seed": 42,
            "device": 0,
            "project": str(tmp_dir / "proj"),
            "name": "init_check",
            "exist_ok": False,
            "mode": "train",
        }
        trainer = DetectionTrainer(overrides=args, _callbacks=model.callbacks)
        assert "nc" not in vars(trainer.args)
        assert trainer.data["nc"] == 73

        trainer.model = trainer.get_model(weights=model.model, cfg=model.model.yaml)
        t_sd = trainer.model.state_dict()
        assert int(trainer.model.model[-1].nc) == 73
        assert int(trainer.model.yaml["nc"]) == 73
        assert all(torch.equal(t_sd[k].cpu(), coco_sd[k].cpu()) for k in matched_keys)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_04_replication_gate_for_seeds_123_456() -> None:
    """Verify Seed 123/456 fail closed without HumanReplicationApproval and pass with valid approval."""
    from experiments.csdei_v1.phase6C_revision3.append_run_registry import AppendOnlyRunRegistry
    from experiments.csdei_v1.phase6C_revision3.immutable_baseline_registry import PINNED_BASELINE_REGISTRY_SHA256
    from experiments.csdei_v1.phase6C_revision3.seed_replication_gate import (
        SeedReplicationGateError,
        verify_seed42_for_replication,
    )
    from experiments.csdei_v1.phase6C_revision5.yolo_protocol_b_runner_v5_1 import (
        DEFAULT_REPLICATION_APPROVAL_PATH,
        load_human_replication_approval,
    )

    spec = APPROVED_MATERIALIZATION_SPECS["YOLO_PROTOCOL_B"]
    seed42_reg = AppendOnlyRunRegistry(
        registry_path=PROJECT_ROOT / "experiments/csdei_v1/phase6C_runs/run_registries/phase6c_yolo11s_protocol_b_clean_v1_seed42_run_registry.json",
        experiment_id=spec.experiment_id,
        split_protocol=spec.protocol,
        parent_baseline_registry_hash=PINNED_BASELINE_REGISTRY_SHA256,
        experiment_config_hash=spec.expected_config_sha256,
        project_root=PROJECT_ROOT,
    )
    seed42_sel_p = PROJECT_ROOT / "experiments/csdei_v1/phase6C_runs/yolo_protocol_b/yolo11s_proto_b_seed42/checkpoint_selection_record.json"

    for s in (123, 456):
        with pytest.raises(SeedReplicationGateError, match="HumanReplicationApproval"):
            verify_seed42_for_replication(
                target_seed=s,
                allowlist_key="YOLO_PROTOCOL_B",
                seed42_run_registry=seed42_reg,
                seed42_selection_record_path=seed42_sel_p,
                human_approval=None,
                project_root=PROJECT_ROOT,
            )

    approval = load_human_replication_approval(DEFAULT_REPLICATION_APPROVAL_PATH)
    for s in (123, 456):
        gate = verify_seed42_for_replication(
            target_seed=s,
            allowlist_key="YOLO_PROTOCOL_B",
            seed42_run_registry=seed42_reg,
            seed42_selection_record_path=seed42_sel_p,
            human_approval=approval,
            project_root=PROJECT_ROOT,
        )
        assert gate["status"] == "AUTHORIZED"
        assert gate["target_seed"] == s

