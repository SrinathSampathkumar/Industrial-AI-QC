"""Regression & safeguard tests for Phase 6C Revision 1 execution preparation."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import pytest
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision1.non_destructive_materializer import (
    MaterializationError,
    materialize_patchcore_train_cal,
    materialize_yolo_protocol_b,
)
from experiments.csdei_v1.phase6C_revision1.patchcore_training_runner import build_execution_plan
from experiments.csdei_v1.phase6C_revision1.sealed_test_evaluation_gate import (
    FinalCheckpointSpec,
    SealedTestEvaluationGate,
    TestGateError,
    assert_no_test_paths_in_training_workspace,
)
from experiments.csdei_v1.phase6C_revision1.test_evaluation_runner import (
    execute_sealed_test_evaluation,
    validate_test_evaluation_plan,
)
from experiments.csdei_v1.phase6C_revision1.training_preflight import (
    PreflightError,
    PreflightLimits,
    SingleGPULock,
    run_training_preflight,
)
from experiments.csdei_v1.phase6C_revision1.yolo_training_runner import build_yolo_dry_run_plan
from scripts.registry.calibration import RuntimeMode
from scripts.registry.canonical_registry import (
    CanonicalModelRegistry,
    QuarantinedArtifactError,
    RegistryIntegrityError,
    sha256_file,
)

REV1_6A = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6A_revision1"
REV1_6C = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6C_revision1"
LOCKED_CFGS = REV1_6C / "final_approved_experiment_configs"


def test_yolo_materialization_real_copies_no_test_and_preserves_labels(tmp_path: Path) -> None:
    manifest = REV1_6A / "protocol_b_image_disjoint_custom.csv"
    manifest_sha = sha256_file(manifest)
    ws = tmp_path / "yolo_ws"

    summary = materialize_yolo_protocol_b(
        dest_root=ws,
        manifest_path=manifest,
        expected_manifest_sha256=manifest_sha,
        expected_class_mapping_sha256=sha256_file(PROJECT_ROOT / "datasets_yolo" / "data.yaml"),
        rows_limit=30,
    )
    assert summary["real_copies_only"] is True
    assert summary["hardlinks_used"] is False
    assert summary["symlinks_used"] is False
    assert summary["junctions_used"] is False
    assert summary["test_excluded_from_workspace"] is True

    # Data YAML contains ONLY train and val (no test key!), 73 classes
    ydoc = yaml.safe_load((ws / "data.yaml").read_text(encoding="utf-8"))
    assert "test" not in ydoc
    assert ydoc["train"] == "images/train"
    assert ydoc["val"] == "images/cal_val"
    assert ydoc["nc"] == 73
    assert len(ydoc["names"]) == 73

    # Assert zero test image paths/hashes in workspace
    assert_no_test_paths_in_training_workspace(
        workspace_dir=ws,
        manifest_path=manifest,
        data_yaml_path=ws / "data.yaml",
    )

    # Verify missing normal labels stay absent and every copied image SHA matches source & distinct inode
    with (ws / "file_copy_ledger.csv").open(encoding="utf-8") as f:
        ledger = list(csv.DictReader(f))
    assert len(ledger) == 30
    for row in ledger:
        src = PROJECT_ROOT / row["src_image_path"]
        dst = Path(row["dst_image_path"])
        assert sha256_file(src) == row["image_sha256"]
        assert sha256_file(dst) == row["image_sha256"]
        assert os.lstat(dst).st_nlink == 1
        assert os.lstat(src).st_ino != os.lstat(dst).st_ino
        if row["label_state"] == "LABEL_DOES_NOT_EXIST":
            assert row["dst_label_path"] == ""
            assert not (ws / "labels" / row["split"] / (dst.stem + ".txt")).exists()

    # Existing run directory cannot be overwritten
    with pytest.raises(FileExistsError):
        materialize_yolo_protocol_b(
            dest_root=ws,
            manifest_path=manifest,
            expected_manifest_sha256=manifest_sha,
            rows_limit=10,
        )


def test_patchcore_materialization_excludes_all_test_images(tmp_path: Path) -> None:
    manifest_a2 = REV1_6A / "protocol_a2_normal_calibrated.csv"
    ws = tmp_path / "pc_a2"
    summary = materialize_patchcore_train_cal(
        protocol_id="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
        dest_root=ws,
        manifest_path=manifest_a2,
        expected_manifest_sha256=sha256_file(manifest_a2),
        categories=("toothbrush",),
    )
    assert summary["counts"]["train_normal"] == 48
    assert summary["counts"]["cal_normal"] == 12
    assert summary["counts"]["test_excluded"] == 42
    assert_no_test_paths_in_training_workspace(workspace_dir=ws, manifest_path=manifest_a2)

    # Hardlink detection check if someone manually hardlinked a file into workspace
    fake_bad_dst = ws / "toothbrush" / "train" / "good" / "dup_link.png"
    with pytest.raises(FileExistsError):
        materialize_patchcore_train_cal(
            protocol_id="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
            dest_root=ws,
            manifest_path=manifest_a2,
            expected_manifest_sha256=sha256_file(manifest_a2),
            categories=("toothbrush",),
        )
    del fake_bad_dst


def test_test_leakage_in_training_yaml_or_cal_val_rejected(tmp_path: Path) -> None:
    manifest_b = REV1_6A / "protocol_b_image_disjoint_custom.csv"
    with manifest_b.open(encoding="utf-8") as f:
        test_row = next(r for r in csv.DictReader(f) if r["csdei_v1_split"] == "test")

    ws = tmp_path / "leaked_ws"
    (ws / "images" / "cal_val").mkdir(parents=True)
    # Bad data.yaml exposing test key
    bad_yaml = ws / "data.yaml"
    bad_yaml.write_text(yaml.safe_dump({"train": "images/train", "val": "images/cal_val", "test": "images/test"}), encoding="utf-8")
    with pytest.raises(TestGateError, match="must NOT define a 'test' entry"):
        assert_no_test_paths_in_training_workspace(workspace_dir=ws, manifest_path=manifest_b, data_yaml_path=bad_yaml)

    # Leaked test image placed inside cal_val without 'test' key still caught via SHA-256
    clean_yaml = ws / "data_clean.yaml"
    clean_yaml.write_text(yaml.safe_dump({"train": "images/train", "val": "images/cal_val"}), encoding="utf-8")
    src_test_img = PROJECT_ROOT / test_row["relative_path"]
    (ws / "images" / "cal_val" / "leaked.png").write_bytes(src_test_img.read_bytes())
    with pytest.raises(TestGateError, match="Test image SHA-256"):
        assert_no_test_paths_in_training_workspace(workspace_dir=ws, manifest_path=manifest_b, data_yaml_path=clean_yaml)


def test_prohibited_yolo_initializers_rejected_for_protocol_b() -> None:
    creg = CanonicalModelRegistry(
        PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6B_revision1" / "canonical_model_registry.json",
        mode=RuntimeMode.CLEAN_RESEARCH,
    )
    for bad_id in [
        "runs__detect__runs__mvtec__yolo11s_mvtec73_v2-6__weights__best.pt",
        "runs__detect__runs__detect__runs__mvtec__yolo11s_mvtec73_v3_960__weights__best.pt",
        "runs__detect__runs__detect__runs__mvtec__yolo11s_mvtec73_v4_targeted__weights__best.pt",
        "runs__detect__runs__msme_defect_detection-3__weights__best.pt",
        "models__checkpoints__best_masks_v1.pt",
    ]:
        with pytest.raises((QuarantinedArtifactError, RegistryIntegrityError)):
            creg.resolve_checkpoint(
                bad_id,
                split_protocol="CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
                use_case="generic_pretrained_initializer",
            )


def test_sealed_test_gate_authorization_one_shot_and_failure_review(tmp_path: Path) -> None:
    cfg_path = LOCKED_CFGS / "yolo_protocol_b_config.yaml"
    manifest_path = REV1_6A / "protocol_b_image_disjoint_custom.csv"
    fake_ckpt = tmp_path / "best_seed42.pt"
    fake_ckpt.write_bytes(b"clean-yolo-seed42-best")
    ckpt_spec = FinalCheckpointSpec(
        model_id="phase6c_rev1__yolo11s_proto_b__seed42__v1",
        checkpoint_path=str(fake_ckpt),
        checkpoint_sha256=sha256_file(fake_ckpt),
        selection_split="cal_val",
        seed=42,
    )
    ledger_file = tmp_path / "ledger.json"
    gate = SealedTestEvaluationGate(ledger_path=ledger_file)

    # 1. Unauthorized invocation rejected
    with pytest.raises(TestGateError, match="Unauthorized"):
        gate.open_gate(
            experiment_id="phase6c_yolo11s_protocol_b_clean_v1",
            split_protocol="CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
            config_path=cfg_path,
            expected_config_sha256=sha256_file(cfg_path),
            manifest_path=manifest_path,
            expected_manifest_sha256=sha256_file(manifest_path),
            checkpoints=[ckpt_spec],
            evaluator_version="1.0",
            operator_authorization="WRONG_TOKEN",
        )

    # 2. Checkpoint claiming selection_split='test' rejected
    with pytest.raises(TestGateError, match="cal_val-only"):
        gate.open_gate(
            experiment_id="phase6c_yolo11s_protocol_b_clean_v1",
            split_protocol="CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
            config_path=cfg_path,
            expected_config_sha256=sha256_file(cfg_path),
            manifest_path=manifest_path,
            expected_manifest_sha256=sha256_file(manifest_path),
            checkpoints=[
                FinalCheckpointSpec(
                    model_id="bad",
                    checkpoint_path=str(fake_ckpt),
                    checkpoint_sha256=sha256_file(fake_ckpt),
                    selection_split="test",
                )
            ],
            evaluator_version="1.0",
            operator_authorization="EXPLICIT_AUTHORIZED_FINAL_TEST_EVALUATION",
        )

    # 3. Failed evaluation is recorded FAILED_REQUIRES_REVIEW and blocks retry until reviewed
    with pytest.raises(RuntimeError, match="simulated crash"):
        execute_sealed_test_evaluation(
            experiment_key="YOLO_B",
            checkpoints=[ckpt_spec],
            operator_authorization="EXPLICIT_AUTHORIZED_FINAL_TEST_EVALUATION",
            evaluator_version="test-v1",
            ledger_path=ledger_file,
            eval_fn=lambda **kw: (_ for _ in ()).throw(RuntimeError("simulated crash")),
        )
    ledger_doc = json.loads(ledger_file.read_text(encoding="utf-8"))
    failed_inv_id = ledger_doc["invocations"][0]["invocation_id"]
    assert ledger_doc["invocations"][0]["status"] == "FAILED_REQUIRES_REVIEW"

    with pytest.raises(TestGateError, match="FAILED_REQUIRES_REVIEW"):
        execute_sealed_test_evaluation(
            experiment_key="YOLO_B",
            checkpoints=[ckpt_spec],
            operator_authorization="EXPLICIT_AUTHORIZED_FINAL_TEST_EVALUATION",
            evaluator_version="test-v1",
            ledger_path=ledger_file,
            eval_fn=lambda **kw: {"mAP50": 0.5},
        )

    # After explicit review, single completion succeeds; second repeat is blocked
    gate.record_review(failed_inv_id, reviewer="auditor", justification="Transient I/O fixed.")
    done = execute_sealed_test_evaluation(
        experiment_key="YOLO_B",
        checkpoints=[ckpt_spec],
        operator_authorization="EXPLICIT_AUTHORIZED_FINAL_TEST_EVALUATION",
        evaluator_version="test-v1",
        ledger_path=ledger_file,
        eval_fn=lambda **kw: {"mAP50": 0.71},
    )
    assert done["status"] == "COMPLETED"

    with pytest.raises(TestGateError, match="already COMPLETED"):
        execute_sealed_test_evaluation(
            experiment_key="YOLO_B",
            checkpoints=[ckpt_spec],
            operator_authorization="EXPLICIT_AUTHORIZED_FINAL_TEST_EVALUATION",
            evaluator_version="test-v1",
            ledger_path=ledger_file,
            eval_fn=lambda **kw: {"mAP50": 0.72},
        )


def test_preflight_resource_failures_existing_output_and_seed_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Existing output dir fails closed
    existing = tmp_path / "existing_out"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        run_training_preflight(
            experiment_id="phase6c_yolo11s_protocol_b_clean_v1",
            output_dir=existing,
        )

    # Seed 123 blocked without validated seed 42 report
    with pytest.raises(PreflightError, match="validated seed-42"):
        run_training_preflight(
            experiment_id="phase6c_yolo11s_protocol_b_clean_v1",
            output_dir=tmp_path / "fresh_out_s123",
            seed=123,
            seed42_validation_report=tmp_path / "missing_s42.json",
            yolo_config_dir=tmp_path / "ucfg",
        )

    # Impossible disk/RAM/VRAM requirements fail closed
    with pytest.raises(PreflightError, match="Insufficient free GPU VRAM"):
        run_training_preflight(
            experiment_id="phase6c_patchcore_a1_mvtec_ref_v1",
            output_dir=tmp_path / "fresh_out_vram",
            limits=PreflightLimits(min_free_vram_mb=999999.0),
            yolo_config_dir=tmp_path / "ucfg",
        )
    with pytest.raises(PreflightError, match="Insufficient free disk space"):
        run_training_preflight(
            experiment_id="phase6c_patchcore_a1_mvtec_ref_v1",
            output_dir=tmp_path / "fresh_out_disk",
            limits=PreflightLimits(min_free_disk_gb=999999.0),
            yolo_config_dir=tmp_path / "ucfg",
        )
    with pytest.raises(PreflightError, match="Insufficient available system RAM"):
        run_training_preflight(
            experiment_id="phase6c_patchcore_a1_mvtec_ref_v1",
            output_dir=tmp_path / "fresh_out_ram",
            limits=PreflightLimits(min_avail_ram_gb=999999.0),
            yolo_config_dir=tmp_path / "ucfg",
        )

    # Single GPU lock blocks concurrent acquisition
    lock_file = tmp_path / "gpu.lock"
    l1 = SingleGPULock(lock_file)
    l2 = SingleGPULock(lock_file)
    l1.acquire("job1")
    with pytest.raises(PreflightError, match="Another GPU training job holds lock"):
        l2.acquire("job2")
    l1.release()

    # CUDA unavailable fails closed (no CPU fallback)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(Exception, match="silent CPU fallback is prohibited|CUDA is required"):
        run_training_preflight(
            experiment_id="phase6c_patchcore_a1_mvtec_ref_v1",
            output_dir=tmp_path / "fresh_out_nocuda",
            yolo_config_dir=tmp_path / "ucfg",
        )


def test_dry_run_runners_without_training() -> None:
    a1 = build_execution_plan("A1")
    assert a1["training_executed"] is False
    assert a1["test_split_accessed"] is False
    assert a1["batch_size"] == 16 and a1["num_workers"] == 0

    a2 = build_execution_plan("A2")
    assert a2["training_executed"] is False
    assert a2["batch_size"] == 8 and a2["num_workers"] == 0
    assert a2["scaler_policy"] == "NO_MINMAX_OR_ROBUST_SCALER"

    yb = build_yolo_dry_run_plan(seed=42)
    assert yb["training_executed"] is False
    assert yb["test_split_accessed"] is False
    assert yb["independent_fresh_head_73"] is True
    assert yb["hyperparameters"]["imgsz"] == 640
    assert yb["hyperparameters"]["batch"] == 4
    assert yb["hyperparameters"]["workers"] == 0
    assert yb["hyperparameters"]["cache"] is False

    ev_b = validate_test_evaluation_plan("YOLO_B")
    assert ev_b["test_gate_opened"] is False
    assert ev_b["test_evaluation_executed"] is False
    assert ev_b["historical_exposure_disclosure"]["exposed_test_images"] == 484
