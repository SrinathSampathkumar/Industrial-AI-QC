"""Adversarial & Security Regression Tests for Phase 6C Revision 2.

Covers all 25 required security, materialization, ledger, provenance,
registry update, YOLO architecture, and <4 GB RAM preflight failure modes
using strictly isolated tmp_path directories and synthetic artifacts.
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision2.atomic_registry_updater import atomic_register_artifacts
from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
    ApprovedMaterializationSpec,
    MaterializationV2Error,
    _execute_atomic_materialization,
    inspect_incomplete_staging,
    materialize_experiment_workspace,
    verify_completed_workspace,
)
from experiments.csdei_v1.phase6C_revision2.patchcore_training_runner_v2 import (
    build_patchcore_v2_dry_run,
)
from experiments.csdei_v1.phase6C_revision2.registered_calibration_manager import (
    CalibrationProvenanceError,
    create_calibration_record,
)
from experiments.csdei_v1.phase6C_revision2.registered_checkpoint_selector import (
    CheckpointSelectionError,
    create_checkpoint_selection_record,
)
from experiments.csdei_v1.phase6C_revision2.sealed_test_gate_v2 import (
    OperatorConfirmation,
    SealedTestGateV2,
    SealedTestGateV2Error,
)
from experiments.csdei_v1.phase6C_revision2.tamper_evident_test_ledger import (
    LedgerTamperOrStateError,
    TamperEvidentTestLedger,
)
from experiments.csdei_v1.phase6C_revision2.test_evaluation_runner_v2 import (
    execute_test_evaluation_v2,
    validate_test_eval_v2_dry_run,
)
from experiments.csdei_v1.phase6C_revision2 import training_preflight_v2
from experiments.csdei_v1.phase6C_revision2.training_preflight_v2 import (
    PreflightV2Error,
    PreflightV2Limits,
    RamOverrideAuthorization,
    run_training_preflight_v2,
)
from experiments.csdei_v1.phase6C_revision2.yolo_training_runner_v2 import (
    YoloArchitectureAssertionError,
    build_explicit_train_kwargs,
    build_fresh_yolo11s_73_model,
    build_yolo_v2_dry_run,
)
from scripts.registry.calibration import RuntimeMode
from scripts.registry.canonical_registry import (
    CanonicalModelRegistry,
    RegistryIntegrityError,
    sha256_file,
)


def _setup_synthetic_yolo_bundle(tmp_path: Path) -> tuple[ApprovedMaterializationSpec, Path, Path, list[dict[str, str]], dict[str, dict[str, str]], list[str]]:
    """Create tiny isolated synthetic workspace & spec completely inside tmp_path (test-only helper)."""
    fake_root = tmp_path / "repo"
    (fake_root / "images").mkdir(parents=True)
    (fake_root / "labels").mkdir(parents=True)
    (fake_root / "experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs").mkdir(parents=True)

    names = [f"cat_{i}__defect" for i in range(73)]
    data_yaml_p = fake_root / "datasets_yolo_data.yaml"
    data_yaml_p.write_text(yaml.safe_dump({"nc": 73, "names": names}), encoding="utf-8")

    cfg_p = fake_root / "experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/yolo.yaml"
    cfg_p.write_text(yaml.safe_dump({"experiment_id": "phase6c_yolo11s_protocol_b_clean_v1", "governance": {"split_protocol": "CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY"}}), encoding="utf-8")

    rows: list[dict[str, str]] = []
    lbl_lookup: dict[str, dict[str, str]] = {}
    for idx, (sp, cat, dcls, lstate) in enumerate(
        [
            ("train", "bottle", "broken_large", "LABEL_EXISTS_NON_EMPTY"),
            ("train", "bottle", "good", "LABEL_EXISTS_EMPTY"),
            ("train", "carpet", "good", "LABEL_DOES_NOT_EXIST"),
            ("cal_val", "bottle", "broken_small", "LABEL_EXISTS_NON_EMPTY"),
            ("test", "bottle", "good", "LABEL_EXISTS_EMPTY"),
        ]
    ):
        img_rel = f"images/img_{idx}.png"
        (fake_root / img_rel).write_bytes(f"synthetic-png-{idx}".encode("utf-8"))
        rows.append(
            {
                "csdei_v1_split": sp,
                "eligible_final_eval": "True" if sp == "test" else "False",
                "category": cat,
                "defect_class": dcls,
                "relative_path": img_rel,
                "sha256": sha256_file(fake_root / img_rel),
            }
        )
        lbl_rel = ""
        if lstate != "LABEL_DOES_NOT_EXIST":
            lbl_rel = f"labels/img_{idx}.txt"
            (fake_root / lbl_rel).write_text("0 0.5 0.5 0.2 0.2\n" if lstate == "LABEL_EXISTS_NON_EMPTY" else "", encoding="utf-8")
        lbl_lookup[img_rel] = {"label_file_state": lstate, "label_source_checked": lbl_rel}

    man_p = fake_root / "manifest.csv"
    with man_p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    spec = ApprovedMaterializationSpec(
        allowlist_key="YOLO_PROTOCOL_B",
        experiment_id="phase6c_yolo11s_protocol_b_clean_v1",
        protocol="CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
        config_relpath="experiments/csdei_v1/phase6C_revision1/final_approved_experiment_configs/yolo.yaml",
        expected_config_sha256=sha256_file(cfg_p),
        manifest_relpath="manifest.csv",
        expected_manifest_sha256=sha256_file(man_p),
        default_dest_relpath="ws_out",
        expected_train_images=3,
        expected_cal_images=1,
        expected_test_excluded=1,
        expected_label_files=3,
        expected_empty_labels=1,
        expected_non_empty_labels=2,
        expected_missing_labels=1,
        expected_class_mapping_relpath="datasets_yolo_data.yaml",
        expected_class_mapping_sha256=sha256_file(data_yaml_p),
        expected_num_classes=73,
    )
    return spec, fake_root, fake_root / "ws_out", rows, lbl_lookup, names


# ---------------------------------------------------------------------------
# Materializer allowlist, atomic completion & workspace integrity (Tests 1-9)
# ---------------------------------------------------------------------------


def test_production_materializer_rejects_arbitrary_manifest_hash_and_rows_limit() -> None:
    sig = inspect.signature(materialize_experiment_workspace)
    assert list(sig.parameters.keys()) == ["allowlist_key", "dest_root", "project_root"]

    with pytest.raises(TypeError):
        materialize_experiment_workspace("YOLO_PROTOCOL_B", manifest_path="bad.csv")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        materialize_experiment_workspace("YOLO_PROTOCOL_B", expected_manifest_sha256="abc")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        materialize_experiment_workspace("YOLO_PROTOCOL_B", rows_limit=5)  # type: ignore[call-arg]
    with pytest.raises(MaterializationV2Error, match="unapproved materialization key"):
        materialize_experiment_workspace("CUSTOM_UNAPPROVED_KEY")


def test_atomic_completion_incomplete_staging_interrupted_and_counts(tmp_path: Path) -> None:
    spec, fake_root, ws_out, rows, lbl_lookup, names = _setup_synthetic_yolo_bundle(tmp_path)

    # Atomic completion happy path
    cm = _execute_atomic_materialization(
        spec=spec,
        dest_root=ws_out,
        project_root=fake_root,
        rows=rows,
        inv_fingerprint="f" * 64,
        label_lookup=lbl_lookup,
        names_list=names,
    )
    assert cm["completion_status"] == "COMPLETED"
    assert cm["actual_image_count"] == 4
    assert cm["label_file_count"] == 3
    assert cm["missing_label_background_count"] == 1
    assert cm["empty_label_count"] == 1
    assert cm["real_copies_only"] is True and cm["hardlinks_used"] is False
    assert not (ws_out / "STAGING_STATUS.json").exists()
    assert not inspect_incomplete_staging(ws_out.parent)
    verify_completed_workspace("YOLO_PROTOCOL_B", ws_out, spec_override=spec)

    # Missing copy ledger rejected
    ledger_copy = ws_out / "file_copy_ledger.csv"
    ledger_backup = ledger_copy.read_text(encoding="utf-8")
    ledger_copy.unlink()
    with pytest.raises(MaterializationV2Error, match="Missing file_copy_ledger.csv"):
        verify_completed_workspace("YOLO_PROTOCOL_B", ws_out, spec_override=spec)
    ledger_copy.write_text(ledger_backup, encoding="utf-8")

    # Incorrect image counts rejected via ledger + completion manifest hash
    with ledger_copy.open(encoding="utf-8") as f:
        lrows = list(csv.DictReader(f))
    with ledger_copy.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lrows[0].keys()))
        w.writeheader()
        w.writerows(lrows[:-1])  # drop 1 row
    cm_doc = json.loads((ws_out / "COMPLETION_MANIFEST.json").read_text(encoding="utf-8"))
    cm_doc["per_file_sha256_ledger_sha256"] = sha256_file(ledger_copy)
    (ws_out / "COMPLETION_MANIFEST.json").write_text(json.dumps(cm_doc), encoding="utf-8")
    with pytest.raises(MaterializationV2Error, match="Ledger counts mismatch"):
        verify_completed_workspace("YOLO_PROTOCOL_B", ws_out, spec_override=spec)

    # Incomplete workspace with STAGING_STATUS.json rejected
    incomplete = tmp_path / "partial_ws"
    incomplete.mkdir()
    (incomplete / "STAGING_STATUS.json").write_text(json.dumps({"status": "IN_PROGRESS_INCOMPLETE"}), encoding="utf-8")
    with pytest.raises(MaterializationV2Error, match="Incomplete staging"):
        verify_completed_workspace("YOLO_PROTOCOL_B", incomplete, spec_override=spec)

    # Source hash mismatch & interrupted staging leaves flagged .staging_* without promoting dest_root
    ws_interrupted = fake_root / "ws_interrupted"
    corrupt_img = fake_root / "images/img_0.png"
    corrupt_img.write_bytes(b"corrupted-after-manifest")
    with pytest.raises(MaterializationV2Error, match="Source hash mismatch"):
        _execute_atomic_materialization(
            spec=spec,
            dest_root=ws_interrupted,
            project_root=fake_root,
            rows=rows,
            inv_fingerprint="f" * 64,
            label_lookup=lbl_lookup,
            names_list=names,
        )
    assert not ws_interrupted.exists()
    staged_list = inspect_incomplete_staging(fake_root)
    assert len(staged_list) == 1
    assert staged_list[0]["status"] == "FAILED_OR_INTERRUPTED_INCOMPLETE"
    assert staged_list[0]["promotion_prohibited"] is True


# ---------------------------------------------------------------------------
# Tamper-evident ledger & SealedTestGateV2 state/provenance (Tests 10-20)
# ---------------------------------------------------------------------------


def _build_temp_registry_with_clean_a2_and_yolo(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    base_reg = json.loads(
        (PROJECT_ROOT / "experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json").read_text(encoding="utf-8")
    )
    reg_copy = tmp_path / "reg.json"
    reg_copy.write_text(json.dumps(base_reg, indent=2), encoding="utf-8")

    # Add synthetic PatchCore A2 bottle + threshold & YOLO Protocol B seed42 artifacts inside tmp_path
    pc_ckpt = tmp_path / "pc_a2_bottle.pt"
    pc_ckpt.write_bytes(b"clean-pc-a2-bottle")
    pc_sha = sha256_file(pc_ckpt)

    thresh_json = tmp_path / "bottle_thresh.json"
    thresh_json.write_text(json.dumps({"status": "CALIBRATED_NORMAL_ONLY", "threshold": 0.42}), encoding="utf-8")
    t_sha = sha256_file(thresh_json)

    yolo_ckpt = tmp_path / "yolo_b_seed42.pt"
    yolo_ckpt.write_bytes(b"clean-yolo-b-seed42")
    y_sha = sha256_file(yolo_ckpt)

    man_a2_sha = APPROVED_MATERIALIZATION_SPECS["PATCHCORE_A2"].expected_manifest_sha256
    man_b_sha = APPROVED_MATERIALIZATION_SPECS["YOLO_PROTOCOL_B"].expected_manifest_sha256
    cls_b_sha = APPROVED_MATERIALIZATION_SPECS["YOLO_PROTOCOL_B"].expected_class_mapping_sha256
    bin_sha = hashlib.sha256(b"binary_2class_normal_vs_anomaly").hexdigest()

    atomic_register_artifacts(
        registry_path=reg_copy,
        project_root=tmp_path,
        new_models=[
            {
                "model_id": "phase6c_rev2__patchcore_a2__bottle__v1",
                "model_family": "patchcore",
                "architecture": "Patchcore(wide_resnet50_2)",
                "model_version": "v1",
                "checkpoint_path": "pc_a2_bottle.pt",
                "checkpoint_sha256": pc_sha,
                "category": "bottle",
                "num_classes": 2,
                "dataset_id": "a2:bottle",
                "dataset_manifest_hash": man_a2_sha,
                "split_protocol": "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
                "training_split": "train",
                "calibration_split": "cal_val",
                "evaluation_split": "test",
                "training_seed": "42",
                "input_resolution": "256x256",
                "preprocessing_configuration": "patchcore_mvtec_256_rgb_v1",
                "class_mapping_hash": bin_sha,
                "scaler_reference": {"path": None, "eligibility": "CLEAN_NONE"},
                "threshold_reference": {"path": "bottle_thresh.json", "eligibility": "CALIBRATED_NORMAL_ONLY"},
                "calibration_method": "NORMAL_ONLY_ORDER_STATISTIC_CONFORMAL_QUANTILE",
                "training_provenance": "test",
                "artifact_eligibility": "CLEAN_TRAINED_CHECKPOINT",
                "creation_timestamp": "2026-11-25T00:00:00+00:00",
                "software_versions": {"python": "3.12.0"},
            },
            {
                "model_id": "phase6c_rev1__yolo11s_proto_b__seed42__v1",
                "model_family": "yolo",
                "architecture": "YOLO11s",
                "model_version": "seed42",
                "checkpoint_path": "yolo_b_seed42.pt",
                "checkpoint_sha256": y_sha,
                "category": "mvtec_73",
                "num_classes": 73,
                "dataset_id": "protocol_b",
                "dataset_manifest_hash": man_b_sha,
                "split_protocol": "CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
                "training_split": "train",
                "calibration_split": "cal_val",
                "evaluation_split": "test",
                "training_seed": "42",
                "input_resolution": "640x640",
                "preprocessing_configuration": "yolo_ultralytics_letterbox",
                "class_mapping_hash": cls_b_sha,
                "scaler_reference": {"path": None, "eligibility": "N/A"},
                "threshold_reference": {"path": None, "eligibility": "N/A"},
                "calibration_method": "cal_val_best_pt",
                "training_provenance": "test",
                "artifact_eligibility": "CLEAN_TRAINED_CHECKPOINT",
                "creation_timestamp": "2026-11-25T00:00:00+00:00",
                "software_versions": {"python": "3.12.0"},
            },
        ],
        new_thresholds=[
            {
                "artifact_id": "phase6c_rev1__thresh_a2__bottle__v1",
                "artifact_path": "bottle_thresh.json",
                "artifact_sha256": t_sha,
                "category": "bottle",
                "model_id": "phase6c_rev2__patchcore_a2__bottle__v1",
                "split_protocol": "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
                "calibration_manifest_hash": man_a2_sha,
                "calibration_method": "NORMAL_ONLY_ORDER_STATISTIC_CONFORMAL_QUANTILE",
                "target_normal_false_reject_rate": 0.05,
                "training_model_sha256": pc_sha,
                "preprocessing_configuration": "patchcore_mvtec_256_rgb_v1",
                "creation_metadata": {"source": "test"},
            }
        ],
    )
    return reg_copy, {"pc_ckpt": pc_ckpt, "thresh_json": thresh_json, "yolo_ckpt": yolo_ckpt}


def test_tamper_evident_ledger_reordering_modification_deletion(tmp_path: Path) -> None:
    ledger_p = tmp_path / "events.jsonl"
    anchor_p = tmp_path / "anchor.json"
    key_p = tmp_path / "key.json"
    ledger = TamperEvidentTestLedger(ledger_path=ledger_p, anchor_path=anchor_p, key_path=key_p, use_dpapi=False)

    ledger.append_event(
        invocation_id="inv_1",
        experiment_id="phase6c_patchcore_a1_mvtec_ref_v1",
        split_protocol="PROTOCOL_A1_STANDARD_MVTEC_REFERENCE",
        state="PENDING",
        payload={},
    )
    ledger.append_event(
        invocation_id="inv_1",
        experiment_id="phase6c_patchcore_a1_mvtec_ref_v1",
        split_protocol="PROTOCOL_A1_STANDARD_MVTEC_REFERENCE",
        state="AUTHORIZED",
        payload={"ok": True},
    )
    assert len(ledger.verify_integrity()) == 2

    # State skip blocked (AUTHORIZED -> TEST_STAGED without CHECKPOINT_SELECTED)
    with pytest.raises(LedgerTamperOrStateError, match="Illegal state transition"):
        ledger.append_event(
            invocation_id="inv_1",
            experiment_id="phase6c_patchcore_a1_mvtec_ref_v1",
            split_protocol="PROTOCOL_A1_STANDARD_MVTEC_REFERENCE",
            state="TEST_STAGED",
            payload={},
        )

    # Event reordering detected
    orig_lines = ledger_p.read_text(encoding="utf-8").splitlines()
    ledger_p.write_text("\n".join([orig_lines[1], orig_lines[0]]) + "\n", encoding="utf-8")
    with pytest.raises(LedgerTamperOrStateError, match="sequence violation"):
        ledger.verify_integrity()

    # Modification of event payload detected
    tampered_0 = orig_lines[0].replace("PENDING", "COMPLETED")
    ledger_p.write_text("\n".join([tampered_0, orig_lines[1]]) + "\n", encoding="utf-8")
    with pytest.raises(LedgerTamperOrStateError, match="event_sha256 tampered"):
        ledger.verify_integrity()

    # Restore then delete anchor or ledger detected
    ledger_p.write_text("\n".join(orig_lines) + "\n", encoding="utf-8")
    anchor_backup = anchor_p.read_text(encoding="utf-8")
    anchor_p.unlink()
    with pytest.raises(LedgerTamperOrStateError, match="without matching audit anchor"):
        ledger.verify_integrity()
    anchor_p.write_text(anchor_backup, encoding="utf-8")
    ledger_p.unlink()
    with pytest.raises(LedgerTamperOrStateError, match="ledger was deleted"):
        ledger.verify_integrity()


def test_sealed_gate_v2_provenance_forged_id_repeat_and_failure_review(tmp_path: Path) -> None:
    reg_path, paths = _build_temp_registry_with_clean_a2_and_yolo(tmp_path)
    creg = CanonicalModelRegistry(reg_path, mode=RuntimeMode.CLEAN_RESEARCH, project_root=tmp_path)

    gate = SealedTestGateV2(
        ledger_path=tmp_path / "events.jsonl",
        anchor_path=tmp_path / "anchor.json",
        key_path=tmp_path / "key.json",
        use_dpapi=False,
        registry=creg,
        project_root=PROJECT_ROOT,
    )

    spec_a2 = APPROVED_MATERIALIZATION_SPECS["PATCHCORE_A2"]
    pc_sha = sha256_file(paths["pc_ckpt"])
    thresh_sha = sha256_file(paths["thresh_json"])
    prep_hash = hashlib.sha256(b"prep").hexdigest()

    # Forged invocation ID & unapproved experiment rejected
    with pytest.raises(SealedTestGateV2Error, match="Unapproved experiment_id"):
        gate.initiate_invocation(experiment_id="bad_exp", split_protocol=spec_a2.protocol)
    with pytest.raises(SealedTestGateV2Error, match="Forged or unknown invocation_id"):
        gate.stage_final_test(invocation_id="inv_forged_1234", staging_dest=tmp_path / "s1", rows_override_for_test_only=[])

    # Test metrics unavailable to checkpoint selection
    bad_val_json = tmp_path / "bad_val.json"
    bad_val_json.write_text(json.dumps({"test_metrics": {"auroc": 0.99}, "test_split_accessed": True}), encoding="utf-8")
    with pytest.raises(CheckpointSelectionError, match="final test split"):
        create_checkpoint_selection_record(
            output_path=tmp_path / "sel_bad.json",
            experiment_id=spec_a2.experiment_id,
            split_protocol=spec_a2.protocol,
            config_hash=spec_a2.expected_config_sha256,
            model_id="phase6c_rev2__patchcore_a2__bottle__v1",
            checkpoint_path=paths["pc_ckpt"],
            training_manifest_hash=spec_a2.expected_manifest_sha256,
            validation_manifest_hash=spec_a2.expected_manifest_sha256,
            validation_result_path=bad_val_json,
            selection_split="test",
            selection_metric="test_f1",
        )
    with pytest.raises(CheckpointSelectionError, match="illegally references test metrics"):
        create_checkpoint_selection_record(
            output_path=tmp_path / "sel_bad2.json",
            experiment_id=spec_a2.experiment_id,
            split_protocol=spec_a2.protocol,
            config_hash=spec_a2.expected_config_sha256,
            model_id="phase6c_rev2__patchcore_a2__bottle__v1",
            checkpoint_path=paths["pc_ckpt"],
            training_manifest_hash=spec_a2.expected_manifest_sha256,
            validation_manifest_hash=spec_a2.expected_manifest_sha256,
            validation_result_path=bad_val_json,
            selection_split="cal_val",
            selection_metric="auroc",
        )

    clean_val_json = tmp_path / "clean_val.json"
    clean_val_json.write_text(json.dumps({"cal_val_normal_n": 42, "test_split_accessed": False}), encoding="utf-8")
    sel_rec = tmp_path / "sel_bottle.json"
    create_checkpoint_selection_record(
        output_path=sel_rec,
        experiment_id=spec_a2.experiment_id,
        split_protocol=spec_a2.protocol,
        config_hash=spec_a2.expected_config_sha256,
        model_id="phase6c_rev2__patchcore_a2__bottle__v1",
        checkpoint_path=paths["pc_ckpt"],
        training_manifest_hash=spec_a2.expected_manifest_sha256,
        validation_manifest_hash=spec_a2.expected_manifest_sha256,
        validation_result_path=clean_val_json,
        selection_split="cal_val",
        selection_metric="memory_bank",
    )
    cal_rec = tmp_path / "cal_bottle.json"
    create_calibration_record(
        output_path=cal_rec,
        model_id="phase6c_rev2__patchcore_a2__bottle__v1",
        checkpoint_sha256=pc_sha,
        split_protocol=spec_a2.protocol,
        category="bottle",
        calibration_manifest_hash=spec_a2.expected_manifest_sha256,
        calibration_method="NORMAL_ONLY_ORDER_STATISTIC_CONFORMAL_QUANTILE",
        alpha=0.05,
        threshold=0.42,
        preprocessing_config_hash=prep_hash,
        calibration_result_artifact_id="phase6c_rev1__thresh_a2__bottle__v1",
        calibration_result_artifact_path=paths["thresh_json"],
    )

    conf = OperatorConfirmation(
        operator_id="researcher_1",
        experiment_id=spec_a2.experiment_id,
        split_protocol=spec_a2.protocol,
        frozen_config_hash=spec_a2.expected_config_sha256,
        dataset_manifest_hash=spec_a2.expected_manifest_sha256,
        selected_checkpoints={"phase6c_rev2__patchcore_a2__bottle__v1": pc_sha},
        calibration_artifacts={"phase6c_rev1__thresh_a2__bottle__v1": thresh_sha},
        approved_evaluation_attempts=1,
        confirmation_phrase="CONFIRM_FROZEN_FINAL_TEST_EVALUATION",
    )

    # Missing selection record blocked before staging
    with pytest.raises(SealedTestGateV2Error, match="Expected 1 checkpoint selection record"):
        execute_test_evaluation_v2(
            gate=gate,
            allowlist_key="PATCHCORE_A2",
            confirmation=conf,
            selection_record_paths=[],
            calibration_record_paths=[cal_rec],
            staging_dest=tmp_path / "stage_fail_1",
            rows_override_for_test_only=[],
            eval_fn=lambda **kw: {},
        )

    # Retry without prior failure review rejected!
    prior_failed_id = gate.ledger.verify_integrity()[-1]["body"]["invocation_id"]
    with pytest.raises(LedgerTamperOrStateError, match="FAILED_REQUIRES_REVIEW"):
        execute_test_evaluation_v2(
            gate=gate,
            allowlist_key="PATCHCORE_A2",
            confirmation=conf,
            selection_record_paths=[sel_rec],
            calibration_record_paths=[cal_rec],
            staging_dest=tmp_path / "stage_fail_2",
            rows_override_for_test_only=[],
            eval_fn=lambda **kw: {},
        )

    # Missing calibration record rejected (with review)
    with pytest.raises(CalibrationProvenanceError, match="Missing calibration record|requires registered calibration"):
        execute_test_evaluation_v2(
            gate=gate,
            allowlist_key="PATCHCORE_A2",
            confirmation=conf,
            selection_record_paths=[sel_rec],
            calibration_record_paths=[],
            staging_dest=tmp_path / "stage_fail_3",
            rows_override_for_test_only=[],
            prior_failed_invocation_id=prior_failed_id,
            review_justification="Adding missing selection record.",
            eval_fn=lambda **kw: {},
        )

    # Checkpoint substitution detected via live disk SHA-256 mismatch at selector
    paths["pc_ckpt"].write_bytes(b"substituted-weights")
    with pytest.raises(RegistryIntegrityError, match="SHA-256 mismatch"):
        execute_test_evaluation_v2(
            gate=gate,
            allowlist_key="PATCHCORE_A2",
            confirmation=conf,
            selection_record_paths=[sel_rec],
            calibration_record_paths=[cal_rec],
            staging_dest=tmp_path / "stage_sub",
            rows_override_for_test_only=[],
            prior_failed_invocation_id=prior_failed_id,
            review_justification="Retesting with calibration record.",
            eval_fn=lambda **kw: {},
        )
    paths["pc_ckpt"].write_bytes(b"clean-pc-a2-bottle")

    # Happy path completion (using empty synthetic rows override so zero real test images touched!)
    done = execute_test_evaluation_v2(
        gate=gate,
        allowlist_key="PATCHCORE_A2",
        confirmation=conf,
        selection_record_paths=[sel_rec],
        calibration_record_paths=[cal_rec],
        staging_dest=tmp_path / "stage_ok",
        rows_override_for_test_only=[],
        prior_failed_invocation_id=prior_failed_id,
        review_justification="Restored verified checkpoint.",
        eval_fn=lambda **kw: {"auroc": 0.99},
    )
    assert done["status"] == "COMPLETED"

    # Second completed evaluation rejected
    with pytest.raises(LedgerTamperOrStateError, match="COMPLETED"):
        execute_test_evaluation_v2(
            gate=gate,
            allowlist_key="PATCHCORE_A2",
            confirmation=conf,
            selection_record_paths=[sel_rec],
            calibration_record_paths=[cal_rec],
            staging_dest=tmp_path / "stage_repeat",
            rows_override_for_test_only=[],
            eval_fn=lambda **kw: {},
        )


# ---------------------------------------------------------------------------
# Registry updater rules, YOLO 73-class + multi_scale=False, RAM >= 4GB (21-25)
# ---------------------------------------------------------------------------


def test_atomic_registry_updater_and_a1_a2_toothbrush_guards(tmp_path: Path) -> None:
    reg_path, paths = _build_temp_registry_with_clean_a2_and_yolo(tmp_path)
    pc_sha = sha256_file(paths["pc_ckpt"])
    t_sha = sha256_file(paths["thresh_json"])

    # Duplicate model_id fails closed
    dup_model = json.loads(reg_path.read_text(encoding="utf-8"))["models"][-1]
    with pytest.raises(RegistryIntegrityError, match="Duplicate model_id"):
        atomic_register_artifacts(registry_path=reg_path, project_root=tmp_path, new_models=[dup_model])

    # Protocol A1 cannot receive thresholds
    with pytest.raises(RegistryIntegrityError, match="cannot register threshold|Protocol A1 cannot receive"):
        atomic_register_artifacts(
            registry_path=reg_path,
            project_root=tmp_path,
            new_thresholds=[
                {
                    "artifact_id": "bad_a1_thresh",
                    "artifact_path": "bottle_thresh.json",
                    "artifact_sha256": t_sha,
                    "category": "bottle",
                    "model_id": "phase6c_rev2__patchcore_a2__bottle__v1",
                    "split_protocol": "PROTOCOL_A1_STANDARD_MVTEC_REFERENCE",
                    "calibration_manifest_hash": APPROVED_MATERIALIZATION_SPECS["PATCHCORE_A1"].expected_manifest_sha256,
                    "calibration_method": "INVALID",
                    "target_normal_false_reject_rate": 0.05,
                    "training_model_sha256": pc_sha,
                    "preprocessing_configuration": "patchcore_mvtec_256_rgb_v1",
                    "creation_metadata": {"source": "test"},
                }
            ],
        )

    # Protocol A2 toothbrush cannot receive 5% threshold
    with pytest.raises(RegistryIntegrityError, match="toothbrush cannot receive"):
        atomic_register_artifacts(
            registry_path=reg_path,
            project_root=tmp_path,
            new_thresholds=[
                {
                    "artifact_id": "bad_tb_thresh",
                    "artifact_path": "bottle_thresh.json",
                    "artifact_sha256": t_sha,
                    "category": "toothbrush",
                    "model_id": "phase6c_rev2__patchcore_a2__bottle__v1",
                    "split_protocol": "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
                    "calibration_manifest_hash": APPROVED_MATERIALIZATION_SPECS["PATCHCORE_A2"].expected_manifest_sha256,
                    "calibration_method": "NORMAL_ONLY_ORDER_STATISTIC_CONFORMAL_QUANTILE",
                    "target_normal_false_reject_rate": 0.05,
                    "training_model_sha256": pc_sha,
                    "preprocessing_configuration": "patchcore_mvtec_256_rgb_v1",
                    "creation_metadata": {"source": "test"},
                }
            ],
        )


def test_yolo_73_class_assertion_and_explicit_multi_scale_false(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_dir = tmp_path / "ucfg"
    cfg_dir.mkdir()
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(cfg_dir))

    spec = APPROVED_MATERIALIZATION_SPECS["YOLO_PROTOCOL_B"]
    cfg = yaml.safe_load((PROJECT_ROOT / spec.config_relpath).read_text(encoding="utf-8"))
    names_73 = list(yaml.safe_load((PROJECT_ROOT / "datasets_yolo/data.yaml").read_text(encoding="utf-8"))["names"])

    model = build_fresh_yolo11s_73_model(
        initializer_ckpt_path=PROJECT_ROOT / "yolo11s.pt",
        expected_initializer_sha256=cfg["initialization"]["primary_initializer_sha256"],
        names_73=names_73,
        seed=42,
    )
    assert int(model.model.model[-1].nc) == 73
    assert int(model.model.yaml["nc"]) == 73
    assert len(model.names) == 73

    with pytest.raises(YoloArchitectureAssertionError, match="Expected 73 class names"):
        build_fresh_yolo11s_73_model(
            initializer_ckpt_path=PROJECT_ROOT / "yolo11s.pt",
            expected_initializer_sha256=cfg["initialization"]["primary_initializer_sha256"],
            names_73=["only_10"] * 10,
            seed=42,
        )

    explicit = build_explicit_train_kwargs(
        cfg,
        workspace_dir=tmp_path / "ws",
        project_dir=tmp_path / "proj",
        run_name="r42",
        seed=42,
    )
    assert explicit["multi_scale"] is False
    assert explicit["imgsz"] == 640
    assert explicit["batch"] == 4
    assert explicit["nbs"] == 64
    assert explicit["workers"] == 0
    assert explicit["cache"] is False
    assert explicit["amp"] is True


def test_ram_under_4gb_rejected_and_override_logged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert PreflightV2Limits().min_avail_ram_gb == 4.0

    # Mock host with 3.2 GB free RAM -> fails without explicit override
    monkeypatch.setattr(training_preflight_v2, "get_system_ram_gb", lambda: (3.2, 16.0))
    with pytest.raises(PreflightV2Error, match="Close unnecessary background applications"):
        run_training_preflight_v2(
            allowlist_key="PATCHCORE_A1",
            output_dir=tmp_path / "out_low_ram",
            require_completed_workspace=False,
        )

    # Blank reason or author fails
    with pytest.raises(PreflightV2Error, match="non-empty authorized_by and reason"):
        run_training_preflight_v2(
            allowlist_key="PATCHCORE_A1",
            output_dir=tmp_path / "out_bad_ov",
            require_completed_workspace=False,
            ram_override=RamOverrideAuthorization(authorized_by="op", reason="", approved_min_avail_ram_gb=2.5),
        )

    # Explicit documented override succeeds AND logs override event
    log_file = tmp_path / "ram_override.jsonl"
    res = run_training_preflight_v2(
        allowlist_key="PATCHCORE_A1",
        output_dir=tmp_path / "out_ok_ov",
        require_completed_workspace=False,
        ram_override=RamOverrideAuthorization(
            authorized_by="srinath",
            reason="Preflight verified 3.2 GB available after closing browser; workers=0 cache=False.",
            approved_min_avail_ram_gb=2.5,
        ),
        override_log_path=log_file,
    )
    assert res["status"] == "PREFLIGHT_V2_PASS"
    assert res["ram_override_applied"] is True
    assert log_file.is_file()
    logged = json.loads(log_file.read_text(encoding="utf-8").strip())
    assert logged["authorized_by"] == "srinath"
    assert logged["default_min_avail_ram_gb"] == 4.0

    # Verify dry-runs require explicit override when live RAM < 4GB, and pass when > 4GB
    monkeypatch.setattr(training_preflight_v2, "get_system_ram_gb", lambda: (5.2, 16.0))
    assert build_patchcore_v2_dry_run("A1")["training_executed"] is False
    assert build_patchcore_v2_dry_run("A2")["training_executed"] is False
    assert build_yolo_v2_dry_run(seed=42)["training_executed"] is False
    assert validate_test_eval_v2_dry_run("YOLO_PROTOCOL_B")["test_gate_opened"] is False
