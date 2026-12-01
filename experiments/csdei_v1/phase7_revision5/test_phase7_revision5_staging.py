"""Regression and integration tests for Phase 7 Revision 5 staging & test gate.

All tests execute strictly against temporary synthetic fixtures under
``tmp_path``. Zero real sealed test assets, real checkpoints, or production
``sealed_test_gate`` files are touched.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from experiments.csdei_v1.phase6C_revision3.hardened_test_gate import HardenedTestGateError
from experiments.csdei_v1.phase6C_revision3.hardened_test_ledger import HardenedLedgerError
from experiments.csdei_v1.phase7_revision5.hardened_test_staging_v5 import (
    Revision5HardenedTestGate,
    TestStagingV5Error,
    _promote_staging_dir_windows_safe,
    resolve_mvtec_mask_relpath,
)
from experiments.csdei_v1.phase7_revision5.synthetic_test_fixtures_v5 import (
    BASELINE_REG_PATH,
    build_synthetic_patchcore_project,
    build_synthetic_yolo_project,
    sha256_file,
)


def _authorize_and_select_gate(
    *,
    root: Path,
    fx: dict,
    allowlist_key: str,
    run_registry: Any = None,
    yolo_audit_csv_relpath: str = "experiments/csdei_v1/phase6A_revision1/yolo_label_semantics_audit.csv",
) -> tuple[Revision5HardenedTestGate, str]:
    gate = Revision5HardenedTestGate(
        ledger=fx["ledger"],
        run_registry=run_registry or fx["run_registry"],
        allowlist_specs={allowlist_key: fx["spec"]},
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=root,
        yolo_audit_csv_relpath=yolo_audit_csv_relpath,
    )
    inv_id = gate.authorize_once(
        allowlist_key=allowlist_key,
        human_authorized_by="Test_Auditor",
        authorization_reason="Synthetic Phase 7 Rev 5 test",
    )
    gate.verify_and_record_multi_selection(
        invocation_id=inv_id,
        allowlist_key=allowlist_key,
        selection_entries=fx["selection_entries"],
    )
    return gate, inv_id


# ---------------------------------------------------------------------------
# Items 1, 2, 3, 5: YOLO test staging, background labels, 73-class data.yaml
# ---------------------------------------------------------------------------

def test_yolo_staging_pairs_labels_creates_background_txts_and_73_class_yaml(tmp_path: Path) -> None:
    fx = build_synthetic_yolo_project(tmp_path / "yolo_ok", create_real_checkpoints=False)
    gate, inv_id = _authorize_and_select_gate(
        root=fx["root"],
        fx=fx,
        allowlist_key="YOLO_PROTOCOL_B",
        run_registry=fx["primary_registry"],
        yolo_audit_csv_relpath=fx["audit_csv_relpath"],
    )
    stage_dir = fx["root"] / "staged_yolo_ok"
    manifest = gate.stage_protocol_test(
        invocation_id=inv_id,
        allowlist_key="YOLO_PROTOCOL_B",
        selection_entries=fx["selection_entries"],
        staging_dir=stage_dir,
        expected_normal_test=fx["expected_normal_test"],
        expected_anomaly_test=fx["expected_anomaly_test"],
    )

    assert manifest["split_protocol"] == "CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY"
    assert manifest["staged_count"] == 6
    assert manifest["normal_background_count"] == 3
    assert manifest["anomalous_label_count"] == 3
    assert manifest["num_classes"] == 73
    assert len(manifest["staged_files"]) == 6

    data_yaml_p = stage_dir / "data.yaml"
    assert data_yaml_p.is_file()
    ydata = yaml.safe_load(data_yaml_p.read_text(encoding="utf-8"))
    assert ydata["nc"] == 73
    assert len(ydata["names"]) == 73
    assert ydata["val"] == "images/test"

    label_states_seen = [item["label_state"] for item in manifest["staged_files"]]
    assert label_states_seen.count("LABEL_EXISTS_NON_EMPTY") == 3
    assert label_states_seen.count("LABEL_EXISTS_EMPTY") == 2
    assert label_states_seen.count("LABEL_DOES_NOT_EXIST") == 1

    for item in manifest["staged_files"]:
        img_dest = stage_dir / item["staged_relpath"]
        lbl_dest = stage_dir / item["staged_label_relpath"]
        assert img_dest.is_file()
        assert lbl_dest.is_file()
        assert sha256_file(img_dest) == item["staged_sha256"] == item["source_sha256"]
        assert sha256_file(lbl_dest) == item["staged_label_sha256"]
        if item["defect_label"] == "good":
            assert lbl_dest.read_text(encoding="utf-8") == ""
        else:
            assert lbl_dest.read_text(encoding="utf-8").strip() != ""


def test_yolo_staging_rejects_missing_anomalous_label_and_cleans_tmp(tmp_path: Path) -> None:
    fx = build_synthetic_yolo_project(
        tmp_path / "yolo_bad_lbl",
        create_real_checkpoints=False,
        corrupt_missing_anomalous_label=True,
    )
    gate, inv_id = _authorize_and_select_gate(
        root=fx["root"],
        fx=fx,
        allowlist_key="YOLO_PROTOCOL_B",
        run_registry=fx["primary_registry"],
        yolo_audit_csv_relpath=fx["audit_csv_relpath"],
    )
    stage_dir = fx["root"] / "staged_yolo_bad"
    with pytest.raises((HardenedTestGateError, TestStagingV5Error)):
        gate.stage_protocol_test(
            invocation_id=inv_id,
            allowlist_key="YOLO_PROTOCOL_B",
            selection_entries=fx["selection_entries"],
            staging_dir=stage_dir,
            expected_normal_test=fx["expected_normal_test"],
            expected_anomaly_test=fx["expected_anomaly_test"],
        )

    assert not stage_dir.exists()
    leftover_tmp = list(fx["root"].glob("staged_yolo_bad.tmp_*"))
    assert leftover_tmp == []


# ---------------------------------------------------------------------------
# Items 6, 7: PatchCore image-mask pairing and category mapping
# ---------------------------------------------------------------------------

def test_patchcore_staging_pairs_masks_and_maps_categories(tmp_path: Path) -> None:
    fx = build_synthetic_patchcore_project(
        tmp_path / "pc_stage_ok",
        allowlist_key="PATCHCORE_A2",
        create_real_checkpoints=False,
    )
    gate, inv_id = _authorize_and_select_gate(
        root=fx["root"], fx=fx, allowlist_key="PATCHCORE_A2"
    )
    stage_dir = fx["root"] / "staged_pc_ok"
    manifest = gate.stage_protocol_test(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A2",
        selection_entries=fx["selection_entries"],
        staging_dir=stage_dir,
        expected_normal_test=fx["expected_normal_test"],
        expected_anomaly_test=fx["expected_anomaly_test"],
    )
    assert manifest["staged_count"] == 12
    assert manifest["normal_count"] == 6
    assert manifest["anomalous_with_mask_count"] == 6
    assert sorted(manifest["categories"]) == ["bottle", "cable", "toothbrush"]

    for item in manifest["staged_files"]:
        img_dest = stage_dir / item["staged_relpath"]
        assert img_dest.is_file()
        assert sha256_file(img_dest) == item["staged_sha256"] == item["source_sha256"]
        if item["defect_label"] == "good":
            assert item["staged_mask_relpath"] is None
            assert item["staged_mask_sha256"] is None
        else:
            mask_dest = stage_dir / item["staged_mask_relpath"]
            assert mask_dest.is_file()
            assert sha256_file(mask_dest) == item["staged_mask_sha256"]


def test_patchcore_staging_rejects_missing_anomaly_mask(tmp_path: Path) -> None:
    fx = build_synthetic_patchcore_project(
        tmp_path / "pc_bad_mask",
        allowlist_key="PATCHCORE_A1",
        create_real_checkpoints=False,
        missing_mask_category="cable",
    )
    gate, inv_id = _authorize_and_select_gate(
        root=fx["root"], fx=fx, allowlist_key="PATCHCORE_A1"
    )
    stage_dir = fx["root"] / "staged_pc_bad"
    with pytest.raises((HardenedTestGateError, TestStagingV5Error)):
        gate.stage_protocol_test(
            invocation_id=inv_id,
            allowlist_key="PATCHCORE_A1",
            selection_entries=fx["selection_entries"],
            staging_dir=stage_dir,
        )
    assert not stage_dir.exists()
    assert list(fx["root"].glob("staged_pc_bad.tmp_*")) == []


# ---------------------------------------------------------------------------
# Items 4, 5, 14, 15, 16, 17: Security, tamper detection, state ordering, ledger
# ---------------------------------------------------------------------------

def test_path_traversal_and_escape_rejected(tmp_path: Path) -> None:
    with pytest.raises(TestStagingV5Error):
        resolve_mvtec_mask_relpath("bad/path.png", category="bottle", defect_label="broken_large")

    fx = build_synthetic_patchcore_project(
        tmp_path / "pc_escape",
        allowlist_key="PATCHCORE_A1",
        create_real_checkpoints=False,
    )
    gate, inv_id = _authorize_and_select_gate(
        root=fx["root"], fx=fx, allowlist_key="PATCHCORE_A1"
    )
    # Inject a custom resolver attempting parent directory escape
    gate.mask_relpath_resolver = lambda row: None if row["defect_class"] == "good" else "../../outside_secret.png"
    with pytest.raises(HardenedTestGateError):
        gate.stage_protocol_test(
            invocation_id=inv_id,
            allowlist_key="PATCHCORE_A1",
            selection_entries=fx["selection_entries"],
            staging_dir=fx["root"] / "staged_escape",
        )


def test_duplicate_staging_rejected_and_start_eval_detects_tampered_staged_file(tmp_path: Path) -> None:
    fx = build_synthetic_patchcore_project(
        tmp_path / "pc_tamper",
        allowlist_key="PATCHCORE_A1",
        categories=("bottle",),
        create_real_checkpoints=False,
    )
    gate, inv_id = _authorize_and_select_gate(
        root=fx["root"], fx=fx, allowlist_key="PATCHCORE_A1"
    )
    stage_dir = fx["root"] / "staged_pc_tamper"
    manifest = gate.stage_protocol_test(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A1",
        selection_entries=fx["selection_entries"],
        staging_dir=stage_dir,
    )

    # Duplicate staging in existing dir or re-staging same invocation fails
    with pytest.raises((FileExistsError, HardenedLedgerError, HardenedTestGateError)):
        gate.stage_protocol_test(
            invocation_id=inv_id,
            allowlist_key="PATCHCORE_A1",
            selection_entries=fx["selection_entries"],
            staging_dir=stage_dir,
        )

    # Tamper with one staged image before start_multi_model_evaluation
    victim_rel = manifest["staged_files"][0]["staged_relpath"]
    (stage_dir / victim_rel).write_bytes(b"TAMPERED_IMAGE_BYTES")

    with pytest.raises(HardenedTestGateError, match="corrupted or tampered"):
        gate.start_multi_model_evaluation(
            invocation_id=inv_id,
            allowlist_key="PATCHCORE_A1",
            selection_entries=fx["selection_entries"],
            staging_dir=stage_dir,
        )


def test_test_gate_state_ordering_and_hmac_ledger_integrity(tmp_path: Path) -> None:
    fx = build_synthetic_patchcore_project(
        tmp_path / "pc_state_order",
        allowlist_key="PATCHCORE_A1",
        categories=("bottle",),
        create_real_checkpoints=False,
    )
    gate = Revision5HardenedTestGate(
        ledger=fx["ledger"],
        run_registry=fx["run_registry"],
        allowlist_specs={"PATCHCORE_A1": fx["spec"]},
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=fx["root"],
    )
    inv_id = gate.authorize_once(
        allowlist_key="PATCHCORE_A1",
        human_authorized_by="Order_Tester",
        authorization_reason="State order check",
    )
    stage_dir = fx["root"] / "staged_order"
    # Cannot stage before selection/calibration verification
    with pytest.raises((HardenedLedgerError, HardenedTestGateError)):
        gate.stage_protocol_test(
            invocation_id=inv_id,
            allowlist_key="PATCHCORE_A1",
            selection_entries=fx["selection_entries"],
            staging_dir=stage_dir,
        )

    gate.verify_and_record_multi_selection(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A1",
        selection_entries=fx["selection_entries"],
    )
    # Cannot start evaluation before TEST_STAGED
    with pytest.raises((HardenedLedgerError, HardenedTestGateError)):
        gate.start_multi_model_evaluation(
            invocation_id=inv_id,
            allowlist_key="PATCHCORE_A1",
            selection_entries=fx["selection_entries"],
            staging_dir=stage_dir,
        )

    gate.stage_protocol_test(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A1",
        selection_entries=fx["selection_entries"],
        staging_dir=stage_dir,
    )
    gate.start_multi_model_evaluation(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A1",
        selection_entries=fx["selection_entries"],
        staging_dir=stage_dir,
    )
    res_art = fx["root"] / "eval_results.json"
    res_art.write_text(json.dumps({"auroc": 0.91}), encoding="utf-8")
    gate.complete_evaluation(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A1",
        results_artifact_path=res_art,
    )

    events = fx["ledger"].verify_integrity()
    states = [e["body"]["state"] for e in events]
    assert states == [
        "PENDING",
        "AUTHORIZED",
        "CHECKPOINT_SELECTED",
        "CALIBRATION_VERIFIED",
        "TEST_STAGED",
        "EVALUATION_RUNNING",
        "COMPLETED",
    ]

    # Tamper ledger JSONL and confirm HardenedLedgerError + SECURITY_INCIDENT
    raw_lines = fx["ledger"].ledger_path.read_text(encoding="utf-8").splitlines()
    last_obj = json.loads(raw_lines[-1])
    last_obj["body"]["payload"]["results_artifact_sha256"] = "0" * 64
    raw_lines[-1] = json.dumps(last_obj)
    fx["ledger"].ledger_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")

    with pytest.raises(HardenedLedgerError):
        fx["ledger"].verify_integrity()
    assert fx["ledger"].incident_path.is_file()


def test_failure_transitions_ledger_to_failed_requires_review(tmp_path: Path) -> None:
    fx = build_synthetic_patchcore_project(
        tmp_path / "pc_fail_review",
        allowlist_key="PATCHCORE_A1",
        categories=("bottle",),
        create_real_checkpoints=False,
    )
    gate, inv_id = _authorize_and_select_gate(
        root=fx["root"], fx=fx, allowlist_key="PATCHCORE_A1"
    )
    stage_dir = fx["root"] / "staged_fail"
    gate.stage_protocol_test(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A1",
        selection_entries=fx["selection_entries"],
        staging_dir=stage_dir,
    )
    gate.start_multi_model_evaluation(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A1",
        selection_entries=fx["selection_entries"],
        staging_dir=stage_dir,
    )
    gate.fail_evaluation(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A1",
        failure_reason="Simulated evaluator crash",
    )
    events = fx["ledger"].verify_integrity()
    assert events[-1]["body"]["state"] == "FAILED_REQUIRES_REVIEW"


def test_staging_manifest_blocks_symlink_in_source_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = build_synthetic_patchcore_project(
        tmp_path / "pc_symlink",
        allowlist_key="PATCHCORE_A1",
        categories=("bottle",),
        create_real_checkpoints=False,
    )
    gate, inv_id = _authorize_and_select_gate(
        root=fx["root"], fx=fx, allowlist_key="PATCHCORE_A1"
    )
    orig_is_symlink = Path.is_symlink

    def _fake_is_symlink(self: Path) -> bool:
        if self.name == "ng_000.png":
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)
    with pytest.raises(HardenedTestGateError, match="[Ss]ymlink"):
        gate.stage_protocol_test(
            invocation_id=inv_id,
            allowlist_key="PATCHCORE_A1",
            selection_entries=fx["selection_entries"],
            staging_dir=fx["root"] / "staged_symlink",
        )


# ---------------------------------------------------------------------------
# Windows promotion retry, destination protection, failure preservation, ledger recovery
# ---------------------------------------------------------------------------

def test_windows_staging_promotion_retries_transient_permission_error_and_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = build_synthetic_patchcore_project(
        tmp_path / "pc_win_retry",
        allowlist_key="PATCHCORE_A2",
        categories=("bottle",),
        create_real_checkpoints=False,
    )
    gate, inv_id = _authorize_and_select_gate(
        root=fx["root"], fx=fx, allowlist_key="PATCHCORE_A2"
    )
    stage_dir = fx["root"] / "staged_win_ok"

    import os as _os
    real_replace = _os.replace
    calls = {"count": 0}

    def _flaky_replace(src, dst):
        if Path(dst) == stage_dir:
            calls["count"] += 1
            if calls["count"] <= 2:
                err = PermissionError(13, "Access is denied")
                err.winerror = 5
                raise err
        return real_replace(src, dst)

    monkeypatch.setattr(_os, "replace", _flaky_replace)
    monkeypatch.setattr(
        "experiments.csdei_v1.phase7_revision5.hardened_test_staging_v5.time.sleep",
        lambda _s: None,
    )

    manifest = gate.stage_protocol_test(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A2",
        selection_entries=fx["selection_entries"],
        staging_dir=stage_dir,
    )
    assert calls["count"] == 3
    assert manifest["promotion_attempts"] == 3
    assert stage_dir.is_dir()
    assert (stage_dir / "STAGING_MANIFEST.json").is_file()
    assert fx["ledger"].verify_integrity()[-1]["body"]["state"] == "TEST_STAGED"


def test_windows_staging_promotion_fails_closed_and_preserves_prior_tmp_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = build_synthetic_patchcore_project(
        tmp_path / "pc_win_fail",
        allowlist_key="PATCHCORE_A2",
        categories=("bottle",),
        create_real_checkpoints=False,
    )
    gate, inv_id = _authorize_and_select_gate(
        root=fx["root"], fx=fx, allowlist_key="PATCHCORE_A2"
    )
    prior_failed_dir = fx["root"] / ".staged_prev.tmp_failed_evidence"
    prior_failed_dir.mkdir(parents=True, exist_ok=True)
    (prior_failed_dir / "marker.txt").write_text("prior_evidence", encoding="utf-8")

    stage_dir = fx["root"] / "staged_win_fail"
    import os as _os
    real_replace = _os.replace

    def _always_denied(src, dst):
        if Path(dst) == stage_dir:
            err = PermissionError(13, "Access is denied")
            err.winerror = 5
            raise err
        return real_replace(src, dst)

    monkeypatch.setattr(_os, "replace", _always_denied)
    monkeypatch.setattr(
        "experiments.csdei_v1.phase7_revision5.hardened_test_staging_v5.time.sleep",
        lambda _s: None,
    )

    with pytest.raises(TestStagingV5Error, match="Windows staging promotion failed"):
        gate.stage_protocol_test(
            invocation_id=inv_id,
            allowlist_key="PATCHCORE_A2",
            selection_entries=fx["selection_entries"],
            staging_dir=stage_dir,
        )

    assert not stage_dir.exists()
    assert list(fx["root"].glob(".staged_win_fail.tmp_*")) == []
    assert prior_failed_dir.is_dir()
    assert (prior_failed_dir / "marker.txt").read_text(encoding="utf-8") == "prior_evidence"


def test_windows_staging_promotion_refuses_existing_destination(tmp_path: Path) -> None:
    tmp_stage = tmp_path / ".staged.tmp_123"
    tmp_stage.mkdir(parents=True)
    (tmp_stage / "STAGING_MANIFEST.json").write_text("{}", encoding="utf-8")

    existing_dst = tmp_path / "staged_existing"
    existing_dst.mkdir(parents=True)
    (existing_dst / "keep.txt").write_text("do_not_overwrite", encoding="utf-8")

    with pytest.raises(FileExistsError):
        _promote_staging_dir_windows_safe(tmp_stage, existing_dst, max_attempts=3, initial_delay_s=0.0)
    assert (existing_dst / "keep.txt").read_text(encoding="utf-8") == "do_not_overwrite"


def test_ledger_recovery_requires_review_justification_before_reentry(tmp_path: Path) -> None:
    fx = build_synthetic_patchcore_project(
        tmp_path / "pc_recover",
        allowlist_key="PATCHCORE_A2",
        categories=("bottle",),
        create_real_checkpoints=False,
    )
    gate, inv_id = _authorize_and_select_gate(
        root=fx["root"], fx=fx, allowlist_key="PATCHCORE_A2"
    )
    gate.fail_evaluation(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A2",
        failure_reason="Simulated transient WinError 5 before inference",
    )

    # New invocation must be blocked while FAILED_REQUIRES_REVIEW exists
    with pytest.raises(HardenedLedgerError, match="Unreviewed failed invocation"):
        gate.authorize_once(
            allowlist_key="PATCHCORE_A2",
            human_authorized_by="Unauthorized_Retry",
            authorization_reason="Must fail",
        )

    # Transitioning FAILED_REQUIRES_REVIEW -> PENDING without review_justification must fail
    with pytest.raises(HardenedLedgerError, match="review_justification"):
        fx["ledger"].append_event(
            invocation_id=inv_id,
            experiment_id=fx["spec"].experiment_id,
            split_protocol=fx["spec"].protocol,
            state="PENDING",
            payload={"allowlist_key": "PATCHCORE_A2"},
        )

    # Transitioning SAME invocation with explicit review_justification succeeds cleanly
    fx["ledger"].append_event(
        invocation_id=inv_id,
        experiment_id=fx["spec"].experiment_id,
        split_protocol=fx["spec"].protocol,
        state="PENDING",
        payload={
            "allowlist_key": "PATCHCORE_A2",
            "review_justification": "Approved recovery: failed at staging before A2 inference; 14 thresholds intact.",
            "reviewed_by": "project_owner",
        },
    )
    fx["ledger"].append_event(
        invocation_id=inv_id,
        experiment_id=fx["spec"].experiment_id,
        split_protocol=fx["spec"].protocol,
        state="AUTHORIZED",
        payload={"human_authorized_by": "project_owner", "authorization_reason": "Verified A2 recovery"},
    )
    gate.verify_and_record_multi_selection(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A2",
        selection_entries=fx["selection_entries"],
    )
    stage_dir = fx["root"] / "staged_recovered"
    gate.stage_protocol_test(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A2",
        selection_entries=fx["selection_entries"],
        staging_dir=stage_dir,
    )
    gate.start_multi_model_evaluation(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A2",
        selection_entries=fx["selection_entries"],
        staging_dir=stage_dir,
    )
    res_p = fx["root"] / "recovered_res.json"
    res_p.write_text('{"status": "ok"}', encoding="utf-8")
    gate.complete_evaluation(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A2",
        results_artifact_path=res_p,
    )
    evts = fx["ledger"].verify_integrity()
    assert evts[-1]["body"]["state"] == "COMPLETED"
    assert evts[-1]["body"]["invocation_id"] == inv_id


def test_runner_cli_recovery_validation_rejects_partial_recovery_args(tmp_path: Path) -> None:
    from experiments.csdei_v1.phase7_revision5.test_evaluation_runner_v5 import (
        TestEvaluationRunnerV5Error,
        execute_sealed_test_evaluation_v5,
    )

    with pytest.raises(TestEvaluationRunnerV5Error, match="recover_invocation_id and review_justification"):
        execute_sealed_test_evaluation_v5(
            allowlist_key="PATCHCORE_A2",
            human_authorized_by="project_owner",
            authorization_reason="Check partial recovery arg validation",
            recover_invocation_id="inv_phase6c_patchcore_a2_normal_cal_v1_c9cc42983a",
            review_justification=None,
            project_root=tmp_path,
        )
