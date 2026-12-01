"""Adversarial, Multi-Process Concurrency, Tamper & Recovery Tests (Phase 6C Revision 3).

All tests use strictly synthetic temporary fixtures under pytest's tmp_path.
Zero real datasets, zero real test images, zero training runs, and zero mutations
to canonical_model_registry.json or prior phase directories.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import inspect
import json
import multiprocessing
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    ApprovedMaterializationSpec,
    _execute_atomic_materialization,
)
from experiments.csdei_v1.phase6C_revision2.training_preflight_v2 import (
    PreflightV2Error,
    PreflightV2Limits,
    RamOverrideAuthorization,
)
from experiments.csdei_v1.phase6C_revision3.append_run_registry import (
    AppendOnlyRunRegistry,
    RunRegistryError,
)
from experiments.csdei_v1.phase6C_revision3.checkpoint_selection_evidence import (
    CheckpointSelectionError,
    create_and_register_selection_record,
    verify_selection_record,
)
from experiments.csdei_v1.phase6C_revision3.hardened_materializer import (
    HardenedMaterializerError,
    materialize_hardened_dataset,
    verify_hardened_workspace,
)
from experiments.csdei_v1.phase6C_revision3.hardened_test_gate import (
    HardenedTestGate,
    HardenedTestGateError,
)
from experiments.csdei_v1.phase6C_revision3.hardened_test_ledger import (
    HardenedLedgerError,
    HardenedTestLedger,
    TerminalSecurityIncidentError,
)
from experiments.csdei_v1.phase6C_revision3.hardened_training_preflight import (
    run_hardened_training_preflight,
)
from experiments.csdei_v1.phase6C_revision3.immutable_baseline_registry import (
    PINNED_BASELINE_REGISTRY_SHA256,
    ImmutableBaselineRegistryError,
    load_immutable_baseline_registry,
    verify_baseline_registry_intact,
)
from experiments.csdei_v1.phase6C_revision3.patchcore_a2_calibration_evidence import (
    PatchCoreA2CalibrationError,
    calibrate_and_register_a2,
)
from experiments.csdei_v1.phase6C_revision3.seed_replication_gate import (
    HumanReplicationApproval,
    SeedReplicationGateError,
    verify_seed42_for_replication,
)
from experiments.csdei_v1.phase6C_revision3.workspace_integrity_verifier import (
    WorkspaceIntegrityError,
    verify_workspace_full,
)
from scripts.registry.canonical_registry import sha256_file

REV3_DIR = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6C_revision3"
BASELINE_REG_PATH = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6B_revision1" / "canonical_model_registry.json"


# ---------------------------------------------------------------------------
# Top-level picklable worker functions for true OS multi-process tests
# ---------------------------------------------------------------------------

def _mp_worker_authorize(args: tuple[str, str, str, str, str, str, str, str, str, int]) -> tuple[bool, str]:
    (
        ledger_p,
        anchor_p,
        key_p,
        incident_p,
        locks_dir,
        run_reg_p,
        exp_id,
        protocol,
        cfg_sha,
        worker_idx,
    ) = args
    # Build identical lightweight spec inside child process
    root = Path(run_reg_p).parent
    m_p = root / "manifest.csv"
    spec = ApprovedMaterializationSpec(
        allowlist_key="SYNTH_TEST",
        experiment_id=exp_id,
        protocol=protocol,
        config_relpath="cfg.yaml",
        expected_config_sha256=cfg_sha,
        manifest_relpath="manifest.csv",
        expected_manifest_sha256=sha256_file(m_p),
        default_dest_relpath="ws",
        expected_train_images=2,
        expected_cal_images=1,
        expected_test_excluded=2,
    )
    ledger = HardenedTestLedger(
        ledger_path=Path(ledger_p),
        anchor_path=Path(anchor_p),
        key_path=Path(key_p),
        incident_path=Path(incident_p),
        locks_dir=Path(locks_dir),
    )
    run_reg = AppendOnlyRunRegistry(
        registry_path=Path(run_reg_p),
        experiment_id=exp_id,
        split_protocol=protocol,
        parent_baseline_registry_hash=PINNED_BASELINE_REGISTRY_SHA256,
        experiment_config_hash=cfg_sha,
        project_root=root,
    )
    gate = HardenedTestGate(
        ledger=ledger,
        run_registry=run_reg,
        allowlist_specs={"SYNTH_TEST": spec},
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=root,
    )
    try:
        inv_id = gate.authorize_once(
            allowlist_key="SYNTH_TEST",
            human_authorized_by=f"auditor_{worker_idx}",
            authorization_reason="simultaneous race test",
            invocation_id=f"inv_worker_{worker_idx}",
        )
        return True, inv_id
    except HardenedLedgerError as exc:
        return False, str(exc)


def _mp_worker_register_record(args: tuple[str, str, str, str, str, int]) -> tuple[bool, str]:
    run_reg_p, exp_id, protocol, cfg_sha, root_p, idx = args
    reg = AppendOnlyRunRegistry(
        registry_path=Path(run_reg_p),
        experiment_id=exp_id,
        split_protocol=protocol,
        parent_baseline_registry_hash=PINNED_BASELINE_REGISTRY_SHA256,
        experiment_config_hash=cfg_sha,
        project_root=Path(root_p),
    )
    rec = {
        "record_id": f"rec_worker_{idx:03d}_{uuid.uuid4().hex[:6]}",
        "worker": idx,
        "status": "OK",
    }
    sha = reg.register_entries(records=[rec])
    return True, f"{rec['record_id']}:{sha}"


# ---------------------------------------------------------------------------
# Synthetic isolated fixture builder
# ---------------------------------------------------------------------------

def _make_synthetic_bundle(
    tmp_path: Path,
    *,
    protocol: str = "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
    exp_id: str = "synth_patchcore_a2_seed42",
    allowlist_key: str = "PATCHCORE_A2",
    n_train: int = 2,
    n_cal: int = 24,
    n_test: int = 2,
    include_toothbrush: bool = False,
) -> dict:
    root = tmp_path / "synth_repo"
    root.mkdir(parents=True, exist_ok=True)

    # Synthetic images (tiny unique byte payloads)
    img_dir = root / "synth_data"
    img_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    cal_scores_list = []

    def _mk_img(name: str, payload: bytes) -> tuple[str, str]:
        p = img_dir / name
        p.write_bytes(payload)
        return p.relative_to(root).as_posix(), sha256_file(p)

    for i in range(n_train):
        rel, sh = _mk_img(f"train_{i}.png", f"SYNTH_PNG_TRAIN_{i}_{uuid.uuid4().hex}".encode())
        manifest_rows.append(
            {
                "image_id": f"tr_{i}",
                "source_image_id": f"tr_{i}",
                "category": "bottle",
                "defect_class": "good",
                "defect_label": "good",
                "split": "train",
                "relative_path": rel,
                "image_path": rel,
                "sha256": sh,
                "eligible_patchcore_normal_train": "True",
                "eligible_patchcore_cal_val": "False",
                "eligible_final_eval": "False",
                "partition_role": "train_normal",
            }
        )

    for i in range(n_cal):
        cat = "toothbrush" if (include_toothbrush and i < 2) else "bottle"
        rel, sh = _mk_img(f"cal_{cat}_{i}.png", f"SYNTH_PNG_CAL_{cat}_{i}".encode())
        img_id = f"cal_{cat}_{i}"
        manifest_rows.append(
            {
                "image_id": img_id,
                "source_image_id": img_id,
                "category": cat,
                "defect_class": "good",
                "defect_label": "good",
                "split": "cal_val",
                "relative_path": rel,
                "image_path": rel,
                "sha256": sh,
                "eligible_patchcore_normal_train": "False",
                "eligible_patchcore_cal_val": "True",
                "eligible_final_eval": "False",
                "partition_role": "cal_normal",
            }
        )
        cal_scores_list.append(
            {
                "image_id": img_id,
                "source_sha256": sh,
                "score": 0.1 + 0.01 * i,
            }
        )

    for i in range(n_test):
        rel, sh = _mk_img(f"test_{i}.png", f"SYNTH_PNG_TEST_{i}".encode())
        img_id = f"te_{i}"
        manifest_rows.append(
            {
                "image_id": img_id,
                "source_image_id": img_id,
                "category": "bottle",
                "defect_class": "broken_large",
                "defect_label": "broken_large",
                "split": "test",
                "relative_path": rel,
                "image_path": rel,
                "sha256": sh,
                "eligible_patchcore_normal_train": "False",
                "eligible_patchcore_cal_val": "False",
                "eligible_final_eval": "True",
                "partition_role": "final_test",
            }
        )

    manifest_p = root / "manifest.csv"
    with manifest_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)
    manifest_sha = sha256_file(manifest_p)

    # Synthetic config matching preflight & spec requirements
    cfg_p = root / "cfg.yaml"
    cfg_doc = {
        "experiment_id": exp_id,
        "governance": {
            "split_protocol": protocol,
            "canonical_registry_path": "experiments/csdei_v1/phase6B_revision1/canonical_model_registry.json",
            "canonical_registry_sha256": PINNED_BASELINE_REGISTRY_SHA256,
        },
        "model": {"preprocessing_configuration_id": "patchcore_mvtec_256_rgb_v1"},
        "resources": {"device_policy": "auto", "num_workers": 0},
        "training": {"cache": False, "workers": 0, "multi_scale": False},
    }
    cfg_p.write_text(yaml.safe_dump(cfg_doc, sort_keys=False), encoding="utf-8")
    cfg_sha = sha256_file(cfg_p)

    # Synthetic trained checkpoint
    ckpt_p = root / "checkpoints" / "model.pt"
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    ckpt_p.write_bytes(b"SYNTH_TRAINED_PATCHCORE_MEMORY_BANK_V1")
    ckpt_sha = sha256_file(ckpt_p)

    run_reg = AppendOnlyRunRegistry(
        registry_path=root / "run_registry.json",
        experiment_id=exp_id,
        split_protocol=protocol,
        parent_baseline_registry_hash=PINNED_BASELINE_REGISTRY_SHA256,
        experiment_config_hash=cfg_sha,
        project_root=root,
    )
    model_id = f"{exp_id}_bottle_seed42"
    run_reg.register_entries(
        models=[
            {
                "model_id": model_id,
                "model_family": "patchcore",
                "architecture": "Patchcore",
                "model_version": "anomalib_2.5.0",
                "checkpoint_path": "checkpoints/model.pt",
                "checkpoint_sha256": ckpt_sha,
                "category": "bottle",
                "dataset_id": "synth_mvtec",
                "dataset_manifest_hash": manifest_sha,
                "split_protocol": protocol,
                "training_split": "train",
                "calibration_split": "cal_val",
                "evaluation_split": "test",
                "training_seed": 42,
                "input_resolution": "256x256_centercrop_224",
                "preprocessing_configuration": "patchcore_mvtec_256_rgb_v1",
                "class_mapping_hash": "0" * 64,
                "scaler_reference": None,
                "threshold_reference": None,
                "calibration_method": "empirical_normal_quantile_strict_gt_alpha_0.05",
                "training_provenance": {"seed": 42, "synthetic": True},
                "artifact_eligibility": "CLEAN_TRAINED_CHECKPOINT",
                "creation_timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "software_versions": {"python": "3.12.0", "anomalib": "2.5.0"},
            }
        ]
    )

    scores_p = root / "cal_val_scores.json"
    scores_p.write_text(
        json.dumps(
            {
                "model_id": model_id,
                "split_protocol": protocol,
                "manifest_sha256": manifest_sha,
                "scores": cal_scores_list,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    spec = ApprovedMaterializationSpec(
        allowlist_key=allowlist_key,
        experiment_id=exp_id,
        protocol=protocol,
        config_relpath="cfg.yaml",
        expected_config_sha256=cfg_sha,
        manifest_relpath="manifest.csv",
        expected_manifest_sha256=manifest_sha,
        default_dest_relpath="workspace",
        expected_train_images=n_train,
        expected_cal_images=n_cal,
        expected_test_excluded=n_test,
    )

    return {
        "root": root,
        "spec": spec,
        "cfg_sha": cfg_sha,
        "manifest_sha": manifest_sha,
        "ckpt_p": ckpt_p,
        "model_id": model_id,
        "run_reg": run_reg,
        "scores_p": scores_p,
        "manifest_rows": manifest_rows,
    }


# ---------------------------------------------------------------------------
# 1. Production surface cleanliness & immutable baseline check
# ---------------------------------------------------------------------------

def test_no_rows_override_for_test_only_in_production() -> None:
    sig_stage = inspect.signature(HardenedTestGate.stage_final_test)
    assert "rows_override_for_test_only" not in sig_stage.parameters
    assert "rows_override_for_test_only" not in inspect.signature(materialize_hardened_dataset).parameters
    assert "rows_limit" not in inspect.signature(materialize_hardened_dataset).parameters
    assert "manifest_path" not in inspect.signature(materialize_hardened_dataset).parameters

    for pyf in REV3_DIR.glob("*.py"):
        if pyf.name == "concurrency_and_recovery_tests.py":
            continue
        tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                arg_names = [a.arg for a in node.args.args + node.args.kwonlyargs]
                assert "rows_override_for_test_only" not in arg_names, f"Found banned arg in {pyf}:{node.name}"


def test_immutable_baseline_registry_intact_and_tamper_rejected(tmp_path: Path) -> None:
    live_sha = verify_baseline_registry_intact()
    assert live_sha == PINNED_BASELINE_REGISTRY_SHA256
    creg = load_immutable_baseline_registry()
    assert len(creg._entries) > 0

    tampered = tmp_path / "canonical_model_registry.json"
    tampered.write_text(BASELINE_REG_PATH.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ImmutableBaselineRegistryError):
        verify_baseline_registry_intact(registry_path=tampered)


# ---------------------------------------------------------------------------
# 2. Multi-process concurrency: authorization & append-only run registry
# ---------------------------------------------------------------------------

def test_multiprocess_simultaneous_test_authorization_only_one_wins(tmp_path: Path) -> None:
    b = _make_synthetic_bundle(tmp_path, n_train=2, n_cal=1, n_test=2)
    root = b["root"]
    args_list = [
        (
            str(root / "ledger.jsonl"),
            str(root / "audit_anchor.json"),
            str(root / "ledger_hmac.key"),
            str(root / "SECURITY_INCIDENT.json"),
            str(root / "locks"),
            str(b["run_reg"].registry_path),
            b["spec"].experiment_id,
            b["spec"].protocol,
            b["cfg_sha"],
            i,
        )
        for i in range(4)
    ]
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as pool:
        results = list(pool.map(_mp_worker_authorize, args_list))

    successes = [r for r in results if r[0]]
    failures = [r for r in results if not r[0]]
    assert len(successes) == 1, f"Expected strictly 1 winner, got {results}"
    assert len(failures) == 3

    ledger = HardenedTestLedger(
        ledger_path=root / "ledger.jsonl",
        anchor_path=root / "audit_anchor.json",
        key_path=root / "ledger_hmac.key",
        incident_path=root / "SECURITY_INCIDENT.json",
        locks_dir=root / "locks",
    )
    events = ledger.verify_integrity()
    assert len(events) == 2
    assert [e["body"]["state"] for e in events] == ["PENDING", "AUTHORIZED"]


def test_multiprocess_concurrent_run_registry_updates_zero_lost_updates(tmp_path: Path) -> None:
    b = _make_synthetic_bundle(tmp_path, n_train=2, n_cal=1, n_test=2)
    root = b["root"]
    run_reg: AppendOnlyRunRegistry = b["run_reg"]
    n_workers = 6
    args_list = [
        (
            str(run_reg.registry_path),
            b["spec"].experiment_id,
            b["spec"].protocol,
            b["cfg_sha"],
            str(root),
            i,
        )
        for i in range(n_workers)
    ]
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as pool:
        results = list(pool.map(_mp_worker_register_record, args_list))

    assert all(ok for ok, _ in results)
    doc = run_reg.verify_and_load()
    assert len(doc["models"]) == 1
    assert len(doc["records"]) == n_workers
    assert len(doc["chain"]) == 1 + n_workers
    assert run_reg.detect_incomplete_updates() == []


# ---------------------------------------------------------------------------
# 3. Atomic crash simulation & recovery
# ---------------------------------------------------------------------------

def test_run_registry_simulated_crash_before_replace_and_recovery(tmp_path: Path) -> None:
    b = _make_synthetic_bundle(tmp_path, n_train=2, n_cal=1, n_test=2)
    run_reg: AppendOnlyRunRegistry = b["run_reg"]
    pre_sha = sha256_file(run_reg.registry_path)

    with pytest.raises(RuntimeError, match="Simulated crash"):
        run_reg.register_entries(
            records=[{"record_id": "rec_crash_test"}],
            simulate_crash_before_replace=True,
        )

    # Prior committed registry remained untouched
    assert sha256_file(run_reg.registry_path) == pre_sha
    leftovers = run_reg.detect_incomplete_updates()
    assert len(leftovers) == 1

    # Fail-closed until explicit recovery clears leftover staging files
    with pytest.raises(RunRegistryError, match="Incomplete temp update"):
        run_reg.verify_and_load()

    archived = run_reg.recover_incomplete_updates(archive_dir=b["root"] / "recovered_tmp")
    assert len(archived) == 1
    assert run_reg.detect_incomplete_updates() == []
    doc = run_reg.verify_and_load()
    assert len(doc["models"]) == 1
    assert len(doc["records"]) == 0


# ---------------------------------------------------------------------------
# 4. Deleted/tampered ledger & anchor -> TERMINAL_SECURITY_INCIDENT
# ---------------------------------------------------------------------------

def test_deleted_or_tampered_ledger_triggers_terminal_security_incident(tmp_path: Path) -> None:
    root = tmp_path / "sec"
    ledger = HardenedTestLedger(
        ledger_path=root / "ledger.jsonl",
        anchor_path=root / "audit_anchor.json",
        key_path=root / "ledger_hmac.key",
        incident_path=root / "SECURITY_INCIDENT.json",
        locks_dir=root / "locks",
    )
    ledger.append_event(
        invocation_id="inv_1",
        experiment_id="exp_1",
        split_protocol="PROTO",
        state="PENDING",
        payload={"a": 1},
    )
    anchor_backup = (root / "audit_anchor.json").read_bytes()
    anchor_sha = hashlib.sha256(anchor_backup).hexdigest()

    # Delete ledger file after initialization -> NEVER recreates empty replacement!
    (root / "ledger.jsonl").unlink()
    with pytest.raises(TerminalSecurityIncidentError):
        ledger.verify_integrity()
    assert (root / "SECURITY_INCIDENT.json").is_file()
    assert not (root / "ledger.jsonl").exists()

    # Subsequent calls remain permanently locked even with deleted ledger
    with pytest.raises(TerminalSecurityIncidentError):
        ledger.append_event(
            invocation_id="inv_2",
            experiment_id="exp_1",
            split_protocol="PROTO",
            state="PENDING",
            payload={"a": 2},
        )


def test_tampered_anchor_and_human_reviewed_recovery(tmp_path: Path) -> None:
    root = tmp_path / "sec_rec"
    ledger = HardenedTestLedger(
        ledger_path=root / "ledger.jsonl",
        anchor_path=root / "audit_anchor.json",
        key_path=root / "ledger_hmac.key",
        incident_path=root / "SECURITY_INCIDENT.json",
        locks_dir=root / "locks",
    )
    ledger.append_event(
        invocation_id="inv_1",
        experiment_id="exp_1",
        split_protocol="PROTO",
        state="PENDING",
        payload={"ok": True},
    )
    valid_anchor_bytes = (root / "audit_anchor.json").read_bytes()
    valid_anchor_sha = hashlib.sha256(valid_anchor_bytes).hexdigest()

    # Tamper anchor
    (root / "audit_anchor.json").write_text('{"body":{"latest_seq":999,"latest_event_sha256":"' + "0" * 64 + '"},"anchor_hmac":"' + "0" * 64 + '"}', encoding="utf-8")
    with pytest.raises(TerminalSecurityIncidentError):
        ledger.verify_integrity()

    # Restore valid anchor and complete documented human review recovery
    (root / "audit_anchor.json").write_bytes(valid_anchor_bytes)
    rec = ledger.human_reviewed_recovery(
        reviewer="Principal_Auditor",
        reason="Restored verified external anchor backup",
        verified_independent_anchor_sha256=valid_anchor_sha,
    )
    assert rec["recovered"] is True
    assert len(ledger.verify_integrity()) == 1


# ---------------------------------------------------------------------------
# 5. Empty synthetic test manifest rejection & pre-stage/eval tamper checks
# ---------------------------------------------------------------------------

def test_hardened_test_gate_rejects_empty_test_manifest(tmp_path: Path) -> None:
    b = _make_synthetic_bundle(tmp_path, n_train=2, n_cal=1, n_test=2)
    root = b["root"]
    bad_spec = ApprovedMaterializationSpec(
        allowlist_key="EMPTY_TEST",
        experiment_id=b["spec"].experiment_id,
        protocol=b["spec"].protocol,
        config_relpath="cfg.yaml",
        expected_config_sha256=b["cfg_sha"],
        manifest_relpath="manifest.csv",
        expected_manifest_sha256=b["manifest_sha"],
        default_dest_relpath="ws",
        expected_train_images=2,
        expected_cal_images=1,
        expected_test_excluded=0,
    )
    ledger = HardenedTestLedger(
        ledger_path=root / "ledger.jsonl",
        anchor_path=root / "audit_anchor.json",
        key_path=root / "ledger_hmac.key",
    )
    gate = HardenedTestGate(
        ledger=ledger,
        run_registry=b["run_reg"],
        allowlist_specs={"EMPTY_TEST": bad_spec},
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=root,
    )
    with pytest.raises(HardenedTestGateError, match="expected_test_excluded must be > 0"):
        gate.authorize_once(
            allowlist_key="EMPTY_TEST",
            human_authorized_by="auditor",
            authorization_reason="should fail",
        )


def test_hardened_test_gate_full_flow_and_tamper_reverification(tmp_path: Path) -> None:
    # A: Clean full flow with A2 calibration -> selection -> pre-stage check -> stage -> pre-eval check -> complete
    b = _make_synthetic_bundle(tmp_path / "clean", n_train=2, n_cal=24, n_test=2, include_toothbrush=True)
    root = b["root"]
    cal_rec_p = root / "a2_calibration_record.json"
    cal_rec = calibrate_and_register_a2(
        run_registry=b["run_reg"],
        model_id=b["model_id"],
        cal_val_scores_path=b["scores_p"],
        threshold_output_dir=root / "thresholds",
        calibration_record_path=cal_rec_p,
        spec_override=b["spec"],
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=root,
    )
    assert cal_rec["categories"]["bottle"]["status"] == "CALIBRATED"
    assert cal_rec["categories"]["toothbrush"]["status"] == "NOT_CALIBRATABLE_AT_TARGET_ALPHA"

    sel_p = root / "selection_record.json"
    create_and_register_selection_record(
        run_registry=b["run_reg"],
        allowlist_key="PATCHCORE_A2",
        model_id=b["model_id"],
        selection_metric="cal_val/bottle_threshold_frr",
        selection_value=cal_rec["categories"]["bottle"]["observed_cal_val_false_reject_rate"],
        best_epoch=0,
        cal_val_result_artifact_path=b["scores_p"],
        selection_record_path=sel_p,
        calibration_record_id=cal_rec["record_id"],
        calibration_record_sha256=cal_rec["record_sha256"],
        spec_override=b["spec"],
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=root,
    )

    ledger = HardenedTestLedger(
        ledger_path=root / "ledger.jsonl",
        anchor_path=root / "audit_anchor.json",
        key_path=root / "ledger_hmac.key",
    )
    gate = HardenedTestGate(
        ledger=ledger,
        run_registry=b["run_reg"],
        allowlist_specs={"PATCHCORE_A2": b["spec"]},
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=root,
    )
    inv_id = gate.authorize_once(
        allowlist_key="PATCHCORE_A2",
        human_authorized_by="Principal_Auditor",
        authorization_reason="Synthetic Rev3 validation",
    )
    gate.verify_and_record_checkpoint_and_calibration(
        invocation_id=inv_id, allowlist_key="PATCHCORE_A2", selection_record_path=sel_p
    )
    stage_dir = root / "staged_test"
    st_manifest = gate.stage_final_test(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A2",
        selection_record_path=sel_p,
        staging_dir=stage_dir,
    )
    assert st_manifest["staged_count"] == 2
    gate.start_evaluation(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A2",
        selection_record_path=sel_p,
        staging_dir=stage_dir,
    )
    res_p = root / "eval_results.json"
    res_p.write_text('{"synthetic": true}', encoding="utf-8")
    gate.complete_evaluation(invocation_id=inv_id, allowlist_key="PATCHCORE_A2", results_artifact_path=res_p)
    assert ledger.get_invocation_state(inv_id) == "COMPLETED"

    # B: Pre-staging tamper (modify checkpoint bytes right before stage_final_test)
    b2 = _make_synthetic_bundle(tmp_path / "tamper", n_train=2, n_cal=24, n_test=2)
    r2 = b2["root"]
    c2 = calibrate_and_register_a2(
        run_registry=b2["run_reg"],
        model_id=b2["model_id"],
        cal_val_scores_path=b2["scores_p"],
        threshold_output_dir=r2 / "thresholds",
        calibration_record_path=r2 / "a2_cal.json",
        spec_override=b2["spec"],
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=r2,
    )
    sel2 = r2 / "sel2.json"
    create_and_register_selection_record(
        run_registry=b2["run_reg"],
        allowlist_key="PATCHCORE_A2",
        model_id=b2["model_id"],
        selection_metric="cal_val/bottle_frr",
        selection_value=0.04,
        best_epoch=0,
        cal_val_result_artifact_path=b2["scores_p"],
        selection_record_path=sel2,
        calibration_record_id=c2["record_id"],
        calibration_record_sha256=c2["record_sha256"],
        spec_override=b2["spec"],
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=r2,
    )
    ledger2 = HardenedTestLedger(
        ledger_path=r2 / "ledger.jsonl",
        anchor_path=r2 / "audit_anchor.json",
        key_path=r2 / "ledger_hmac.key",
    )
    gate2 = HardenedTestGate(
        ledger=ledger2,
        run_registry=b2["run_reg"],
        allowlist_specs={"PATCHCORE_A2": b2["spec"]},
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=r2,
    )
    inv2 = gate2.authorize_once(
        allowlist_key="PATCHCORE_A2",
        human_authorized_by="Principal_Auditor",
        authorization_reason="Tamper test",
    )
    gate2.verify_and_record_checkpoint_and_calibration(
        invocation_id=inv2, allowlist_key="PATCHCORE_A2", selection_record_path=sel2
    )
    # Tamper checkpoint byte on disk before staging
    b2["ckpt_p"].write_bytes(b"TAMPERED_CHECKPOINT_BYTES")
    with pytest.raises(CheckpointSelectionError, match="SHA-256 mismatch"):
        gate2.stage_final_test(
            invocation_id=inv2,
            allowlist_key="PATCHCORE_A2",
            selection_record_path=sel2,
            staging_dir=r2 / "staged_test",
        )


# ---------------------------------------------------------------------------
# 6. Full workspace disk re-scan & materializer rejection
# ---------------------------------------------------------------------------

def test_workspace_integrity_verifier_catches_extra_missing_modified_files(tmp_path: Path) -> None:
    b = _make_synthetic_bundle(tmp_path, n_train=2, n_cal=2, n_test=2)
    root = b["root"]
    ws_dir = root / "workspace"
    _execute_atomic_materialization(
        spec=b["spec"],
        dest_root=ws_dir,
        project_root=root,
        rows=b["manifest_rows"],
        inv_fingerprint="synth_fp",
    )
    res = verify_workspace_full(allowlist_key="PATCHCORE_A2", workspace_dir=ws_dir, spec_override=b["spec"])
    assert res["verified_file_count"] == 4

    # Extra file rejected
    rogue = ws_dir / "bottle" / "train" / "good" / "rogue.png"
    rogue.write_bytes(b"ROGUE")
    with pytest.raises(WorkspaceIntegrityError, match="Extra unexpected"):
        verify_workspace_full(allowlist_key="PATCHCORE_A2", workspace_dir=ws_dir, spec_override=b["spec"])
    rogue.unlink()

    # Modified image byte rejected even when metadata counts remain identical
    img_files = sorted((ws_dir / "bottle" / "train" / "good").glob("*.png"))
    orig_bytes = img_files[0].read_bytes()
    img_files[0].write_bytes(b"MODIFIED_IMAGE_CONTENT")
    with pytest.raises(WorkspaceIntegrityError, match="Post-materialization modification"):
        verify_workspace_full(allowlist_key="PATCHCORE_A2", workspace_dir=ws_dir, spec_override=b["spec"])

    # Missing file rejected
    img_files[0].unlink()
    with pytest.raises(WorkspaceIntegrityError, match="Missing expected"):
        verify_workspace_full(allowlist_key="PATCHCORE_A2", workspace_dir=ws_dir, spec_override=b["spec"])

    # Unapproved allowlist key rejected by hardened_materializer
    with pytest.raises(HardenedMaterializerError):
        materialize_hardened_dataset("UNAPPROVED_KEY", dest_root=tmp_path / "bad_ws")


# ---------------------------------------------------------------------------
# 7. PatchCore A2 bad provenance / NaN / test leakage + Selection TBD rejection
# ---------------------------------------------------------------------------

def test_patchcore_a2_calibration_and_selection_rejects_contamination_and_nan(tmp_path: Path) -> None:
    b = _make_synthetic_bundle(tmp_path, n_train=2, n_cal=22, n_test=2)
    root = b["root"]

    # Test image leaked into cal_val_scores -> rejected
    bad_scores = root / "bad_scores.json"
    doc = json.loads(b["scores_p"].read_text(encoding="utf-8"))
    doc_leak = dict(doc)
    doc_leak["scores"] = doc["scores"][:-1] + [{"image_id": "te_0", "score": 0.5}]
    bad_scores.write_text(json.dumps(doc_leak), encoding="utf-8")
    with pytest.raises(PatchCoreA2CalibrationError, match="CONTAMINATION"):
        calibrate_and_register_a2(
            run_registry=b["run_reg"],
            model_id=b["model_id"],
            cal_val_scores_path=bad_scores,
            threshold_output_dir=root / "t_bad",
            calibration_record_path=root / "c_bad.json",
            spec_override=b["spec"],
            baseline_registry_path=BASELINE_REG_PATH,
            project_root=root,
        )

    # NaN score rejected
    doc_nan = dict(doc)
    doc_nan["scores"] = doc["scores"][:-1] + [{"image_id": doc["scores"][-1]["image_id"], "score": float("nan")}]
    bad_scores.write_text(json.dumps(doc_nan), encoding="utf-8").__str__()  # write NaN JSON literally
    with pytest.raises(PatchCoreA2CalibrationError, match="Non-finite"):
        calibrate_and_register_a2(
            run_registry=b["run_reg"],
            model_id=b["model_id"],
            cal_val_scores_path=bad_scores,
            threshold_output_dir=root / "t_nan",
            calibration_record_path=root / "c_nan.json",
            spec_override=b["spec"],
            baseline_registry_path=BASELINE_REG_PATH,
            project_root=root,
        )

    # Selection metric "TBD" or NaN rejected
    cal_rec = calibrate_and_register_a2(
        run_registry=b["run_reg"],
        model_id=b["model_id"],
        cal_val_scores_path=b["scores_p"],
        threshold_output_dir=root / "t_ok",
        calibration_record_path=root / "c_ok.json",
        spec_override=b["spec"],
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=root,
    )
    with pytest.raises(CheckpointSelectionError, match="TBD"):
        create_and_register_selection_record(
            run_registry=b["run_reg"],
            allowlist_key="PATCHCORE_A2",
            model_id=b["model_id"],
            selection_metric="TBD",
            selection_value=0.5,
            best_epoch=0,
            cal_val_result_artifact_path=b["scores_p"],
            selection_record_path=root / "sel_bad.json",
            calibration_record_id=cal_rec["record_id"],
            calibration_record_sha256=cal_rec["record_sha256"],
            spec_override=b["spec"],
            baseline_registry_path=BASELINE_REG_PATH,
            project_root=root,
        )


# ---------------------------------------------------------------------------
# 8. Seed 42 complete 12-item gate + Preflight 4 GB RAM gate
# ---------------------------------------------------------------------------

def test_seed42_replication_gate_and_preflight_ram_gate(tmp_path: Path) -> None:
    b = _make_synthetic_bundle(tmp_path, n_train=2, n_cal=22, n_test=2)
    root = b["root"]
    ws_dir = root / "workspace"
    _execute_atomic_materialization(
        spec=b["spec"],
        dest_root=ws_dir,
        project_root=root,
        rows=b["manifest_rows"],
        inv_fingerprint="synth_fp",
    )
    cal_rec = calibrate_and_register_a2(
        run_registry=b["run_reg"],
        model_id=b["model_id"],
        cal_val_scores_path=b["scores_p"],
        threshold_output_dir=root / "t_ok",
        calibration_record_path=root / "c_ok.json",
        spec_override=b["spec"],
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=root,
    )
    sel_p = root / "sel42.json"
    create_and_register_selection_record(
        run_registry=b["run_reg"],
        allowlist_key="PATCHCORE_A2",
        model_id=b["model_id"],
        selection_metric="cal_val/bottle_frr",
        selection_value=0.04,
        best_epoch=0,
        cal_val_result_artifact_path=b["scores_p"],
        selection_record_path=sel_p,
        calibration_record_id=cal_rec["record_id"],
        calibration_record_sha256=cal_rec["record_sha256"],
        spec_override=b["spec"],
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=root,
    )
    sel_sha = sha256_file(sel_p)

    # Blocked without HumanReplicationApproval
    with pytest.raises(SeedReplicationGateError, match="HumanReplicationApproval is mandatory"):
        verify_seed42_for_replication(
            target_seed=123,
            allowlist_key="PATCHCORE_A2",
            seed42_run_registry=b["run_reg"],
            seed42_selection_record_path=sel_p,
            human_approval=None,
            spec_override=b["spec"],
            baseline_registry_path=BASELINE_REG_PATH,
            project_root=root,
        )

    approval = HumanReplicationApproval(
        approved_by="Lead_Researcher",
        reason="Seed 42 cal_val validated and approved",
        approved_at_utc="2026-11-25T23:00:00+00:00",
        target_seeds=(123, 456),
        seed42_experiment_id=b["spec"].experiment_id,
        seed42_selection_record_sha256=sel_sha,
    )
    ok_gate = verify_seed42_for_replication(
        target_seed=123,
        allowlist_key="PATCHCORE_A2",
        seed42_run_registry=b["run_reg"],
        seed42_selection_record_path=sel_p,
        human_approval=approval,
        spec_override=b["spec"],
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=root,
    )
    assert ok_gate["status"] == "AUTHORIZED"

    # Preflight blocks < 4.0 GB RAM when unapproved, passes cleanly when RAM >= 4.0 GB
    with mock.patch(
        "experiments.csdei_v1.phase6C_revision3.hardened_training_preflight.get_system_ram_gb",
        return_value=(3.2, 16.0),
    ):
        with pytest.raises(PreflightV2Error, match="Insufficient available RAM"):
            run_hardened_training_preflight(
                allowlist_key="PATCHCORE_A2",
                output_dir=root / "new_run_out",
                workspace_dir=ws_dir,
                seed=123,
                limits=PreflightV2Limits(min_free_disk_gb=1.0),
                gpu_lock_path=root / "gpu.lock",
                run_registry=b["run_reg"],
                seed42_run_registry=b["run_reg"],
                seed42_selection_record_path=sel_p,
                human_replication_approval=approval,
                spec_override=b["spec"],
                baseline_registry_path=BASELINE_REG_PATH,
                yolo_config_dir=root / "yolo_cfg",
                project_root=root,
            )

    with mock.patch(
        "experiments.csdei_v1.phase6C_revision3.hardened_training_preflight.get_system_ram_gb",
        return_value=(5.5, 16.0),
    ):
        pf = run_hardened_training_preflight(
            allowlist_key="PATCHCORE_A2",
            output_dir=root / "new_run_out",
            workspace_dir=ws_dir,
            seed=123,
            limits=PreflightV2Limits(min_free_disk_gb=1.0),
            gpu_lock_path=root / "gpu.lock",
            run_registry=b["run_reg"],
            seed42_run_registry=b["run_reg"],
            seed42_selection_record_path=sel_p,
            human_replication_approval=approval,
            spec_override=b["spec"],
            baseline_registry_path=BASELINE_REG_PATH,
            yolo_config_dir=root / "yolo_cfg",
            project_root=root,
        )
        assert pf["status"] == "HARDENED_PREFLIGHT_V3_PASS"
        assert pf["seed_gate"]["status"] == "AUTHORIZED"


# ---------------------------------------------------------------------------
# 9. Additional adversarial checks: deleted anchor, pre-eval staged tamper,
#    missing cal_val_scores, tampered workspace preflight block
# ---------------------------------------------------------------------------

def test_deleted_anchor_triggers_terminal_security_incident(tmp_path: Path) -> None:
    root = tmp_path / "sec_anchor_del"
    ledger = HardenedTestLedger(
        ledger_path=root / "ledger.jsonl",
        anchor_path=root / "audit_anchor.json",
        key_path=root / "ledger_hmac.key",
        incident_path=root / "SECURITY_INCIDENT.json",
        locks_dir=root / "locks",
    )
    ledger.append_event(
        invocation_id="inv_a",
        experiment_id="exp_a",
        split_protocol="PROTO",
        state="PENDING",
        payload={"ok": True},
    )
    (root / "audit_anchor.json").unlink()
    with pytest.raises(TerminalSecurityIncidentError):
        ledger.verify_integrity()
    assert (root / "SECURITY_INCIDENT.json").is_file()


def test_hardened_test_gate_pre_eval_staged_image_tamper_rejected(tmp_path: Path) -> None:
    b = _make_synthetic_bundle(tmp_path, n_train=2, n_cal=22, n_test=2)
    root = b["root"]
    cal_rec = calibrate_and_register_a2(
        run_registry=b["run_reg"],
        model_id=b["model_id"],
        cal_val_scores_path=b["scores_p"],
        threshold_output_dir=root / "thresholds",
        calibration_record_path=root / "cal_rec.json",
        spec_override=b["spec"],
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=root,
    )
    sel_p = root / "sel.json"
    create_and_register_selection_record(
        run_registry=b["run_reg"],
        allowlist_key="PATCHCORE_A2",
        model_id=b["model_id"],
        selection_metric="cal_val/bottle_frr",
        selection_value=0.04,
        best_epoch=0,
        cal_val_result_artifact_path=b["scores_p"],
        selection_record_path=sel_p,
        calibration_record_id=cal_rec["record_id"],
        calibration_record_sha256=cal_rec["record_sha256"],
        spec_override=b["spec"],
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=root,
    )
    ledger = HardenedTestLedger(
        ledger_path=root / "ledger.jsonl",
        anchor_path=root / "audit_anchor.json",
        key_path=root / "ledger_hmac.key",
    )
    gate = HardenedTestGate(
        ledger=ledger,
        run_registry=b["run_reg"],
        allowlist_specs={"PATCHCORE_A2": b["spec"]},
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=root,
    )
    inv_id = gate.authorize_once(
        allowlist_key="PATCHCORE_A2",
        human_authorized_by="Principal_Auditor",
        authorization_reason="Pre-eval tamper test",
    )
    gate.verify_and_record_checkpoint_and_calibration(
        invocation_id=inv_id, allowlist_key="PATCHCORE_A2", selection_record_path=sel_p
    )
    stage_dir = root / "staged_test"
    gate.stage_final_test(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A2",
        selection_record_path=sel_p,
        staging_dir=stage_dir,
    )
    # Tamper one staged test image AFTER TEST_STAGED -> start_evaluation must fail closed
    staged_imgs = sorted((stage_dir / "images").glob("*.png"))
    staged_imgs[0].write_bytes(b"TAMPERED_TEST_IMAGE_ON_DISK")
    with pytest.raises(HardenedTestGateError, match="corrupted or tampered"):
        gate.start_evaluation(
            invocation_id=inv_id,
            allowlist_key="PATCHCORE_A2",
            selection_record_path=sel_p,
            staging_dir=stage_dir,
        )


def test_patchcore_a2_missing_scores_and_preflight_blocks_tampered_workspace(tmp_path: Path) -> None:
    b = _make_synthetic_bundle(tmp_path, n_train=2, n_cal=22, n_test=2)
    root = b["root"]
    with pytest.raises(PatchCoreA2CalibrationError, match="Missing cal_val_scores"):
        calibrate_and_register_a2(
            run_registry=b["run_reg"],
            model_id=b["model_id"],
            cal_val_scores_path=root / "nonexistent_scores.json",
            threshold_output_dir=root / "thresholds",
            calibration_record_path=root / "cal_rec.json",
            spec_override=b["spec"],
            baseline_registry_path=BASELINE_REG_PATH,
            project_root=root,
        )

    ws_dir = root / "workspace"
    _execute_atomic_materialization(
        spec=b["spec"],
        dest_root=ws_dir,
        project_root=root,
        rows=b["manifest_rows"],
        inv_fingerprint="synth_fp",
    )
    # Mutate copied workspace image byte WITHOUT changing COMPLETION_MANIFEST.json
    copied_img = next((ws_dir / "bottle" / "train" / "good").glob("*.png"))
    copied_img.write_bytes(b"TAMPERED_AFTER_COMPLETION")
    with mock.patch(
        "experiments.csdei_v1.phase6C_revision3.hardened_training_preflight.get_system_ram_gb",
        return_value=(6.0, 16.0),
    ):
        with pytest.raises(WorkspaceIntegrityError, match="Post-materialization modification"):
            run_hardened_training_preflight(
                allowlist_key="PATCHCORE_A2",
                output_dir=root / "out_run",
                workspace_dir=ws_dir,
                seed=42,
                limits=PreflightV2Limits(min_free_disk_gb=1.0),
                gpu_lock_path=root / "gpu.lock",
                run_registry=b["run_reg"],
                spec_override=b["spec"],
                baseline_registry_path=BASELINE_REG_PATH,
                yolo_config_dir=root / "yolo_cfg",
                project_root=root,
            )
