"""Phase 6C Revision 4 — Integration, Schema, Deprecation & Concurrency Regression Suite.

All execution checks use isolated temporary synthetic fixtures under pytest's tmp_path or
read-only CSV header/config inspections. Zero models are trained, zero full datasets
are materialized, zero real test images are opened/staged, and the >= 4.0 GB RAM
requirement is never lowered or bypassed.

IMPORTANT (Windows spawn safety):
Module top-level intentionally avoids heavy ML imports (torch/numpy/ultralytics/anomalib)
so multiprocessing `spawn` worker processes start in milliseconds without DLL/memory stalls.
"""

from __future__ import annotations

import csv
import hashlib
import inspect
import json
import math
import multiprocessing
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REV4_DIR = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6C_revision4"
BASELINE_REG_PATH = (
    PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6B_revision1" / "canonical_model_registry.json"
)
PINNED_BASELINE_SHA = "9d9c94f50e03536a9a0b69308a00cf2ee1a67a5a9d8f9db0f268e0af5ccc920d"


def _sha256_file_local(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Lightweight spawn-safe top-level worker functions
# ---------------------------------------------------------------------------

def _spawn_worker_authorize_ledger(
    start_evt: multiprocessing.synchronize.Event,
    ledger_p: str,
    anchor_p: str,
    key_p: str,
    incident_p: str,
    locks_dir: str,
    diag_path: str,
    worker_idx: int,
) -> None:
    t0 = time.perf_counter()
    result: dict[str, object] = {
        "worker_idx": worker_idx,
        "pid": multiprocessing.current_process().pid,
        "acquired": False,
        "error": None,
        "elapsed_ms": 0.0,
    }
    try:
        from experiments.csdei_v1.phase6C_revision3.hardened_test_ledger import (
            HardenedTestLedger,
        )

        if not start_evt.wait(timeout=15.0):
            raise TimeoutError("Start event timeout in child process.")

        ledger = HardenedTestLedger(
            ledger_path=Path(ledger_p),
            anchor_path=Path(anchor_p),
            key_path=Path(key_p),
            incident_path=Path(incident_p),
            locks_dir=Path(locks_dir),
        )
        inv_id = f"inv_race_{worker_idx}"
        ledger.append_event(
            invocation_id=inv_id,
            experiment_id="phase6c_patchcore_a2_normal_cal_v1",
            split_protocol="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
            state="PENDING",
            payload={"worker_idx": worker_idx},
        )
        ledger.append_event(
            invocation_id=inv_id,
            experiment_id="phase6c_patchcore_a2_normal_cal_v1",
            split_protocol="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
            state="AUTHORIZED",
            payload={"human_authorized_by": f"worker_{worker_idx}"},
        )
        result["acquired"] = True
        result["invocation_id"] = inv_id
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        Path(diag_path).write_text(json.dumps(result, indent=2), encoding="utf-8")


def _spawn_worker_append_run_registry(
    start_evt: multiprocessing.synchronize.Event,
    reg_path: str,
    exp_id: str,
    protocol: str,
    cfg_sha: str,
    root_dir: str,
    diag_path: str,
    worker_idx: int,
) -> None:
    t0 = time.perf_counter()
    result: dict[str, object] = {
        "worker_idx": worker_idx,
        "pid": multiprocessing.current_process().pid,
        "committed": False,
        "error": None,
        "elapsed_ms": 0.0,
    }
    try:
        from experiments.csdei_v1.phase6C_revision3.append_run_registry import AppendOnlyRunRegistry

        if not start_evt.wait(timeout=20.0):
            raise TimeoutError("Start event timeout in run_registry worker.")

        reg = AppendOnlyRunRegistry(
            registry_path=Path(reg_path),
            experiment_id=exp_id,
            split_protocol=protocol,
            parent_baseline_registry_hash=PINNED_BASELINE_SHA,
            experiment_config_hash=cfg_sha,
            project_root=Path(root_dir),
        )
        rec = {"record_id": f"rec_w{worker_idx:02d}_{uuid.uuid4().hex[:6]}", "worker_idx": worker_idx}
        new_sha = reg.register_entries(records=[rec])
        result["committed"] = True
        result["record_id"] = rec["record_id"]
        result["registry_sha256"] = new_sha
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        Path(diag_path).write_text(json.dumps(result, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Obsolete Revision 2 runners disabled + Revision 4 APIs clean
# ---------------------------------------------------------------------------

def test_rev2_execution_paths_blocked_and_rev4_excludes_rev2_bypasses() -> None:
    from experiments.csdei_v1.phase6C_revision2 import (
        patchcore_training_runner_v2,
        test_evaluation_runner_v2,
        yolo_training_runner_v2,
    )
    from experiments.csdei_v1.phase6C_revision4.patchcore_a1_runner_v4 import run_patchcore_a1_v4
    from experiments.csdei_v1.phase6C_revision4.patchcore_a2_runner_v4 import run_patchcore_a2_v4
    from experiments.csdei_v1.phase6C_revision4.test_evaluation_runner_v4 import evaluate_final_test_v4
    from experiments.csdei_v1.phase6C_revision4.yolo_protocol_b_runner_v4 import run_yolo_protocol_b_v4

    with pytest.raises(RuntimeError, match="DEPRECATED_EXECUTION_PATH"):
        patchcore_training_runner_v2.run_patchcore_v2("A1", execute=True)
    with pytest.raises(RuntimeError, match="DEPRECATED_EXECUTION_PATH"):
        patchcore_training_runner_v2.run_patchcore_v2("A2", execute=True)
    with pytest.raises(RuntimeError, match="DEPRECATED_EXECUTION_PATH"):
        yolo_training_runner_v2.run_yolo_v2(seed=42, execute=True)
    with pytest.raises(RuntimeError, match="DEPRECATED_EXECUTION_PATH"):
        test_evaluation_runner_v2.execute_test_evaluation_v2(
            gate=None,  # type: ignore[arg-type]
            allowlist_key="PATCHCORE_A1",
            confirmation=None,  # type: ignore[arg-type]
            selection_record_paths=[],
            calibration_record_paths=[],
            staging_dest=Path("unused"),
            eval_fn=lambda **_: {},
        )

    banned_imports = {
        "materialize_experiment_workspace",
        "run_training_preflight_v2",
        "SealedTestGateV2",
        "atomic_register_artifacts",
        "tamper_evident_test_ledger",
    }
    for pyname in (
        "patchcore_a1_runner_v4.py",
        "patchcore_a2_runner_v4.py",
        "yolo_protocol_b_runner_v4.py",
        "test_evaluation_runner_v4.py",
    ):
        src = (REV4_DIR / pyname).read_text(encoding="utf-8")
        for sym in banned_imports:
            assert sym not in src, f"{pyname} references prohibited Revision 2 symbol {sym!r}"

    sig_eval = inspect.signature(evaluate_final_test_v4).parameters
    for banned_param in (
        "rows_override_for_test_only",
        "manifest_path",
        "invocation_id",
        "checkpoint_sha256",
    ):
        assert banned_param not in sig_eval
    assert "ram_override" not in inspect.signature(run_patchcore_a1_v4).parameters
    assert "ram_override" not in inspect.signature(run_patchcore_a2_v4).parameters
    assert "ram_override" not in inspect.signature(run_yolo_protocol_b_v4).parameters


# ---------------------------------------------------------------------------
# 2. Real Phase 6A Revision 1 manifest schema compatibility + synthetic checks
# ---------------------------------------------------------------------------

def test_real_phase6a_revision1_manifests_adapt_cleanly_without_opening_images() -> None:
    from experiments.csdei_v1.phase6C_revision4.approved_manifest_schema_adapter import adapt_approved_manifest

    s_a1, _ = adapt_approved_manifest("PATCHCORE_A1")
    assert s_a1.schema_variant == "PATCHCORE_A1_PARTITION_ROLE_SCHEMA"
    assert (s_a1.train_count, s_a1.cal_val_count, s_a1.test_count) == (3629, 0, 1725)

    s_a2, _ = adapt_approved_manifest("PATCHCORE_A2")
    assert s_a2.schema_variant == "PATCHCORE_A2_PARTITION_ROLE_SCHEMA"
    assert (s_a2.train_count, s_a2.cal_val_count, s_a2.test_count) == (2903, 726, 1725)

    s_b, _ = adapt_approved_manifest("YOLO_PROTOCOL_B")
    assert s_b.schema_variant == "YOLO_PROTOCOL_B_CSDEI_SPLIT_SCHEMA"
    assert (s_b.train_count, s_b.cal_val_count, s_b.test_count) == (3656, 1214, 484)


def test_schema_adapter_synthetic_header_compat_and_rejections() -> None:
    from experiments.csdei_v1.phase6C_revision4.approved_manifest_schema_adapter import (
        ManifestSchemaAdapterError,
        validate_manifest_headers,
    )

    a2_headers = [
        "protocol", "calibration_mode", "calibration_rule", "source_image_id",
        "exact_file_id", "pixel_equiv_id", "physical_specimen_identity_status",
        "relative_path", "sha256", "pixel_sha256", "category", "defect_class",
        "original_mvtec_split", "partition_role", "eligible_patchcore_normal_train",
        "eligible_patchcore_cal_val", "eligible_yolo_train", "eligible_yolo_val",
        "eligible_final_eval", "mask_available", "provenance_status",
    ]
    assert validate_manifest_headers(a2_headers, allowlist_key="PATCHCORE_A2") == "PATCHCORE_A2_PARTITION_ROLE_SCHEMA"

    with pytest.raises(ManifestSchemaAdapterError, match="Ambiguous"):
        validate_manifest_headers(a2_headers + ["csdei_v1_split"], allowlist_key="PATCHCORE_A2")

    with pytest.raises(ManifestSchemaAdapterError, match="missing mandatory columns"):
        validate_manifest_headers([c for c in a2_headers if c != "defect_class"], allowlist_key="PATCHCORE_A2")

    with pytest.raises(ManifestSchemaAdapterError, match="Unknown/unapproved allowlist_key"):
        validate_manifest_headers(a2_headers, allowlist_key="UNKNOWN_PROTOCOL")


# ---------------------------------------------------------------------------
# 3. Revision 4 dry-runs & 4.0 GB RAM gate non-bypass verification
# ---------------------------------------------------------------------------

def test_rev4_dry_runs_verify_controls_and_enforce_4gb_ram_gate() -> None:
    from experiments.csdei_v1.phase6C_revision4.patchcore_a1_runner_v4 import build_patchcore_a1_dry_run_v4
    from experiments.csdei_v1.phase6C_revision4.patchcore_a2_runner_v4 import build_patchcore_a2_dry_run_v4
    from experiments.csdei_v1.phase6C_revision4.test_evaluation_runner_v4 import build_test_evaluation_dry_run_v4
    from experiments.csdei_v1.phase6C_revision4.yolo_protocol_b_runner_v4 import build_yolo_protocol_b_dry_run_v4

    d_a1 = build_patchcore_a1_dry_run_v4()
    assert d_a1["train_batch_size"] == 16 and d_a1["num_workers"] == 0
    assert d_a1["threshold_creation_permitted"] is False
    assert d_a1["ram_gate"]["required_min_avail_ram_gb"] == 4.0
    assert d_a1["ram_gate"]["ram_override_permitted"] is False
    assert d_a1["training_executed"] is False and d_a1["dataset_materialized"] is False

    d_a2 = build_patchcore_a2_dry_run_v4()
    assert d_a2["train_batch_size"] == 8 and d_a2["num_workers"] == 0
    assert d_a2["scaler_policy"] == "NO_MINMAX_OR_ROBUST_SCALER"
    assert d_a2["toothbrush_status"] == "NOT_CALIBRATABLE_AT_TARGET_ALPHA"
    assert d_a2["ram_gate"]["required_min_avail_ram_gb"] == 4.0

    d_yolo = build_yolo_protocol_b_dry_run_v4(seed=42)
    assert d_yolo["expected_nc"] == 73
    assert d_yolo["explicit_train_kwargs"]["imgsz"] == 640
    assert d_yolo["explicit_train_kwargs"]["batch"] == 4
    assert d_yolo["explicit_train_kwargs"]["nbs"] == 64
    assert d_yolo["explicit_train_kwargs"]["workers"] == 0
    assert d_yolo["explicit_train_kwargs"]["cache"] is False
    assert d_yolo["explicit_train_kwargs"]["amp"] is True
    assert d_yolo["explicit_train_kwargs"]["multi_scale"] is False
    assert d_yolo["ram_gate"]["required_min_avail_ram_gb"] == 4.0

    d_eval = build_test_evaluation_dry_run_v4("PATCHCORE_A2")
    assert d_eval["test_gate_opened"] is False
    assert d_eval["test_evaluation_executed"] is False
    assert d_eval["manifest_schema_adapter"]["test_count"] == 1725


# ---------------------------------------------------------------------------
# 4. PatchCore A2 conformal k = ceil((n+1)*(1-alpha)) & final test gate integration
# ---------------------------------------------------------------------------

def test_a2_conformal_calibration_and_schema_adapted_test_eval_runner(tmp_path: Path) -> None:
    import yaml
    from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import ApprovedMaterializationSpec
    from experiments.csdei_v1.phase6C_revision3.append_run_registry import AppendOnlyRunRegistry
    from experiments.csdei_v1.phase6C_revision3.checkpoint_selection_evidence import create_and_register_selection_record
    from experiments.csdei_v1.phase6C_revision3.hardened_test_ledger import HardenedLedgerError, HardenedTestLedger
    from experiments.csdei_v1.phase6C_revision4.patchcore_a2_runner_v4 import calibrate_category_conformal_a2
    from experiments.csdei_v1.phase6C_revision4.test_evaluation_runner_v4 import _execute_eval_with_bound_spec

    root = tmp_path / "synth_repo"
    (root / "synth_data").mkdir(parents=True, exist_ok=True)
    (root / "checkpoints").mkdir(parents=True, exist_ok=True)

    rows = []
    cal_bottle = []
    cal_tooth = []

    def _add_img(name: str, payload: bytes) -> tuple[str, str]:
        p = root / "synth_data" / name
        p.write_bytes(payload)
        return p.relative_to(root).as_posix(), _sha256_file_local(p)

    for i in range(2):
        rel, sh = _add_img(f"tr_{i}.png", f"TR_{i}".encode())
        rows.append({
            "protocol": "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
            "source_image_id": f"src_tr_{i}",
            "relative_path": rel,
            "sha256": sh,
            "category": "bottle",
            "defect_class": "good",
            "partition_role": "memory_bank_train",
            "eligible_patchcore_normal_train": "True",
            "eligible_patchcore_cal_val": "False",
            "eligible_final_eval": "False",
            "provenance_status": "VERIFIED",
        })
    for i in range(20):
        rel, sh = _add_img(f"cal_bottle_{i}.png", f"CB_{i}".encode())
        iid = f"src_cal_bottle_{i}"
        rows.append({
            "protocol": "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
            "source_image_id": iid,
            "relative_path": rel,
            "sha256": sh,
            "category": "bottle",
            "defect_class": "good",
            "partition_role": "normal_only_cal_val",
            "eligible_patchcore_normal_train": "False",
            "eligible_patchcore_cal_val": "True",
            "eligible_final_eval": "False",
            "provenance_status": "VERIFIED",
        })
        cal_bottle.append({"image_id": iid, "source_sha256": sh, "score": 0.1 + 0.02 * i})
    for i in range(12):
        rel, sh = _add_img(f"cal_tooth_{i}.png", f"CT_{i}".encode())
        iid = f"src_cal_tooth_{i}"
        rows.append({
            "protocol": "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
            "source_image_id": iid,
            "relative_path": rel,
            "sha256": sh,
            "category": "toothbrush",
            "defect_class": "good",
            "partition_role": "normal_only_cal_val",
            "eligible_patchcore_normal_train": "False",
            "eligible_patchcore_cal_val": "True",
            "eligible_final_eval": "False",
            "provenance_status": "VERIFIED",
        })
        cal_tooth.append({"image_id": iid, "source_sha256": sh, "score": 0.2 + 0.01 * i})
    for i in range(2):
        rel, sh = _add_img(f"test_{i}.png", f"TE_{i}".encode())
        rows.append({
            "protocol": "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
            "source_image_id": f"src_te_{i}",
            "relative_path": rel,
            "sha256": sh,
            "category": "bottle",
            "defect_class": "broken_large",
            "partition_role": "official_test_untouched",
            "eligible_patchcore_normal_train": "False",
            "eligible_patchcore_cal_val": "False",
            "eligible_final_eval": "True",
            "provenance_status": "VERIFIED",
        })

    m_p = root / "protocol_a2_synth.csv"
    with m_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    m_sha = _sha256_file_local(m_p)

    cfg_p = root / "patchcore_a2_cfg.yaml"
    cfg_p.write_text(yaml.safe_dump({"experiment_id": "synth_a2", "calibration": {"enabled": True}}), encoding="utf-8")
    cfg_sha = _sha256_file_local(cfg_p)

    ckpt_p = root / "checkpoints" / "bottle.pt"
    ckpt_p.write_bytes(b"SYNTH_A2_BOTTLE_CKPT")
    ckpt_sha = _sha256_file_local(ckpt_p)

    spec = ApprovedMaterializationSpec(
        allowlist_key="PATCHCORE_A2",
        experiment_id="synth_a2",
        protocol="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
        config_relpath="patchcore_a2_cfg.yaml",
        expected_config_sha256=cfg_sha,
        manifest_relpath="protocol_a2_synth.csv",
        expected_manifest_sha256=m_sha,
        default_dest_relpath="ws_a2",
        expected_train_images=2,
        expected_cal_images=32,
        expected_test_excluded=2,
    )

    run_reg = AppendOnlyRunRegistry(
        registry_path=root / "a2_run_registry.json",
        experiment_id="synth_a2",
        split_protocol="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
        parent_baseline_registry_hash=PINNED_BASELINE_SHA,
        experiment_config_hash=cfg_sha,
        project_root=root,
    )
    run_reg.register_entries(
        models=[
            {
                "model_id": "synth_a2_bottle",
                "model_family": "patchcore",
                "architecture": "Patchcore",
                "model_version": "rev4",
                "checkpoint_path": "checkpoints/bottle.pt",
                "checkpoint_sha256": ckpt_sha,
                "category": "bottle",
                "dataset_id": "synth",
                "dataset_manifest_hash": m_sha,
                "split_protocol": "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
                "training_split": "train",
                "calibration_split": "cal_val",
                "evaluation_split": "test",
                "training_seed": 42,
                "input_resolution": "256x256_centercrop_224",
                "preprocessing_configuration": "patchcore_mvtec_256_rgb_v1",
                "class_mapping_hash": "0" * 64,
                "scaler_reference": None,
                "threshold_reference": None,
                "calibration_method": "NORMAL_ONLY_ORDER_STATISTIC_CONFORMAL_QUANTILE",
                "training_provenance": {"seed": 42},
                "artifact_eligibility": "CLEAN_TRAINED_CHECKPOINT",
                "creation_timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "software_versions": {"python": "3.12.0"},
            }
        ]
    )

    cal_bottle_rec = calibrate_category_conformal_a2(
        run_registry=run_reg,
        spec_protocol=spec.protocol,
        spec_experiment_id=spec.experiment_id,
        spec_manifest_sha256=m_sha,
        baseline_sha256=PINNED_BASELINE_SHA,
        preprocessing_config_id="patchcore_mvtec_256_rgb_v1",
        category="bottle",
        model_id="synth_a2_bottle",
        checkpoint_sha256=ckpt_sha,
        scored_cal_entries=cal_bottle,
        scores_artifact_path=root / "bottle_scores.json",
        threshold_file_path=root / "thresholds" / "bottle_threshold.json",
        calibration_record_path=root / "thresholds" / "bottle_cal_rec.json",
        project_root=root,
    )
    assert cal_bottle_rec["status"] == "CALIBRATED_NORMAL_ONLY"
    assert cal_bottle_rec["order_statistic_k"] == math.ceil((20 + 1) * (1.0 - 0.05)) == 20

    cal_tooth_rec = calibrate_category_conformal_a2(
        run_registry=run_reg,
        spec_protocol=spec.protocol,
        spec_experiment_id=spec.experiment_id,
        spec_manifest_sha256=m_sha,
        baseline_sha256=PINNED_BASELINE_SHA,
        preprocessing_config_id="patchcore_mvtec_256_rgb_v1",
        category="toothbrush",
        model_id="synth_a2_bottle",
        checkpoint_sha256=ckpt_sha,
        scored_cal_entries=cal_tooth,
        scores_artifact_path=root / "tooth_scores.json",
        threshold_file_path=root / "thresholds" / "tooth_threshold.json",
        calibration_record_path=root / "thresholds" / "tooth_cal_rec.json",
        project_root=root,
    )
    assert cal_tooth_rec["status"] == "NOT_CALIBRATABLE_AT_TARGET_ALPHA"
    assert cal_tooth_rec["order_statistic_k"] == 13
    assert cal_tooth_rec["threshold_value"] is None
    assert not (root / "thresholds" / "tooth_threshold.json").exists()

    sel_p = root / "bottle_selection.json"
    create_and_register_selection_record(
        run_registry=run_reg,
        allowlist_key="PATCHCORE_A2",
        model_id="synth_a2_bottle",
        selection_metric="cal_val/normal_only_conformal_alpha_0.05",
        selection_value=cal_bottle_rec["observed_cal_val_false_reject_rate"],
        best_epoch=0,
        cal_val_result_artifact_path=root / "bottle_scores.json",
        selection_record_path=sel_p,
        calibration_record_id=cal_bottle_rec["record_id"],
        calibration_record_sha256=cal_bottle_rec["record_sha256"],
        cal_val_status="COMPLETED_CAL_VAL",
        spec_override=spec,
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=root,
    )

    ledger = HardenedTestLedger(
        ledger_path=root / "ledger.jsonl",
        anchor_path=root / "anchor.json",
        key_path=root / "key.json",
        incident_path=root / "SECURITY_INCIDENT.json",
        locks_dir=root / "locks",
    )
    eval_done = _execute_eval_with_bound_spec(
        allowlist_key="PATCHCORE_A2",
        spec=spec,
        run_registry=run_reg,
        selection_record_path=sel_p,
        ledger=ledger,
        staging_root=root / "gate_stage",
        eval_fn=lambda **kw: {"eval_count": kw["staging_manifest"]["staged_count"], "auroc": 0.99},
        human_authorized_by="Principal_Auditor",
        authorization_reason="Rev 4 schema-adapted gate verification",
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=root,
    )
    assert eval_done["status"] == "COMPLETED"
    assert eval_done["staged_count"] == 2

    with pytest.raises(HardenedLedgerError, match="Completed invocation"):
        _execute_eval_with_bound_spec(
            allowlist_key="PATCHCORE_A2",
            spec=spec,
            run_registry=run_reg,
            selection_record_path=sel_p,
            ledger=ledger,
            staging_root=root / "gate_stage_2",
            eval_fn=lambda **kw: {},
            human_authorized_by="Principal_Auditor",
            authorization_reason="Must fail duplicate eval",
            baseline_registry_path=BASELINE_REG_PATH,
            project_root=root,
        )


# ---------------------------------------------------------------------------
# 5. Windows-safe bounded-timeout multiprocessing tests (Section 9)
# ---------------------------------------------------------------------------

def test_bounded_spawn_multiprocess_authorization_only_one_wins(tmp_path: Path) -> None:
    root = tmp_path / "mp_auth"
    root.mkdir(parents=True, exist_ok=True)
    ctx = multiprocessing.get_context("spawn")
    start_evt = ctx.Event()

    n_workers = 4
    diag_paths = [root / f"diag_auth_{i}.json" for i in range(n_workers)]
    procs = [
        ctx.Process(
            target=_spawn_worker_authorize_ledger,
            args=(
                start_evt,
                str(root / "ledger.jsonl"),
                str(root / "anchor.json"),
                str(root / "key.json"),
                str(root / "SECURITY_INCIDENT.json"),
                str(root / "locks"),
                str(diag_paths[i]),
                i,
            ),
        )
        for i in range(n_workers)
    ]
    timed_out: list[int] = []
    try:
        for p in procs:
            p.start()
        time.sleep(0.25)
        start_evt.set()
        for idx, p in enumerate(procs):
            p.join(timeout=15.0)
            if p.is_alive():
                timed_out.append(idx)
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=3.0)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=2.0)

    assert not timed_out, f"Multiprocess authorization workers stalled/timed out: {timed_out}"
    assert all(p.exitcode == 0 for p in procs)
    diags = [json.loads(dp.read_text(encoding="utf-8")) for dp in diag_paths]
    winners = [d for d in diags if d["acquired"] is True]
    losers = [d for d in diags if d["acquired"] is False]
    assert len(winners) == 1, f"Expected strictly 1 winner, got diags={diags}"
    assert len(losers) == n_workers - 1
    assert all("HardenedLedgerError" in str(d["error"]) for d in losers)


def test_bounded_spawn_multiprocess_run_registry_concurrent_writes_and_isolation(tmp_path: Path) -> None:
    from experiments.csdei_v1.phase6C_revision3.append_run_registry import AppendOnlyRunRegistry
    from experiments.csdei_v1.phase6C_revision3.immutable_baseline_registry import (
        PINNED_BASELINE_REGISTRY_SHA256,
        verify_baseline_registry_intact,
    )

    root = tmp_path / "mp_reg"
    root.mkdir(parents=True, exist_ok=True)
    cfg_sha = "1" * 64
    reg_a1 = AppendOnlyRunRegistry(
        registry_path=root / "a1_run_registry.json",
        experiment_id="phase6c_patchcore_a1_mvtec_ref_v1",
        split_protocol="PROTOCOL_A1_STANDARD_MVTEC_REFERENCE",
        parent_baseline_registry_hash=PINNED_BASELINE_REGISTRY_SHA256,
        experiment_config_hash=cfg_sha,
        project_root=root,
    )
    reg_a2 = AppendOnlyRunRegistry(
        registry_path=root / "a2_run_registry.json",
        experiment_id="phase6c_patchcore_a2_normal_cal_v1",
        split_protocol="PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE",
        parent_baseline_registry_hash=PINNED_BASELINE_SHA,
        experiment_config_hash=cfg_sha,
        project_root=root,
    )
    reg_a1.verify_and_load()
    reg_a2.verify_and_load()

    ctx = multiprocessing.get_context("spawn")
    start_evt = ctx.Event()
    n_workers = 4
    diag_paths = [root / f"diag_reg_{i}.json" for i in range(n_workers)]
    procs = [
        ctx.Process(
            target=_spawn_worker_append_run_registry,
            args=(
                start_evt,
                str(reg_a1.registry_path),
                "phase6c_patchcore_a1_mvtec_ref_v1",
                "PROTOCOL_A1_STANDARD_MVTEC_REFERENCE",
                cfg_sha,
                str(root),
                str(diag_paths[i]),
                i,
            ),
        )
        for i in range(n_workers)
    ]
    timed_out: list[int] = []
    try:
        for p in procs:
            p.start()
        time.sleep(0.25)
        start_evt.set()
        for idx, p in enumerate(procs):
            p.join(timeout=25.0)
            if p.is_alive():
                timed_out.append(idx)
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=3.0)
                if p.is_alive():
                    p.kill()
                    p.join(timeout=2.0)

    assert not timed_out, f"Run registry workers timed out: {timed_out}"
    diags = [json.loads(dp.read_text(encoding="utf-8")) for dp in diag_paths]
    assert all(d["committed"] is True for d in diags), f"Worker error: {diags}"
    a1_doc = reg_a1.verify_and_load()
    assert len(a1_doc["records"]) == n_workers
    assert len(a1_doc["chain"]) == n_workers
    assert reg_a2.verify_and_load()["records"] == []
    assert verify_baseline_registry_intact() == PINNED_BASELINE_SHA
