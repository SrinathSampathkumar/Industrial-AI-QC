"""Regression and integration tests for Phase 7 Revision 5 evaluators & dry-runs.

Covers:
  - Item 8: PatchCore A1 threshold-free enforcement (AUROC / AUPR / AUPRO(0.30))
  - Item 9: PatchCore A2 strict `score > threshold` registered threshold metrics
  - Item 10: Toothbrush `NOT_CALIBRATABLE_AT_TARGET_ALPHA` threshold blocking
  - Item 11: Multi-model synthetic YOLO execution (multiple seeds independently,
             no cross-seed ensembling, nc=73, locked settings, CM / FP / FN / AP)
  - Item 12: Multi-model synthetic PatchCore A1 & A2 end-to-end execution
  - Item 13 & 18: Frozen manifest preservation & read-only dry-run non-access checks
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from experiments.csdei_v1.phase7_revision5.frozen_manifest_loader import (
    PINNED_BASELINE_REGISTRY_SHA256,
    build_evaluation_config_manifest,
    load_and_verify_freeze_manifests,
    verify_protected_baselines_and_v4,
)
from experiments.csdei_v1.phase7_revision5.hardened_test_staging_v5 import (
    Revision5HardenedTestGate,
)
from experiments.csdei_v1.phase7_revision5.patchcore_test_evaluator_v5 import (
    PatchCoreTestEvaluatorError,
    _compute_operating_point_metrics,
    _compute_raw_auprc,
    _compute_raw_auroc,
    evaluate_patchcore_protocol_v5,
)
from experiments.csdei_v1.phase7_revision5.synthetic_test_fixtures_v5 import (
    BASELINE_REG_PATH,
    PROJECT_ROOT,
    build_synthetic_patchcore_project,
    build_synthetic_yolo_project,
)
from experiments.csdei_v1.phase7_revision5.test_evaluation_runner_v5 import (
    build_test_evaluation_dry_run_v5,
)
from experiments.csdei_v1.phase7_revision5.yolo_test_evaluator_v5 import (
    YoloTestEvaluatorError,
    _extract_confusion_counts,
    evaluate_yolo_multi_seed_v5,
)


def _stage_and_start_synthetic_gate(
    *,
    fx: dict,
    allowlist_key: str,
    run_registry=None,
    yolo_audit_csv_relpath: str = "experiments/csdei_v1/phase6A_revision1/yolo_label_semantics_audit.csv",
) -> tuple[Revision5HardenedTestGate, str, Path, dict]:
    gate = Revision5HardenedTestGate(
        ledger=fx["ledger"],
        run_registry=run_registry or fx["run_registry"],
        allowlist_specs={allowlist_key: fx["spec"]},
        baseline_registry_path=BASELINE_REG_PATH,
        project_root=fx["root"],
        yolo_audit_csv_relpath=yolo_audit_csv_relpath,
    )
    inv_id = gate.authorize_once(
        allowlist_key=allowlist_key,
        human_authorized_by="Synthetic_Eval_Auditor",
        authorization_reason=f"Synthetic end-to-end eval {allowlist_key}",
    )
    gate.verify_and_record_multi_selection(
        invocation_id=inv_id,
        allowlist_key=allowlist_key,
        selection_entries=fx["selection_entries"],
    )
    stage_dir = fx["root"] / f"staged_{allowlist_key.lower()}"
    staging_manifest = gate.stage_protocol_test(
        invocation_id=inv_id,
        allowlist_key=allowlist_key,
        selection_entries=fx["selection_entries"],
        staging_dir=stage_dir,
        expected_normal_test=fx["expected_normal_test"],
        expected_anomaly_test=fx["expected_anomaly_test"],
    )
    gate.start_multi_model_evaluation(
        invocation_id=inv_id,
        allowlist_key=allowlist_key,
        selection_entries=fx["selection_entries"],
        staging_dir=stage_dir,
    )
    return gate, inv_id, stage_dir, staging_manifest


# ---------------------------------------------------------------------------
# Item 9 (unit): Strict `score > threshold` operating-point decision boundary
# ---------------------------------------------------------------------------

def test_patchcore_a2_strict_greater_than_threshold_rule() -> None:
    # Equality `score == threshold` must NOT trigger anomaly (must use `score > threshold`)
    res = _compute_operating_point_metrics(
        scores=[1.0, 2.0, 2.0, 3.0],
        targets=[0, 0, 1, 1],
        threshold_value=2.0,
    )
    assert res["decision_rule"] == "score > threshold"
    assert res["counts"] == {"tp": 1, "tn": 2, "fp": 0, "fn": 1, "total": 4}
    assert res["normal_false_reject_rate"] == pytest.approx(0.0)
    assert res["miss_rate_far"] == pytest.approx(0.5)
    assert res["precision"] == pytest.approx(1.0)
    assert res["recall"] == pytest.approx(0.5)


def test_raw_patchcore_auroc_auprc_above_17_matches_sklearn_and_avoids_sigmoid_saturation() -> None:
    import torch
    from anomalib.metrics.aupro import _AUPRO
    from anomalib.metrics.auroc import _AUROC
    from sklearn.metrics import average_precision_score, roc_auc_score

    # Realistic unbounded PatchCore distances (20..100) including exact ties
    scores = np.array([20.5, 24.0, 28.0, 28.0, 32.1, 41.0, 55.2, 72.8, 88.4, 99.7], dtype=np.float32)
    targets = np.array([0, 0, 0, 1, 0, 1, 1, 1, 1, 1], dtype=np.int64)

    # Proof that legacy Anomalib/TorchMetrics _AUROC silently saturates >= 17 to 0.5
    legacy_auroc = _AUROC()
    legacy_auroc.update(torch.tensor(scores, dtype=torch.float32), torch.tensor(targets, dtype=torch.long))
    assert float(legacy_auroc.compute()) == pytest.approx(0.5, abs=1e-6)

    # Fixed raw-score metrics match scikit-learn exactly
    img_auroc = _compute_raw_auroc(scores, targets, "synth.image_auroc")
    img_auprc = _compute_raw_auprc(scores, targets, "synth.image_auprc")
    assert img_auroc == pytest.approx(roc_auc_score(targets, scores.astype(np.float64)), abs=1e-12)
    assert img_auprc == pytest.approx(average_precision_score(targets, scores.astype(np.float64)), abs=1e-12)
    assert img_auroc > 0.90

    # Pixel-level 2D maps up to 100.0 without saturation + _AUPRO(fpr_limit=0.30)
    pix_maps = torch.full((4, 32, 32), 22.0, dtype=torch.float32)
    pix_masks = torch.zeros((4, 32, 32), dtype=torch.long)
    pix_masks[2:, 8:20, 8:20] = 1
    pix_maps[2:, 8:20, 8:20] = 95.5

    pix_auroc = _compute_raw_auroc(pix_maps.reshape(-1).numpy(), pix_masks.reshape(-1).numpy(), "synth.pixel_auroc")
    assert pix_auroc == pytest.approx(1.0, abs=1e-12)

    aupro = _AUPRO(fpr_limit=0.30)
    aupro.update(pix_maps, pix_masks)
    assert float(aupro.compute()) == pytest.approx(1.0, abs=1e-6)


def test_evaluate_patchcore_category_v5_end_to_end_large_scores_match_sklearn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score
    from experiments.csdei_v1.phase7_revision5.patchcore_test_evaluator_v5 import (
        evaluate_patchcore_category_v5,
    )

    fx = build_synthetic_patchcore_project(
        tmp_path / "pc_large_e2e",
        allowlist_key="PATCHCORE_A2",
        categories=("bottle",),
        create_real_checkpoints=True,
    )
    gate, inv_id, stage_dir, staging_manifest = _stage_and_start_synthetic_gate(
        fx=fx, allowlist_key="PATCHCORE_A2"
    )
    bottle_items = [it for it in staging_manifest["staged_files"] if it["category"] == "bottle"]
    bottle_entry = dict(fx["protocol_freeze_block"]["models"][0])
    # Update registered threshold in synthetic freeze entry to 50.0 (no test fitting)
    bottle_entry["threshold_artifact"] = dict(bottle_entry["threshold_artifact"])
    bottle_entry["threshold_artifact"]["threshold_value"] = 50.0

    # Deterministic mock model emitting large raw distances (> 17, up to 96) matching test items
    class _LargeScoreInnerModel:
        def __call__(self, batch_t: torch.Tensor):
            bsz = batch_t.shape[0]
            scores = []
            maps = []
            for idx in range(bsz):
                # Synthetic anomalous images contain a bright red center square (r - g > 2.5 after ImageNet norm)
                center_diff = float((batch_t[idx, 0, 112:144, 112:144] - batch_t[idx, 1, 112:144, 112:144]).mean().item())
                is_red = center_diff > 2.5
                scores.append(78.5 if is_red else 26.25)
                m = torch.full((256, 256), 22.0, dtype=torch.float32)
                if is_red:
                    m[96:160, 96:160] = 94.0
                maps.append(m)
            return types.SimpleNamespace(
                pred_score=torch.tensor(scores, dtype=torch.float32),
                anomaly_map=torch.stack(maps, dim=0),
            )

    fake_wrapper = types.SimpleNamespace(model=_LargeScoreInnerModel())
    monkeypatch.setattr(
        "experiments.csdei_v1.phase7_revision5.patchcore_test_evaluator_v5._load_frozen_patchcore_model",
        lambda **_kw: fake_wrapper,
    )

    cat_res = evaluate_patchcore_category_v5(
        protocol_key="PATCHCORE_A2",
        model_entry=bottle_entry,
        category_items=bottle_items,
        staging_dir=stage_dir,
        eval_batch_size=2,
        device="cpu",
        project_root=fx["root"],
    )
    tf = cat_res["threshold_free_metrics"]
    scores_obs = [p["raw_anomaly_score"] for p in cat_res["per_image_predictions"]]
    targets_obs = [1 if p["is_anomaly"] else 0 for p in cat_res["per_image_predictions"]]
    assert min(scores_obs) > 20.0
    assert max(scores_obs) > 70.0
    assert tf["image_auroc"] == pytest.approx(roc_auc_score(targets_obs, scores_obs), abs=1e-12) == pytest.approx(1.0)
    assert tf["image_auprc"] == pytest.approx(average_precision_score(targets_obs, scores_obs), abs=1e-12) == pytest.approx(1.0)
    assert tf["pixel_auroc"] > 0.98
    assert tf["pixel_aupro_fpr030"] > 0.90

    td = cat_res["threshold_dependent_metrics"]
    assert td["threshold_value"] == 50.0
    assert td["decision_rule"] == "score > threshold"
    assert td["counts"] == {"tp": 2, "tn": 2, "fp": 0, "fn": 0, "total": 4}
    assert all(p["raw_anomaly_score"] > 20.0 for p in cat_res["per_image_predictions"])


# ---------------------------------------------------------------------------
# Item 11 (unit): Ultralytics ConfusionMatrix orientation & FP/FN extraction
# ---------------------------------------------------------------------------

def test_yolo_confusion_matrix_orientation_and_fp_fn_extraction() -> None:
    nc = 73
    mat = np.zeros((nc + 1, nc + 1), dtype=np.int64)
    # Class 0: 3 TP, 1 missed to background FN (row nc, col 0), 2 background FP (row 0, col nc)
    mat[0, 0] = 3
    mat[nc, 0] = 1
    mat[0, nc] = 2
    # Class 5: 2 TP, 1 confused with class 0 (pred=0, gt=5) -> FN for class 5, FP for class 0
    mat[5, 5] = 2
    mat[0, 5] = 1

    names = {i: f"cls_{i}" for i in range(nc)}
    out = _extract_confusion_counts(mat, names, nc)
    assert out["matrix_shape"] == [74, 74]
    assert out["fp_fn_summary"]["total_tp"] == 5
    assert out["fp_fn_summary"]["total_gt_instances"] == 7
    assert out["fp_fn_summary"]["total_pred_detections"] == 8
    assert out["fp_fn_summary"]["total_fp"] == 3
    assert out["fp_fn_summary"]["total_fn"] == 2

    by_cls = {row["class_id"]: row for row in out["per_class_detection_counts"]}
    assert by_cls[0]["tp"] == 3 and by_cls[0]["fp"] == 3 and by_cls[0]["fn"] == 1
    assert by_cls[5]["tp"] == 2 and by_cls[5]["fp"] == 0 and by_cls[5]["fn"] == 1


# ---------------------------------------------------------------------------
# Items 8, 12: Multi-model synthetic PatchCore A1 (threshold-free only)
# ---------------------------------------------------------------------------

def test_synthetic_patchcore_a1_multi_category_threshold_free_end_to_end(tmp_path: Path) -> None:
    fx = build_synthetic_patchcore_project(
        tmp_path / "pc_a1_eval",
        allowlist_key="PATCHCORE_A1",
        categories=("bottle", "cable"),
        create_real_checkpoints=True,
    )
    gate, inv_id, stage_dir, staging_manifest = _stage_and_start_synthetic_gate(
        fx=fx, allowlist_key="PATCHCORE_A1"
    )
    result = evaluate_patchcore_protocol_v5(
        protocol_key="PATCHCORE_A1",
        protocol_freeze_block=fx["protocol_freeze_block"],
        staging_dir=stage_dir,
        staging_manifest=staging_manifest,
        eval_batch_size=4,
        device="cpu",
        project_root=fx["root"],
    )
    assert result["protocol_key"] == "PATCHCORE_A1"
    assert result["categories_evaluated"] == 2
    assert len(result["per_category_results"]) == 2
    assert result["threshold_dependent_macro_mean"] is None

    for cat, cat_res in result["per_category_results"].items():
        assert cat in {"bottle", "cable"}
        assert cat_res["calibration_status"] == "THRESHOLD_FREE_ONLY"
        assert cat_res["operating_point_eval_status"] == "PROHIBITED_BY_PROTOCOL_A1"
        assert cat_res["threshold_dependent_metrics"] is None
        tf = cat_res["threshold_free_metrics"]
        assert 0.0 <= tf["image_auroc"] <= 1.0
        assert 0.0 <= tf["image_auprc"] <= 1.0
        assert 0.0 <= tf["pixel_auroc"] <= 1.0
        assert 0.0 <= tf["pixel_aupro_fpr030"] <= 1.0

    # Attempting A1 evaluation with an injected threshold artifact must fail loudly
    bad_block = dict(fx["protocol_freeze_block"])
    bad_models = [dict(m) for m in bad_block["models"]]
    bad_models[0]["threshold_artifact"] = {"threshold_value": 1.0}
    bad_block["models"] = bad_models
    with pytest.raises(PatchCoreTestEvaluatorError, match="[Tt]hreshold"):
        evaluate_patchcore_protocol_v5(
            protocol_key="PATCHCORE_A1",
            protocol_freeze_block=bad_block,
            staging_dir=stage_dir,
            staging_manifest=staging_manifest,
            eval_batch_size=4,
            device="cpu",
            project_root=fx["root"],
        )

    import json

    res_art = fx["root"] / "a1_results.json"
    res_art.write_text(json.dumps(result, indent=2), encoding="utf-8")
    gate.complete_evaluation(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A1",
        results_artifact_path=res_art,
    )
    assert fx["ledger"].verify_integrity()[-1]["body"]["state"] == "COMPLETED"


# ---------------------------------------------------------------------------
# Items 9, 10, 12: Multi-model synthetic PatchCore A2 + toothbrush blocking
# ---------------------------------------------------------------------------

def test_synthetic_patchcore_a2_calibrated_and_toothbrush_blocked(tmp_path: Path) -> None:
    fx = build_synthetic_patchcore_project(
        tmp_path / "pc_a2_eval",
        allowlist_key="PATCHCORE_A2",
        categories=("bottle", "cable", "toothbrush"),
        create_real_checkpoints=True,
    )
    gate, inv_id, stage_dir, staging_manifest = _stage_and_start_synthetic_gate(
        fx=fx, allowlist_key="PATCHCORE_A2"
    )
    result = evaluate_patchcore_protocol_v5(
        protocol_key="PATCHCORE_A2",
        protocol_freeze_block=fx["protocol_freeze_block"],
        staging_dir=stage_dir,
        staging_manifest=staging_manifest,
        eval_batch_size=4,
        device="cpu",
        project_root=fx["root"],
    )
    assert result["protocol_key"] == "PATCHCORE_A2"
    assert result["categories_evaluated"] == 3
    td_sum = result["threshold_dependent_macro_mean"]
    assert td_sum is not None
    assert td_sum["calibrated_categories_count"] == 2
    assert td_sum["blocked_categories"] == ["toothbrush"]

    by_cat = result["per_category_results"]
    for cal_cat in ("bottle", "cable"):
        cr = by_cat[cal_cat]
        assert cr["calibration_status"] == "CALIBRATED_NORMAL_ONLY"
        assert cr["operating_point_eval_status"] == "EVALUATED_REGISTERED_CONFORMAL_THRESHOLD"
        assert cr["threshold_dependent_metrics"] is not None
        assert cr["threshold_dependent_metrics"]["decision_rule"] == "score > threshold"
        assert cr["threshold_free_metrics"]["pixel_aupro_fpr030"] >= 0.0

    tb = by_cat["toothbrush"]
    assert tb["calibration_status"] == "NOT_CALIBRATABLE_AT_TARGET_ALPHA"
    assert tb["operating_point_eval_status"] == "BLOCKED_NOT_CALIBRATABLE_AT_TARGET_ALPHA"
    assert tb["threshold_dependent_metrics"] is None
    assert tb["threshold_free_metrics"]["image_auroc"] >= 0.0
    assert tb["threshold_free_metrics"]["pixel_aupro_fpr030"] >= 0.0

    import json

    res_art = fx["root"] / "a2_results.json"
    res_art.write_text(json.dumps(result, indent=2), encoding="utf-8")
    gate.complete_evaluation(
        invocation_id=inv_id,
        allowlist_key="PATCHCORE_A2",
        results_artifact_path=res_art,
    )
    assert fx["ledger"].verify_integrity()[-1]["body"]["state"] == "COMPLETED"


# ---------------------------------------------------------------------------
# Item 11: Multi-model synthetic YOLO execution (independent seeds, no ensemble)
# ---------------------------------------------------------------------------

def test_synthetic_yolo_multi_seed_independent_evaluation(tmp_path: Path) -> None:
    fx = build_synthetic_yolo_project(
        tmp_path / "yolo_eval",
        seeds=(42, 123),
        create_real_checkpoints=True,
    )
    gate, inv_id, stage_dir, _ = _stage_and_start_synthetic_gate(
        fx=fx,
        allowlist_key="YOLO_PROTOCOL_B",
        run_registry=fx["primary_registry"],
        yolo_audit_csv_relpath=fx["audit_csv_relpath"],
    )

    out_dir = fx["root"] / "yolo_eval_out"
    result = evaluate_yolo_multi_seed_v5(
        frozen_models=fx["frozen_models"],
        staging_dir=stage_dir,
        eval_output_dir=out_dir,
        eval_settings=fx["locked_evaluation_settings"],
        expected_num_classes=73,
        device="cpu",
        project_root=fx["root"],
        yolo_config_dir=fx["yolo_config_dir"],
    )
    assert result["ensemble_used"] is False
    assert result["independent_per_seed_evaluation"] is True
    assert result["evaluated_seeds"] == [42, 123]
    assert len(result["per_seed_results"]) == 2

    for seed_str, sr in result["per_seed_results"].items():
        assert sr["metrics"]["precision"] >= 0.0
        assert sr["metrics"]["recall"] >= 0.0
        assert sr["metrics"]["mAP50"] >= 0.0
        assert sr["metrics"]["mAP50-95"] >= 0.0
        assert sr["confusion_matrix_shape"] == [74, 74]
        assert "total_fp" in sr["fp_fn_summary"]
        assert "total_fn" in sr["fp_fn_summary"]
        assert sr["per_class_ap_count"] == 3
        assert [row["class_id"] for row in sr["per_class_ap"]] == [0, 5, 72]

    assert "mAP50" in result["multi_seed_summary"]
    assert "mean" in result["multi_seed_summary"]["mAP50"]
    assert "pop_std_ddof0" in result["multi_seed_summary"]["mAP50"]

    # Reject attempting cross-seed ensembling or last.pt
    bad_settings = dict(fx["locked_evaluation_settings"])
    bad_settings["ensemble_authorized"] = True
    with pytest.raises(YoloTestEvaluatorError, match="[Ee]nsembl"):
        evaluate_yolo_multi_seed_v5(
            frozen_models=fx["frozen_models"],
            staging_dir=stage_dir,
            eval_output_dir=out_dir / "bad",
            eval_settings=bad_settings,
            expected_num_classes=73,
            device="cpu",
            project_root=fx["root"],
            yolo_config_dir=fx["yolo_config_dir"],
        )

    bad_models = [dict(m) for m in fx["frozen_models"]]
    bad_models[0]["best_checkpoint_path"] = "checkpoints/yolo_seed42/weights/last.pt"
    with pytest.raises(YoloTestEvaluatorError, match="last\\.pt"):
        evaluate_yolo_multi_seed_v5(
            frozen_models=bad_models,
            staging_dir=stage_dir,
            eval_output_dir=out_dir / "bad_last",
            eval_settings=fx["locked_evaluation_settings"],
            expected_num_classes=73,
            device="cpu",
            project_root=fx["root"],
            yolo_config_dir=fx["yolo_config_dir"],
        )

    import json

    res_art = fx["root"] / "yolo_results.json"
    res_art.write_text(json.dumps(result, indent=2), encoding="utf-8")
    gate.complete_evaluation(
        invocation_id=inv_id,
        allowlist_key="YOLO_PROTOCOL_B",
        results_artifact_path=res_art,
    )
    assert fx["ledger"].verify_integrity()[-1]["body"]["state"] == "COMPLETED"


# ---------------------------------------------------------------------------
# Items 13, 18: Frozen manifests, protected SHA checks, and read-only dry-runs
# ---------------------------------------------------------------------------

def test_frozen_manifests_protected_files_and_dry_runs_leave_gate_closed(tmp_path: Path) -> None:
    protected = verify_protected_baselines_and_v4(PROJECT_ROOT)
    assert protected["baseline_registry_sha256"] == PINNED_BASELINE_REGISTRY_SHA256
    assert (
        protected["test_evaluation_runner_v4_sha256"]
        == "f156be385a241b6ca0aa3c642c5a0def83eb8391329aad874805e5354ef1b2c0"
    )

    bundle = load_and_verify_freeze_manifests(project_root=PROJECT_ROOT, verify_weights_on_disk=True)
    assert len(bundle["yolo_freeze"]["frozen_models"]) == 3
    assert bundle["patchcore_freeze"]["protocol_a1"]["models_count"] == 15
    assert bundle["patchcore_freeze"]["protocol_a2"]["models_count"] == 15
    assert bundle["patchcore_freeze"]["protocol_a2"]["valid_thresholds_count"] == 14
    assert bundle["patchcore_freeze"]["protocol_a2"]["not_calibratable_categories"] == ["toothbrush"]

    cfg_manifest = build_evaluation_config_manifest(project_root=PROJECT_ROOT)
    assert set(cfg_manifest.keys()) >= {"yolo_protocol_b", "patchcore_a1", "patchcore_a2", "disclosures"}
    assert cfg_manifest["yolo_protocol_b"]["num_classes"] == 73
    assert cfg_manifest["yolo_protocol_b"]["locked_evaluation_settings"]["ensemble_authorized"] is False

    ledger_p = PROJECT_ROOT / "experiments" / "csdei_v1" / "phase6C_runs" / "sealed_test_gate" / "hardened_test_ledger.jsonl"
    before_ledger_bytes = ledger_p.read_bytes() if ledger_p.is_file() else None

    dry_all = build_test_evaluation_dry_run_v5("ALL", project_root=PROJECT_ROOT, gate_dir=tmp_path / "fresh_gate")
    assert dry_all["test_gate_opened"] is False
    assert dry_all["test_evaluation_executed"] is False
    assert dry_all["real_test_assets_accessed"] is False
    assert dry_all["test_gate_dir_exists"] is False
    assert set(dry_all["protocols"].keys()) == {"YOLO_PROTOCOL_B", "PATCHCORE_A1", "PATCHCORE_A2"}
    assert dry_all["protocols"]["YOLO_PROTOCOL_B"]["models_resolved"] == 3
    assert dry_all["protocols"]["YOLO_PROTOCOL_B"]["test_images_expected"] == 484
    assert dry_all["protocols"]["PATCHCORE_A1"]["models_resolved"] == 15
    assert dry_all["protocols"]["PATCHCORE_A1"]["test_images_expected"] == 1725
    assert dry_all["protocols"]["PATCHCORE_A2"]["models_resolved"] == 15
    assert dry_all["protocols"]["PATCHCORE_A2"]["valid_thresholds_resolved"] == 14
    assert "blocked" in dry_all["protocols"]["PATCHCORE_A2"]["toothbrush_policy"].lower()

    after_ledger_bytes = ledger_p.read_bytes() if ledger_p.is_file() else None
    assert before_ledger_bytes == after_ledger_bytes
