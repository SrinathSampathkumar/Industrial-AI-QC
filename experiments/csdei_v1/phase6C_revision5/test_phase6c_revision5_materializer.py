"""Phase 6C Revision 5 — Collision, Mapping & Isolated Materializer Tests.

Validates all 12 mandatory requirements against the real approved Protocol B manifest
(read-only metadata) and synthetic isolated temporary-directory copies.
Never touches phase6C_runs, test images, or protected historical artifacts.
"""

from __future__ import annotations

import csv
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import (
    APPROVED_MATERIALIZATION_SPECS,
    ApprovedMaterializationSpec,
)
from experiments.csdei_v1.phase6C_revision3.hardened_materializer import _load_yolo_labels_for_spec
from experiments.csdei_v1.phase6C_revision5.non_destructive_materializer_v5 import (
    EXPECTED_REV2_MATERIALIZER_SHA256,
    PRESERVED_FAILED_STAGING_RELPATH,
    REV2_MATERIALIZER_RELPATH,
    MaterializationV5Error,
    build_yolo_destination_stem,
    materialize_hardened_dataset_v5,
    run_yolo_collision_audit,
    sanitize_filename_token,
    validate_yolo_materialization_plan,
)
from experiments.csdei_v1.phase6C_revision5.yolo_protocol_b_seed42_rev5_runner import (
    EXPECTED_REV4_RUNNER_SHA256,
    run_seed42_with_rev5,
)
from scripts.registry.canonical_registry import sha256_file


def test_01_to_09_real_manifest_collision_audit_and_rev2_preservation() -> None:
    """Checks 1-9 & 12: counts, source_image_id uniqueness, zero collisions, label pairing, Rev 2 untouched."""
    rev2_path = PROJECT_ROOT / REV2_MATERIALIZER_RELPATH
    rev4_path = PROJECT_ROOT / "experiments/csdei_v1/phase6C_revision4/yolo_protocol_b_runner_v4.py"
    assert sha256_file(rev2_path) == EXPECTED_REV2_MATERIALIZER_SHA256
    assert sha256_file(rev4_path) == EXPECTED_REV4_RUNNER_SHA256

    spec = APPROVED_MATERIALIZATION_SPECS["YOLO_PROTOCOL_B"]
    with (PROJECT_ROOT / spec.manifest_relpath).open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    label_lookup, _ = _load_yolo_labels_for_spec(
        project_root=PROJECT_ROOT,
        class_mapping_relpath=str(spec.expected_class_mapping_relpath),
    )

    plan_result = validate_yolo_materialization_plan(
        rows, spec=spec, label_lookup=label_lookup, project_root=PROJECT_ROOT
    )
    c = plan_result["counts"]
    assert c["train_total"] == 3656
    assert c["train_normal"] == 2903
    assert c["train_anomaly"] == 753
    assert c["cal_val_total"] == 1214
    assert c["cal_val_normal"] == 962
    assert c["cal_val_anomaly"] == 252
    assert c["eligible_total"] == 4870
    assert c["test_excluded_total"] == 484
    assert c["test_excluded_normal"] == 231
    assert c["test_excluded_anomaly"] == 253

    lbl = plan_result["labels"]
    assert lbl["label_file_count"] == 4635
    assert lbl["empty_label_count"] == 3630
    assert lbl["non_empty_label_count"] == 1005
    assert lbl["missing_label_background_count"] == 235

    assert plan_result["source_image_id_unique_count"] == 4870
    assert plan_result["legacy_filename_collisions"]["duplicate_collision_count"] == 63
    assert plan_result["revision5_collisions"]["destination_filename_collisions"] == 0
    assert plan_result["revision5_collisions"]["destination_image_path_collisions"] == 0
    assert plan_result["revision5_collisions"]["destination_label_path_collisions"] == 0
    assert plan_result["revision5_collisions"]["test_images_opened_or_copied"] == 0

    # Verify every destination maps cleanly back to source row and retains category/defect_class
    plan_items = plan_result["plan"]
    assert len(plan_items) == 4870
    by_src = {r["relative_path"]: r for r in rows}
    for item in plan_items:
        src_r = by_src[item["src_image_relpath"]]
        assert item["source_image_id"] == src_r["source_image_id"]
        assert item["category"] == src_r["category"]
        assert item["defect_class"] == src_r["defect_class"]
        assert item["split"] == src_r["csdei_v1_split"]
        assert Path(item["dst_rel_image_path"]).stem == (
            f"{src_r['category']}__{src_r['defect_class']}__{src_r['source_image_id']}"
        )
        if item["dst_rel_label_path"]:
            assert Path(item["dst_rel_label_path"]).stem == Path(item["dst_rel_image_path"]).stem


def test_10_to_11_rejections_and_overwrite_refusal_synthetic() -> None:
    """Checks 10 & 11: duplicate/invalid source_image_id fails closed; repeated materialization refuses overwrite."""
    tmp_root = Path(tempfile.mkdtemp(prefix="rev5_mat_test_"))
    try:
        # Build tiny synthetic dataset reproducing the exact MVTec train/good/000 + test/good/000 collision in cal_val
        img1 = tmp_root / "datasets/bottle/train/good/000.png"
        img2 = tmp_root / "datasets/bottle/test/good/000.png"
        img3 = tmp_root / "datasets/bottle/test/broken_large/000.png"
        lbl1 = tmp_root / "src_labels/train_good_000.txt"
        lbl2 = tmp_root / "src_labels/test_good_000.txt"
        for p, data in [
            (img1, b"IMG_TRAIN_GOOD_000"),
            (img2, b"IMG_TEST_GOOD_000"),
            (img3, b"IMG_BROKEN_000"),
            (lbl1, b""),
            (lbl2, b"0 0.5 0.5 0.2 0.2\n"),
        ]:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)

        cls_yaml = tmp_root / "data_73.yaml"
        cls_yaml.write_text(
            yaml.safe_dump({"names": [f"cls_{i}" for i in range(73)]}, sort_keys=False),
            encoding="utf-8",
        )
        cfg_yaml = tmp_root / "cfg.yaml"
        cfg_yaml.write_text(
            yaml.safe_dump(
                {
                    "experiment_id": "synthetic_yolo_b",
                    "governance": {"split_protocol": "CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY"},
                }
            ),
            encoding="utf-8",
        )

        # Synthetic manifest: 1 train + 2 colliding-name cal_val + 1 sealed test (missing on disk intentionally)
        man_csv = tmp_root / "manifest.csv"
        fieldnames = [
            "protocol", "source_image_id", "relative_path", "sha256", "category",
            "defect_class", "csdei_v1_split", "eligible_yolo_train", "eligible_yolo_val",
            "eligible_final_eval", "provenance_status",
        ]
        synth_rows = [
            {
                "protocol": "CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
                "source_image_id": "spec_mvtec_bottle_train_good_000",
                "relative_path": "datasets/bottle/train/good/000.png",
                "sha256": sha256_file(img1),
                "category": "bottle",
                "defect_class": "good",
                "csdei_v1_split": "cal_val",
                "eligible_yolo_train": "False",
                "eligible_yolo_val": "True",
                "eligible_final_eval": "False",
                "provenance_status": "VERIFIED",
            },
            {
                "protocol": "CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
                "source_image_id": "spec_mvtec_bottle_test_good_000",
                "relative_path": "datasets/bottle/test/good/000.png",
                "sha256": sha256_file(img2),
                "category": "bottle",
                "defect_class": "good",
                "csdei_v1_split": "cal_val",
                "eligible_yolo_train": "False",
                "eligible_yolo_val": "True",
                "eligible_final_eval": "False",
                "provenance_status": "VERIFIED",
            },
            {
                "protocol": "CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
                "source_image_id": "spec_mvtec_bottle_test_broken_large_000",
                "relative_path": "datasets/bottle/test/broken_large/000.png",
                "sha256": sha256_file(img3),
                "category": "bottle",
                "defect_class": "broken_large",
                "csdei_v1_split": "train",
                "eligible_yolo_train": "True",
                "eligible_yolo_val": "False",
                "eligible_final_eval": "False",
                "provenance_status": "VERIFIED",
            },
            {
                "protocol": "CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
                "source_image_id": "spec_mvtec_bottle_sealed_test_999",
                "relative_path": "datasets/bottle/test/does_not_exist_999.png",
                "sha256": "0" * 64,
                "category": "bottle",
                "defect_class": "broken_large",
                "csdei_v1_split": "test",
                "eligible_yolo_train": "False",
                "eligible_yolo_val": "False",
                "eligible_final_eval": "True",
                "provenance_status": "VERIFIED",
            },
        ]
        with man_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(synth_rows)

        audit_csv = tmp_root / "experiments/csdei_v1/phase6A_revision1/yolo_label_semantics_audit.csv"
        audit_csv.parent.mkdir(parents=True, exist_ok=True)
        with audit_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["relative_path", "label_file_state", "label_source_checked"])
            w.writeheader()
            w.writerows([
                {"relative_path": "datasets/bottle/train/good/000.png", "label_file_state": "LABEL_EXISTS_EMPTY", "label_source_checked": "src_labels/train_good_000.txt"},
                {"relative_path": "datasets/bottle/test/good/000.png", "label_file_state": "LABEL_DOES_NOT_EXIST", "label_source_checked": ""},
                {"relative_path": "datasets/bottle/test/broken_large/000.png", "label_file_state": "LABEL_EXISTS_NON_EMPTY", "label_source_checked": "src_labels/test_good_000.txt"},
            ])

        spec = ApprovedMaterializationSpec(
            allowlist_key="YOLO_PROTOCOL_B",
            experiment_id="synthetic_yolo_b",
            protocol="CUSTOM_CSDEI_V1_INTERNAL_RESEARCH_ONLY",
            config_relpath="cfg.yaml",
            expected_config_sha256=sha256_file(cfg_yaml),
            manifest_relpath="manifest.csv",
            expected_manifest_sha256=sha256_file(man_csv),
            default_dest_relpath="ws_out",
            expected_train_images=1,
            expected_cal_images=2,
            expected_test_excluded=1,
            expected_label_files=2,
            expected_empty_labels=1,
            expected_non_empty_labels=1,
            expected_missing_labels=1,
            expected_class_mapping_relpath="data_73.yaml",
            expected_class_mapping_sha256=sha256_file(cls_yaml),
            expected_num_classes=73,
        )

        # Duplicate source_image_id rejection
        dup_rows = list(synth_rows)
        dup_rows[1] = dict(dup_rows[1], source_image_id=dup_rows[0]["source_image_id"])
        with pytest.raises(MaterializationV5Error, match="Duplicate source_image_id"):
            validate_yolo_materialization_plan(dup_rows, spec=spec, label_lookup={}, project_root=tmp_root)

        # Invalid / traversal source_image_id rejection
        for bad_id in ["", "   ", "../escape", "bad/id", "bad\\id", "id with spaces"]:
            with pytest.raises(MaterializationV5Error):
                sanitize_filename_token(bad_id, "source_image_id")

        # Real isolated byte-copy materialization succeeds and pairs labels cleanly
        dest_ws = tmp_root / "ws_out"
        res = materialize_hardened_dataset_v5(
            "YOLO_PROTOCOL_B", dest_root=dest_ws, project_root=tmp_root, spec_override=spec
        )
        assert res["completion_manifest"]["completion_status"] == "COMPLETED"
        assert res["full_disk_verification"]["status"] == "WORKSPACE_FULL_REVALIDATION_PASS"
        assert (dest_ws / "images/cal_val/bottle__good__spec_mvtec_bottle_train_good_000.png").read_bytes() == b"IMG_TRAIN_GOOD_000"
        assert (dest_ws / "images/cal_val/bottle__good__spec_mvtec_bottle_test_good_000.png").read_bytes() == b"IMG_TEST_GOOD_000"
        assert (dest_ws / "labels/train/bottle__broken_large__spec_mvtec_bottle_test_broken_large_000.txt").read_bytes() == b"0 0.5 0.5 0.2 0.2\n"

        # Repeated materialization refuses silent overwrite
        with pytest.raises(FileExistsError, match="Refusing to overwrite"):
            materialize_hardened_dataset_v5(
                "YOLO_PROTOCOL_B", dest_root=dest_ws, project_root=tmp_root, spec_override=spec
            )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def test_rev5_dry_run_and_failed_staging_preserved() -> None:
    """Dry run passes collision audit and preserves .datasets_protocol_b_train_val.staging_10cedfde87."""
    res = run_seed42_with_rev5(seed=42, execute=False, project_root=PROJECT_ROOT)
    assert res["mode"] == "DRY_RUN_ONLY"
    assert res["rev2_preserved_sha256"] == EXPECTED_REV2_MATERIALIZER_SHA256
    assert res["rev4_preserved_sha256"] == EXPECTED_REV4_RUNNER_SHA256
    assert res["collision_audit"]["revision5_collisions"]["destination_filename_collisions"] == 0
    assert (PROJECT_ROOT / PRESERVED_FAILED_STAGING_RELPATH).is_dir()

    # Non-42 seeds blocked strictly under this authorization wrapper
    with pytest.raises(ValueError, match="seed=42"):
        run_seed42_with_rev5(seed=123, execute=False, project_root=PROJECT_ROOT)
