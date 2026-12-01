"""Phase 6C Revision 5 — Strict Ultralytics Label-Cache Inspector & Archiver.

Distinguishes known Ultralytics-generated label cache files
(`labels/train.cache`, `labels/cal_val.cache`) from any unexpected files inside
`datasets_protocol_b_train_val`, validates their contents contain zero test paths
and exact expected train/cal_val counts, archives them cleanly outside the workspace,
and runs unmodified Revision 3 `verify_workspace_full()`.
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import APPROVED_MATERIALIZATION_SPECS
from experiments.csdei_v1.phase6C_revision3.workspace_integrity_verifier import (
    WorkspaceIntegrityError,
    _assert_not_link,
    verify_workspace_full,
)
from scripts.registry.canonical_registry import sha256_file

ALLOWED_GENERATED_CACHE_RELPATHS = frozenset({"labels/train.cache", "labels/cal_val.cache"})


def validate_and_archive_yolo_caches(
    *,
    workspace_dir: Path,
    archive_dir: Path,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Validate derived `.cache` files strictly, archive them cleanly, then run verify_workspace_full()."""
    ws = workspace_dir.resolve()
    spec = APPROVED_MATERIALIZATION_SPECS["YOLO_PROTOCOL_B"]
    ledger_p = ws / "file_copy_ledger.csv"
    if not ledger_p.is_file():
        raise WorkspaceIntegrityError(f"Missing file_copy_ledger.csv in {ws}")

    with ledger_p.open("r", encoding="utf-8") as fh:
        lrows = list(csv.DictReader(fh))
    expected_set: set[str] = {"COMPLETION_MANIFEST.json", "file_copy_ledger.csv", "data.yaml"}
    for r in lrows:
        expected_set.add(r["dst_rel_image_path"])
        if r.get("dst_rel_label_path"):
            expected_set.add(r["dst_rel_label_path"])

    actual_files: set[str] = set()
    for p in ws.rglob("*"):
        _assert_not_link(p)
        if p.is_file():
            actual_files.add(p.relative_to(ws).as_posix())

    extra_files = sorted(actual_files - expected_set)
    disallowed = [rel for rel in extra_files if rel not in ALLOWED_GENERATED_CACHE_RELPATHS]
    if disallowed:
        raise WorkspaceIntegrityError(
            f"Unexpected non-cache extra file(s) detected in workspace: {disallowed}"
        )

    os.environ.setdefault(
        "YOLO_CONFIG_DIR",
        str((project_root / "experiments/csdei_v1/phase6C_runs/_ultralytics_cfg").resolve()),
    )
    from ultralytics.data.utils import load_dataset_cache_file

    archive_dir.mkdir(parents=True, exist_ok=True)
    archived_records: list[dict[str, Any]] = []
    for rel in extra_files:
        cache_p = ws / rel
        split_tag = "train" if rel == "labels/train.cache" else "cal_val"
        expected_n = spec.expected_train_images if split_tag == "train" else spec.expected_cal_images

        obj = load_dataset_cache_file(cache_p)
        if not isinstance(obj, dict) or "labels" not in obj or "results" not in obj:
            raise WorkspaceIntegrityError(f"Malformed Ultralytics cache file: {rel}")
        labels = obj["labels"]
        im_files = [str(item.get("im_file", "")) for item in labels]
        test_hits = [f for f in im_files if "test" in Path(f).parts]
        wrong_split = [f for f in im_files if f"/images/{split_tag}/" not in f.replace("\\", "/")]
        corrupt_count = int(obj["results"][3]) if len(obj["results"]) >= 4 else -1
        if len(labels) != expected_n or test_hits or wrong_split or corrupt_count != 0:
            raise WorkspaceIntegrityError(
                f"Cache validation failed for {rel}: n={len(labels)} (exp={expected_n}), "
                f"test_hits={len(test_hits)}, wrong_split={len(wrong_split)}, corrupt={corrupt_count}"
            )

        pre_sha = sha256_file(cache_p)
        dst_p = archive_dir / cache_p.name
        shutil.move(str(cache_p), str(dst_p))
        post_sha = sha256_file(dst_p)
        if post_sha != pre_sha:
            raise WorkspaceIntegrityError(f"Archive SHA-256 mismatch moving {rel}")
        archived_records.append(
            {
                "workspace_relpath": rel,
                "archived_path": dst_p.resolve().relative_to(project_root.resolve()).as_posix(),
                "sha256": post_sha,
                "bytes": dst_p.stat().st_size,
                "n_entries": len(labels),
                "corrupt_count": corrupt_count,
                "test_paths_found": 0,
            }
        )

    ws_verification = verify_workspace_full(allowlist_key="YOLO_PROTOCOL_B", workspace_dir=ws)
    manifest_p = archive_dir / "cache_archive_manifest.json"
    doc = {
        "schema_version": "phase6c_revision5.yolo_cache_archive.v1",
        "recorded_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "archived_caches": archived_records,
        "post_archive_workspace_verification": ws_verification,
    }
    manifest_p.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return doc


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate & archive Ultralytics derived label caches cleanly.")
    parser.add_argument(
        "--archive-dir",
        type=Path,
        required=True,
        help="Destination folder for archived train.cache and cal_val.cache.",
    )
    args = parser.parse_args()
    res = validate_and_archive_yolo_caches(
        workspace_dir=PROJECT_ROOT / "experiments/csdei_v1/phase6C_runs/datasets_protocol_b_train_val",
        archive_dir=args.archive_dir.resolve(),
        project_root=PROJECT_ROOT,
    )
    print(json.dumps(res, indent=2))
