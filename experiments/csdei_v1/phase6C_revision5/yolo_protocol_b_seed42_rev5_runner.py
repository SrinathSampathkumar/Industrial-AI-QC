"""Phase 6C Revision 5 — YOLO11s Protocol B Seed-42 Runner with Rev 5 Materializer Integration.

Preserves Revision 4 (`yolo_protocol_b_runner_v4.py`) and Revision 2
(`non_destructive_materializer_v2.py`) untouched on disk while binding Revision 5
collision-free dataset materialization into Revision 4's hardened pipeline.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision2.non_destructive_materializer_v2 import APPROVED_MATERIALIZATION_SPECS
from experiments.csdei_v1.phase6C_revision4 import yolo_protocol_b_runner_v4 as v4_runner
from experiments.csdei_v1.phase6C_revision5.non_destructive_materializer_v5 import (
    EXPECTED_REV2_MATERIALIZER_SHA256,
    MATERIALIZER_VERSION,
    PRESERVED_FAILED_STAGING_RELPATH,
    REV2_MATERIALIZER_RELPATH,
    materialize_hardened_dataset_v5,
    run_yolo_collision_audit,
)
from scripts.registry.canonical_registry import sha256_file

EXPECTED_REV4_RUNNER_SHA256 = "afa92791c4a548f19b298c4d4a6d6d80446983300c78b8b6713403ff584c72af"


def run_seed42_with_rev5(
    *,
    seed: int = 42,
    execute: bool = False,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Run collision audit, dry-run/preflight, and optionally Seed-42 training via Rev 4 + Rev 5."""
    if seed != 42:
        raise ValueError(
            f"Authorization strictly covers seed=42 only; seed={seed} is NOT authorized."
        )

    root = project_root.resolve()
    rev2_p = root / REV2_MATERIALIZER_RELPATH
    rev4_p = root / "experiments/csdei_v1/phase6C_revision4/yolo_protocol_b_runner_v4.py"
    rev5_p = Path(__file__).resolve().parent / "non_destructive_materializer_v5.py"

    rev2_sha = sha256_file(rev2_p)
    rev4_sha = sha256_file(rev4_p)
    rev5_sha = sha256_file(rev5_p)

    if rev2_sha != EXPECTED_REV2_MATERIALIZER_SHA256:
        raise RuntimeError(f"Revision 2 materializer was unexpectedly modified: {rev2_sha}")
    if rev4_sha != EXPECTED_REV4_RUNNER_SHA256:
        raise RuntimeError(f"Revision 4 YOLO runner was unexpectedly modified: {rev4_sha}")

    collision_audit = run_yolo_collision_audit(project_root=root)
    if collision_audit["revision5_collisions"]["destination_filename_collisions"] != 0:
        raise RuntimeError("Revision 5 collision audit reported non-zero collisions.")

    dry = v4_runner.build_yolo_protocol_b_dry_run_v4(seed=42, project_root=root)

    if not execute:
        return {
            "runner": "yolo_protocol_b_seed42_rev5_runner",
            "mode": "DRY_RUN_ONLY",
            "materializer_version": MATERIALIZER_VERSION,
            "materializer_sha256": rev5_sha,
            "rev2_preserved_sha256": rev2_sha,
            "rev4_preserved_sha256": rev4_sha,
            "preserved_failed_staging_exists": (root / PRESERVED_FAILED_STAGING_RELPATH).is_dir(),
            "collision_audit": collision_audit,
            "v4_dry_run": dry,
        }

    # Bind Rev 5 materializer in memory into Rev 4's runner without altering Rev 4 source
    orig_fn = v4_runner.materialize_hardened_dataset
    v4_runner.materialize_hardened_dataset = materialize_hardened_dataset_v5
    started_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    t0 = time.monotonic()
    try:
        exec_res = v4_runner.run_yolo_protocol_b_v4(seed=42, execute=True, project_root=root)
    finally:
        v4_runner.materialize_hardened_dataset = orig_fn
    elapsed_s = round(time.monotonic() - t0, 2)
    completed_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    spec = APPROVED_MATERIALIZATION_SPECS["YOLO_PROTOCOL_B"]
    ws_dir = (root / spec.default_dest_relpath).resolve()
    run_dir = (root / "experiments/csdei_v1/phase6C_runs/yolo_protocol_b/yolo11s_proto_b_seed42").resolve()

    provenance_doc = {
        "schema_version": "phase6c_revision5.execution_provenance.v1",
        "materializer_version": MATERIALIZER_VERSION,
        "materializer_relpath": rev5_p.relative_to(root).as_posix(),
        "materializer_sha256": rev5_sha,
        "rev2_materializer_preserved_sha256": sha256_file(rev2_p),
        "rev4_runner_preserved_sha256": sha256_file(rev4_p),
        "workspace_completion_manifest_sha256": sha256_file(ws_dir / "COMPLETION_MANIFEST.json"),
        "collision_audit": collision_audit,
        "started_at_utc": started_utc,
        "completed_at_utc": completed_utc,
        "wall_seconds": elapsed_s,
        "runner_result": exec_res,
    }
    prov_path = run_dir / "rev5_materializer_provenance.json"
    prov_path.write_text(json.dumps(provenance_doc, indent=2), encoding="utf-8")
    return provenance_doc


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6C Revision 5 YOLO11s Protocol B Seed-42 Runner")
    parser.add_argument("--seed", type=int, default=42, choices=[42])
    parser.add_argument("--execute", action="store_true", help="Execute Seed 42 via Rev 4 + Rev 5 materializer.")
    args = parser.parse_args()
    res = run_seed42_with_rev5(seed=args.seed, execute=bool(args.execute))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
