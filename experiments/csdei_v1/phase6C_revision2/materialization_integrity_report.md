# Phase 6C Revision 2 — Materialization Integrity Report

**Implementation:** [non_destructive_materializer_v2.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision2/non_destructive_materializer_v2.py)

## 1. Strict Allowlist Interface (No Caller Manifest/Hash/Row-Limit Overrides)
- `materialize_experiment_workspace(allowlist_key, *, dest_root=None, project_root=PROJECT_ROOT)` accepts ONLY keys in `APPROVED_MATERIALIZATION_SPECS`:
  - `PATCHCORE_A1`: `patchcore_a1_config.yaml` (`SHA: e6dd2cf4...`) + `protocol_a1_standard_mvtec.csv` (`SHA: 61a6bc55...`) -> exact `3,629` normal train / `0` cal / `1,725` test excluded.
  - `PATCHCORE_A2`: `patchcore_a2_config.yaml` (`SHA: d2d8d3cb...`) + `protocol_a2_normal_calibrated.csv` (`SHA: b458c002...`) -> exact `2,903` normal train / `726` normal cal / `1,725` test excluded.
  - `YOLO_PROTOCOL_B`: `yolo_protocol_b_config.yaml` (`SHA: e900269a...`) + `protocol_b_image_disjoint_custom.csv` (`SHA: ff082628...`) -> exact `3,656` train / `1,214` `cal_val` / `4,635` label files (`1,005` non-empty + `3,630` empty) / `235` missing normal labels / `484` test excluded / `73` classes (`datasets_yolo/data.yaml` `SHA: 2232d2a7...`).
- `manifest_path`, `expected_manifest_sha256`, and `rows_limit` are excluded from the production signature (`TypeError` if passed).

## 2. Atomic 10-Step Transaction & Recovery Guarantees
1. Verify `config_lock_manifest.json` (`08e49635...`), config YAML SHA-256, manifest SHA-256, inventory fingerprint (`e25b3686...`), and 73-class mapping YAML SHA-256.
2. Create isolated temporary staging directory `.<dest>.staging_<uuid>` containing `STAGING_STATUS.json` (`status="IN_PROGRESS_INCOMPLETE"`).
3. Copy every image & label via true byte copy (`shutil.copyfileobj` + `copystat`) checking zero symlinks, zero NTFS reparse/junction flags, `st_nlink == 1`, and distinct inodes.
4. Verify destination SHA-256 == manifest SHA-256.
5. Re-verify source SHA-256 unchanged after copy.
6. Verify exact expected image and label counts BEFORE committing.
7. Write `file_copy_ledger.csv` and compute its SHA-256.
8. Write `COMPLETION_MANIFEST.json` (`completion_status="COMPLETED"`) with all 13 required provenance & count fields, then delete `STAGING_STATUS.json`.
9. Re-scan staging directory to confirm zero links/junctions.
10. Atomically promote via `os.replace(staging_dir, dest_root)`.

- On interruption, `STAGING_STATUS.json` is updated to `FAILED_OR_INTERRUPTED_INCOMPLETE` (`promotion_prohibited: true`), never promoted, never accepted by `verify_completed_workspace()`, and inspectable via `inspect_incomplete_staging()`.
