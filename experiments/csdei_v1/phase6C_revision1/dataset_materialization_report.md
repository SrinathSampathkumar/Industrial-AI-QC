# Phase 6C Revision 1 — Non-Destructive Dataset Materialization Report

**Implementation:** [non_destructive_materializer.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision1/non_destructive_materializer.py)  
**Status:** Verified via unit & regression tests; **full dataset materialization not launched yet (zero training executed).**

---

## 1. Non-Destructive Real-Copy Guarantees
- Reads exclusively verified Phase 6A Revision 1 CSV manifests (`protocol_a1_standard_mvtec.csv`, `protocol_a2_normal_calibrated.csv`, `protocol_b_image_disjoint_custom.csv`) after SHA-256 verification.
- Uses explicit byte-stream copy (`shutil.copyfileobj` + `shutil.copystat`) — **zero hardlinks, zero symlinks, zero NTFS junctions.**
- Actively enforces on every file copy:
  1. Source and destination have `not path.is_symlink()` and no `FILE_ATTRIBUTE_REPARSE_POINT` flag.
  2. `os.lstat(dst).st_nlink == 1` and distinct inodes (`st_ino(src) != st_ino(dst)`).
  3. Post-copy `sha256_file(dst) == sha256_file(src) == manifest_row['sha256']`.
  4. Existing destination directory fails closed (`FileExistsError`).

## 2. Split & Label Semantics Enforcement
- **YOLO Protocol B (`materialize_yolo_protocol_b`):**
  - Materializes `train` (`3,656` images) and `cal_val` (`1,214` images) ONLY.
  - Emits `data.yaml` containing **ONLY `train: images/train` and `val: images/cal_val`** (`test` key intentionally omitted; `nc: 73` verified against `datasets_yolo/data.yaml` `SHA-256: 2232d2a7...`).
  - Preserves empty normal `.txt` files (`LABEL_EXISTS_EMPTY`) and absent normal `.txt` files (`LABEL_DOES_NOT_EXIST`, zero synthetic files created).
- **PatchCore A1 & A2 (`materialize_patchcore_train_cal`):**
  - Materializes `3,629` normal `train/good` (A1) or `2,903` normal `train/good` + `726` normal `cal_val/good` (A2) ONLY.
  - **Zero** `test` images are copied into training workspaces.
- **Test Verification Summary:** Confirmed in `test_yolo_materialization_real_copies_no_test_and_preserves_labels` (`30` sampled images + `0` test leaks + `st_nlink == 1`) and `test_patchcore_materialization_excludes_all_test_images` (`toothbrush` `48` train / `12` cal / `42` test excluded).
