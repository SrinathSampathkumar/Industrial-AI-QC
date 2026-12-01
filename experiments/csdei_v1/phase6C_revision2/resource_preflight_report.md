# Phase 6C Revision 2 — Resource Preflight Report (4 GB RAM Gate)

**Implementation:** [training_preflight_v2.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision2/training_preflight_v2.py)

## Mandatory Resource Thresholds (Default)
- **Available System RAM:** **`min_avail_ram_gb = 4.0 GB`** (mandatory default out of `15.65 GB` total).
  - Below `4.0 GB`, preflight **FAILS CLOSED**, does not launch training, and advises closing unnecessary applications and rechecking RAM/VRAM.
  - Any override below `4.0 GB` requires an explicit `RamOverrideAuthorization(authorized_by, reason, approved_min_avail_ram_gb)` and writes an immutable entry to `ram_override_audit.jsonl` (never silently reduced).
- **GPU / VRAM:** `NVIDIA GeForce RTX 2050` (`4,095.5 MB` total, CUDA required, `min_free_vram_mb = 2,500.0`, no silent CPU fallback, `SingleGPULock` exclusive file lock).
- **Disk:** `min_free_disk_gb = 20.0 GB` (`167+ GB` available on `C:`).
- **Worker / Cache Pins:** `workers = 0`, `cache = False`, sequential PatchCore category execution with explicit `gc.collect()` + `torch.cuda.empty_cache()`, and `multi_scale = False` explicitly pinned on YOLO Protocol B.
- **Workspace Completion Gate:** `require_completed_workspace=True` verifies `COMPLETION_MANIFEST.json` (`COMPLETED`), `file_copy_ledger.csv` SHA-256, and exact manifest image & label counts from the ledger itself (ignoring config-text claims).
