# Phase 6C Revision 1 — Resource & Hardware Preflight Report

**Validator:** [training_preflight.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision1/training_preflight.py)  
**Verified Live Measurements (`2026-11-25`):**

| Resource / Dependency | Live Measured Value | Locked Requirement | Status |
|---|---|---|---|
| **GPU / CUDA** | `NVIDIA GeForce RTX 2050` (`4,095.5 MB` total / `3,305.7 MB` free VRAM, `torch==2.5.1+cu121`) | `CUDA required` (`device_policy='cuda'`, `min_free_vram_mb=2500.0`, no CPU fallback) | **PASS** |
| **System RAM** | `15.65 GB` total / `1.75–2.43 GB` currently available | `min_total_ram_gb=14.0`, `min_avail_ram_gb=1.5`, `cache=False`, `workers=0` mandatory | **PASS (Tight RAM)** |
| **Disk (`C:`)** | `167.44 GB` free | `min_free_disk_gb=20.0` (estimated A1+A2+B real copies & weights ~`16.5 GB`) | **PASS** |
| **Packages** | `ultralytics==8.4.84`, `anomalib==2.5.0`, `torch==2.5.1+cu121` | Exact pinned version checks inside `run_training_preflight()` | **PASS** |
| **Single-GPU Concurrency Lock** | `gpu_training.lock` exclusive `O_CREAT | O_EXCL` | `max_parallel_gpu_jobs=1`; sequential category eviction (`gc.collect()` + `torch.cuda.empty_cache()`) | **PASS** |
| **Output Non-Overwrite** | `phase6C_runs/` absent | Fails closed (`FileExistsError`) if target dir already exists | **PASS** |
