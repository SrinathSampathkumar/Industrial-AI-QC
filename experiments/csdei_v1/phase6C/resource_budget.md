# Phase 6C — RTX 2050 & System Resource Budget

**Measured Live Host Environment (`2026-11-25`):**
- **GPU:** `NVIDIA GeForce RTX 2050` — **`4,095.5 MB` (~4.00 GB) VRAM**, CUDA Compute Capability `8.6` (`torch==2.5.1+cu121`)
- **CPU:** `12` logical cores
- **Host System RAM:** **`15.65 GB` total / `2.90 GB` available** (tight RAM constraint!)
- **Disk Space (`C:`):** **`167.57 GB` free** / `475.59 GB` total
- **Ultralytics / PyTorch Stack:** `ultralytics==8.4.84`, PyTorch `2.5.1+cu121`, `anomalib==2.5.0`

---

## 1. Per-Experiment Budget Estimates

| Experiment | Peak GPU VRAM Est. | Batch / Grad Accum | Host RAM Strategy | Estimated Wall-Clock (RTX 2050) | Estimated Disk Footprint |
|---|---|---|---|---|---|
| **Track A1 — PatchCore (`15` cats sequential)** | ~1.2–1.8 GB (`wide_resnet50_2` frozen FP32 + coreset kNN) | `train_bs=16`, `eval_bs=8`, `max_resident_models=1` | `workers=2`, explicit `gc.collect()` + `torch.cuda.empty_cache()` after each category | ~35–55 min total (15 cats) | ~3.5–4.0 GB (`model.pt` ~1.89 GB + Lightning `.ckpt` ~1.9 GB; CSVs `<5 MB`) |
| **Track A2 — PatchCore (`15` cats sequential)** | ~1.2–1.8 GB | `train_bs=16`, `eval_bs=8`, `max_resident_models=1` | `workers=2`, explicit cache eviction between categories | ~35–55 min total (15 cats) | ~3.2–3.8 GB (smaller 2,903-image memory banks + JSON thresholds `<1 MB`) |
| **Track B — YOLO11s (`640px`, 120 epochs, `seed=42`)** | ~2.0–2.6 GB (`imgsz=640`, `batch=4`, `amp=True`) | `batch=4`, `nbs=64` (accum `16`) | **`cache=False` mandatory** (live RAM `2.90 GB` free is insufficient for RAM caching), `workers=2` | ~60–90 min per seed (~3–4.5 hr for 3 seeds) | ~0.08–0.15 GB per run (`best.pt`+`last.pt`+plots ~50–100 MB each) + ~0.5 GB materialized hardlink/dataset view (`~0 GB` extra blocks if hardlinked on NTFS) |

- **Total Disk Required (A1 + A2 + Track B 3 seeds):** **`~8.0 GB`** vs **`167.57 GB` free** -> **PASS (4.8% of free disk)**
- **Critical Memory Safeguards:**
  1. Never run YOLO and PatchCore concurrently (`max_parallel_gpu_jobs = 1`).
  2. Set `cache: false` and `workers: 2` on Windows due to `2.90 GB` available RAM (close background browser/IDE bloat before launching).
  3. Force `num_threads` / `empty_cache()` / `del model` between every PatchCore category so category `screw` (~301 MB memory bank) does not fragment VRAM before `transistor`/`zipper`.
  4. Checkpoint saving: Ultralytics saves `best.pt` (on `cal_val`) and `last.pt` every epoch + `save_period: 10`, supporting clean resume on `--resume last.pt` in case of Windows sleep/power interruption.
