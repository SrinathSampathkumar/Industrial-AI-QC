c"""
YOLO11s Training Resume Script
Run this script to resume training from the last saved epoch.

Fixes applied:
  - PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  → reduces VRAM fragmentation
    that causes OOM on long runs even when total usage looks OK
  - torch.backends.cudnn.benchmark = False            → stable cuDNN kernel paths
  - torch.backends.cudnn.deterministic = True
  - multi_scale=False                                 → fixed imgsz=800, no variation
  - batch=2                                           → safest for 4GB over 200 epochs
  - OOM handler exits cleanly instead of retrying     → in-process retry itself OOMs
    when GPU memory is fully locked; restart the script instead
"""
import os
import sys
import torch

# Must be set BEFORE any CUDA calls — reduces allocator fragmentation
# that builds up silently over many epochs and causes OOM mid-training
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def main():
    from ultralytics import YOLO

    LAST_PT = r"runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/weights/last.pt"

    if not os.path.exists(LAST_PT):
        print(f"[ERROR] Checkpoint not found: {LAST_PT}")
        return

    print("="*60)
    print("Resuming YOLO11s Training (OOM-safe + cuDNN-safe mode)...")
    print(f"Checkpoint : {LAST_PT}")
    print(f"batch=2, multi_scale=False, expandable_segments=True")
    print("="*60)

    # ── GPU / cuDNN stability setup ────────────────────────────────────
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark     = False   # no auto-kernel selection
        torch.backends.cudnn.deterministic = True
        torch.cuda.empty_cache()

        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        print(f"\n[GPU] {torch.cuda.get_device_name(0)}")
        print(f"[GPU] VRAM total={total_bytes/1024**3:.2f} GB  free={free_bytes/1024**3:.2f} GB")
        print(f"[GPU] cudnn.benchmark=False  deterministic=True")
    else:
        print("[WARNING] No GPU — CPU training (very slow)")

    # ── Load checkpoint ────────────────────────────────────────────────
    print("\n[TRAIN] Loading checkpoint...")
    model = YOLO(LAST_PT)

    # ── Resume training ────────────────────────────────────────────────
    # batch=2   : safest setting for 4 GB VRAM over long 200-epoch runs.
    #             Avoids the incremental VRAM fragmentation OOM that hit at epoch 63.
    # multi_scale=False : fixed imgsz=800 — variable sizes caused cuDNN crash before.
    # resume=True       : restores optimizer state + epoch counter from checkpoint.
    try:
        results = model.train(resume=True, multi_scale=False, batch=2)
        print("\n[DONE] Training complete!")
        print("Run `python validate_v2.py` to evaluate the final model.")

    except RuntimeError as exc:
        err = str(exc).lower()
        if "out of memory" in err or "cuda error" in err:
            # Do NOT attempt in-process recovery — when GPU is fully OOM,
            # even empty_cache() fails. Exit cleanly; restart the script.
            print(f"\n[OOM] CUDA out of memory: {exc}")
            print("[OOM] GPU is fully locked — cannot recover in-process.")
            print("[OOM] last.pt is safe. Restart: python resume_training.py")
            sys.exit(1)
        elif "cudnn" in err:
            print(f"\n[cuDNN ERROR] {exc}")
            print("Check GPU temperature and driver. last.pt is safe.")
            sys.exit(1)
        else:
            raise

if __name__ == "__main__":
    main()

