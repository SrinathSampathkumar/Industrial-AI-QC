import os
import sys
import torch
from ultralytics import YOLO

# Must be set BEFORE any CUDA calls to reduce allocator fragmentation
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def main():
    print("="*60)
    print("Resuming YOLO11s V3 Balanced Training (Robust Mode)")
    print("="*60)

    # Original directories
    LAST_PT = r"runs/detect/runs/mvtec/yolo11s_mvtec73_v3_balanced/weights/last.pt"
    
    if not os.path.exists(LAST_PT):
        print(f"[ERROR] Checkpoint not found: {LAST_PT}")
        sys.exit(1)

    print(f"Checkpoint found: {LAST_PT}")

    # GPU / cuDNN stability setup
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.cuda.empty_cache()

        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        print(f"\n[GPU] {torch.cuda.get_device_name(0)}")
        print(f"[GPU] VRAM total={total_bytes/1024**3:.2f} GB  free={free_bytes/1024**3:.2f} GB")
    else:
        print("[WARNING] No GPU detected!")

    print("\n[TRAIN] Loading checkpoint...")
    
    # We must load the checkpoint
    try:
        model = YOLO(LAST_PT)
        print("[TRAIN] Checkpoint loaded successfully.")
    except Exception as e:
        print(f"[ERROR] Failed to load checkpoint: {e}")
        sys.exit(1)

    print("\n[TRAIN] Resuming training...")
    # Using project and name to direct output to a new directory as requested
    # exist_ok=True prevents YOLO from appending numbers if the script is restarted
    try:
        results = model.train(
            resume=True,
            project="runs/mvtec",
            name="yolo11s_mvtec73_v3_balanced_resumed",
            exist_ok=True,
            # Force the batch size and imgsz to remain consistent with original
            batch=4,
            imgsz=800,
            device=0,
            workers=2,
            cache=False
        )
        print("\n[DONE] Training complete!")
    except RuntimeError as exc:
        err = str(exc).lower()
        if "out of memory" in err or "cuda error" in err:
            print(f"\n[OOM] CUDA out of memory: {exc}")
            print("[OOM] GPU is fully locked. Restart the script.")
            sys.exit(1)
        elif "cudnn" in err:
            print(f"\n[cuDNN ERROR] {exc}")
            sys.exit(1)
        else:
            raise

if __name__ == "__main__":
    main()
