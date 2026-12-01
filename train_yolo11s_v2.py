"""
YOLO11s Training Experiment — Industrial-AI-QC
Run: yolo11s_mvtec73_v2
Dataset: datasets_yolo/data.yaml (73 classes)

IMPORTANT: Windows requires if __name__ == '__main__' guard for DataLoader workers.
cache='ram' disabled — insufficient RAM (only 1.4 GB free vs 2.7 GB needed).
"""
import os
import hashlib
import time
import torch


def main():
    from ultralytics import YOLO

    # ─────────────────────────────────────────────
    # 0. Safety guard — old run must be untouched
    # ─────────────────────────────────────────────
    OLD_BEST = r"runs/detect/runs/mvtec/yolo11n_mvtec73/weights/best.pt"
    OLD_RUN  = r"runs/detect/runs/mvtec/yolo11n_mvtec73"

    assert os.path.exists(OLD_BEST), f"ERROR: {OLD_BEST} missing"
    old_md5 = hashlib.md5(open(OLD_BEST, "rb").read()).hexdigest()
    print(f"[SAFETY] Old best.pt MD5={old_md5}  (must match after training)")
    print(f"[SAFETY] Old run dir: {OLD_RUN}  exists={os.path.exists(OLD_RUN)}")

    # ─────────────────────────────────────────────
    # 1. GPU / VRAM check
    # ─────────────────────────────────────────────
    if torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        free_gb  = free_bytes  / 1024**3
        total_gb = total_bytes / 1024**3
        print(f"\n[GPU] {torch.cuda.get_device_name(0)}")
        print(f"[GPU] VRAM total={total_gb:.2f} GB   free={free_gb:.2f} GB")

        # RTX 2050 4GB: yolo11s at imgsz=800, batch=8 may be tight
        # Start with batch=8; OOM handler will reduce to 4
        BATCH = 8
        IMGSZ = 800
        print(f"[GPU] Attempting batch={BATCH}, imgsz={IMGSZ}")
    else:
        print("[WARNING] No GPU — CPU training (very slow)")
        BATCH = 4
        IMGSZ = 640

    # ─────────────────────────────────────────────
    # 2. Load YOLO11s
    # ─────────────────────────────────────────────
    print("\n[TRAIN] Loading yolo11s.pt ...")
    model = YOLO("yolo11s.pt")

    # ─────────────────────────────────────────────
    # 3. Train
    # Note: cache=False (insufficient RAM for cache='ram')
    #       workers=2 (safer on Windows with 4GB VRAM)
    # ─────────────────────────────────────────────
    TRAIN_KWARGS = dict(
        data="datasets_yolo/data.yaml",
        epochs=200,
        imgsz=IMGSZ,
        batch=BATCH,
        device=0,
        project="runs/mvtec",
        name="yolo11s_mvtec73_v2",
        exist_ok=False,
        # LR
        lr0=0.01,
        lrf=0.001,
        cos_lr=True,
        warmup_epochs=5,
        # Regularization
        dropout=0.1,
        weight_decay=0.0005,
        # Augmentation
        degrees=10.0,
        flipud=0.3,
        fliplr=0.5,
        scale=0.6,
        mixup=0.15,
        copy_paste=0.3,
        close_mosaic=30,
        multi_scale=True,
        # Loss weights
        box=7.5,
        cls=1.0,
        dfl=1.5,
        # Training settings
        patience=50,
        seed=42,
        amp=True,
        cache=False,      # RAM insufficient for cache='ram' (need 2.7GB, have 1.4GB)
        workers=2,        # Reduced for Windows stability
        plots=True,
        save=True,
        verbose=True,
    )

    print("\n[TRAIN] Configuration:")
    for k, v in TRAIN_KWARGS.items():
        print(f"  {k:<22s} = {v}")

    t_start = time.time()

    try:
        results = model.train(**TRAIN_KWARGS)
        batch_used = BATCH

    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            print(f"\n[OOM] CUDA out of memory with batch={BATCH}!")
            print(f"[OOM] Clearing cache and retrying with batch=4 ...")
            torch.cuda.empty_cache()
            model = YOLO("yolo11s.pt")
            TRAIN_KWARGS["batch"] = 4
            TRAIN_KWARGS["exist_ok"] = True
            results = model.train(**TRAIN_KWARGS)
            batch_used = 4
            print("[OOM] Recovered — trained with batch=4")
        else:
            raise

    t_end = time.time()
    elapsed_min = (t_end - t_start) / 60

    print(f"\n{'='*60}")
    print(f"[DONE] Training complete!")
    print(f"[DONE] Batch size used : {batch_used}")
    print(f"[DONE] Total time      : {elapsed_min:.1f} minutes")
    print(f"[DONE] Save dir        : runs/mvtec/yolo11s_mvtec73_v2/")
    print(f"{'='*60}")

    # ─────────────────────────────────────────────
    # 4. Verify old run still intact
    # ─────────────────────────────────────────────
    old_md5_after = hashlib.md5(open(OLD_BEST, "rb").read()).hexdigest()
    if old_md5 == old_md5_after:
        print(f"\n[SAFETY] ✓ Old best.pt unchanged (MD5={old_md5_after})")
    else:
        print(f"\n[SAFETY] !!! ERROR: Old best.pt was MODIFIED !!!")
        print(f"  Before: {old_md5}")
        print(f"  After : {old_md5_after}")

    print("\n[NEXT] Run: python validate_v2.py")


if __name__ == "__main__":
    main()
