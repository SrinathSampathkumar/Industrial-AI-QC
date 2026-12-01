import os
import torch
import gc
from ultralytics import YOLO

def check_gpu():
    if torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        free_gb = free_bytes / 1024**3
        total_gb = total_bytes / 1024**3
        print(f"[GPU] {torch.cuda.get_device_name(0)}")
        print(f"[GPU] VRAM total={total_gb:.2f} GB, free={free_gb:.2f} GB")
    else:
        print("[WARNING] No GPU detected.")

def run_experiment(name, imgsz, initial_batch):
    print(f"\n{'='*60}")
    print(f"Starting Experiment: {name}")
    check_gpu()
    
    base_model = "runs/detect/runs/mvtec/yolo11s_mvtec73_v2-6/weights/best.pt"
    if not os.path.exists(base_model):
        raise FileNotFoundError(f"Base model not found: {base_model}")
        
    train_kwargs = dict(
        data="datasets_yolo_balanced/data_balanced.yaml",
        epochs=150,
        patience=50,
        imgsz=imgsz,
        batch=initial_batch,
        device=0,
        project="runs/mvtec",
        name=name,
        exist_ok=False,
        seed=42,
        amp=True,
        cache=False,
        workers=2,
        cos_lr=True,
        # Moderate augmentations, no copy_paste
        degrees=3.0,
        translate=0.05,
        scale=0.40,
        shear=1.0,
        perspective=0.0003,
        fliplr=0.5,
        mosaic=0.7,
        mixup=0.05,
        close_mosaic=15,
        copy_paste=0.0,
    )
    
    print("\n[CONFIG]")
    for k, v in train_kwargs.items():
        print(f"  {k}: {v}")
        
    batch_to_try = initial_batch
    
    while batch_to_try >= 1:
        try:
            model = YOLO(base_model)
            train_kwargs['batch'] = batch_to_try
            # If we fall back, we might need to exist_ok=True if the run dir was created but failed
            if batch_to_try < initial_batch:
                train_kwargs['exist_ok'] = True
                
            print(f"Attempting training with batch={batch_to_try}...")
            model.train(**train_kwargs)
            print(f"Experiment {name} finished successfully with batch={batch_to_try}.")
            break
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"[OOM] Out of memory with batch={batch_to_try}.")
                batch_to_try //= 2
                
                # Force cleanup
                del model
                torch.cuda.empty_cache()
                gc.collect()
                
                if batch_to_try < 1:
                    print("[ERROR] Cannot reduce batch size below 1. Training failed.")
                    raise e
            else:
                raise e

if __name__ == "__main__":
    # Experiment 1
    run_experiment("yolo11s_mvtec73_v3_balanced", imgsz=800, initial_batch=4)
    
    # Clean up before Experiment 2
    torch.cuda.empty_cache()
    gc.collect()
    
    # Experiment 2
    run_experiment("yolo11s_mvtec73_v3_960", imgsz=960, initial_batch=2)
    
    print("\nAll training experiments completed.")
