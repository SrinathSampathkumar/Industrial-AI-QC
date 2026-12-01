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

def resume_experiment(name, last_pt_path):
    print(f"\n{'='*60}")
    print(f"Resuming Experiment: {name}")
    check_gpu()
    
    if not os.path.exists(last_pt_path):
        print(f"[ERROR] Checkpoint not found: {last_pt_path}. Cannot resume.")
        return False
        
    try:
        model = YOLO(last_pt_path)
        print(f"Resuming training from {last_pt_path}...")
        # Ultralytics resume=True automatically picks up kwargs from the run's args.yaml
        model.train(resume=True)
        print(f"Experiment {name} resumed and finished successfully.")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to resume {name}: {e}")
        return False

def run_experiment_new(name, imgsz, initial_batch):
    print(f"\n{'='*60}")
    print(f"Starting New Experiment: {name}")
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
        project="runs/detect/runs/mvtec", # Use the same project dir format that ultralytics created
        name=name,
        exist_ok=False,
        seed=42,
        amp=True,
        cache=False,
        workers=2,
        cos_lr=True,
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
    
    batch_to_try = initial_batch
    while batch_to_try >= 1:
        try:
            model = YOLO(base_model)
            train_kwargs['batch'] = batch_to_try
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
                
                del model
                torch.cuda.empty_cache()
                gc.collect()
                
                if batch_to_try < 1:
                    print("[ERROR] Cannot reduce batch size below 1. Training failed.")
                    raise e
            else:
                raise e

if __name__ == "__main__":
    # 1. Resume v3_balanced
    last_pt_balanced = "runs/detect/runs/mvtec/yolo11s_mvtec73_v3_balanced/weights/last.pt"
    resume_experiment("yolo11s_mvtec73_v3_balanced", last_pt_balanced)
    
    # Clean up before next experiment
    torch.cuda.empty_cache()
    gc.collect()
    
    # 2. Start v3_960
    run_experiment_new("yolo11s_mvtec73_v3_960", imgsz=960, initial_batch=2)
    
    print("\nAll training experiments completed.")
