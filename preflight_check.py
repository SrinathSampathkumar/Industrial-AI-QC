"""Pre-flight check before YOLO11s training."""
import hashlib, os, yaml, torch
from ultralytics import YOLO

print("=" * 60)
print("PRE-FLIGHT CHECKS — YOLO11s Training Experiment")
print("=" * 60)

print("\n[1] GPU / ENVIRONMENT")
print(f"  PyTorch version    : {torch.__version__}")
print(f"  CUDA available     : {torch.cuda.is_available()}")
print(f"  CUDA version       : {torch.version.cuda}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"  GPU name           : {p.name}")
    print(f"  VRAM total         : {p.total_memory / 1024**3:.2f} GB")
    free, total = torch.cuda.mem_get_info(0)
    print(f"  VRAM free          : {free / 1024**3:.2f} GB")
    print(f"  Compute capability : {p.major}.{p.minor}")

import ultralytics
print(f"  Ultralytics ver    : {ultralytics.__version__}")

print("\n[2] YOLO11s LOAD TEST")
model11s = YOLO("yolo11s.pt")
params = sum(p.numel() for p in model11s.model.parameters())
print(f"  yolo11s.pt loaded  : OK")
print(f"  Parameters         : {params:,}")
del model11s  # free VRAM

print("\n[3] EXISTING MODEL INTEGRITY")
old_path = r"runs/detect/runs/mvtec/yolo11n_mvtec73/weights/best.pt"
if os.path.exists(old_path):
    size = os.path.getsize(old_path)
    md5 = hashlib.md5(open(old_path, "rb").read()).hexdigest()
    old_model = YOLO(old_path)
    nc = len(old_model.names)
    del old_model
    print(f"  best.pt exists     : YES")
    print(f"  best.pt size       : {size:,} bytes")
    print(f"  best.pt MD5        : {md5}")
    print(f"  best.pt classes    : {nc}")
    print(f"  UNTOUCHED          : will not be modified")
else:
    print(f"  !!! ERROR: {old_path} NOT FOUND")

print("\n[4] DATA.YAML VERIFICATION")
with open("datasets_yolo/data.yaml") as f:
    data = yaml.safe_load(f)
nc = len(data["names"])
print(f"  File               : datasets_yolo/data.yaml")
print(f"  Class count        : {nc}")
print(f"  Train path         : {data['train']}")
print(f"  Val path           : {data['val']}")
print(f"  First class        : {data['names'][0]}")
print(f"  Last class         : {data['names'][72]}")
print(f"  73 classes OK      : {nc == 73}")

print("\n[5] RUN DIRECTORY CHECK")
old_run = r"runs/detect/runs/mvtec/yolo11n_mvtec73"
new_run_check = r"runs/detect/runs/mvtec/yolo11s_mvtec73_v2"
print(f"  Old run exists     : {os.path.exists(old_run)}")
print(f"  New run pre-exists : {os.path.exists(new_run_check)}")

print("\n" + "=" * 60)
print("ALL PRE-FLIGHT CHECKS COMPLETE")
print("=" * 60)
