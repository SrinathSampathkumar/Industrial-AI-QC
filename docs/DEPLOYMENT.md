# Deployment Guide — Industrial AI Quality Control

> Step-by-step instructions to set up and run the system from scratch.

---

## System Requirements

| Component | Requirement |
|---|---|
| **Operating System** | Windows 10/11, Ubuntu 20.04+, macOS 12+ |
| **Python** | 3.12 (exact version recommended) |
| **GPU (recommended)** | NVIDIA CUDA 12.1 compatible GPU, ≥ 6 GB VRAM |
| **RAM** | ≥ 16 GB (loading 15 PatchCore models requires significant memory) |
| **Disk Space** | ≥ 10 GB (for models, datasets, and virtual environment) |

> **CPU-only mode** is supported but significantly slower. Inference time increases approximately 5–10× compared to GPU.

---

## Step 1 — Install Python 3.12

Download from [python.org](https://www.python.org/downloads/release/python-3120/).

Verify installation:
```bash
python --version
# Expected: Python 3.12.x
```

---

## Step 2 — Clone or Extract the Repository

```bash
git clone https://github.com/SrinathSampathkumar/Industrial-AI-QC.git
cd Industrial-AI-QC
```

Or extract the provided archive and navigate into the folder.

---

## Step 3 — Create a Virtual Environment

```bash
python -m venv venv
```

---

## Step 4 — Activate the Virtual Environment

**Windows (Command Prompt):**
```cmd
venv\Scripts\activate
```

**Windows (PowerShell):**
```powershell
venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

After activation, your prompt will show `(venv)` as a prefix.

---

## Step 5 — Install Dependencies

```bash
pip install -r requirements.txt
```

This installs all packages including:
- `anomalib==2.5.0` — PatchCore framework
- `torch==2.5.1+cu121` — PyTorch with CUDA 12.1
- `ultralytics==8.4.84` — YOLO11
- `fastapi` + `uvicorn` — API server
- `opencv-python`, `Pillow`, `scikit-learn` — image processing and ML utilities

> **CPU-only PyTorch:** If you do not have a CUDA GPU, install the CPU build instead:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
> pip install -r requirements.txt --ignore-installed torch torchvision
> ```

---

## Step 6 — Verify Model Files Are Present

Ensure the following files and directories exist before starting the API:

```
models/patchcore/<category>/Patchcore/MVTecAD/<category>/v1/weights/lightning/model.ckpt
models/thresholds/thresholds.json
models/scalers/<category>_scaler.pkl
models/checkpoints/best_masks_v1.pt
```

If the models are distributed as a ZIP archive, extract them:
```bash
# Windows
Expand-Archive models/Industrial_AI_QC_PatchCore_Models.zip -DestinationPath models/

# Linux / macOS
unzip models/Industrial_AI_QC_PatchCore_Models.zip -d models/
```

---

## Step 7 — Start the FastAPI Server

```bash
uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

For development with auto-reload on code changes:
```bash
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

**Expected startup output:**
```
INFO:     Started server process
INFO:     Waiting for application startup.
INFO     [api] Loading HybridInspectionPipeline ...
INFO     Loading YOLO model from: models/checkpoints/best_masks_v1.pt
INFO     YOLO model ready. Classes: 73
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

---

## Step 8 — Open Swagger UI

Navigate to:
```
http://localhost:8000/docs
```

The Swagger UI loads all endpoints automatically. No additional configuration is needed.

---

## Step 9 — (Optional) Live Webcam Mode

```bash
# Basic usage
python backend/live.py --category bottle

# Specify camera index
python backend/live.py --category leather --camera 1

# Disable GradCAM overlay
python backend/live.py --category cable --no-gradcam

# Custom skip frames (run PatchCore every 5 frames instead of 3)
python backend/live.py --category tile --skip-frames 5
```

**Controls:**
- `Q` — Quit
- `S` — Save snapshot to `results/gradcam/snapshot_XXXX.png`

---

## Common Startup Problems and Fixes

### Problem: `ModuleNotFoundError: No module named 'anomalib'`

**Cause:** Virtual environment is not activated, or dependencies are not installed.

**Fix:**
```bash
venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

---

### Problem: `FileNotFoundError: No valid checkpoint found for 'bottle'`

**Cause:** PatchCore model files are missing from `models/patchcore/`.

**Fix:** Extract the model archive or run training:
```bash
python scripts/training/train_patchcore.py --category bottle
```

---

### Problem: `FileNotFoundError: Scaler not found: models/scalers/bottle_scaler.pkl`

**Cause:** MinMax scalers have not been generated.

**Fix:**
```bash
python scripts/training/generate_scalers.py
```

---

### Problem: CUDA out of memory error

**Cause:** Loading multiple large PatchCore models simultaneously exceeds GPU VRAM.

**Fix:** Reduce concurrent model loading by only inspecting one category at a time. Alternatively, the `ModelRegistry` only loads models on first request — if only a few categories are used regularly, memory usage will be limited.

---

### Problem: `Address already in use` when starting the server

**Cause:** Another process is already running on port 8000.

**Fix:**
```bash
# Windows — find and kill the process on port 8000
netstat -ano | findstr :8000
taskkill /PID <PID> /F

# Linux
lsof -ti:8000 | xargs kill -9
```

Or use a different port:
```bash
uvicorn backend.app:app --port 8001
```

---

### Problem: `ImportError: DLL load failed` (Windows, PyTorch)

**Cause:** CUDA DLLs are not on the system PATH, or the CUDA toolkit version mismatches PyTorch's expected version.

**Fix:** Install CUDA Toolkit 12.1 from [developer.nvidia.com/cuda-downloads](https://developer.nvidia.com/cuda-downloads) and restart the system.

---

### Problem: Swagger UI shows `Failed to fetch`

**Cause:** The API server is not running, or CORS is blocking the browser request.

**Fix:** Ensure the server is running (`uvicorn` process is active) and access Swagger at the exact same host/port as the server (e.g., `localhost:8000/docs`, not `127.0.0.1:8000/docs` if the server was started on `localhost`).

---

### Problem: `FutureWarning: Importing from timm.models.layers is deprecated`

**Cause:** The version of `timm` installed has a deprecation in its import path. This is a warning from the `anomalib` dependency, not from project code.

**Fix:** This warning does not affect functionality. It can be suppressed with:
```python
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
```
Or by upgrading `timm`:
```bash
pip install --upgrade timm
```

---

## Environment Variable Reference

| Variable | Default | Description |
|---|---|---|
| `PORT` | `8000` | Override via `--port` flag to `uvicorn` |
| `LOG_LEVEL` | `INFO` | Set to `DEBUG` for verbose inference logs |
