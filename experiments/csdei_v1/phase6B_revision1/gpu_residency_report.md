# Phase 6B Revision 1 — GPU Residency & Device Reporting

**Generated (UTC):** 2026-11-25T16:27:59+00:00
**Target Hardware:** NVIDIA GeForce RTX 2050 (4 GB VRAM)

## Enforced Lifecycle Guarantees
- **On-demand loading:** No batch pre-loading of all 15 PatchCore categories at startup.
- **Single-residency default (`max_resident_models=1`):** Loading a second heavy model automatically evicts the prior resident model (`unload_model()` + `gc.collect()` + `torch.cuda.empty_cache()`).
- **Thread safety:** Protected by `threading.RLock()` inside `CanonicalModelRegistry` (`load_model_on_demand`, `unload_model`, `clear_cache`, `get_residency_status`).
- **No silent CPU fallback:** `resolve_runtime_device('cuda')` fails closed with `RegistryIntegrityError` if CUDA is unavailable; active device (`cuda:0` or `cpu`) and `device_policy` are reported in every response provenance record.
- **Live camera exception:** `backend/live.py` explicitly allows `max_resident_models=2` ONLY after canonical protocol, SHA-256, class-mapping, and mode checks succeed, and releases all models in a `finally` cleanup block.
