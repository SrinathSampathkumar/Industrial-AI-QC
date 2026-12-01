# Phase 6B Revision 1 — Registry Schema Validation Report

**Generated (UTC):** 2026-11-25T16:27:59+00:00
**Schema Version:** `phase6b_revision1.canonical_model_registry.v1`

## Enforced Schema & Path Security Checks (`scripts/registry/canonical_registry.py`)

1. `schema_version` required and validated against `SUPPORTED_SCHEMA_VERSIONS`.
2. Top-level types (`models`, `thresholds`, `scalers` as lists) validated atomically before populating internal state (zero partial loading on malformed JSON).
3. Unique `model_id` and unique calibration `artifact_id` enforced (`Duplicate ... rejected`).
4. Strict 64-char lowercase hex SHA-256 regex `^[0-9a-f]{64}$` validated for checkpoints, thresholds, and scalers.
5. Enum checks enforced for `model_family`, `split_protocol`, `artifact_eligibility`, `RuntimeMode`, and `category` (including family<->taxonomy alignment & `num_classes`).
6. Relative path enforcement: rejects absolute paths, Windows drive letters, `..` traversal, empty segments, unsupported extensions, backup tokens (`_backup_`, `backup`, `.old`), and symlink escapes outside `PROJECT_ROOT`.
7. Missing files and SHA-256 mismatches fail closed with `FileNotFoundError` / `RegistryIntegrityError` before weights are loaded.
