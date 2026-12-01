# Phase 6C Revision 2 — Test Gate Security & Threat Model Report

**Implementations:**
- [tamper_evident_test_ledger.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision2/tamper_evident_test_ledger.py)
- [sealed_test_gate_v2.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision2/sealed_test_gate_v2.py)
- [registered_checkpoint_selector.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision2/registered_checkpoint_selector.py)
- [registered_calibration_manager.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision2/registered_calibration_manager.py)
- [test_evaluation_runner_v2.py](file:///C:/PROJECTS/Industrial-AI-QC/experiments/csdei_v1/phase6C_revision2/test_evaluation_runner_v2.py)

---

## 1. Tamper-Evident Append-Only Ledger Controls
- Sequential monotonic `seq` (`1..N`), unique `event_id`, `prev_event_hash` SHA-256 chain from `0*64`, canonical JSON hashing, and **HMAC-SHA256** authentication (`event_hmac`).
- HMAC secret key stored outside project root (`%LOCALAPPDATA%/Industrial-AI-QC/phase6c_rev2/ledger_hmac.key`) with Windows DPAPI (`CryptProtectData` / `CryptUnprotectData`) protection when enabled.
- Exclusive Windows file lock (`msvcrt.locking`) around append & verification, `os.fsync()`, and atomic separate `audit_anchor.json` (`latest_seq`, `latest_event_sha256`, `latest_event_hmac`, `anchor_hmac`).
- Full integrity check (`verify_integrity()`) runs before every read or state transition, catching deletion, truncation, payload alteration, anchor desync, and event reordering.

## 2. Strict State Machine & Provenance Verification
`PENDING -> AUTHORIZED -> CHECKPOINT_SELECTED -> CALIBRATION_VERIFIED -> TEST_STAGED -> EVALUATION_RUNNING -> COMPLETED` (failures transition to `FAILED_REQUIRES_REVIEW`).
- Gate generates its own `invocation_id = inv_<16 hex>` inside `initiate_invocation()`; forged IDs fail.
- Never trusts `selection_split='cal_val'` or `calibration_frozen=True` caller assertions; requires verified `checkpoint_selection_record.json` (plus live disk checkpoint SHA-256 check via `CanonicalModelRegistry`) and verified `calibration_record.json` (with A1 threshold prohibition & A2 `toothbrush` 5% prohibition).
- Once `COMPLETED`, repeat attempts fail closed; `FAILED_REQUIRES_REVIEW` blocks retries until documented review justification is passed.

## 3. Honest Threat-Model & Windows Access Limits
- **Not hardware-enforced OS isolation:** On a single-user Windows laptop where the same local Windows user / Administrator owns both training and evaluation sessions, DPAPI credentials, external `%LOCALAPPDATA%` key storage, and local directories remain accessible to that OS user or Administrator.
- Therefore, this design provides **cryptographic tamper-evidence, strict workflow-enforced state separation, and fail-closed verification against accidental leakage, script bugs, or casual ledger edits**, rather than absolute hardware immutability against a privileged local Administrator.
