"""Tamper-Evident Append-Only Event Ledger with Hash Chaining & HMAC Signing.

Features:
- Sequential monotonic seq (1..N) and unique event_id
- prev_event_hash SHA-256 chain from 64-zero genesis
- Canonical JSON payload hashing + HMAC-SHA256 authentication
- Optional Windows DPAPI protection (CryptProtectData / CryptUnprotectData) for key file at rest
- File-locked append + atomic audit anchor update (audit_anchor.json)
- Full integrity & state-machine verification BEFORE every read or transition

Honest Threat-Model Note:
An operator with full local Windows account / Administrator privileges owns the DPAPI user
credentials, local key storage, and local disk, so cryptographic HMAC + external anchor
provides **tamper-evidence and workflow-enforced fail-closed verification**, NOT absolute
hardware-enforced immutability against an Administrator who controls both key & anchor.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes
import hashlib
import hmac
import json
import msvcrt
import os
import secrets
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

GENESIS_HASH = "0" * 64

VALID_STATES = frozenset(
    {
        "PENDING",
        "AUTHORIZED",
        "CHECKPOINT_SELECTED",
        "CALIBRATION_VERIFIED",
        "TEST_STAGED",
        "EVALUATION_RUNNING",
        "COMPLETED",
        "FAILED_REQUIRES_REVIEW",
    }
)

ALLOWED_TRANSITIONS: dict[str | None, frozenset[str]] = {
    None: frozenset({"PENDING"}),
    "PENDING": frozenset({"AUTHORIZED", "FAILED_REQUIRES_REVIEW"}),
    "AUTHORIZED": frozenset({"CHECKPOINT_SELECTED", "FAILED_REQUIRES_REVIEW"}),
    "CHECKPOINT_SELECTED": frozenset({"CALIBRATION_VERIFIED", "FAILED_REQUIRES_REVIEW"}),
    "CALIBRATION_VERIFIED": frozenset({"TEST_STAGED", "FAILED_REQUIRES_REVIEW"}),
    "TEST_STAGED": frozenset({"EVALUATION_RUNNING", "FAILED_REQUIRES_REVIEW"}),
    "EVALUATION_RUNNING": frozenset({"COMPLETED", "FAILED_REQUIRES_REVIEW"}),
    "COMPLETED": frozenset(),  # terminal: cannot repeat or re-transition
    "FAILED_REQUIRES_REVIEW": frozenset({"PENDING"}),  # only with documented review note
}


class LedgerTamperOrStateError(RuntimeError):
    """Raised when hash-chain, HMAC signature, anchor, deletion, or state-machine checks fail."""


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [("cbData", ctypes.wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_byte))]


def _dpapi_protect(raw_bytes: bytes) -> bytes:
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    buf = (ctypes.c_byte * len(raw_bytes))(*raw_bytes)
    in_blob = _DATA_BLOB(len(raw_bytes), buf)
    out_blob = _DATA_BLOB()
    if not crypt32.CryptProtectData(ctypes.byref(in_blob), "Phase6CLedgerKey", None, None, None, 0, ctypes.byref(out_blob)):
        raise OSError("Windows DPAPI CryptProtectData failed.")
    try:
        return bytes(ctypes.string_at(out_blob.pbData, out_blob.cbData))
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _dpapi_unprotect(enc_bytes: bytes) -> bytes:
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    buf = (ctypes.c_byte * len(enc_bytes))(*enc_bytes)
    in_blob = _DATA_BLOB(len(enc_bytes), buf)
    out_blob = _DATA_BLOB()
    if not crypt32.CryptUnprotectData(ctypes.byref(in_blob), None, None, None, None, 0, ctypes.byref(out_blob)):
        raise OSError("Windows DPAPI CryptUnprotectData failed.")
    try:
        return bytes(ctypes.string_at(out_blob.pbData, out_blob.cbData))
    finally:
        kernel32.LocalFree(out_blob.pbData)


def canonical_json(obj: dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def default_external_key_path() -> Path:
    local_app = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return Path(local_app) / "Industrial-AI-QC" / "phase6c_rev2" / "ledger_hmac.key"


class TamperEvidentTestLedger:
    """Hash-chained, HMAC-signed, anchor-verified append-only event ledger."""

    def __init__(
        self,
        *,
        ledger_path: Path,
        anchor_path: Path,
        key_path: Path | None = None,
        use_dpapi: bool = True,
    ) -> None:
        self.ledger_path = ledger_path.resolve()
        self.anchor_path = anchor_path.resolve()
        self.key_path = (key_path or default_external_key_path()).resolve()
        self.lock_path = self.ledger_path.with_suffix(".lock")
        self.use_dpapi = use_dpapi

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+b") as fh:
            fh.seek(0)
            for attempt in range(40):
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if attempt == 39:
                        raise LedgerTamperOrStateError(f"Timeout acquiring ledger file lock: {self.lock_path}")
                    time.sleep(0.05)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)

    def _load_or_init_key(self, *, allow_create: bool) -> bytes:
        if not self.key_path.is_file():
            if not allow_create:
                raise LedgerTamperOrStateError(f"Missing HMAC key file: {self.key_path}")
            self.key_path.parent.mkdir(parents=True, exist_ok=True)
            raw_key = secrets.token_bytes(32)
            payload = {"dpapi": False, "hex": raw_key.hex()}
            if self.use_dpapi:
                try:
                    payload = {"dpapi": True, "blob_hex": _dpapi_protect(raw_key).hex()}
                except Exception:
                    payload = {"dpapi": False, "hex": raw_key.hex()}
            tmp_k = self.key_path.with_suffix(".tmp")
            tmp_k.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp_k, self.key_path)
            return raw_key

        data = json.loads(self.key_path.read_text(encoding="utf-8"))
        if data.get("dpapi"):
            return _dpapi_unprotect(bytes.fromhex(data["blob_hex"]))
        return bytes.fromhex(data["hex"])

    def _sign_hmac(self, key: bytes, msg: str) -> str:
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).hexdigest()

    def _verify_all_unlocked(self) -> tuple[list[dict[str, Any]], bytes | None]:
        ledger_exists = self.ledger_path.is_file()
        anchor_exists = self.anchor_path.is_file()

        if anchor_exists and not ledger_exists:
            raise LedgerTamperOrStateError("Audit anchor exists but event ledger was deleted!")
        if ledger_exists and self.ledger_path.stat().st_size > 0 and not anchor_exists:
            raise LedgerTamperOrStateError("Non-empty event ledger exists without matching audit anchor!")
        if not ledger_exists and not anchor_exists:
            return [], None

        key = self._load_or_init_key(allow_create=False)
        raw_lines = [ln for ln in self.ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        events: list[dict[str, Any]] = []
        expected_seq = 1
        expected_prev = GENESIS_HASH

        for ln in raw_lines:
            evt = json.loads(ln)
            body = dict(evt["body"])
            if int(body["seq"]) != expected_seq:
                raise LedgerTamperOrStateError(
                    f"Ledger sequence violation (reordering/deletion): expected seq={expected_seq}, got={body['seq']}"
                )
            if body["prev_event_hash"] != expected_prev:
                raise LedgerTamperOrStateError(
                    f"Ledger prev_event_hash mismatch at seq={expected_seq}: {body['prev_event_hash']} != {expected_prev}"
                )
            canon = canonical_json(body)
            actual_sha = hashlib.sha256(canon.encode("utf-8")).hexdigest()
            if actual_sha != evt["event_sha256"]:
                raise LedgerTamperOrStateError(f"Ledger event_sha256 tampered at seq={expected_seq}!")
            expected_hmac = self._sign_hmac(key, evt["event_sha256"])
            if not hmac.compare_digest(expected_hmac, evt["event_hmac"]):
                raise LedgerTamperOrStateError(f"Ledger HMAC verification failed at seq={expected_seq}!")
            events.append(evt)
            expected_seq += 1
            expected_prev = actual_sha

        anchor = json.loads(self.anchor_path.read_text(encoding="utf-8"))
        anchor_body = dict(anchor["body"])
        expected_anchor_hmac = self._sign_hmac(key, canonical_json(anchor_body))
        if not hmac.compare_digest(expected_anchor_hmac, anchor["anchor_hmac"]):
            raise LedgerTamperOrStateError("Audit anchor HMAC tampered!")
        if int(anchor_body["latest_seq"]) != len(events):
            raise LedgerTamperOrStateError(
                f"Anchor/ledger count mismatch (truncation/append bypass): anchor={anchor_body['latest_seq']}, ledger={len(events)}"
            )
        last_sha = events[-1]["event_sha256"] if events else GENESIS_HASH
        if anchor_body["latest_event_sha256"] != last_sha:
            raise LedgerTamperOrStateError("Audit anchor latest_event_sha256 disagrees with ledger tail!")

        return events, key

    def verify_integrity(self) -> list[dict[str, Any]]:
        with self._locked():
            events, _ = self._verify_all_unlocked()
            return events

    def get_invocation_history(self, invocation_id: str) -> list[dict[str, Any]]:
        events = self.verify_integrity()
        return [e for e in events if e["body"]["invocation_id"] == invocation_id]

    def get_invocation_state(self, invocation_id: str) -> str | None:
        hist = self.get_invocation_history(invocation_id)
        return hist[-1]["body"]["state"] if hist else None

    def append_event(
        self,
        *,
        invocation_id: str,
        experiment_id: str,
        split_protocol: str,
        state: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        if state not in VALID_STATES:
            raise LedgerTamperOrStateError(f"Invalid ledger state {state!r}")

        with self._locked():
            events, key = self._verify_all_unlocked()
            if key is None:
                key = self._load_or_init_key(allow_create=True)

            # Verify valid state transition for this invocation_id AND no completed sibling for experiment
            inv_hist = [e for e in events if e["body"]["invocation_id"] == invocation_id]
            cur_state = inv_hist[-1]["body"]["state"] if inv_hist else None
            if state not in ALLOWED_TRANSITIONS[cur_state]:
                raise LedgerTamperOrStateError(
                    f"Illegal state transition for {invocation_id}: {cur_state} -> {state}"
                )

            if state == "PENDING":
                if cur_state == "FAILED_REQUIRES_REVIEW":
                    if not payload.get("review_justification"):
                        raise LedgerTamperOrStateError("Retrying FAILED_REQUIRES_REVIEW requires documented review.")
                else:
                    # Ensure no existing active/completed invocation blocks creating a fresh run
                    for e in events:
                        other_id = e["body"]["invocation_id"]
                        if e["body"]["experiment_id"] == experiment_id and e["body"]["split_protocol"] == split_protocol:
                            other_hist = [x for x in events if x["body"]["invocation_id"] == other_id]
                            other_state = other_hist[-1]["body"]["state"]
                            if other_state in {"COMPLETED", "EVALUATION_RUNNING", "TEST_STAGED", "AUTHORIZED", "CHECKPOINT_SELECTED", "CALIBRATION_VERIFIED"}:
                                raise LedgerTamperOrStateError(
                                    f"Experiment '{experiment_id}' already has active/COMPLETED invocation '{other_id}' ({other_state})."
                                )
                            if other_state == "FAILED_REQUIRES_REVIEW":
                                raise LedgerTamperOrStateError(
                                    f"Prior invocation '{other_id}' ended in FAILED_REQUIRES_REVIEW; review that invocation before opening a new one."
                                )

            seq = len(events) + 1
            prev_hash = events[-1]["event_sha256"] if events else GENESIS_HASH
            body = {
                "seq": seq,
                "event_id": f"evt_{seq:04d}_{uuid.uuid4().hex[:8]}",
                "timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
                "invocation_id": invocation_id,
                "experiment_id": experiment_id,
                "split_protocol": split_protocol,
                "state": state,
                "prev_event_hash": prev_hash,
                "payload": payload,
            }
            canon = canonical_json(body)
            event_sha = hashlib.sha256(canon.encode("utf-8")).hexdigest()
            event_hmac = self._sign_hmac(key, event_sha)
            record = {"body": body, "event_sha256": event_sha, "event_hmac": event_hmac}

            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            with self.ledger_path.open("a", encoding="utf-8") as f:
                f.write(canonical_json(record) + "\n")
                f.flush()
                os.fsync(f.fileno())

            # Update separate audit anchor atomically
            self.anchor_path.parent.mkdir(parents=True, exist_ok=True)
            anchor_body = {
                "latest_seq": seq,
                "latest_event_sha256": event_sha,
                "latest_event_hmac": event_hmac,
                "updated_at_utc": body["timestamp_utc"],
            }
            anchor_doc = {
                "body": anchor_body,
                "anchor_hmac": self._sign_hmac(key, canonical_json(anchor_body)),
            }
            tmp_anchor = self.anchor_path.with_suffix(".tmp")
            with tmp_anchor.open("w", encoding="utf-8") as af:
                af.write(json.dumps(anchor_doc, indent=2))
                af.flush()
                os.fsync(af.fileno())
            os.replace(tmp_anchor, self.anchor_path)
            return record
