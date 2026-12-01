"""Hardened Test Event Ledger with TERMINAL_SECURITY_INCIDENT & Exclusive Locks.

Fixes Revision 2 audit gaps:
- Tracks ledger initialization state persistently via audit_anchor.json,
  ledger_hmac.key, and SECURITY_INCIDENT.json: if an initialized ledger or
  anchor goes missing or fails HMAC/hash verification, raises TerminalSecurityIncidentError
  and writes SECURITY_INCIDENT.json instead of silently recreating an empty ledger.
- Enforces exclusive per-(experiment_id, split_protocol) interprocess active lock
  and scans verified ledger state on EVERY transition so two concurrent processes
  cannot both reach AUTHORIZED.
- Explicitly documents Windows same-user/Administrator threat-model boundaries
  (same-user rollback = NOT PROTECTED without a separate restricted Windows account).
"""

from __future__ import annotations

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

ACTIVE_STATES = frozenset(
    {
        "PENDING",
        "AUTHORIZED",
        "CHECKPOINT_SELECTED",
        "CALIBRATION_VERIFIED",
        "TEST_STAGED",
        "EVALUATION_RUNNING",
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
    "COMPLETED": frozenset(),
    "FAILED_REQUIRES_REVIEW": frozenset({"PENDING"}),
}


class HardenedLedgerError(RuntimeError):
    """Raised on illegal state transition, concurrent active invocation, or lock contention."""


class TerminalSecurityIncidentError(HardenedLedgerError):
    """Raised on deleted/tampered ledger or anchor; blocks all operations until human recovery."""


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


class HardenedTestLedger:
    """Interprocess-locked, hash-chained, HMAC-signed ledger with TERMINAL_SECURITY_INCIDENT."""

    def __init__(
        self,
        *,
        ledger_path: Path,
        anchor_path: Path,
        key_path: Path,
        incident_path: Path | None = None,
        locks_dir: Path | None = None,
    ) -> None:
        self.ledger_path = ledger_path.resolve()
        self.anchor_path = anchor_path.resolve()
        self.key_path = key_path.resolve()
        self.incident_path = (incident_path or self.ledger_path.with_name("SECURITY_INCIDENT.json")).resolve()
        self.locks_dir = (locks_dir or self.ledger_path.parent / "locks").resolve()
        self.ledger_lock_path = self.ledger_path.with_suffix(".lock")

    @contextmanager
    def _ledger_lock(self) -> Iterator[None]:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with self.ledger_lock_path.open("a+b") as fh:
            fh.seek(0)
            for attempt in range(80):
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if attempt == 79:
                        raise HardenedLedgerError(f"Timeout acquiring ledger lock: {self.ledger_lock_path}")
                    time.sleep(0.05)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)

    @contextmanager
    def _experiment_lock(self, experiment_id: str, split_protocol: str) -> Iterator[None]:
        self.locks_dir.mkdir(parents=True, exist_ok=True)
        safe_name = f"{experiment_id}__{split_protocol}.active.lock"
        lock_file = self.locks_dir / safe_name
        with lock_file.open("a+b") as fh:
            fh.seek(0)
            for attempt in range(80):
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if attempt == 79:
                        raise HardenedLedgerError(f"Timeout acquiring experiment lock: {lock_file}")
                    time.sleep(0.05)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)

    def _trigger_incident(self, reason: str) -> None:
        self.incident_path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "incident_code": "TERMINAL_SECURITY_INCIDENT",
            "timestamp_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "reason": reason,
            "ledger_path": str(self.ledger_path),
            "anchor_path": str(self.anchor_path),
            "auto_recreation_prohibited": True,
            "recovery_required": "Explicit human_reviewed_recovery() with verified independent anchor.",
        }
        tmp = self.incident_path.with_suffix(f".tmp_{os.getpid()}_{uuid.uuid4().hex[:6]}")
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(doc, indent=2))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.incident_path)

    def _sign(self, key: bytes, msg: str) -> str:
        return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).hexdigest()

    def _load_or_init_key(self, *, allow_create: bool) -> bytes:
        if not self.key_path.is_file():
            if not allow_create:
                self._trigger_incident(f"Missing HMAC key file {self.key_path} after ledger initialization.")
                raise TerminalSecurityIncidentError(
                    f"TERMINAL_SECURITY_INCIDENT: Missing HMAC key file {self.key_path}."
                )
            self.key_path.parent.mkdir(parents=True, exist_ok=True)
            raw_key = secrets.token_bytes(32)
            tmp_k = self.key_path.with_suffix(f".tmp_{os.getpid()}_{uuid.uuid4().hex[:6]}")
            tmp_k.write_text(json.dumps({"alg": "HMAC-SHA256", "hex": raw_key.hex()}), encoding="utf-8")
            os.replace(tmp_k, self.key_path)
            return raw_key
        return bytes.fromhex(json.loads(self.key_path.read_text(encoding="utf-8"))["hex"])

    def _verify_all_unlocked(self) -> tuple[list[dict[str, Any]], bytes | None]:
        if self.incident_path.is_file():
            inc = json.loads(self.incident_path.read_text(encoding="utf-8"))
            raise TerminalSecurityIncidentError(
                f"TERMINAL_SECURITY_INCIDENT active ({inc.get('reason')}); automatic recovery prohibited."
            )

        ledger_exists = self.ledger_path.is_file()
        anchor_exists = self.anchor_path.is_file()
        key_exists = self.key_path.is_file()

        # Critical invariant: once initialized (key/anchor/ledger exists), NEVER auto-init an empty replacement!
        if key_exists and (not ledger_exists or not anchor_exists):
            reason = (
                f"Initialized key exists ({self.key_path}) while ledger_exists={ledger_exists}, anchor_exists={anchor_exists}!"
            )
            self._trigger_incident(reason)
            raise TerminalSecurityIncidentError(f"TERMINAL_SECURITY_INCIDENT: {reason}")
        if anchor_exists and not ledger_exists:
            reason = f"Audit anchor exists ({self.anchor_path}) but event ledger was deleted!"
            self._trigger_incident(reason)
            raise TerminalSecurityIncidentError(f"TERMINAL_SECURITY_INCIDENT: {reason}")
        if ledger_exists and not anchor_exists:
            reason = f"Event ledger exists ({self.ledger_path}) without audit anchor!"
            self._trigger_incident(reason)
            raise TerminalSecurityIncidentError(f"TERMINAL_SECURITY_INCIDENT: {reason}")
        if not ledger_exists and not anchor_exists and not key_exists:
            return [], None

        key = self._load_or_init_key(allow_create=False)
        raw_lines = [ln for ln in self.ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        events: list[dict[str, Any]] = []
        expected_seq = 1
        expected_prev = GENESIS_HASH

        for ln in raw_lines:
            try:
                evt = json.loads(ln)
            except json.JSONDecodeError as exc:
                self._trigger_incident(f"Corrupt JSON line in ledger at seq={expected_seq}: {exc}")
                raise TerminalSecurityIncidentError(f"TERMINAL_SECURITY_INCIDENT: Corrupt ledger JSON at seq={expected_seq}.") from exc
            body = dict(evt["body"])
            if int(body["seq"]) != expected_seq or body["prev_event_hash"] != expected_prev:
                reason = f"Chain/sequence violation at seq={expected_seq}"
                self._trigger_incident(reason)
                raise TerminalSecurityIncidentError(f"TERMINAL_SECURITY_INCIDENT: {reason}")
            actual_sha = hashlib.sha256(_canon(body).encode("utf-8")).hexdigest()
            if actual_sha != evt["event_sha256"] or not hmac.compare_digest(self._sign(key, actual_sha), evt["event_hmac"]):
                reason = f"Hash/HMAC verification failed at seq={expected_seq}"
                self._trigger_incident(reason)
                raise TerminalSecurityIncidentError(f"TERMINAL_SECURITY_INCIDENT: {reason}")
            events.append(evt)
            expected_seq += 1
            expected_prev = actual_sha

        anchor = json.loads(self.anchor_path.read_text(encoding="utf-8"))
        anchor_body = dict(anchor["body"])
        if not hmac.compare_digest(self._sign(key, _canon(anchor_body)), anchor["anchor_hmac"]):
            self._trigger_incident("Audit anchor HMAC tampered.")
            raise TerminalSecurityIncidentError("TERMINAL_SECURITY_INCIDENT: Audit anchor HMAC tampered.")
        last_sha = events[-1]["event_sha256"] if events else GENESIS_HASH
        if int(anchor_body["latest_seq"]) != len(events) or anchor_body["latest_event_sha256"] != last_sha:
            self._trigger_incident("Audit anchor disagrees with event ledger head.")
            raise TerminalSecurityIncidentError("TERMINAL_SECURITY_INCIDENT: Audit anchor mismatch.")

        return events, key

    def verify_integrity(self) -> list[dict[str, Any]]:
        with self._ledger_lock():
            events, _ = self._verify_all_unlocked()
            return events

    def get_invocation_history(self, invocation_id: str) -> list[dict[str, Any]]:
        return [e for e in self.verify_integrity() if e["body"]["invocation_id"] == invocation_id]

    def get_invocation_state(self, invocation_id: str) -> str | None:
        hist = self.get_invocation_history(invocation_id)
        return hist[-1]["body"]["state"] if hist else None

    def _active_invocations_for_experiment(
        self, events: list[dict[str, Any]], experiment_id: str, split_protocol: str
    ) -> dict[str, str]:
        by_inv: dict[str, str] = {}
        for e in events:
            b = e["body"]
            if b["experiment_id"] == experiment_id and b["split_protocol"] == split_protocol:
                by_inv[b["invocation_id"]] = b["state"]
        return by_inv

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
            raise HardenedLedgerError(f"Invalid ledger state {state!r}")

        with self._experiment_lock(experiment_id, split_protocol):
            with self._ledger_lock():
                events, key = self._verify_all_unlocked()
                if key is None:
                    key = self._load_or_init_key(allow_create=True)

                by_inv = self._active_invocations_for_experiment(events, experiment_id, split_protocol)
                cur_state = by_inv.get(invocation_id)
                if state not in ALLOWED_TRANSITIONS[cur_state]:
                    raise HardenedLedgerError(
                        f"Illegal transition for {invocation_id}: {cur_state} -> {state}"
                    )

                # Enforce STRICT ONE active/completed invocation across ALL processes at EVERY transition!
                for other_id, other_st in by_inv.items():
                    if other_id != invocation_id:
                        if other_st in ACTIVE_STATES:
                            raise HardenedLedgerError(
                                f"Concurrent/duplicate active invocation '{other_id}' ({other_st}) already holds "
                                f"'{experiment_id}' under '{split_protocol}'."
                            )
                        if other_st == "COMPLETED":
                            raise HardenedLedgerError(
                                f"Completed invocation '{other_id}' already exists for '{experiment_id}'."
                            )
                        if other_st == "FAILED_REQUIRES_REVIEW":
                            raise HardenedLedgerError(
                                f"Unreviewed failed invocation '{other_id}' blocks new invocation."
                            )

                if state == "PENDING" and cur_state == "FAILED_REQUIRES_REVIEW":
                    if not payload.get("review_justification"):
                        raise HardenedLedgerError("Retry after failure requires documented review_justification.")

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
                event_sha = hashlib.sha256(_canon(body).encode("utf-8")).hexdigest()
                event_hmac = self._sign(key, event_sha)
                record = {"body": body, "event_sha256": event_sha, "event_hmac": event_hmac}

                self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
                with self.ledger_path.open("a", encoding="utf-8") as fh:
                    fh.write(_canon(record) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())

                anchor_body = {
                    "latest_seq": seq,
                    "latest_event_sha256": event_sha,
                    "latest_event_hmac": event_hmac,
                    "updated_at_utc": body["timestamp_utc"],
                }
                anchor_doc = {
                    "body": anchor_body,
                    "anchor_hmac": self._sign(key, _canon(anchor_body)),
                }
                tmp_anchor = self.anchor_path.with_suffix(f".tmp_{os.getpid()}_{uuid.uuid4().hex[:6]}")
                with tmp_anchor.open("w", encoding="utf-8") as af:
                    af.write(json.dumps(anchor_doc, indent=2))
                    af.flush()
                    os.fsync(af.fileno())
                os.replace(tmp_anchor, self.anchor_path)
                return record

    def human_reviewed_recovery(
        self,
        *,
        reviewer: str,
        reason: str,
        verified_independent_anchor_sha256: str,
    ) -> dict[str, Any]:
        """Clear a TERMINAL_SECURITY_INCIDENT ONLY after documented human review & external anchor check."""
        if not reviewer.strip() or not reason.strip():
            raise HardenedLedgerError("Reviewer name and detailed recovery reason are mandatory.")
        if not self.incident_path.is_file():
            raise HardenedLedgerError("No active TERMINAL_SECURITY_INCIDENT to recover.")
        with self._ledger_lock():
            if not self.anchor_path.is_file():
                raise HardenedLedgerError(
                    "Cannot complete automatic recovery without an independently restored audit_anchor.json."
                )
            if sha256_file_bytes(self.anchor_path.read_bytes()) != verified_independent_anchor_sha256:
                raise HardenedLedgerError("Restored anchor SHA-256 disagrees with verified_independent_anchor_sha256.")
            inc_doc = json.loads(self.incident_path.read_text(encoding="utf-8"))
            self.incident_path.unlink()
            events, _ = self._verify_all_unlocked()
            return {
                "recovered": True,
                "reviewer": reviewer,
                "reason": reason,
                "cleared_incident": inc_doc,
                "verified_events": len(events),
            }


def sha256_file_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()
