"""Per-Experiment Append-Only Run Registry with Interprocess Locking & Atomic Recovery.

Keeps Phase 6B's baseline canonical_model_registry.json 100% immutable while
allowing separate, concurrency-safe registration of Phase 6C training checkpoints,
calibration score artifacts, thresholds, checkpoint selection records, and
replication approvals under a per-experiment JSON file linked by baseline hash.
"""

from __future__ import annotations

import hashlib
import json
import msvcrt
import os
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.registry.canonical_registry import (
    RegistryIntegrityError,
    sha256_file,
    validate_calibration_artifact_entry,
    validate_registry_entry,
    validate_sha256_hex,
)

GENESIS_CHAIN_HASH = "0" * 64
RUN_REGISTRY_SCHEMA = "phase6c_revision3.run_registry.v1"


class RunRegistryError(RegistryIntegrityError):
    """Raised on concurrency lock timeout, chain tampering, stale temp files, or invalid records."""


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha_obj(obj: Any) -> str:
    return hashlib.sha256(_canon(obj).encode("utf-8")).hexdigest()


class AppendOnlyRunRegistry:
    """Concurrency-safe per-experiment append-only artifact registry."""

    def __init__(
        self,
        *,
        registry_path: Path,
        experiment_id: str,
        split_protocol: str,
        parent_baseline_registry_hash: str,
        experiment_config_hash: str,
        project_root: Path = PROJECT_ROOT,
    ) -> None:
        self.registry_path = registry_path.resolve()
        self.lock_path = self.registry_path.with_suffix(".lock")
        self.experiment_id = experiment_id
        self.split_protocol = split_protocol
        self.parent_baseline_registry_hash = validate_sha256_hex(
            parent_baseline_registry_hash, "parent_baseline_registry_hash"
        )
        self.experiment_config_hash = validate_sha256_hex(
            experiment_config_hash, "experiment_config_hash"
        )
        self.project_root = project_root.resolve()

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+b") as fh:
            fh.seek(0)
            for attempt in range(80):
                try:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if attempt == 79:
                        raise RunRegistryError(f"Timeout acquiring run-registry lock: {self.lock_path}")
                    time.sleep(0.05)
            try:
                yield
            finally:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)

    def detect_incomplete_updates(self) -> list[Path]:
        """Detect leftover unique temporary staging files from interrupted atomic writes."""
        if not self.registry_path.parent.is_dir():
            return []
        pattern = f".{self.registry_path.name}.tmp_*"
        return sorted(self.registry_path.parent.glob(pattern))

    def recover_incomplete_updates(self, *, archive_dir: Path) -> list[dict[str, str]]:
        """Explicit recovery: verify live registry remains intact and archive leftover .tmp_* files."""
        with self._locked():
            if self.registry_path.is_file():
                live_doc = json.loads(self.registry_path.read_text(encoding="utf-8"))
                self._validate_doc(live_doc)
            leftovers = self.detect_incomplete_updates()
            archived: list[dict[str, str]] = []
            archive_dir.mkdir(parents=True, exist_ok=True)
            for tmp_p in leftovers:
                dst = archive_dir / tmp_p.name
                tmp_p.replace(dst)
                archived.append({"archived_tmp": str(dst), "sha256": sha256_file(dst)})
            if self.registry_path.is_file():
                self._read_and_validate_unlocked()
            return archived

    def _empty_doc(self) -> dict[str, Any]:
        return {
            "schema_version": RUN_REGISTRY_SCHEMA,
            "experiment_id": self.experiment_id,
            "split_protocol": self.split_protocol,
            "parent_baseline_registry_hash": self.parent_baseline_registry_hash,
            "experiment_config_hash": self.experiment_config_hash,
            "created_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
            "models": [],
            "thresholds": [],
            "records": [],
            "chain": [],
        }

    def _validate_doc(self, doc: dict[str, Any]) -> None:
        if not isinstance(doc, dict) or doc.get("schema_version") != RUN_REGISTRY_SCHEMA:
            raise RunRegistryError(f"Invalid run registry schema_version: {doc.get('schema_version')!r}")
        if doc.get("experiment_id") != self.experiment_id:
            raise RunRegistryError("Run registry experiment_id mismatch.")
        if doc.get("split_protocol") != self.split_protocol:
            raise RunRegistryError("Run registry split_protocol mismatch.")
        if doc.get("parent_baseline_registry_hash") != self.parent_baseline_registry_hash:
            raise RunRegistryError("Run registry parent_baseline_registry_hash mismatch.")
        if doc.get("experiment_config_hash") != self.experiment_config_hash:
            raise RunRegistryError("Run registry experiment_config_hash mismatch.")

        models = doc.get("models", [])
        thresholds = doc.get("thresholds", [])
        records = doc.get("records", [])
        chain = doc.get("chain", [])

        seen_m: set[str] = set()
        for m in models:
            validate_registry_entry(m)
            mid = str(m["model_id"])
            if mid in seen_m:
                raise RunRegistryError(f"Duplicate model_id {mid!r} in run registry.")
            seen_m.add(mid)

        seen_t: set[str] = set()
        for t in thresholds:
            validate_calibration_artifact_entry(t, kind="threshold")
            if t["split_protocol"] == "PROTOCOL_A1_STANDARD_MVTEC_REFERENCE":
                raise RunRegistryError("Protocol A1 cannot carry threshold calibration artifacts.")
            if t["split_protocol"] == "PROTOCOL_A2_NORMAL_ONLY_CALIBRATION_REFERENCE" and t["category"] == "toothbrush":
                raise RunRegistryError("Protocol A2 toothbrush cannot carry alpha=0.05 threshold artifact.")
            tid = str(t["artifact_id"])
            if tid in seen_t:
                raise RunRegistryError(f"Duplicate threshold artifact_id {tid!r} in run registry.")
            seen_t.add(tid)

        seen_r: set[str] = set()
        for r in records:
            rid = str(r.get("record_id", ""))
            if not rid or rid in seen_r:
                raise RunRegistryError(f"Invalid or duplicate record_id {rid!r} in run registry.")
            seen_r.add(rid)

        # Verify hash-chain covers every appended model/threshold/record sequentially
        expected_prev = GENESIS_CHAIN_HASH
        if len(chain) != (len(models) + len(thresholds) + len(records)):
            raise RunRegistryError("Run registry chain length does not match artifact count.")
        for idx, link in enumerate(chain, 1):
            if int(link.get("seq", -1)) != idx or link.get("prev_chain_hash") != expected_prev:
                raise RunRegistryError(f"Run registry chain broken at seq={idx}.")
            expected_link_hash = _sha_obj(
                {
                    "seq": idx,
                    "prev_chain_hash": expected_prev,
                    "kind": link["kind"],
                    "item_id": link["item_id"],
                    "item_sha256": link["item_sha256"],
                }
            )
            if link.get("chain_sha256") != expected_link_hash:
                raise RunRegistryError(f"Run registry chain_sha256 tampered at seq={idx}.")
            expected_prev = expected_link_hash

    def _read_and_validate_unlocked(self) -> dict[str, Any]:
        if self.detect_incomplete_updates():
            raise RunRegistryError(
                f"Incomplete temp update file(s) detected in {self.registry_path.parent}; "
                "run recover_incomplete_updates() before continuing."
            )
        if not self.registry_path.is_file():
            return self._empty_doc()
        doc = json.loads(self.registry_path.read_text(encoding="utf-8"))
        self._validate_doc(doc)
        return doc

    def verify_and_load(self) -> dict[str, Any]:
        with self._locked():
            return self._read_and_validate_unlocked()

    def _atomic_commit_unlocked(
        self,
        new_doc: dict[str, Any],
        *,
        expected_pre_sha256: str | None,
        simulate_crash_before_replace: bool = False,
    ) -> str:
        # Verify current disk registry hash was not unexpectedly altered
        actual_pre = sha256_file(self.registry_path) if self.registry_path.is_file() else None
        if actual_pre != expected_pre_sha256:
            raise RunRegistryError("Run registry changed concurrently before atomic commit.")

        self._validate_doc(new_doc)
        # Unique per-PID/UUID temporary filename (never static .tmp_reg!)
        tmp_name = f".{self.registry_path.name}.tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        tmp_path = self.registry_path.parent / tmp_name
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(new_doc, indent=2))
            fh.flush()
            os.fsync(fh.fileno())

        # Re-read & re-validate written temp file before atomic swap
        written = json.loads(tmp_path.read_text(encoding="utf-8"))
        self._validate_doc(written)
        if simulate_crash_before_replace:
            raise RuntimeError("Simulated crash prior to atomic os.replace (leaving intact prior registry).")
        os.replace(tmp_path, self.registry_path)
        return sha256_file(self.registry_path)

    def _append_chain_link(self, doc: dict[str, Any], *, kind: str, item_id: str, item: dict[str, Any]) -> None:
        seq = len(doc["chain"]) + 1
        prev = doc["chain"][-1]["chain_sha256"] if doc["chain"] else GENESIS_CHAIN_HASH
        item_sha = _sha_obj(item)
        chain_sha = _sha_obj(
            {
                "seq": seq,
                "prev_chain_hash": prev,
                "kind": kind,
                "item_id": item_id,
                "item_sha256": item_sha,
            }
        )
        doc["chain"].append(
            {
                "seq": seq,
                "prev_chain_hash": prev,
                "kind": kind,
                "item_id": item_id,
                "item_sha256": item_sha,
                "chain_sha256": chain_sha,
            }
        )

    def register_entries(
        self,
        *,
        models: list[dict[str, Any]] | None = None,
        thresholds: list[dict[str, Any]] | None = None,
        records: list[dict[str, Any]] | None = None,
        simulate_crash_before_replace: bool = False,
    ) -> str:
        """Atomically append validated models, thresholds, and/or provenance records."""
        with self._locked():
            pre_sha = sha256_file(self.registry_path) if self.registry_path.is_file() else None
            doc = self._read_and_validate_unlocked()

            for m in models or []:
                doc["models"].append(m)
                self._append_chain_link(doc, kind="model", item_id=str(m["model_id"]), item=m)
            for t in thresholds or []:
                doc["thresholds"].append(t)
                self._append_chain_link(doc, kind="threshold", item_id=str(t["artifact_id"]), item=t)
            for r in records or []:
                doc["records"].append(r)
                self._append_chain_link(doc, kind="record", item_id=str(r["record_id"]), item=r)

            return self._atomic_commit_unlocked(
                doc,
                expected_pre_sha256=pre_sha,
                simulate_crash_before_replace=simulate_crash_before_replace,
            )

    def get_model(self, model_id: str) -> dict[str, Any]:
        doc = self.verify_and_load()
        for m in doc["models"]:
            if m["model_id"] == model_id:
                return dict(m)
        raise KeyError(f"Model {model_id!r} not in run registry {self.registry_path}.")

    def get_threshold(self, artifact_id: str) -> dict[str, Any]:
        doc = self.verify_and_load()
        for t in doc["thresholds"]:
            if t["artifact_id"] == artifact_id:
                return dict(t)
        raise KeyError(f"Threshold {artifact_id!r} not in run registry {self.registry_path}.")

    def get_record(self, record_id: str) -> dict[str, Any]:
        doc = self.verify_and_load()
        for r in doc["records"]:
            if r["record_id"] == record_id:
                return dict(r)
        raise KeyError(f"Record {record_id!r} not in run registry {self.registry_path}.")
