"""Phase 6C Revision 5 — GPU Lock Ordering & Concurrency Regression Tests.

Tests all required locking invariants without mutating real registries, workspaces,
or protected Revision 2 / Revision 4 files.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import signal
import sys
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.csdei_v1.phase6C_revision2.training_preflight_v2 import PreflightV2Error, SingleGPULock
from experiments.csdei_v1.phase6C_revision5.non_destructive_materializer_v5 import (
    EXPECTED_REV2_MATERIALIZER_SHA256,
    REV2_MATERIALIZER_RELPATH,
)
from experiments.csdei_v1.phase6C_revision5.yolo_protocol_b_runner_v5 import (
    EXPECTED_REV4_RUNNER_SHA256,
    _execute_with_safe_gpu_lock,
    build_yolo_protocol_b_dry_run_v5,
    run_yolo_protocol_b_v5,
)
from scripts.registry.canonical_registry import sha256_file


def _spawn_competing_lock_worker(
    start_evt: multiprocessing.synchronize.Event,
    lock_path_str: str,
    diag_path_str: str,
    worker_idx: int,
) -> None:
    """Spawn-safe child process racing to acquire the exclusive SingleGPULock."""
    result: dict[str, object] = {
        "worker_idx": worker_idx,
        "pid": os.getpid(),
        "acquired": False,
        "error": None,
    }
    try:
        if not start_evt.wait(timeout=15.0):
            raise TimeoutError("Start event timeout")
        lock = SingleGPULock(Path(lock_path_str))
        lock.acquire(f"worker_{worker_idx}")
        result["acquired"] = True
        time.sleep(0.35)
        lock.release()
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        Path(diag_path_str).write_text(json.dumps(result, indent=2), encoding="utf-8")


def test_01_preflight_succeeds_without_lock_and_fails_with_competing_lock(tmp_path: Path) -> None:
    """Checks 1 & 2: preflight check passes without lock and blocks when a competing lock exists."""
    lock_path = tmp_path / "gpu_training.lock"

    def _preflight_checks_lock() -> dict[str, object]:
        if lock_path.exists():
            raise PreflightV2Error(f"Active GPU lock detected: {lock_path}")
        return {"preflight": "PASS", "lock_seen": False}

    # Succeeds when no lock exists
    out = _execute_with_safe_gpu_lock(
        preflight_fn=_preflight_checks_lock,
        gpu_lock_path=lock_path,
        holder_id="owner_job",
        work_fn=lambda pf: {"preflight": pf, "lock_exists_inside_work": lock_path.is_file()},
    )
    assert out["lock_exists_inside_work"] is True
    assert not lock_path.exists()

    # Blocks when an active competing lock exists
    competing = SingleGPULock(lock_path)
    competing.acquire("competing_job")
    try:
        with pytest.raises(PreflightV2Error, match="Active GPU lock detected"):
            _execute_with_safe_gpu_lock(
                preflight_fn=_preflight_checks_lock,
                gpu_lock_path=lock_path,
                holder_id="blocked_job",
                work_fn=lambda pf: {"should_not_run": True},
            )
    finally:
        competing.release()
    assert not lock_path.exists()


def test_02_owner_continues_and_does_not_self_deadlock(tmp_path: Path) -> None:
    """Checks 3, 5, 6: runner passes preflight, acquires lock as owner, does not detect own lock, releases cleanly."""
    lock_path = tmp_path / "gpu_training.lock"
    events: list[str] = []

    def _preflight() -> dict[str, object]:
        assert not lock_path.exists(), "Lock must NOT exist during preflight"
        events.append("preflight_pass")
        return {"status": "HARDENED_PREFLIGHT_V3_PASS"}

    def _work(pf: dict[str, object]) -> dict[str, object]:
        assert lock_path.is_file(), "Lock MUST exist during work execution"
        payload = json.loads(lock_path.read_text(encoding="utf-8"))
        assert payload["holder_id"] == "seed42_owner"
        assert int(payload["pid"]) == os.getpid()
        events.append("owner_executed")
        return {"status": "DONE", "preflight": pf}

    res = _execute_with_safe_gpu_lock(
        preflight_fn=_preflight,
        gpu_lock_path=lock_path,
        holder_id="seed42_owner",
        work_fn=_work,
    )
    assert res["status"] == "DONE"
    assert events == ["preflight_pass", "owner_executed"]
    assert not lock_path.exists(), "Lock must be released after success"


def test_03_second_process_cannot_acquire_same_lock(tmp_path: Path) -> None:
    """Check 4: Windows spawn multiprocessing confirms only 1 process acquires lock and 2nd process fails closed."""
    lock_path = tmp_path / "mp_gpu_training.lock"
    ctx = multiprocessing.get_context("spawn")
    start_evt = ctx.Event()
    diags = [tmp_path / f"diag_{i}.json" for i in range(2)]
    procs = [
        ctx.Process(
            target=_spawn_competing_lock_worker,
            args=(start_evt, str(lock_path), str(diags[i]), i),
        )
        for i in range(2)
    ]
    try:
        for p in procs:
            p.start()
        time.sleep(0.25)
        start_evt.set()
        for p in procs:
            p.join(timeout=15.0)
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=3.0)

    assert all(p.exitcode == 0 for p in procs)
    results = [json.loads(d.read_text(encoding="utf-8")) for d in diags]
    winners = [r for r in results if r["acquired"] is True]
    losers = [r for r in results if r["acquired"] is False]
    assert len(winners) == 1, f"Expected strictly 1 lock winner, got {results}"
    assert len(losers) == 1, f"Expected strictly 1 blocked process, got {results}"
    assert "PreflightV2Error: Another GPU job holds lock" in str(losers[0]["error"])
    assert not lock_path.exists()


def test_04_lock_released_on_exception_and_interrupt(tmp_path: Path) -> None:
    """Checks 7 & 8: lock is reliably released both after arbitrary exceptions and KeyboardInterrupt/SIGINT."""
    lock_path = tmp_path / "exc_gpu.lock"

    # Exception unwinding
    def _work_raises(_pf: dict[str, object]) -> dict[str, object]:
        assert lock_path.is_file()
        raise RuntimeError("Simulated training failure")

    with pytest.raises(RuntimeError, match="Simulated training failure"):
        _execute_with_safe_gpu_lock(
            preflight_fn=lambda: {"ok": True},
            gpu_lock_path=lock_path,
            holder_id="exc_owner",
            work_fn=_work_raises,
        )
    assert not lock_path.exists(), "Lock leaked after exception!"

    # KeyboardInterrupt unwinding (simulating Ctrl+C / SIGINT)
    def _work_interrupt(_pf: dict[str, object]) -> dict[str, object]:
        assert lock_path.is_file()
        raise KeyboardInterrupt("Simulated SIGINT")

    with pytest.raises(KeyboardInterrupt, match="Simulated SIGINT"):
        _execute_with_safe_gpu_lock(
            preflight_fn=lambda: {"ok": True},
            gpu_lock_path=lock_path,
            holder_id="int_owner",
            work_fn=_work_interrupt,
        )
    assert not lock_path.exists(), "Lock leaked after KeyboardInterrupt!"

    # Real in-process SIGINT and SIGTERM signal delivery while inside lock
    for sig in (signal.SIGINT, signal.SIGTERM):
        def _work_signal(_pf: dict[str, object], s: int = sig) -> dict[str, object]:
            assert lock_path.is_file()
            signal.raise_signal(s)
            return {"unreachable": True}

        with pytest.raises(KeyboardInterrupt, match="Training interrupted by signal"):
            _execute_with_safe_gpu_lock(
                preflight_fn=lambda: {"ok": True},
                gpu_lock_path=lock_path,
                holder_id=f"sig_{sig}_owner",
                work_fn=_work_signal,
            )
        assert not lock_path.exists(), f"Lock leaked after signal {sig}!"


def test_05_rev5_dry_run_and_rev2_rev4_preserved() -> None:
    """Verify dry-run uses fixed lock ordering and Rev 2 / Rev 4 hashes remain byte-identical."""
    assert sha256_file(PROJECT_ROOT / REV2_MATERIALIZER_RELPATH) == EXPECTED_REV2_MATERIALIZER_SHA256
    assert (
        sha256_file(PROJECT_ROOT / "experiments/csdei_v1/phase6C_revision4/yolo_protocol_b_runner_v4.py")
        == EXPECTED_REV4_RUNNER_SHA256
    )

    dry = build_yolo_protocol_b_dry_run_v5(seed=42, project_root=PROJECT_ROOT)
    assert dry["mode"] == "DRY_RUN_ONLY"
    assert dry["lock_ordering"] == "PREFLIGHT_THEN_ATOMIC_LOCK_THEN_FINALLY_RELEASE"
    assert dry["expected_nc"] == 73
    assert dry["explicit_train_kwargs"]["epochs"] == 120
    assert dry["explicit_train_kwargs"]["batch"] == 4
    assert dry["explicit_train_kwargs"]["nbs"] == 64
    assert dry["explicit_train_kwargs"]["imgsz"] == 640
    assert dry["explicit_train_kwargs"]["workers"] == 0
    assert dry["explicit_train_kwargs"]["cache"] is False
    assert dry["explicit_train_kwargs"]["amp"] is True
    assert dry["explicit_train_kwargs"]["multi_scale"] is False
    assert dry["explicit_train_kwargs"]["patience"] == 30
    assert dry["explicit_train_kwargs"]["close_mosaic"] == 20
    assert dry["explicit_train_kwargs"]["seed"] == 42

    with pytest.raises(Exception, match="42"):
        run_yolo_protocol_b_v5(seed=123, execute=False, project_root=PROJECT_ROOT)
