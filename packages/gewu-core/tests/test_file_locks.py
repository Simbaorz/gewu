"""Task-reentrant cross-process filesystem locks."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest
from filelock import FileLock
from filelock import Timeout as FileLockTimeout

from gewu_core import file_locks, file_tasks
from gewu_core.file_locks import TaskReentrantFileLock
from gewu_core.runtime_temp import set_runtime_temp_root_provider


async def test_file_lock_serializes_independent_coordinators(tmp_path: Path) -> None:
    lock_path = tmp_path / "shared.lock"
    first = TaskReentrantFileLock("first")
    second = TaskReentrantFileLock("second")
    acquired = asyncio.Event()

    async with first.async_lock(lock_path):
        waiter = asyncio.create_task(_acquire_and_signal(second, lock_path, acquired))
        await asyncio.sleep(0.05)
        assert acquired.is_set() is False

    await asyncio.wait_for(waiter, timeout=0.5)
    assert acquired.is_set() is True


async def test_file_lock_is_reentrant_for_owning_task(tmp_path: Path) -> None:
    coordinator = TaskReentrantFileLock("reentrant")
    lock_path = tmp_path / "shared.lock"

    async with coordinator.async_lock(lock_path):
        async with coordinator.async_lock(lock_path):
            pass


async def test_file_lock_releases_when_interactive_lane_is_full(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lane = file_tasks.FileTaskLane.INTERACTIVE
    runner = file_tasks._runner(
        lane=lane,
        max_workers=1,
        queue_capacity=0,
        admission_timeout_seconds=0.1,
        execution_warn_seconds=2,
    )
    monkeypatch.setitem(file_tasks._FILE_TASK_RUNNERS, lane, runner)
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finish = threading.Event()
    lock_path = tmp_path / "shared.lock"
    coordinator = TaskReentrantFileLock("test")
    busy: asyncio.Task[None] | None = None

    def occupy_worker() -> None:
        loop.call_soon_threadsafe(started.set)
        assert finish.wait(timeout=5)

    try:
        async with coordinator.async_lock(lock_path):
            busy = asyncio.create_task(file_tasks.run_file_task(occupy_worker, lane=lane))
            await asyncio.wait_for(started.wait(), timeout=1)
            with pytest.raises(file_tasks.FileTaskCapacityExceededError):
                async with coordinator.async_lock(tmp_path / "another.lock"):
                    pytest.fail("lock acquisition bypassed file task admission")

        assert not busy.done()
        with FileLock(lock_path, timeout=0):
            pass
    finally:
        finish.set()
        if busy is not None:
            await busy
        runner.shutdown()


async def test_file_lock_waits_to_release_before_propagating_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = asyncio.get_running_loop()
    release_started = asyncio.Event()
    finish_release = threading.Event()
    lock_path = tmp_path / "shared.lock"

    class DelayedReleaseFileLock(FileLock):
        def release(self, force: bool = False) -> None:
            if self.is_locked:
                loop.call_soon_threadsafe(release_started.set)
                assert finish_release.wait(timeout=5)
            super().release(force=force)

    monkeypatch.setattr(file_locks, "FileLock", DelayedReleaseFileLock)

    async def hold_lock() -> None:
        async with TaskReentrantFileLock("test").async_lock(lock_path):
            pass

    task = asyncio.create_task(hold_lock())
    try:
        await asyncio.wait_for(release_started.wait(), timeout=1)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        with pytest.raises(FileLockTimeout):
            with FileLock(lock_path, timeout=0):
                pytest.fail("another owner acquired the lock before release finished")

        finish_release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        with FileLock(lock_path, timeout=0):
            pass
    finally:
        finish_release.set()
        await asyncio.gather(task, return_exceptions=True)


async def test_filesystem_mutation_lock_does_not_use_default_executor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = asyncio.get_running_loop()
    original_run_in_executor = loop.run_in_executor

    def reject_default_executor(executor, operation, *args):
        if executor is None:
            raise AssertionError("filesystem lock used asyncio's default executor")
        return original_run_in_executor(executor, operation, *args)

    monkeypatch.setattr(loop, "run_in_executor", reject_default_executor)
    previous = set_runtime_temp_root_provider(lambda: tmp_path / ".runtime-temp")
    try:
        async with file_locks.filesystem_mutation_lock((tmp_path / "asset",)):
            pass
    finally:
        set_runtime_temp_root_provider(previous)


async def test_bounded_file_lock_releases_late_acquire_after_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acquire_started = threading.Event()
    finish_acquire = threading.Event()
    released = threading.Event()

    def delayed_acquire(_lock) -> bool:
        acquire_started.set()
        finish_acquire.wait(timeout=2)
        return True

    def record_release(_lock, acquired: bool) -> None:
        if acquired:
            released.set()

    monkeypatch.setattr(file_locks, "_try_acquire_file_lock", delayed_acquire)
    monkeypatch.setattr(file_locks, "_release_file_lock_if_acquired", record_release)

    async def hold_lock() -> None:
        async with file_locks._bounded_file_lock(tmp_path / "asset.lock"):
            pytest.fail("cancelled lock waiter entered its critical section")

    task = asyncio.create_task(hold_lock())
    assert await asyncio.to_thread(acquire_started.wait, 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    finish_acquire.set()

    assert await asyncio.to_thread(released.wait, 2)


async def _acquire_and_signal(
    coordinator: TaskReentrantFileLock,
    lock_path: Path,
    acquired: asyncio.Event,
) -> None:
    async with coordinator.async_lock(lock_path):
        acquired.set()
