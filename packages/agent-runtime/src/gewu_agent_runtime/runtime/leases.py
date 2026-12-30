"""Run-lease renewal, monitoring, and release helpers for AgentRuntime."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from gewu_agent_runtime.coordination import RunLease, RunLeaseStatus
from gewu_agent_runtime.domain import AgentRun

logger = logging.getLogger(__name__)


async def waiting_run_is_unowned(
    run_lease: RunLease,
    run: AgentRun,
    *,
    log: logging.Logger = logger,
) -> bool:
    """Return whether a waiting run has no active lease holder."""

    try:
        status = await run_lease.status(run.conversation_id, run.run_id)
    except Exception as exc:  # noqa: BLE001
        log.error(
            "Unable to reconcile Pending Ask coordination state exception_type=%s",
            type(exc).__name__,
        )
        return False
    return status is RunLeaseStatus.LOST


async def release_run_lease(
    run_lease: RunLease,
    run: AgentRun,
    lost: asyncio.Event,
    *,
    log: logging.Logger = logger,
) -> None:
    """Release a run lease while suppressing best-effort cleanup errors after lease loss."""

    try:
        await run_lease.release(run.conversation_id, run.run_id)
    except Exception as exc:  # noqa: BLE001
        if not lost.is_set():
            raise
        # An expired/replaced lease is already unusable. Redis being unavailable
        # during best-effort release must not hide the persisted lease-loss result.
        log.warning("Lost Agent run lease release failed exception_type=%s", type(exc).__name__)


def start_renewal(
    run_lease: RunLease,
    run: AgentRun,
    lost: asyncio.Event,
    owner_task: asyncio.Task[Any],
    *,
    acquired_at: float,
    execution_finished: asyncio.Event,
    log: logging.Logger = logger,
) -> asyncio.Task[None] | None:
    """Spawn periodic lease renewal until execution finishes or lease ownership is lost."""

    interval = run_lease.renewal_interval_seconds
    if interval is None:
        return None

    async def renew() -> None:
        loop = asyncio.get_running_loop()
        ttl = run_lease.ttl_seconds
        deadline = asyncio.timeout_at(acquired_at + ttl if ttl is not None else None)
        try:
            async with deadline:
                while True:
                    await asyncio.sleep(interval)
                    requested_at = loop.time()
                    try:
                        renewed = await run_lease.renew(run.conversation_id, run.run_id)
                    except Exception as exc:  # noqa: BLE001
                        log.error(
                            "Agent run lease renewal failed; retrying exception_type=%s",
                            type(exc).__name__,
                        )
                        continue
                    # A late response cannot revive execution, including clients
                    # that suppress cancellation or return after a loop stall.
                    expires_at = deadline.when()
                    if (
                        not renewed
                        or deadline.expired()
                        or (expires_at is not None and loop.time() >= expires_at)
                    ):
                        break
                    if ttl is not None:
                        # Start at request send time, not response arrival time.
                        deadline.reschedule(requested_at + ttl)
        except TimeoutError:
            if not deadline.expired():
                raise
        lost.set()
        if not execution_finished.is_set():
            owner_task.cancel()

    return asyncio.create_task(renew())


def start_lease_monitor(
    run_lease: RunLease,
    run: AgentRun,
    cancel_requested: asyncio.Event,
    lost: asyncio.Event,
    owner_task: asyncio.Task[Any],
    *,
    execution_finished: asyncio.Event,
    log: logging.Logger = logger,
) -> asyncio.Task[None] | None:
    """Spawn periodic lease status monitoring for cancellation or ownership loss."""

    interval = run_lease.monitor_interval_seconds
    if interval is None:
        return None

    async def monitor() -> None:
        while True:
            await asyncio.sleep(interval)
            try:
                status = await run_lease.status(run.conversation_id, run.run_id)
            except Exception as exc:  # noqa: BLE001
                log.error(
                    "Agent run lease monitor failed; retrying exception_type=%s",
                    type(exc).__name__,
                )
                continue
            if status is RunLeaseStatus.ACTIVE:
                continue
            if status is RunLeaseStatus.CANCEL_REQUESTED:
                cancel_requested.set()
                owner_task.cancel()
            else:
                lost.set()
                if not execution_finished.is_set():
                    owner_task.cancel()
            return

    return asyncio.create_task(monitor())
