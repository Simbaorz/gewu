"""Bounded live child events alongside an acknowledged parent Engine stream."""

import asyncio
from collections.abc import AsyncGenerator

from gewu_agent_runtime.domain import SubagentEvent
from gewu_agent_runtime.engine import AgentEvent, FullCompactProgress
from gewu_core.concurrency import finish_before_cancelling

type StreamEvent = AgentEvent | FullCompactProgress | SubagentEvent
type QueueItem = tuple[
    StreamEvent, asyncio.Future[None] | None
] | Exception | asyncio.CancelledError | None


class SubagentEventChannel:
    """Backpressure live events without letting a tool overtake its persisted ToolUse."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[QueueItem] = asyncio.Queue(maxsize=1)
        self._closed = asyncio.Event()

    async def publish(self, event: SubagentEvent) -> None:
        if self._closed.is_set():
            return
        put = asyncio.create_task(self._queue.put((event, None)))
        closed = asyncio.create_task(self._closed.wait())
        try:
            await asyncio.wait((put, closed), return_when=asyncio.FIRST_COMPLETED)
        finally:
            put.cancel()
            closed.cancel()
            await finish_before_cancelling(asyncio.gather(put, closed, return_exceptions=True))

    async def stream(
        self, source: AsyncGenerator[AgentEvent | FullCompactProgress, None]
    ) -> AsyncGenerator[StreamEvent, None]:
        close_failure: BaseException | None = None

        async def drive() -> None:
            nonlocal close_failure
            posted_terminal = False
            closing_source = False
            try:
                # Keep every Engine iteration in the same task, including model
                # timeout/context-manager scopes that remain open across yields.
                try:
                    async for event in source:
                        acknowledged = asyncio.get_running_loop().create_future()
                        await self._queue.put((event, acknowledged))
                        await acknowledged
                except asyncio.CancelledError:
                    if not self._closed.is_set():
                        raise
                finally:
                    closing_source = True
                    await finish_before_cancelling(source.aclose())
            except asyncio.CancelledError as exc:
                if closing_source:
                    close_failure = exc
                elif not self._closed.is_set():
                    posted_terminal = True
                    await self._queue.put(exc)
            except Exception as exc:
                if self._closed.is_set():
                    close_failure = exc
                else:
                    posted_terminal = True
                    await self._queue.put(exc)
            else:
                if not self._closed.is_set():
                    posted_terminal = True
                    await self._queue.put(None)
            finally:
                if not posted_terminal and not self._closed.is_set():
                    try:
                        self._queue.put_nowait(None)
                    except asyncio.QueueFull:
                        pass

        driver = asyncio.create_task(drive())
        try:
            while True:
                item = await self._queue.get()
                if item is None:
                    break
                if isinstance(item, (Exception, asyncio.CancelledError)):
                    raise item
                event, acknowledged = item
                try:
                    yield event
                finally:
                    # The next tool may create a durable child only after the
                    # Runtime has processed and persisted its parent ToolUse.
                    if acknowledged is not None and not acknowledged.done():
                        acknowledged.set_result(None)
        finally:
            self._closed.set()
            driver.cancel()
            await finish_before_cancelling(asyncio.gather(driver, return_exceptions=True))
            if close_failure is not None:
                raise close_failure
