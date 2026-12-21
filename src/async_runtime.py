"""Bounded asynchronous coordination for blocking runtime operations."""

import asyncio
import functools
import threading
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

R = TypeVar("R")


class AsyncOperationTimeoutError(TimeoutError):
    """Raised when a blocking operation exceeds its configured deadline."""

    def __init__(self, operation: str, timeout_seconds: float) -> None:
        super().__init__(
            f"Operation '{operation}' exceeded its {timeout_seconds:g} second timeout."
        )
        self.operation = operation
        self.timeout_seconds = timeout_seconds


class AsyncRuntime:
    """Offload blocking calls with bounded concurrency and cancellable waiting."""

    def __init__(self, *, max_concurrency: int) -> None:
        if max_concurrency < 1:
            raise ValueError("max concurrency must be positive")
        self.max_concurrency = max_concurrency
        self._executor = ThreadPoolExecutor(
            max_workers=max_concurrency,
            thread_name_prefix="txt2sql-runtime",
        )
        self._semaphores: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop,
            asyncio.Semaphore,
        ] = weakref.WeakKeyDictionary()
        self._active_operations = 0
        self._active_lock = threading.Lock()
        self._closed = False

    @property
    def active_operations(self) -> int:
        """Return operations still occupying a concurrency slot, including timed-out work."""
        with self._active_lock:
            return self._active_operations

    @property
    def is_closed(self) -> bool:
        """Return whether this runtime has been permanently shut down."""
        return self._closed

    async def run_blocking(
        self,
        operation: Callable[..., R],
        *args: Any,
        timeout_seconds: float,
        operation_name: str,
        **kwargs: Any,
    ) -> R:
        """Run a synchronous operation in the bounded executor under one deadline."""
        if self._closed:
            raise RuntimeError("Async runtime is closed")
        if timeout_seconds <= 0:
            raise ValueError("operation timeout must be positive")

        loop = asyncio.get_running_loop()
        semaphore = self._semaphore_for(loop)
        deadline = loop.time() + timeout_seconds
        try:
            await asyncio.wait_for(
                semaphore.acquire(),
                timeout=max(deadline - loop.time(), 0.0),
            )
        except TimeoutError as exc:
            raise AsyncOperationTimeoutError(operation_name, timeout_seconds) from exc

        if self._closed:
            semaphore.release()
            raise RuntimeError("Async runtime is closed")
        remaining_seconds = deadline - loop.time()
        if remaining_seconds <= 0:
            semaphore.release()
            raise AsyncOperationTimeoutError(operation_name, timeout_seconds)

        future: asyncio.Future[R] | None = None
        released = False

        def release_slot(completed: asyncio.Future[R] | None = None) -> None:
            nonlocal released
            if released:
                return
            if completed is not None:
                try:
                    completed.exception()
                except asyncio.CancelledError:
                    pass
            released = True
            semaphore.release()
            with self._active_lock:
                self._active_operations -= 1

        with self._active_lock:
            self._active_operations += 1

        try:
            future = loop.run_in_executor(
                self._executor,
                functools.partial(operation, *args, **kwargs),
            )
            return await asyncio.wait_for(
                asyncio.shield(future),
                timeout=max(deadline - loop.time(), 0.0),
            )
        except TimeoutError as exc:
            raise AsyncOperationTimeoutError(operation_name, timeout_seconds) from exc
        finally:
            if future is None or future.done():
                release_slot(future)
            else:
                future.add_done_callback(release_slot)

    def _semaphore_for(self, loop: asyncio.AbstractEventLoop) -> asyncio.Semaphore:
        """Return the concurrency semaphore associated with the current event loop."""
        semaphore = self._semaphores.get(loop)
        if semaphore is None:
            semaphore = asyncio.Semaphore(self.max_concurrency)
            self._semaphores[loop] = semaphore
        return semaphore

    async def shutdown(self) -> None:
        """Stop accepting work and wait for submitted operations to finish."""
        if self._closed:
            return
        self._closed = True
        await asyncio.to_thread(
            self._executor.shutdown,
            wait=True,
            cancel_futures=True,
        )
