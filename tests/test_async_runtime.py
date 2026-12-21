import asyncio
import threading
import time
import unittest

from async_runtime import AsyncOperationTimeoutError, AsyncRuntime


class AsyncRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.runtime = AsyncRuntime(max_concurrency=1)

    async def asyncTearDown(self) -> None:
        await self.runtime.shutdown()

    async def test_blocking_operation_does_not_block_event_loop(self) -> None:
        stop_heartbeat = threading.Event()
        ticks = 0

        async def heartbeat() -> None:
            nonlocal ticks
            while not stop_heartbeat.is_set():
                ticks += 1
                await asyncio.sleep(0.01)

        def blocking_delay() -> str:
            time.sleep(0.06)
            return "done"

        heartbeat_task = asyncio.create_task(heartbeat())
        result = await self.runtime.run_blocking(
            blocking_delay,
            timeout_seconds=1.0,
            operation_name="heartbeat probe",
        )
        stop_heartbeat.set()
        await heartbeat_task

        self.assertEqual(result, "done")
        self.assertGreaterEqual(ticks, 3)
        self.assertEqual(self.runtime.active_operations, 0)

    async def test_timeout_abandons_waiting_but_keeps_slot_until_worker_finishes(self) -> None:
        started = threading.Event()
        release = threading.Event()

        def blocking_operation() -> str:
            started.set()
            release.wait(timeout=2.0)
            return "finished"

        with self.assertRaisesRegex(AsyncOperationTimeoutError, "deadline probe"):
            await self.runtime.run_blocking(
                blocking_operation,
                timeout_seconds=0.02,
                operation_name="deadline probe",
            )

        self.assertTrue(started.is_set())
        self.assertEqual(self.runtime.active_operations, 1)
        release.set()
        await self.wait_for_runtime_idle()
        self.assertEqual(self.runtime.active_operations, 0)

    async def test_timed_out_worker_failure_is_observed_without_loop_warning(self) -> None:
        loop = asyncio.get_running_loop()
        loop_errors: list[dict] = []
        release = threading.Event()
        previous_handler = loop.get_exception_handler()
        loop.set_exception_handler(lambda _loop, context: loop_errors.append(context))

        def fail_after_timeout() -> None:
            release.wait(timeout=2.0)
            raise RuntimeError("late worker failure")

        try:
            with self.assertRaises(AsyncOperationTimeoutError):
                await self.runtime.run_blocking(
                    fail_after_timeout,
                    timeout_seconds=0.01,
                    operation_name="late failure",
                )
            release.set()
            await self.wait_for_runtime_idle()
            await asyncio.sleep(0)
        finally:
            loop.set_exception_handler(previous_handler)

        self.assertEqual(loop_errors, [])

    async def test_cancelled_wait_does_not_release_worker_capacity_early(self) -> None:
        started = threading.Event()
        release = threading.Event()
        second_started = threading.Event()

        def first_operation() -> str:
            started.set()
            release.wait(timeout=2.0)
            return "first"

        first_task = asyncio.create_task(
            self.runtime.run_blocking(
                first_operation,
                timeout_seconds=1.0,
                operation_name="first operation",
            )
        )
        await asyncio.to_thread(started.wait, 1.0)
        first_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first_task

        def second_operation() -> str:
            second_started.set()
            return "second"

        second_task = asyncio.create_task(
            self.runtime.run_blocking(
                second_operation,
                timeout_seconds=1.0,
                operation_name="second operation",
            )
        )
        await asyncio.sleep(0.02)
        self.assertFalse(second_started.is_set())

        release.set()
        self.assertEqual(await second_task, "second")
        await self.wait_for_runtime_idle()

    async def test_admission_timeout_does_not_queue_work_after_deadline(self) -> None:
        started = threading.Event()
        release = threading.Event()
        second_started = threading.Event()

        def first_operation() -> str:
            started.set()
            release.wait(timeout=2.0)
            return "first"

        first_task = asyncio.create_task(
            self.runtime.run_blocking(
                first_operation,
                timeout_seconds=1.0,
                operation_name="first operation",
            )
        )
        await asyncio.to_thread(started.wait, 1.0)

        def second_operation() -> str:
            second_started.set()
            return "second"

        with self.assertRaises(AsyncOperationTimeoutError):
            await self.runtime.run_blocking(
                second_operation,
                timeout_seconds=0.02,
                operation_name="queued operation",
            )

        self.assertFalse(second_started.is_set())
        release.set()
        self.assertEqual(await first_task, "first")

    async def test_shutdown_rejects_waiter_after_capacity_is_released(self) -> None:
        started = threading.Event()
        release = threading.Event()

        def first_operation() -> str:
            started.set()
            release.wait(timeout=2.0)
            return "first"

        first_task = asyncio.create_task(
            self.runtime.run_blocking(
                first_operation,
                timeout_seconds=1.0,
                operation_name="first operation",
            )
        )
        await asyncio.to_thread(started.wait, 1.0)
        waiting_task = asyncio.create_task(
            self.runtime.run_blocking(
                lambda: "second",
                timeout_seconds=1.0,
                operation_name="waiting operation",
            )
        )
        shutdown_task = asyncio.create_task(self.runtime.shutdown())
        await asyncio.sleep(0.01)
        release.set()

        self.assertEqual(await first_task, "first")
        with self.assertRaisesRegex(RuntimeError, "runtime is closed"):
            await waiting_task
        await shutdown_task

    async def test_operation_exception_releases_capacity(self) -> None:
        def fail() -> None:
            raise RuntimeError("worker failed")

        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            await self.runtime.run_blocking(
                fail,
                timeout_seconds=1.0,
                operation_name="failing operation",
            )

        self.assertEqual(self.runtime.active_operations, 0)
        result = await self.runtime.run_blocking(
            lambda: "recovered",
            timeout_seconds=1.0,
            operation_name="recovery operation",
        )
        self.assertEqual(result, "recovered")

    async def test_shutdown_is_idempotent_and_prevents_new_work(self) -> None:
        await self.runtime.shutdown()
        await self.runtime.shutdown()

        self.assertTrue(self.runtime.is_closed)
        with self.assertRaisesRegex(RuntimeError, "runtime is closed"):
            await self.runtime.run_blocking(
                lambda: "not run",
                timeout_seconds=1.0,
                operation_name="closed operation",
            )

    async def test_rejects_non_positive_timeout(self) -> None:
        with self.assertRaisesRegex(ValueError, "timeout must be positive"):
            await self.runtime.run_blocking(
                lambda: None,
                timeout_seconds=0,
                operation_name="invalid timeout",
            )

    async def wait_for_runtime_idle(self) -> None:
        for _ in range(100):
            if self.runtime.active_operations == 0:
                return
            await asyncio.sleep(0.01)
        self.fail("runtime did not become idle")


class AsyncRuntimeConfigurationTests(unittest.TestCase):
    def test_rejects_non_positive_concurrency(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            AsyncRuntime(max_concurrency=0)


if __name__ == "__main__":
    unittest.main()
