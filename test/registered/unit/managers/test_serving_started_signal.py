"""Unit tests for the MarkServingStarted control request, no server, no GPU.

Covers the wire round trip, the tokenizer-side fan-out, the scheduler handler
counting signals up to the number of tokenizer workers, and the launch-path
predicate that decides whether a scheduler marks at init instead.
"""

import asyncio
import unittest
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.managers.communicator import FanOutCommunicator
from sglang.srt.managers.io_struct import (
    MarkServingStartedReqInput,
    MarkServingStartedReqOutput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.tokenizer_control_mixin import (
    _COMMUNICATOR_SPECS,
    TokenizerControlMixin,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.utils import triton_load_watch
from sglang.srt.utils.triton_load_watch import expected_serving_started_signals

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

SCHEDULER_MOD = "sglang.srt.managers.scheduler"


class TestWireRoundTrip(unittest.TestCase):
    def test_input_carries_its_worker_route(self):
        req = MarkServingStartedReqInput(http_worker_ipc="ipc:///tmp/worker-3")
        decoded = msgpack_decode(msgpack_encode(req))
        self.assertIsInstance(decoded, MarkServingStartedReqInput)
        self.assertEqual(decoded.http_worker_ipc, "ipc:///tmp/worker-3")

    def test_output_round_trips_every_field(self):
        out = MarkServingStartedReqOutput(
            marked=False, signals_received=1, signals_expected=2, rid="r"
        )
        decoded = msgpack_decode(msgpack_encode(out))
        self.assertIsInstance(decoded, MarkServingStartedReqOutput)
        self.assertEqual(
            (decoded.marked, decoded.signals_received, decoded.signals_expected),
            (False, 1, 2),
        )


class TestTokenizerFanOut(unittest.TestCase):
    def test_a_communicator_is_declared_for_the_reply(self):
        self.assertIn(
            ("mark_serving_started", MarkServingStartedReqOutput),
            [spec[:2] for spec in _COMMUNICATOR_SPECS],
        )

    def test_mark_serving_started_fans_out_and_collects_every_rank(self):
        """The mixin sends one MarkServingStartedReqInput and waits for one
        reply per DP rank, like every other control request."""

        class FakeTokenizerManager(TokenizerControlMixin):
            def __init__(self):
                self.sent = []
                self.mark_serving_started_communicator = FanOutCommunicator(
                    self.sent.append, fan_out=2
                )

            def auto_create_handle_loop(self):
                pass

        async def scenario():
            tm = FakeTokenizerManager()
            task = asyncio.create_task(tm.mark_serving_started())
            await asyncio.sleep(0)
            self.assertEqual(len(tm.sent), 1)
            self.assertIsInstance(tm.sent[0], MarkServingStartedReqInput)
            comm = tm.mark_serving_started_communicator
            comm.handle_recv(
                MarkServingStartedReqOutput(
                    marked=True, signals_received=1, signals_expected=1
                )
            )
            await asyncio.sleep(0)
            self.assertFalse(task.done())
            comm.handle_recv(
                MarkServingStartedReqOutput(
                    marked=True, signals_received=1, signals_expected=1
                )
            )
            return await task

        replies = asyncio.run(scenario())
        self.assertEqual(len(replies), 2)
        self.assertTrue(all(r.marked for r in replies))


class TestExpectedSignals(unittest.TestCase):
    """The single helper deciding who marks: one signal per tokenizer worker,
    none (mark at init) when no Python TokenizerManager exists."""

    def _with_workers(self, n):
        override = get_context().override_server_args(tokenizer_worker_num=n)
        override.install()
        self.addCleanup(override.restore)

    def test_one_signal_per_tokenizer_worker(self):
        self._with_workers(1)
        self.assertEqual(expected_serving_started_signals(), 1)

    def test_multiple_tokenizer_workers(self):
        self._with_workers(3)
        self.assertEqual(expected_serving_started_signals(), 3)

    def test_rust_server_never_receives_one(self):
        self._with_workers(3)
        with envs.SGLANG_RUST_SERVER.override(True):
            self.assertEqual(expected_serving_started_signals(), 0)


class TestSchedulerHandler(unittest.TestCase):
    def setUp(self):
        patcher = patch(f"{SCHEDULER_MOD}.triton_load_watch.mark_serving_started")
        self.mark = patcher.start()
        self.addCleanup(patcher.stop)

    def _scheduler(self, tokenizer_worker_num) -> Scheduler:
        override = get_context().override_server_args(
            tokenizer_worker_num=tokenizer_worker_num
        )
        override.install()
        self.addCleanup(override.restore)
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.serving_started_signals_received = 0
        return scheduler

    def test_single_worker_marks_on_the_first_signal(self):
        scheduler = self._scheduler(1)
        with self.assertLogs(SCHEDULER_MOD, level="INFO") as cm:
            out = scheduler.handle_mark_serving_started(MarkServingStartedReqInput())
        self.assertTrue(out.marked)
        self.assertEqual((out.signals_received, out.signals_expected), (1, 1))
        self.mark.assert_called_once_with()
        self.assertTrue(any("late loads" in line for line in cm.output))

    def test_marks_only_when_every_worker_has_signalled(self):
        scheduler = self._scheduler(2)

        first = scheduler.handle_mark_serving_started(MarkServingStartedReqInput())
        self.assertFalse(first.marked)
        self.assertEqual((first.signals_received, first.signals_expected), (1, 2))
        self.mark.assert_not_called()

        second = scheduler.handle_mark_serving_started(MarkServingStartedReqInput())
        self.assertTrue(second.marked)
        self.assertEqual((second.signals_received, second.signals_expected), (2, 2))
        self.mark.assert_called_once_with()

    def test_a_surplus_signal_is_harmless(self):
        scheduler = self._scheduler(1)
        scheduler.handle_mark_serving_started(MarkServingStartedReqInput())
        out = scheduler.handle_mark_serving_started(MarkServingStartedReqInput())
        self.assertTrue(out.marked)
        self.assertEqual(out.signals_received, 2)
        # mark_serving_started is idempotent; a second call changes nothing.
        self.assertEqual(self.mark.call_count, 2)

    def test_replies_are_per_rank_state(self):
        # Two ranks each keep their own count.
        a = self._scheduler(2)
        b = Scheduler.__new__(Scheduler)
        b.serving_started_signals_received = 0
        a.handle_mark_serving_started(MarkServingStartedReqInput())
        out_b = b.handle_mark_serving_started(MarkServingStartedReqInput())
        self.assertEqual(out_b.signals_received, 1)
        self.assertFalse(out_b.marked)


class TestMarkIsIdempotent(unittest.TestCase):
    def test_mark_twice_stays_marked(self):
        with patch.object(triton_load_watch, "_serving_started", False):
            triton_load_watch.mark_serving_started()
            triton_load_watch.mark_serving_started()
            self.assertTrue(triton_load_watch._serving_started)


if __name__ == "__main__":
    unittest.main()
