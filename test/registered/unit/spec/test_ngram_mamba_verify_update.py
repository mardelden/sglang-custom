import unittest
from unittest.mock import MagicMock, patch

import torch

import sglang.srt
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=23, suite="base-a-test-cpu")


class TestNgramMambaVerifyUpdate(CustomTestCase):
    def _make_mock_target_worker(self):
        target_worker = MagicMock()
        target_worker.model_runner.model = MagicMock()
        target_worker.model_runner.attn_backend.update_mamba_state_after_mtp_verify = (
            MagicMock()
        )
        mamba_pool = target_worker.model_runner.req_to_token_pool.mamba_pool
        mamba_pool.replayssm_spec_fold = False
        mamba_pool.replayssm_cache_base = None
        return target_worker

    def test_mamba_verify_update_called_with_correct_indices(self):
        from sglang.srt.speculative.spec_utils import commit_mamba_states_after_verify

        target_worker = self._make_mock_target_worker()
        batch = MagicMock()
        batch.forward_mode.is_idle.return_value = False
        batch.mamba_track_indices = None
        batch.seq_lens = torch.tensor([10, 20, 30], dtype=torch.int32)
        accept_lens = torch.tensor([3, 1, 5], dtype=torch.int32)
        accept_index = torch.tensor(
            [
                [0, 1, 2, -1, -1],
                [5, -1, -1, -1, -1],
                [10, 11, 12, 13, 14],
            ],
            dtype=torch.int32,
        )

        with (
            patch(
                "sglang.srt.speculative.spec_utils.mambaish_config",
                return_value={"some": "config"},
            ),
            patch(
                "sglang.srt.speculative.spec_utils.get_spec",
                return_value=MagicMock(speculative_eagle_topk=2),
            ),
            patch(
                "sglang.srt.speculative.spec_utils.mamba_track_grid",
                return_value=256,
            ),
        ):
            commit_mamba_states_after_verify(
                target_worker,
                batch,
                accept_lens,
                accept_index,
                draft_token_num=5,
            )

        update_call = (
            target_worker.model_runner.attn_backend.update_mamba_state_after_mtp_verify
        )
        update_call.assert_called_once()
        call_kwargs = update_call.call_args[1]
        self.assertTrue(
            torch.equal(
                call_kwargs["last_correct_step_indices"],
                torch.tensor([2, 0, 4], dtype=torch.int32),
            )
        )
        self.assertIsNone(call_kwargs["mamba_track_indices"])
        self.assertIsNone(call_kwargs["mamba_steps_to_track"])

    def test_mamba_verify_update_not_called_for_non_mamba_model(self):
        from sglang.srt.speculative.spec_utils import commit_mamba_states_after_verify

        target_worker = self._make_mock_target_worker()
        batch = MagicMock()
        batch.forward_mode.is_idle.return_value = False
        batch.mamba_track_indices = None
        accept_lens = torch.tensor([1], dtype=torch.int32)
        accept_index = torch.tensor([[0, -1, -1, -1, -1]], dtype=torch.int32)

        with patch(
            "sglang.srt.speculative.spec_utils.mambaish_config",
            return_value=None,
        ):
            commit_mamba_states_after_verify(
                target_worker,
                batch,
                accept_lens,
                accept_index,
                draft_token_num=5,
            )

        update_call = (
            target_worker.model_runner.attn_backend.update_mamba_state_after_mtp_verify
        )
        update_call.assert_not_called()

    def test_mamba_verify_update_with_track_indices(self):
        from sglang.srt.speculative.spec_utils import commit_mamba_states_after_verify

        target_worker = self._make_mock_target_worker()
        batch = MagicMock()
        batch.forward_mode.is_idle.return_value = False
        batch.mamba_track_indices = torch.tensor([100, 200], dtype=torch.int64)
        # Only the first request crosses the 256-token tracking boundary.
        batch.seq_lens = torch.tensor([253, 128], dtype=torch.int32)
        accept_lens = torch.tensor([4, 3], dtype=torch.int32)
        accept_index = torch.tensor(
            [
                [0, 1, 2, 3, -1],
                [5, 6, 7, -1, -1],
            ],
            dtype=torch.int32,
        )

        with (
            patch(
                "sglang.srt.speculative.spec_utils.mambaish_config",
                return_value={"some": "config"},
            ),
            patch(
                "sglang.srt.speculative.spec_utils.mamba_track_grid",
                return_value=256,
            ),
            patch(
                "sglang.srt.speculative.spec_utils.get_spec",
                return_value=MagicMock(speculative_eagle_topk=2),
            ),
        ):
            commit_mamba_states_after_verify(
                target_worker,
                batch,
                accept_lens,
                accept_index,
                draft_token_num=5,
            )

        update_call = (
            target_worker.model_runner.attn_backend.update_mamba_state_after_mtp_verify
        )
        update_call.assert_called_once()
        call_kwargs = update_call.call_args[1]
        self.assertTrue(
            torch.equal(
                call_kwargs["last_correct_step_indices"],
                torch.tensor([3, 2], dtype=torch.int32),
            )
        )
        self.assertTrue(
            torch.equal(
                call_kwargs["mamba_steps_to_track"],
                torch.tensor([2, -1], dtype=torch.int32),
            )
        )


class TestMtpVerifyHookSignature(CustomTestCase):
    """Every ``update_mamba_state_after_mtp_verify`` override must accept the full
    keyword call the spec workers make, or it raises TypeError at verify time on
    whatever hardware it serves.

    Parses sources rather than importing: the accelerator backends defining
    overrides are exactly the ones whose deps are absent on most hosts, so an
    import-based check would skip the cases that matter.
    """

    CALL_KWARGS = {
        "last_correct_step_indices",
        "mamba_track_indices",
        "mamba_steps_to_track",
        "model",
        "req_pool_indices",
    }
    HOOK = "update_mamba_state_after_mtp_verify"

    def test_all_overrides_accept_the_call_kwargs(self):
        import ast
        import pathlib

        srt = pathlib.Path(next(iter(sglang.srt.__path__)))
        found = []
        for path in srt.rglob("*.py"):
            try:
                tree = ast.parse(path.read_text())
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if node.name != self.HOOK:
                    continue
                args = node.args
                if args.kwarg is not None:
                    continue  # **kwargs passthrough accepts everything
                names = {a.arg for a in args.args} | {a.arg for a in args.kwonlyargs}
                found.append((path.relative_to(srt), node.lineno, names))

        self.assertTrue(found, f"no {self.HOOK} definitions found under sglang.srt")
        for rel, lineno, names in found:
            missing = self.CALL_KWARGS - names
            self.assertFalse(
                missing,
                f"{rel}:{lineno} {self.HOOK} is missing {sorted(missing)}; "
                "the spec workers call this hook by keyword.",
            )


class TestMambaTrackSkipAdaptiveBound(CustomTestCase):
    """The interval-crossing skip must bound its reach by the CONFIGURED
    maximum draft size: adaptive gear switches overwrite
    server_args.speculative_num_draft_tokens with the current gear, while the
    in-flight verify the host counter lags behind may still be from a larger
    gear. Regression for the downshift-near-boundary case.
    """

    def _run_commit(self, kv_committed_len, current_draft=2, max_draft=8, interval=256):
        from sglang.srt.speculative.spec_utils import commit_mamba_states_after_verify

        target_worker = MagicMock()
        target_worker.model_runner.model = MagicMock()
        # This test isolates the generic Mamba commit path.  A bare MagicMock
        # would make the upstream ReplaySSM feature flags truthy and divert the
        # call into the unrelated KDA fold path.
        target_worker.model_runner.req_to_token_pool.mamba_pool = None

        batch = MagicMock()
        batch.forward_mode.is_idle.return_value = False
        batch.mamba_track_indices = torch.tensor([100], dtype=torch.int64)
        batch.seq_lens = torch.tensor([kv_committed_len + 4], dtype=torch.int32)
        # GPU-only backend (no CPU mirror): force the host-counter bound.
        batch.seq_lens_cpu = None
        req = MagicMock()
        req.kv_committed_len = kv_committed_len
        batch.reqs = [req]
        accept_lens = torch.tensor([current_draft], dtype=torch.int32)
        accept_index = torch.tensor([[0, 1, -1, -1]], dtype=torch.int32)

        prologue = MagicMock(
            return_value=(
                torch.tensor([1], dtype=torch.int32),
                torch.tensor([-1], dtype=torch.int32),
            )
        )
        with (
            patch(
                "sglang.srt.speculative.spec_utils.mambaish_config",
                return_value={"some": "config"},
            ),
            patch(
                "sglang.srt.speculative.spec_utils.get_spec",
                return_value=MagicMock(speculative_eagle_topk=1),
            ),
            patch(
                "sglang.srt.speculative.spec_utils.mamba_track_grid",
                return_value=interval,
            ),
            patch(
                "sglang.srt.speculative.spec_utils.max_speculative_num_draft_tokens",
                return_value=max_draft,
            ),
            patch("sglang.srt.speculative.spec_utils._is_cuda", True),
            patch("sglang.srt.speculative.spec_utils._is_hip", False),
            patch(
                "sglang.kernels.ops.speculative.eagle.nextn_mamba_commit_prologue_func",
                prologue,
            ),
        ):
            commit_mamba_states_after_verify(
                target_worker,
                batch,
                accept_lens,
                accept_index,
                draft_token_num=current_draft,
            )
        return prologue

    def test_downshift_near_boundary_keeps_track_commit(self):
        # lb=249, interval=256: a current-gear reach (3*2=6) would stay in
        # bucket 0 (249 -> 255) and wrongly skip, but the in-flight verify may
        # have used the configured gear; the configured-max reach (3*8=24)
        # crosses (249 -> 273), so the exact tracked path must be kept.
        prologue = self._run_commit(kv_committed_len=249)
        prologue.assert_called_once()
        args = prologue.call_args[0]
        self.assertEqual(args[2], 256, "track interval must be passed through")
        self.assertTrue(args[3], "has_track must stay True near the boundary")

    def test_far_from_boundary_skips_track_commit(self):
        # lb=10: even the configured-max reach (3*8=24) stays inside bucket 0,
        # so skipping the track commit is provably safe.
        prologue = self._run_commit(kv_committed_len=10)
        prologue.assert_called_once()
        args = prologue.call_args[0]
        self.assertEqual(args[2], 0, "skip must disable interval tracking")
        self.assertFalse(args[3])


if __name__ == "__main__":
    unittest.main()
