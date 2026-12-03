"""CPU unit tests for LogitsProcessor deferred softcap gather and argmax merge selection."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch import nn

import sglang.srt.layers.logits_processor as lp_mod
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FullGatherCalled(RuntimeError):
    pass


class _FakeLogits:
    def __init__(
        self,
        *,
        is_cuda: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        shape: tuple[int, ...] = (4, 51200),
        contiguous: bool = True,
    ) -> None:
        self.is_cuda = is_cuda
        self.dtype = dtype
        self.shape = shape
        self._contiguous = contiguous

    def dim(self) -> int:
        return len(self.shape)

    def is_contiguous(self) -> bool:
        return self._contiguous


class _FakeCudaGathered:
    is_cuda = True

    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor

    def view(self, *shape):
        return self._tensor.view(*shape)


def _make_processor(**overrides) -> LogitsProcessor:
    lp = object.__new__(LogitsProcessor)
    nn.Module.__init__(lp)
    defaults = dict(
        do_tensor_parallel_all_gather=True,
        use_attn_tp_group=False,
        do_tensor_parallel_all_gather_dp_attn=False,
        final_logit_softcapping=30.0,
        defer_verify_gather=True,
        defer_plain_gather=False,
        logit_scale=None,
        vocab_size=204800,
    )
    defaults.update(overrides)
    for k, v in defaults.items():
        setattr(lp, k, v)
    lp._can_use_tp_lm_head_all_to_all = lambda *args: False
    return lp


class TestLogitsProcessorDeferredSoftcap(CustomTestCase):
    def test_get_logits_defers_only_target_verify_when_enabled(self):
        hidden = torch.zeros(4, 16)

        def _run_get_logits(
            lp: LogitsProcessor, logits: _FakeLogits, mode: ForwardMode
        ):
            lp._gather_dp_attn_hidden_states = lambda h, m: (h, h)
            lp._compute_lm_head = lambda *args, **kwargs: logits
            fused_sentinel = object()
            lp._gather_softcap_fused = MagicMock(return_value=fused_sentinel)
            lp._logits_gatherer = MagicMock(side_effect=_FullGatherCalled)
            lp._gather_attn_tp_logits = MagicMock(side_effect=_FullGatherCalled)
            meta = SimpleNamespace(forward_mode=mode, next_token_logits_buffer=None)
            with (
                patch.object(lp_mod, "_is_cpu", False),
                patch.object(lp_mod, "_is_npu", False),
            ):
                out = lp._get_logits(hidden, None, meta)
            return out, fused_sentinel, lp._gather_softcap_fused, lp._logits_gatherer

        # bf16/fp16 TARGET_VERIFY with defer_verify_gather=True return ungathered shard.
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(defer_dtype=dtype):
                lp = _make_processor(defer_verify_gather=True)
                shard = _FakeLogits(dtype=dtype)
                out, _, fused_mock, gather_mock = _run_get_logits(
                    lp, shard, ForwardMode.TARGET_VERIFY
                )
                self.assertIs(out, shard)
                fused_mock.assert_not_called()
                gather_mock.assert_not_called()

        # bf16 DECODE/EXTEND, defer_verify_gather=False, and attn-TP gather all fall back.
        for label, lp_kw, mode in (
            ("decode", dict(defer_verify_gather=True), ForwardMode.DECODE),
            ("extend", dict(defer_verify_gather=True), ForwardMode.EXTEND),
            ("defer_off", dict(defer_verify_gather=False), ForwardMode.TARGET_VERIFY),
            (
                "attn_tp_group",
                dict(defer_verify_gather=True, use_attn_tp_group=True),
                ForwardMode.TARGET_VERIFY,
            ),
            (
                "no_softcap",
                dict(defer_verify_gather=True, final_logit_softcapping=None),
                ForwardMode.TARGET_VERIFY,
            ),
        ):
            with self.subTest(fallback=label):
                lp = _make_processor(**lp_kw)
                with self.assertRaises(_FullGatherCalled):
                    _run_get_logits(lp, _FakeLogits(dtype=torch.bfloat16), mode)

        # fp32 TARGET_VERIFY defers; fp32 DECODE takes _gather_softcap_fused.
        lp = _make_processor(defer_verify_gather=True)
        fp32_shard = _FakeLogits(dtype=torch.float32)
        out, _, fused_mock, _ = _run_get_logits(
            lp, fp32_shard, ForwardMode.TARGET_VERIFY
        )
        self.assertIs(out, fp32_shard)
        fused_mock.assert_not_called()

        lp = _make_processor(defer_verify_gather=True)
        out, fused_sentinel, fused_mock, _ = _run_get_logits(
            lp, _FakeLogits(dtype=torch.float32), ForwardMode.DECODE
        )
        self.assertIs(out, fused_sentinel)
        fused_mock.assert_called_once()

    def test_deferred_argmax_uses_triton_merge_on_cuda_and_torch_fallback_on_cpu(self):
        lp = _make_processor()
        # Ranks 1 and 2 tie at 9.0 on row 0 -> lowest rank (1, vocab idx 51205) must win.
        gathered_data = torch.tensor(
            [
                [[3.0, 10.0], [8.0, 20.0]],
                [[9.0, 51205.0], [4.0, 51210.0]],
                [[9.0, 102401.0], [7.0, 102402.0]],
                [[2.0, 153600.0], [1.0, 153601.0]],
            ],
            dtype=torch.float32,
        )
        group = SimpleNamespace(
            world_size=4,
            all_gather_into_tensor=lambda dst, src: dst.copy_(
                gathered_data.view(-1, 2)
            ),
        )
        lp.deferred_local_argmax = lambda x: torch.zeros(2, 2, dtype=torch.float32)
        logits = torch.zeros(2, 51200, dtype=torch.bfloat16)

        # CPU tensor (is_cuda=False): does not call merge_row_argmax_shards, matches tie-break.
        merge_mock = MagicMock()
        with (
            patch.object(
                lp_mod, "get_parallel", return_value=SimpleNamespace(tp_group=group)
            ),
            patch.object(lp_mod, "merge_row_argmax_shards", merge_mock),
        ):
            out_cpu = lp.deferred_argmax(logits)
        merge_mock.assert_not_called()
        self.assertEqual(out_cpu.tolist(), [51205, 20])

        # CUDA tensor (is_cuda=True, non-HIP): routes through merge_row_argmax_shards.
        fake_cuda_gathered = _FakeCudaGathered(torch.empty(4, 2, 2))
        merge_result = torch.tensor([51205, 20], dtype=torch.int64)
        merge_mock = MagicMock(return_value=merge_result)
        with (
            patch.object(
                lp_mod, "get_parallel", return_value=SimpleNamespace(tp_group=group)
            ),
            patch.object(lp_mod, "merge_row_argmax_shards", merge_mock),
            patch.object(torch, "empty", return_value=fake_cuda_gathered),
        ):
            out_cuda = lp.deferred_argmax(logits)
        merge_mock.assert_called_once_with(fake_cuda_gathered)
        self.assertIs(out_cuda, merge_result)


if __name__ == "__main__":
    unittest.main()
