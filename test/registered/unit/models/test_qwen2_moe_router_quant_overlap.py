"""CPU unit tests for Qwen2MoeSparseMoeBlock routed-input quant overlap."""

from functools import partial
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm
from sglang.srt.layers.moe.topk import BypassedTopKOutput
from sglang.srt.models import qwen2_moe
from sglang.test.test_utils import CustomTestCase


class _FakeStreamCtx:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


def _make_fake_moe(overlap_spec, seen_pre_quant, *, shared_expert=object()):
    alt_event = object()
    cur_event = object()
    alt_stream = SimpleNamespace(
        wait_stream=lambda s: None,
        record_event=lambda: alt_event,
    )
    cur_stream = SimpleNamespace(
        wait_stream=lambda s: None,
        record_event=lambda: cur_event,
    )

    def _experts_call(h, topk, pre_quant_input=None):
        seen_pre_quant.append(("normal", pre_quant_input))
        return torch.zeros(h.shape, dtype=h.dtype)

    def _experts_deferred(h, topk, pre_quant_input=None):
        seen_pre_quant.append(("deferred", pre_quant_input))
        return SimpleNamespace(gemm2_out=torch.zeros(h.shape, dtype=h.dtype))

    experts = SimpleNamespace(
        w13_input_scale_quant=torch.tensor([1.0], dtype=torch.float32),
        forward_deferred_finalize=_experts_deferred,
    )
    # Callable SimpleNamespace via a tiny wrapper object
    class _ExpertsCallable:
        def __init__(self):
            self.w13_input_scale_quant = experts.w13_input_scale_quant

        def __call__(self, h, topk, pre_quant_input=None):
            return _experts_call(h, topk, pre_quant_input=pre_quant_input)

        def forward_deferred_finalize(self, h, topk, pre_quant_input=None):
            return _experts_deferred(h, topk, pre_quant_input=pre_quant_input)

    moe = SimpleNamespace(
        alt_stream=alt_stream,
        shared_expert=shared_expert,
        shared_expert_gate=None,
        supports_deferred_finalize=True,
        enable_shared_expert_fusion=False,
        _tiny_router_max_tokens=0,
        _tiny_router_align=32,
        _router_quant_overlap_spec=overlap_spec,
        gate=lambda h: (torch.zeros(h.shape[0], 4), None),
        topk=lambda h, logits: BypassedTopKOutput(
            hidden_states=h,
            raw_router_logits=logits,
            topk_config=None,
        ),
        experts=_ExpertsCallable(),
        _forward_shared_experts=lambda h, apply_gate=True: torch.zeros(
            h.shape, dtype=h.dtype
        ),
    )
    moe._can_overlap_router_quant = partial(
        qwen2_moe.Qwen2MoeSparseMoeBlock._can_overlap_router_quant, moe
    )
    moe._pre_quant_routed_input = partial(
        qwen2_moe.Qwen2MoeSparseMoeBlock._pre_quant_routed_input, moe
    )
    moe._forward_router_experts = partial(
        qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts, moe
    )
    return moe, cur_stream, alt_stream, cur_event, alt_event


class TestQwen2MoeRouterQuantOverlap(CustomTestCase):
    def test_fp8_group_overlap_deferred_and_normal_streams(self):
        x = torch.ones(4, 128, dtype=torch.bfloat16)
        fake_fp8 = flashinfer_trtllm.Fp8GroupQuantInputPreQuant(
            torch.zeros(4, 128, dtype=torch.float8_e4m3fn),
            torch.ones(1, 4, dtype=torch.float32),
        )
        seen = []
        moe, cur_stream, alt_stream, cur_event, alt_event = _make_fake_moe(
            ("fp8_group", 128), seen
        )

        with (
            envs.SGLANG_OPT_QWEN_ROUTER_QUANT_OVERLAP.override(True),
            patch.object(qwen2_moe, "is_in_tc_piecewise_cuda_graph", return_value=False),
            patch.object(torch.cuda, "current_stream", return_value=cur_stream),
            patch.object(torch.cuda, "stream", return_value=_FakeStreamCtx()),
            patch.object(
                flashinfer_trtllm,
                "quantize_fp8_group_input",
                return_value=fake_fp8,
            ),
        ):
            qwen2_moe.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream(
                moe, x, defer_finalize=True
            )
            qwen2_moe.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream(
                moe, x, defer_finalize=False
            )

        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0][0], "deferred")
        self.assertIsInstance(seen[0][1], flashinfer_trtllm.Fp8GroupQuantInputPreQuant)
        self.assertIs(seen[0][1].ready, alt_event)

        self.assertEqual(seen[1][0], "normal")
        self.assertIsInstance(seen[1][1], flashinfer_trtllm.Fp8GroupQuantInputPreQuant)
        self.assertIs(seen[1][1].ready, cur_event)

    def test_nvfp4_static_and_per_token_and_piecewise_skip(self):
        x = torch.ones(2, 64, dtype=torch.bfloat16)
        fake_static = flashinfer_trtllm.Nvfp4InputPreQuant(
            torch.zeros(2, 32, dtype=torch.uint8),
            torch.zeros(2, 4, dtype=torch.uint8),
        )
        fake_pt = flashinfer_trtllm.Nvfp4PerTokenInputPreQuant(
            torch.zeros(2, 32, dtype=torch.uint8),
            torch.zeros(2, 4, dtype=torch.uint8),
            torch.ones(2, dtype=torch.float32),
        )
        seen = []
        moe, cur_stream, _, _, alt_event = _make_fake_moe(("nvfp4_static", None), seen)

        with (
            envs.SGLANG_OPT_QWEN_ROUTER_QUANT_OVERLAP.override(True),
            patch.object(qwen2_moe, "is_in_tc_piecewise_cuda_graph", return_value=False),
            patch.object(torch.cuda, "current_stream", return_value=cur_stream),
            patch.object(torch.cuda, "stream", return_value=_FakeStreamCtx()),
            patch.object(
                flashinfer_trtllm,
                "quantize_nvfp4_static_input",
                return_value=fake_static,
            ),
        ):
            qwen2_moe.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream(
                moe, x, fused_finalize_gate=True
            )

        self.assertEqual(len(seen), 1)
        self.assertIsInstance(seen[0][1], flashinfer_trtllm.Nvfp4InputPreQuant)
        self.assertIs(seen[0][1].ready, alt_event)

        seen.clear()
        moe._router_quant_overlap_spec = ("nvfp4_per_token", None)
        with (
            envs.SGLANG_OPT_QWEN_ROUTER_QUANT_OVERLAP.override(True),
            patch.object(qwen2_moe, "is_in_tc_piecewise_cuda_graph", return_value=False),
            patch.object(torch.cuda, "current_stream", return_value=cur_stream),
            patch.object(torch.cuda, "stream", return_value=_FakeStreamCtx()),
            patch.object(
                flashinfer_trtllm,
                "quantize_nvfp4_per_token_input",
                return_value=fake_pt,
            ),
        ):
            qwen2_moe.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream(
                moe, x, defer_finalize=True
            )
        self.assertEqual(len(seen), 1)
        self.assertIsInstance(seen[0][1], flashinfer_trtllm.Nvfp4PerTokenInputPreQuant)
        self.assertIs(seen[0][1].ready, alt_event)

        # Under TC piecewise CUDA graph, pre_quant must be skipped.
        seen.clear()
        with (
            envs.SGLANG_OPT_QWEN_ROUTER_QUANT_OVERLAP.override(True),
            patch.object(qwen2_moe, "is_in_tc_piecewise_cuda_graph", return_value=True),
            patch.object(torch.cuda, "current_stream", return_value=cur_stream),
            patch.object(torch.cuda, "stream", return_value=_FakeStreamCtx()),
            patch.object(
                flashinfer_trtllm,
                "quantize_nvfp4_per_token_input",
                side_effect=AssertionError("should not pre-quant under TC piecewise"),
            ),
        ):
            qwen2_moe.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream(
                moe, x, defer_finalize=True
            )
        self.assertEqual(seen, [("deferred", None)])

    def test_tiny_router_disables_pdl_only_when_pre_quant_active(self):
        """tiny_gemm_bf16 triggers PDL before its store epilogue, so it must
        disable PDL when pre_quant runs concurrently and keep PDL otherwise."""
        from sglang.kernels.ops.gemm import tiny_gemm as tiny_gemm_mod

        fake_x = SimpleNamespace(
            shape=(16, 128),
            dtype=torch.bfloat16,
            ndim=2,
            is_cuda=True,
            is_contiguous=lambda: True,
            data_ptr=lambda: 64,
            clone=lambda: fake_x,
        )
        fake_w = SimpleNamespace(
            dtype=torch.bfloat16,
            is_contiguous=lambda: True,
            data_ptr=lambda: 64,
        )
        fake_fp8 = flashinfer_trtllm.Fp8GroupQuantInputPreQuant(
            torch.zeros(16, 128, dtype=torch.float8_e4m3fn),
            torch.ones(1, 16, dtype=torch.float32),
        )
        trace = []
        seen = []
        moe, cur_stream, alt_stream, _, alt_event = _make_fake_moe(
            ("fp8_group", 128), seen
        )
        moe._tiny_router_max_tokens = 16
        moe.gate = SimpleNamespace(weight=fake_w)
        alt_stream.wait_stream = lambda s: trace.append(("alt_wait", s is cur_stream))
        alt_stream.record_event = lambda: (trace.append(("record_event",)), alt_event)[1]
        cur_stream.wait_stream = lambda s: trace.append(("cur_wait", s is alt_stream))

        def _fake_quant(h, block_k):
            trace.append(("pre_quant", block_k))
            return fake_fp8

        def _fake_tiny_gemm(x, w, *, out_dtype=None, enable_pdl=None):
            trace.append(("tiny_gemm", enable_pdl))
            return torch.zeros(x.shape[0], 4, dtype=out_dtype)

        exec_cfg = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False)
        )
        with (
            envs.SGLANG_OPT_QWEN_ROUTER_QUANT_OVERLAP.override(True),
            patch.object(qwen2_moe, "is_in_tc_piecewise_cuda_graph", return_value=False),
            patch.object(qwen2_moe, "is_batch_invariant_mode_enabled", return_value=False),
            patch.object(qwen2_moe, "get_exec", return_value=exec_cfg),
            patch.object(torch.cuda, "current_stream", return_value=cur_stream),
            patch.object(torch.cuda, "stream", return_value=_FakeStreamCtx()),
            patch.object(flashinfer_trtllm, "quantize_fp8_group_input", side_effect=_fake_quant),
            patch.object(tiny_gemm_mod, "tiny_gemm_bf16", side_effect=_fake_tiny_gemm),
        ):
            qwen2_moe.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream(
                moe, fake_x, defer_finalize=True
            )

        self.assertEqual(
            trace,
            [
                ("alt_wait", True),
                ("pre_quant", 128),
                ("record_event",),
                ("tiny_gemm", False),
                ("cur_wait", True),
            ],
        )
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0][1].ready, alt_event)

        # With overlap disabled, pre_quant is None and tiny_gemm keeps enable_pdl=True.
        trace.clear()
        seen.clear()
        with (
            envs.SGLANG_OPT_QWEN_ROUTER_QUANT_OVERLAP.override(False),
            patch.object(qwen2_moe, "is_in_tc_piecewise_cuda_graph", return_value=False),
            patch.object(qwen2_moe, "is_batch_invariant_mode_enabled", return_value=False),
            patch.object(qwen2_moe, "get_exec", return_value=exec_cfg),
            patch.object(torch.cuda, "current_stream", return_value=cur_stream),
            patch.object(torch.cuda, "stream", return_value=_FakeStreamCtx()),
            patch.object(tiny_gemm_mod, "tiny_gemm_bf16", side_effect=_fake_tiny_gemm),
        ):
            qwen2_moe.Qwen2MoeSparseMoeBlock.forward_normal_dual_stream(
                moe, fake_x, defer_finalize=True
            )

        self.assertEqual(
            trace,
            [
                ("alt_wait", True),
                ("tiny_gemm", True),
                ("cur_wait", True),
            ],
        )
        self.assertEqual(seen, [("deferred", None)])


if __name__ == "__main__":
    unittest.main()
