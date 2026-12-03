"""CPU behavioral tests scoping ML4 MLP/MoE optimizations away from other DeepSeek models."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch import nn

import sglang.srt.layers.moe.moe_runner.flashinfer_trtllm as fi_trtllm_mod
import sglang.srt.models.deepseek_v2 as deepseek_v2_mod
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import Nvfp4RoutedInputPreQuant
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import (
    deepgemm_w8a8_block_fp8_linear_with_fallback,
)
from sglang.srt.layers.quantization.modelopt_quant import ModelOptNvFp4FusedMoEMethod
from sglang.srt.models.deepseek_v2 import DeepseekV2MLP, DeepseekV2MoE
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeFp8Weight:
    ndim = 2
    dtype = torch.float8_e4m3fn
    is_cuda = True

    def __init__(self, n: int, k: int) -> None:
        self.shape = (n, k)

    def is_contiguous(self) -> bool:
        return True

    def data_ptr(self) -> int:
        return 16


def _make_mlp(*, enable_fusion: bool, n: int = 64, k: int = 512):
    mlp = object.__new__(DeepseekV2MLP)
    nn.Module.__init__(mlp)
    mlp.is_replicated = False
    mlp.swiglu_limit = None
    mlp.allow_fused_down = False
    mlp.use_fused_clamp_act_mul = False
    mlp._fused_clamp_fp8_checked = False
    mlp._fused_clamp_use_fp8 = False
    mlp._can_fuse_silu_fp8_down = None if enable_fusion else False

    qm = object.__new__(Fp8LinearMethod)
    qm.block_quant = True
    qm.use_mxfp8 = False
    qm.use_marlin = False
    qm.block_fp8_as_mxfp8 = False
    qm.weight_block_size = [128, 128]
    qm.quant_config = SimpleNamespace(scale_fmt=None)
    qm.w8a8_block_fp8_linear = deepgemm_w8a8_block_fp8_linear_with_fallback

    gate_up = torch.randn(4, 2 * k, dtype=torch.bfloat16)
    mlp.gate_up_proj = lambda x: (gate_up, None)
    act_mock = MagicMock(return_value=torch.zeros(4, k, dtype=torch.bfloat16))
    mlp.act_fn = act_mock

    down_calls = []

    def _down_proj(inp, forward_batch=None):
        down_calls.append(inp)
        return torch.zeros(4, n, dtype=torch.bfloat16), None

    down = SimpleNamespace(
        quant_method=qm,
        input_is_parallel=True,
        weight=_FakeFp8Weight(n, k),
        bias=None,
    )
    mlp.down_proj = MagicMock(side_effect=_down_proj)
    mlp.down_proj.quant_method = down.quant_method
    mlp.down_proj.input_is_parallel = down.input_is_parallel
    mlp.down_proj.weight = down.weight
    mlp.down_proj.bias = down.bias
    return mlp, act_mock, down_calls


class TestMistralLarge4MoEScoping(CustomTestCase):
    def test_silu_fp8_down_fusion_scoped_to_ml4_and_enforces_kernel_bounds(self):
        x = torch.randn(4, 64, dtype=torch.bfloat16)
        fused_mock = MagicMock()
        scale_mock = MagicMock(return_value=torch.ones(4, 4, dtype=torch.float32))

        with (
            get_context().override_server_args(),
            patch.object(deepseek_v2_mod, "_is_cuda", True),
            patch.object(
                deepseek_v2_mod, "silu_and_mul_contig_post_quant", fused_mock
            ),
            patch.object(
                deepseek_v2_mod,
                "create_per_token_group_quant_fp8_output_scale",
                scale_mock,
            ),
            patch.object(
                deepseek_v2_mod.deep_gemm_wrapper, "DEEPGEMM_SCALE_UE8M0", True
            ),
        ):
            # Non-ML4 default (enable_fusion=False) stays on unfused act_fn -> down_proj.
            mlp_other, act_other, down_other = _make_mlp(enable_fusion=False, k=512)
            mlp_other.forward(x)
            fused_mock.assert_not_called()
            act_other.assert_called_once()
            self.assertIsInstance(down_other[0], torch.Tensor)

            # ML4 (enable_fusion=True) with valid k=512 takes fused silu+FP8 -> down_proj.
            mlp_ml4, act_ml4, down_ml4 = _make_mlp(enable_fusion=True, k=512)
            mlp_ml4.forward(x)
            fused_mock.assert_called_once()
            act_ml4.assert_not_called()
            self.assertIsInstance(down_ml4[0], tuple)

            # Kernel bounds: k > 8192 or UE8M0 k % 512 != 0 falls back to unfused.
            for bad_k in (8448, 256):
                with self.subTest(bad_k=bad_k):
                    fused_mock.reset_mock()
                    mlp_bad, act_bad, _ = _make_mlp(enable_fusion=True, k=bad_k)
                    mlp_bad.forward(x)
                    fused_mock.assert_not_called()
                    act_bad.assert_called_once()

    def test_routed_nvfp4_prequant_scoped_to_ml4(self):
        for is_ml4 in (False, True):
            with self.subTest(is_ml4=is_ml4):
                moe = object.__new__(DeepseekV2MoE)
                nn.Module.__init__(moe)
                moe._is_mistral_large_4 = is_ml4
                moe._enable_a2a_moe = False
                moe._fuse_shared_experts_inside_sbo = False
                moe._shared_expert_tp1 = False
                moe._deferred_finalize_max_tokens = 0
                moe.num_fused_shared_experts = 0
                moe.routed_scaling_factor = 1.0
                moe._maybe_quant_moe_input_once = lambda h: None
                moe.gate = lambda h, alloc: torch.zeros(h.shape[0], 2)
                moe.topk = lambda h, r: SimpleNamespace(
                    format=deepseek_v2_mod.TopKOutputFormat.STANDARD
                )
                moe._forward_shared_experts = lambda h, *args, **kwargs: h * 2.0

                alt_stream = SimpleNamespace(wait_stream=MagicMock())
                ready_event = object()
                routed_quant_stream = SimpleNamespace(
                    wait_stream=MagicMock(),
                    record_event=MagicMock(return_value=ready_event),
                )
                main_stream = SimpleNamespace(wait_stream=MagicMock())
                moe.alt_stream = alt_stream
                moe.routed_quant_stream = routed_quant_stream

                backend = SimpleNamespace(
                    is_flashinfer_mxfp4=lambda: False,
                    is_flashinfer_trtllm=lambda: True,
                )
                qm = object.__new__(ModelOptNvFp4FusedMoEMethod)
                qm._moe_runner_backend = backend
                qm.quant_config = SimpleNamespace(use_per_token_activation=False)

                experts = object.__new__(FusedMoE)
                nn.Module.__init__(experts)
                experts.quant_method = qm
                experts.trtllm_padded_hidden_size = None
                experts._mega_moe_nvfp4 = False
                experts.w13_input_scale_quant = torch.ones(1)
                experts.dispatcher = object.__new__(StandardDispatcher)
                experts.supports_deferred_finalize = False
                experts.supports_routed_deferred_finalize = False

                seen_pre_quant = []

                def _experts_forward(h, topk_out, pre_quant_input=None):
                    seen_pre_quant.append(pre_quant_input)
                    return h + 1.0

                experts.forward = _experts_forward
                moe.experts = experts

                cur_stream = [main_stream]
                quant_streams = []

                @contextlib.contextmanager
                def _fake_stream_ctx(s):
                    prev = cur_stream[0]
                    cur_stream[0] = s
                    try:
                        yield
                    finally:
                        cur_stream[0] = prev

                def _fake_quant_fp4(h, scale, *, enable_pdl=None):
                    quant_streams.append(cur_stream[0])
                    return (
                        torch.zeros(h.shape[0], h.shape[1] // 2, dtype=torch.uint8),
                        torch.ones(h.shape[0], 1, dtype=torch.uint8),
                    )

                with (
                    get_context().override_server_args(),
                    patch.object(deepseek_v2_mod, "_is_cuda", True),
                    patch.object(deepseek_v2_mod, "_is_hip", False),
                    patch.object(
                        deepseek_v2_mod, "get_moe_runner_backend", return_value=backend
                    ),
                    patch.object(
                        deepseek_v2_mod,
                        "should_use_flashinfer_cutlass_moe_fp4_allgather",
                        return_value=False,
                    ),
                    patch.object(
                        deepseek_v2_mod,
                        "is_in_tc_piecewise_cuda_graph",
                        return_value=False,
                    ),
                    patch.object(
                        fi_trtllm_mod, "quantize_hidden_states_fp4", _fake_quant_fp4
                    ),
                    patch.object(
                        torch.cuda, "current_stream", return_value=main_stream
                    ),
                    patch.object(
                        torch.cuda, "is_current_stream_capturing", return_value=True
                    ),
                    patch.object(torch.cuda, "stream", _fake_stream_ctx),
                ):
                    moe.forward_normal_dual_stream(
                        torch.ones(4, 8, dtype=torch.bfloat16), return_moe_output=True
                    )

                if is_ml4:
                    self.assertEqual(quant_streams, [routed_quant_stream])
                    routed_quant_stream.wait_stream.assert_called_once_with(main_stream)
                    self.assertIsInstance(seen_pre_quant[0], Nvfp4RoutedInputPreQuant)
                    self.assertIs(seen_pre_quant[0].ready, ready_event)
                else:
                    self.assertEqual(quant_streams, [])
                    routed_quant_stream.wait_stream.assert_not_called()
                    self.assertEqual(seen_pre_quant, [None])

    def test_eager_shared_expert_overlap_scoped_to_ml4(self):
        for is_ml4 in (False, True):
            with self.subTest(is_ml4=is_ml4):
                moe = object.__new__(DeepseekV2MoE)
                nn.Module.__init__(moe)
                moe._is_mistral_large_4 = is_ml4
                moe.shared_experts = None
                moe.num_fused_shared_experts = 0
                moe._fuse_shared_experts_inside_sbo = False
                moe.routed_scaling_factor = 1.0
                moe._shared_expert_tp1 = False
                moe._maybe_quant_moe_input_once = lambda h: None
                moe._gate_and_topk = lambda *args: object()

                alt_stream = SimpleNamespace(wait_stream=MagicMock())
                main_stream = SimpleNamespace(wait_stream=MagicMock())
                moe.alt_stream = alt_stream

                in_alt = [False]
                shared_ran_in_alt = []

                @contextlib.contextmanager
                def _fake_stream_ctx(s):
                    prev = in_alt[0]
                    in_alt[0] = s is alt_stream
                    try:
                        yield
                    finally:
                        in_alt[0] = prev

                def _forward_shared(h, *args, **kwargs):
                    shared_ran_in_alt.append(in_alt[0])
                    return h * 2.0

                moe._forward_shared_experts = _forward_shared
                experts = MagicMock(side_effect=lambda h, topk: h + 1.0)
                experts.moe_runner_config = SimpleNamespace(inplace=False)
                experts.quant_method = object()
                moe.experts = experts

                with (
                    patch.object(deepseek_v2_mod, "_is_cuda", True),
                    patch.object(deepseek_v2_mod, "_use_aiter_gfx95", False),
                    patch.object(
                        deepseek_v2_mod, "is_in_breakable_cuda_graph", return_value=False
                    ),
                    patch.object(
                        deepseek_v2_mod,
                        "is_in_tc_piecewise_cuda_graph",
                        return_value=False,
                    ),
                    patch.object(torch.compiler, "is_compiling", return_value=False),
                    patch.object(
                        torch.cuda, "current_stream", return_value=main_stream
                    ),
                    patch.object(
                        torch.cuda, "is_current_stream_capturing", return_value=True
                    ),
                    patch.object(torch.cuda, "stream", _fake_stream_ctx),
                ):
                    out = moe.forward_normal(
                        torch.ones(4, 8), return_moe_output=True
                    )

                self.assertEqual(shared_ran_in_alt, [is_ml4])
                self.assertEqual(alt_stream.wait_stream.called, is_ml4)
                self.assertEqual(main_stream.wait_stream.called, is_ml4)
                self.assertIsNotNone(out.shared)


if __name__ == "__main__":
    unittest.main()
