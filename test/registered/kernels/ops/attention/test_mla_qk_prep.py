"""Correctness tests for concat_and_cast_q_fp8_heads (including NoPE zero-rope)."""

import unittest

import torch

from sglang.kernels.ops.attention.mla_qk_prep import concat_and_cast_q_fp8_heads
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")

DEV = "cuda"
FP8 = torch.float8_e4m3fn


class TestMlaQkPrep(CustomTestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        if torch.version.hip is not None:
            self.skipTest("float8_e4m3fn concat_and_cast_q_fp8_heads requires CUDA")
        if torch.cuda.get_device_capability() < (8, 9):
            self.skipTest("FP8 requires SM89+")
        torch.manual_seed(42)

    def test_concat_and_cast_q_fp8_heads_zero_and_regular_rope(self):
        kv_lora, rope = 512, 64
        width = kv_lora + rope
        # (16, 16) = ML4 TP4; (64, 64) = replicated; (96, 128) = non-pow2 padded heads.
        for heads, out_heads in ((16, 16), (64, 64), (96, 128)):
            for tokens in (0, 1, 7, 2048):
                for zero_rope in (True, False):
                    # Mirror absorbed BMM output: [H, T, kv_lora].transpose(0, 1).
                    q_nope = (
                        (torch.randn(heads, tokens, kv_lora, device=DEV) * 4)
                        .to(torch.bfloat16)
                        .transpose(0, 1)
                    )
                    q_rope = (
                        torch.randn(
                            tokens, heads, rope, device=DEV, dtype=torch.bfloat16
                        )
                        * 2
                    )
                    sentinel = torch.full(
                        (tokens, out_heads, width), 0x11, device=DEV, dtype=torch.uint8
                    )
                    out = sentinel.clone().view(FP8)

                    res = concat_and_cast_q_fp8_heads(
                        out, q_nope, None if zero_rope else q_rope
                    )
                    if tokens > 0:
                        self.assertEqual(res.data_ptr(), out.data_ptr())

                    # Exact reference: torch.cat([q_nope, q_pe], -1).to(fp8) on [:H],
                    # leaving padded heads [H:out_heads] untouched at 0x11.
                    ref = sentinel.clone()
                    q_pe = torch.zeros_like(q_rope) if zero_rope else q_rope
                    ref[:, :heads, :kv_lora] = q_nope.to(FP8).view(torch.uint8)
                    ref[:, :heads, kv_lora:] = q_pe.to(FP8).view(torch.uint8)
                    self.assertTrue(torch.equal(res.view(torch.uint8), ref))

    def test_concat_and_cast_q_fp8_heads_zero_rope_dim(self):
        tokens, heads, out_heads, kv_lora = 7, 16, 32, 512
        q_nope = (
            (torch.randn(heads, tokens, kv_lora, device=DEV) * 4)
            .to(torch.bfloat16)
            .transpose(0, 1)
        )
        sentinel = torch.full(
            (tokens, out_heads, kv_lora), 0x22, device=DEV, dtype=torch.uint8
        )
        out = sentinel.clone().view(FP8)
        res = concat_and_cast_q_fp8_heads(out, q_nope, None)
        ref = sentinel.clone()
        ref[:, :heads, :] = q_nope.to(FP8).view(torch.uint8)
        self.assertTrue(torch.equal(res.view(torch.uint8), ref))


if __name__ == "__main__":
    unittest.main()
