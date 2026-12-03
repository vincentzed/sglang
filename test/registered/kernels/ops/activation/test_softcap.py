"""Correctness tests for in-place Triton logit softcapping (bf16 and fp32)."""

import unittest

import torch

from sglang.kernels.ops.activation.softcap import softcap_inplace_logits
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")

DEV = "cuda"
SOFTCAP = 30.0
VOCAB = 204800
SHARD = VOCAB // 4


def _ordered_bits(x: torch.Tensor) -> torch.Tensor:
    x = x.detach().contiguous()
    if x.dtype in (torch.bfloat16, torch.float16):
        bits = x.view(torch.int16).to(torch.int32)
        mag, neg = bits & 0x7FFF, bits < 0
    elif x.dtype == torch.float32:
        bits = x.view(torch.int32).to(torch.int64)
        mag, neg = bits & 0x7FFFFFFF, bits < 0
    else:
        raise TypeError(f"Unsupported dtype for ULP check: {x.dtype}")
    return torch.where(neg, -mag, mag)


def _assert_max_ulp(out: torch.Tensor, ref: torch.Tensor, max_ulp: int) -> None:
    assert out.shape == ref.shape and out.dtype == ref.dtype
    of, rf = out.detach().float(), ref.detach().float()
    finite = torch.isfinite(of) & torch.isfinite(rf)
    special = int(
        (~finite & ~((of == rf) | (torch.isnan(of) & torch.isnan(rf)))).sum()
    )
    assert special == 0, f"non-finite mismatches: {special}"
    if out.numel() == 0:
        return
    ulps = (_ordered_bits(out) - _ordered_bits(ref)).abs()[finite]
    worst = int(ulps.max()) if ulps.numel() else 0
    bad = int((ulps > max_ulp).sum())
    assert bad == 0, (
        f"exceeded {max_ulp} ULP: {bad}/{ulps.numel()} elements, worst={worst} ULP"
    )


class TestSoftcapInplaceLogits(CustomTestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        torch.manual_seed(42)

    def test_softcap_inplace_logits_bf16_and_fp32(self):
        shapes = ((1, SHARD), (7, SHARD), (2048, SHARD), (7, VOCAB), (512, VOCAB))
        for dtype in (torch.bfloat16, torch.float32):
            for rows, cols in shapes:
                x = (torch.randn(rows, cols, device=DEV) * 12).to(dtype)
                x_in = x.clone()
                out = softcap_inplace_logits(x_in, SOFTCAP)
                self.assertEqual(out.data_ptr(), x_in.data_ptr())
                if dtype == torch.bfloat16:
                    # Eager bf16 reference (rounds after /cap, tanh, and *cap).
                    eager_ref = torch.tanh(x / SOFTCAP) * SOFTCAP
                    _assert_max_ulp(out, eager_ref, max_ulp=2)
                    # Single-rounding fp32 reference.
                    fp32_ref = (torch.tanh(x.float() / SOFTCAP) * SOFTCAP).to(dtype)
                    _assert_max_ulp(out, fp32_ref, max_ulp=1)
                else:
                    ref = SOFTCAP * torch.tanh(x / SOFTCAP)
                    _assert_max_ulp(out, ref, max_ulp=2)

    def test_softcap_inplace_logits_strided_view(self):
        # Mirrors full_logits[..., :org_vocab_size] when vocab is padded.
        for dtype in (torch.bfloat16, torch.float32):
            big = (torch.randn(7, SHARD + 64, device=DEV) * 12).to(dtype)
            pad_before = big[:, SHARD:].clone()
            x = big[:, :SHARD]
            ref = (torch.tanh(x.float() / SOFTCAP) * SOFTCAP).to(dtype)
            out = softcap_inplace_logits(x, SOFTCAP)
            self.assertEqual(out.data_ptr(), x.data_ptr())
            _assert_max_ulp(out, ref, max_ulp=1 if dtype == torch.bfloat16 else 2)
            self.assertTrue(torch.equal(big[:, SHARD:], pad_before))


if __name__ == "__main__":
    unittest.main()
