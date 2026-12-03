"""Strided RMSNorm Triton kernel parity against eager fp32 PyTorch."""

import unittest

import torch

from sglang.kernels.ops.layernorm.strided_rmsnorm import strided_rmsnorm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")

DEV = "cuda"
HEADS = 16
KV_LORA_RANK = 512


def _ordered_bits(x: torch.Tensor) -> torch.Tensor:
    x = x.detach().contiguous()
    bits = x.view(torch.int16).to(torch.int32)
    mag, neg = bits & 0x7FFF, bits < 0
    return torch.where(neg, -mag, mag)


def _assert_max_ulp(
    out: torch.Tensor, ref: torch.Tensor, max_ulp: int, atol: float = 0.0
) -> None:
    assert out.shape == ref.shape and out.dtype == ref.dtype
    of, rf = out.detach().float(), ref.detach().float()
    finite = torch.isfinite(of) & torch.isfinite(rf)
    special = int((~finite & ~((of == rf) | (torch.isnan(of) & torch.isnan(rf)))).sum())
    assert special == 0, f"non-finite mismatches: {special}"
    if out.numel() == 0:
        return
    ulps = (_ordered_bits(out) - _ordered_bits(ref)).abs()[finite]
    absd = (of - rf).abs()[finite]
    bad = int(((ulps > max_ulp) & (absd > atol)).sum())
    worst = int(ulps.max()) if ulps.numel() else 0
    assert bad == 0, (
        f"exceeded {max_ulp} ULP (atol={atol}): {bad}/{ulps.numel()} elements, "
        f"worst={worst} ULP, max_abs={float(absd.max()):.3e}"
    )


class TestStridedRMSNorm(CustomTestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        torch.manual_seed(42)

    def test_strided_rmsnorm_matches_reference(self):
        rope_dim = 64
        q_size = HEADS * (128 + rope_dim)
        eps = 1e-6
        # Mirrors ML4 DSpark strided latent slices: latent_pe[:, :512] and q_kv_a[:, q_size:q_size+512].
        for row_width, offset in (
            (KV_LORA_RANK + rope_dim, 0),
            (q_size + KV_LORA_RANK + rope_dim, q_size),
        ):
            for tokens in (0, 1, 7, 2048):
                buf = (
                    torch.randn(tokens, row_width, device=DEV, dtype=torch.bfloat16) * 2
                )
                latent = buf[:, offset : offset + KV_LORA_RANK]
                weight = (1 + 0.1 * torch.randn(KV_LORA_RANK, device=DEV)).to(
                    torch.bfloat16
                )

                out = strided_rmsnorm(latent, weight, eps)
                xf = latent.contiguous().float()
                ref = (
                    xf
                    * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
                    * weight.float()
                ).to(torch.bfloat16)
                _assert_max_ulp(out, ref, max_ulp=1)


if __name__ == "__main__":
    unittest.main()
