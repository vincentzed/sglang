"""DSpark MLA Q/K/V prep and strided RMSNorm Triton kernels against eager PyTorch.
The prep kernel needs power-of-two head dims; Mistral Large 4 (128 + 64) skips it."""

import unittest

import torch

from sglang.kernels.ops.speculative.dspark.mla_qkv_prep import (
    strided_rmsnorm,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")

DEV = "cuda"
HEADS = 16
KV_LORA_RANK = 512
MAX_POS = 32768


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


def _rope_cos_sin_cache(
    rope_dim: int, max_pos: int, base: float = 10000.0
) -> torch.Tensor:
    inv_freq = 1.0 / (
        base ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim)
    )
    freqs = torch.outer(torch.arange(max_pos, dtype=torch.float32), inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).to(DEV)


def _native_rope_inplace(
    x: torch.Tensor, cos_sin: torch.Tensor, positions: torch.Tensor, is_neox: bool
) -> None:
    cos, sin = cos_sin.index_select(0, positions).chunk(2, dim=-1)
    cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
    xf = x.float()
    if is_neox:
        x1, x2 = torch.chunk(xf, 2, dim=-1)
    else:
        x1, x2 = xf[..., ::2], xf[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    if is_neox:
        out = torch.cat((o1, o2), dim=-1)
    else:
        out = torch.stack((o1, o2), dim=-1).flatten(-2)
    x.copy_(out.to(x.dtype))


class TestDsparkMlaQkvPrep(CustomTestCase):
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
