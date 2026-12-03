"""Correctness tests for DSpark MLA Q/K/V prep and strided RMSNorm Triton kernels.

Note: fused_dspark_mla_qkv_prep requires power-of-two qk_nope_head_dim,
qk_rope_head_dim, and head_dim = qk_nope_head_dim + qk_rope_head_dim, so
Mistral Large 4's head_dim=192 (128 + 64) declines it at the call site.
"""

import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.speculative.dspark.mla_qkv_prep import (
    fused_dspark_mla_qkv_prep,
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
    special = int(
        (~finite & ~((of == rf) | (torch.isnan(of) & torch.isnan(rf)))).sum()
    )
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

    def test_fused_dspark_mla_qkv_prep_matches_reference(self):
        # Power-of-two (nope, rope, v_dim) geometries accepted by the call-site gate.
        for nope, rope, v_dim in ((64, 64, 128), (64, 64, 64), (128, 128, 128)):
            head_dim = nope + rope
            cos_sin = _rope_cos_sin_cache(rope, MAX_POS)
            q_size = HEADS * head_dim
            for is_neox in (False, True):
                for tokens in (0, 1, 4, 7, 28, 2048):
                    q_kv_a = torch.randn(
                        tokens,
                        q_size + KV_LORA_RANK + rope,
                        device=DEV,
                        dtype=torch.bfloat16,
                    )
                    q = q_kv_a[:, :q_size].view(tokens, HEADS, head_dim)
                    k_pe = q_kv_a[:, q_size + KV_LORA_RANK :]
                    kv = torch.randn(
                        tokens, HEADS, nope + v_dim, device=DEV, dtype=torch.bfloat16
                    )
                    positions = torch.randint(0, MAX_POS, (tokens,), device=DEV)

                    q_out, k_out, v_out = fused_dspark_mla_qkv_prep(
                        q,
                        kv,
                        k_pe,
                        positions,
                        cos_sin,
                        qk_nope_head_dim=nope,
                        qk_rope_head_dim=rope,
                        v_head_dim=v_dim,
                        is_neox_style=is_neox,
                    )

                    # Exact e0e103bf6a reference (dspark_mla.py project_kv / forward).
                    k_nope_r, v_r = kv.split([nope, v_dim], -1)
                    v_r = F.pad(v_r, (0, head_dim - v_dim))
                    k_pe_r = k_pe.unsqueeze(1).contiguous()
                    q_nope_r, q_pe_r = q.split([nope, rope], -1)
                    q_pe_r = q_pe_r.contiguous()
                    _native_rope_inplace(q_pe_r, cos_sin, positions, is_neox)
                    _native_rope_inplace(k_pe_r, cos_sin, positions, is_neox)
                    q_r = torch.cat([q_nope_r, q_pe_r], dim=-1)
                    k_r = torch.cat([k_nope_r, k_pe_r.expand(-1, HEADS, -1)], dim=-1)

                    _assert_max_ulp(q_out, q_r, max_ulp=1, atol=1e-6)
                    _assert_max_ulp(k_out, k_r, max_ulp=1, atol=1e-6)
                    self.assertTrue(torch.equal(v_out, v_r))

    def test_fused_dspark_mla_qkv_prep_context_kv_without_q(self):
        for nope, rope, v_dim in ((64, 64, 128), (64, 64, 64), (128, 128, 128)):
            head_dim = nope + rope
            cos_sin = _rope_cos_sin_cache(rope, MAX_POS)
            for is_neox in (False, True):
                for tokens in (0, 1, 7, 256):
                    latent_pe = torch.randn(
                        tokens, KV_LORA_RANK + rope, device=DEV, dtype=torch.bfloat16
                    )
                    k_pe = latent_pe[:, KV_LORA_RANK:]
                    kv = torch.randn(
                        tokens, HEADS, nope + v_dim, device=DEV, dtype=torch.bfloat16
                    )
                    positions = torch.randint(0, MAX_POS, (tokens,), device=DEV)

                    q_none, k_out, v_out = fused_dspark_mla_qkv_prep(
                        None,
                        kv,
                        k_pe,
                        positions,
                        cos_sin,
                        qk_nope_head_dim=nope,
                        qk_rope_head_dim=rope,
                        v_head_dim=v_dim,
                        is_neox_style=is_neox,
                    )
                    self.assertIsNone(q_none)

                    k_nope_r, v_r = kv.split([nope, v_dim], -1)
                    v_r = F.pad(v_r, (0, head_dim - v_dim))
                    k_pe_r = k_pe.unsqueeze(1).contiguous()
                    _native_rope_inplace(k_pe_r, cos_sin, positions, is_neox)
                    k_r = torch.cat([k_nope_r, k_pe_r.expand(-1, HEADS, -1)], dim=-1)

                    _assert_max_ulp(k_out, k_r, max_ulp=1, atol=1e-6)
                    self.assertTrue(torch.equal(v_out, v_r))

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
