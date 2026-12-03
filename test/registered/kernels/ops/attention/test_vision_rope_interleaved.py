"""Correctness tests for Triton interleaved 2D vision RoPE (Pixtral)."""

import unittest

import torch

from sglang.kernels.ops.attention.vision_rope_interleaved import (
    apply_interleaved_rope_qk_inplace,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")

DEV = "cuda"
HEAD_DIM = 128
MAX_SIDE = 110
THETA = 10000.0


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


def _base_precompute_freqs_cis_2d(
    dim: int, height: int, width: int, theta: float
) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    h = torch.arange(height, device=freqs.device)
    w = torch.arange(width, device=freqs.device)
    freqs_h = torch.outer(h, freqs[::2]).float()
    freqs_w = torch.outer(w, freqs[1::2]).float()
    freqs_2d = torch.cat(
        [
            freqs_h[:, None, :].repeat(1, width, 1),
            freqs_w[None, :, :].repeat(height, 1, 1),
        ],
        dim=-1,
    )
    return torch.polar(torch.ones_like(freqs_2d), freqs_2d)


def _base_apply_rotary_emb_vit(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_b = freqs_cis.view(1, xq_.shape[1], 1, xq_.shape[-1])
    xq_out = torch.view_as_real(xq_ * freqs_b).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_b).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


def _meshgrid_positions(images: list[tuple[int, int]]) -> torch.Tensor:
    grids = [
        torch.stack(
            torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij"), dim=-1
        ).reshape(-1, 2)
        for h, w in images
    ]
    return torch.cat(grids, dim=0).to(DEV)


class TestVisionRoPEInterleaved(CustomTestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        torch.manual_seed(42)

    def test_interleaved_rope_qk_inplace_matches_polar_reference(self):
        freqs_cis = _base_precompute_freqs_cis_2d(
            HEAD_DIM, MAX_SIDE, MAX_SIDE, THETA
        ).to(DEV)
        images_by_case = [
            [(1, 1)],
            [(1, 7)],
            [(32, 64)],
            [(32, 64), (20, 30)],
            [(MAX_SIDE, MAX_SIDE)],
        ]
        for images in images_by_case:
            positions = _meshgrid_positions(images)
            tokens = positions.shape[0]
            fc = freqs_cis[positions[:, 0], positions[:, 1]]
            cos, sin = fc.real.contiguous(), fc.imag.contiguous()
            # 4 = TP4 rank shard of 16 Pixtral heads; 16 = replicated encoder.
            for heads in (4, 16):
                for strided in (False, True):
                    hd = heads * HEAD_DIM
                    if strided:
                        qkv = (
                            torch.randn(
                                tokens, 3 * hd, device=DEV, dtype=torch.bfloat16
                            )
                            * 2
                        )
                        q = qkv[:, :hd].view(tokens, heads, HEAD_DIM)
                        k = qkv[:, hd : 2 * hd].view(tokens, heads, HEAD_DIM)
                        v_before = qkv[:, 2 * hd :].clone()
                    else:
                        q = (
                            torch.randn(
                                tokens,
                                heads,
                                HEAD_DIM,
                                device=DEV,
                                dtype=torch.bfloat16,
                            )
                            * 2
                        )
                        k = (
                            torch.randn(
                                tokens,
                                heads,
                                HEAD_DIM,
                                device=DEV,
                                dtype=torch.bfloat16,
                            )
                            * 2
                        )
                    q_ref, k_ref = _base_apply_rotary_emb_vit(
                        q.unsqueeze(0), k.unsqueeze(0), fc
                    )
                    q_out, k_out = apply_interleaved_rope_qk_inplace(q, k, cos, sin)
                    self.assertEqual(q_out.data_ptr(), q.data_ptr())
                    self.assertEqual(k_out.data_ptr(), k.data_ptr())
                    _assert_max_ulp(q_out, q_ref.squeeze(0), max_ulp=1, atol=1e-6)
                    _assert_max_ulp(k_out, k_ref.squeeze(0), max_ulp=1, atol=1e-6)
                    if strided:
                        self.assertTrue(torch.equal(qkv[:, 2 * hd :], v_before))

    def test_interleaved_rope_qk_inplace_empty_fp16_and_gqa(self):
        # Empty tokens early return.
        q_empty = torch.empty(0, 4, HEAD_DIM, device=DEV, dtype=torch.bfloat16)
        k_empty = torch.empty(0, 4, HEAD_DIM, device=DEV, dtype=torch.bfloat16)
        cos_empty = torch.empty(0, HEAD_DIM // 2, device=DEV, dtype=torch.float32)
        sin_empty = torch.empty(0, HEAD_DIM // 2, device=DEV, dtype=torch.float32)
        q_out, k_out = apply_interleaved_rope_qk_inplace(
            q_empty, k_empty, cos_empty, sin_empty
        )
        self.assertEqual(q_out.shape, q_empty.shape)
        self.assertEqual(k_out.shape, k_empty.shape)

        # Unequal head counts (GQA) + fp16.
        freqs_cis = _base_precompute_freqs_cis_2d(HEAD_DIM, 16, 16, THETA).to(DEV)
        positions = _meshgrid_positions([(8, 12)])
        tokens = positions.shape[0]
        fc = freqs_cis[positions[:, 0], positions[:, 1]]
        cos, sin = fc.real.contiguous(), fc.imag.contiguous()
        q = torch.randn(tokens, 16, HEAD_DIM, device=DEV, dtype=torch.float16) * 2
        k = torch.randn(tokens, 4, HEAD_DIM, device=DEV, dtype=torch.float16) * 2
        q_ref, k_ref = _base_apply_rotary_emb_vit(q.unsqueeze(0), k.unsqueeze(0), fc)
        q_out, k_out = apply_interleaved_rope_qk_inplace(q, k, cos, sin)
        _assert_max_ulp(q_out, q_ref.squeeze(0), max_ulp=1, atol=1e-5)
        _assert_max_ulp(k_out, k_ref.squeeze(0), max_ulp=1, atol=1e-5)

    def test_precompute_cos_sin_2d_matches_polar_table(self):
        from sglang.srt.models.pixtral import precompute_cos_sin_2d

        cos_2d, sin_2d = precompute_cos_sin_2d(
            dim=HEAD_DIM, height=MAX_SIDE, width=MAX_SIDE, theta=THETA, device=DEV
        )
        base_table = _base_precompute_freqs_cis_2d(
            HEAD_DIM, MAX_SIDE, MAX_SIDE, THETA
        ).to(DEV)
        torch.testing.assert_close(cos_2d, base_table.real, atol=5e-5, rtol=0.0)
        torch.testing.assert_close(sin_2d, base_table.imag, atol=5e-5, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
