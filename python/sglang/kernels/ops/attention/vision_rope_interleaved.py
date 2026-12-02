"""Fused in-place Triton interleaved (GPT-J) 2D RoPE kernel for vision encoders."""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _interleaved_rope_qk_inplace_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    q_s0,
    q_s1,
    k_s0,
    k_s1,
    cos_s0,
    sin_s0,
    H_Q: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_HALF: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, BLOCK_HALF)
    mask = offs < HALF

    cos = tl.load(cos_ptr + t * cos_s0 + offs, mask=mask, other=0.0).to(tl.float32)
    sin = tl.load(sin_ptr + t * sin_s0 + offs, mask=mask, other=0.0).to(tl.float32)

    even_offs = offs * 2
    odd_offs = even_offs + 1
    # A dtype cannot leave a runtime branch, so q and k share one dtype (checked by the wrapper).
    out_dtype = q_ptr.dtype.element_ty
    if head_idx < H_Q:
        base = q_ptr + t * q_s0 + head_idx * q_s1
    else:
        base = k_ptr + t * k_s0 + (head_idx - H_Q) * k_s1

    x0 = tl.load(base + even_offs, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(base + odd_offs, mask=mask, other=0.0).to(tl.float32)
    y0 = (x0 * cos - x1 * sin).to(out_dtype)
    y1 = (x1 * cos + x0 * sin).to(out_dtype)
    tl.store(base + even_offs, y0, mask=mask)
    tl.store(base + odd_offs, y1, mask=mask)


def apply_interleaved_rope_qk_inplace(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate q [T, H_q, D] and k [T, H_k, D] in place using interleaved cos/sin [T, D//2]."""
    num_tokens, h_q, head_dim = q.shape
    h_k = k.shape[1]
    half = head_dim // 2
    assert head_dim % 2 == 0 and cos.shape == (num_tokens, half)
    assert sin.shape == (num_tokens, half)
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and q.dtype == k.dtype
    assert cos.stride(-1) == 1 and sin.stride(-1) == 1
    if num_tokens == 0:
        return q, k
    block_half = triton.next_power_of_2(half)
    _interleaved_rope_qk_inplace_kernel[(num_tokens, h_q + h_k)](
        q,
        k,
        cos,
        sin,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        cos.stride(0),
        sin.stride(0),
        H_Q=h_q,
        HALF=half,
        BLOCK_HALF=block_half,
        num_warps=2 if block_half <= 64 else 4,
    )
    return q, k
