from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _ssmax_scale_q_kernel(
    q_ptr,
    out_ptr,
    log1p_ptr,
    s_ptr,
    b_ptr,
    q_s0,
    q_s1,
    out_s0,
    out_s1,
    lp_s0,
    H,
    D: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h_start = tl.program_id(1) * BLOCK_H
    h = h_start + tl.arange(0, BLOCK_H)
    h_mask = h < H
    d = tl.arange(0, BLOCK_D)
    d_mask = d < D
    mask = h_mask[:, None] & d_mask[None, :]

    lp = tl.load(log1p_ptr + t * lp_s0).to(tl.float32)
    s_val = tl.load(s_ptr + h, mask=h_mask, other=0.0).to(tl.float32)
    b_val = tl.load(b_ptr + h, mask=h_mask, other=0.0).to(tl.float32)

    q_ptrs = q_ptr + t * q_s0 + h[:, None].to(tl.int64) * q_s1 + d[None, :]
    q_val = tl.load(q_ptrs, mask=mask)
    factor_q = (lp * s_val + b_val).to(q_val.dtype)[:, None]
    scaled = (q_val.to(tl.float32) * factor_q.to(tl.float32)).to(q_val.dtype)
    out_ptrs = out_ptr + t * out_s0 + h[:, None].to(tl.int64) * out_s1 + d[None, :]
    tl.store(out_ptrs, scaled, mask=mask)


def ssmax_scale_q(
    q: torch.Tensor,
    log1p_pos: torch.Tensor,
    s: torch.Tensor,
    b: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Scale q [T, H, D] by (log1p_pos[t] * s[h] + b[h]).to(q.dtype) in one launch."""
    num_tokens, num_heads, head_dim = q.shape
    assert q.stride(-1) == 1
    assert log1p_pos.dtype == torch.float32 and log1p_pos.shape == (num_tokens,)
    assert s.shape == (num_heads,) and s.is_contiguous()
    assert b.shape == (num_heads,) and b.is_contiguous()
    if num_tokens == 0 or num_heads == 0 or head_dim == 0:
        return q if inplace else q.clone()
    out = q if inplace else torch.empty_like(q)
    block_h = min(16, triton.next_power_of_2(num_heads))
    block_d = triton.next_power_of_2(head_dim)
    grid = (num_tokens, triton.cdiv(num_heads, block_h))
    _ssmax_scale_q_kernel[grid](
        q,
        out,
        log1p_pos,
        s,
        b,
        q.stride(0),
        q.stride(1),
        out.stride(0),
        out.stride(1),
        log1p_pos.stride(0),
        num_heads,
        D=head_dim,
        BLOCK_H=block_h,
        BLOCK_D=block_d,
        num_warps=4 if block_h * block_d >= 1024 else 2,
    )
    return out


@triton.jit
def _ssmax_scale_head_gates_kernel(
    w_ptr,
    out_ptr,
    log1p_ptr,
    s_ptr,
    b_ptr,
    w_s0,
    out_s0,
    lp_s0,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    lp = tl.load(log1p_ptr + t * lp_s0).to(tl.float32)
    h = tl.arange(0, BLOCK_H)
    mask = h < H
    s_val = tl.load(s_ptr + h, mask=mask, other=0.0).to(tl.float32)
    b_val = tl.load(b_ptr + h, mask=mask, other=0.0).to(tl.float32)
    w_val = tl.load(w_ptr + t * w_s0 + h, mask=mask, other=0.0)
    scaled = (w_val.to(tl.float32) * (lp * s_val + b_val)).to(w_val.dtype)
    tl.store(out_ptr + t * out_s0 + h, scaled, mask=mask)


def ssmax_scale_head_gates(
    weights: torch.Tensor,
    log1p_pos: torch.Tensor,
    s: torch.Tensor,
    b: torch.Tensor,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Scale indexer head gates [T, H] by (log1p_pos[t] * s[h] + b[h]) in one launch."""
    num_tokens, num_heads = weights.shape
    assert weights.stride(-1) == 1
    assert log1p_pos.dtype == torch.float32 and log1p_pos.shape == (num_tokens,)
    assert s.shape == (num_heads,) and s.is_contiguous()
    assert b.shape == (num_heads,) and b.is_contiguous()
    if num_tokens == 0 or num_heads == 0:
        return weights if inplace else weights.clone()
    out = weights if inplace else torch.empty_like(weights)
    _ssmax_scale_head_gates_kernel[(num_tokens,)](
        weights,
        out,
        log1p_pos,
        s,
        b,
        weights.stride(0),
        out.stride(0),
        log1p_pos.stride(0),
        H=num_heads,
        BLOCK_H=triton.next_power_of_2(num_heads),
        num_warps=1 if num_heads <= 64 else 2,
    )
    return out
