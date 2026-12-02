"""Fused Triton Q/K/V RoPE and head-assembly kernels for MLA DSpark drafts."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _dspark_mla_qkv_prep_kernel(
    q_in_ptr,
    kv_in_ptr,
    k_pe_ptr,
    pos_ptr,
    cs_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    q_in_s0,
    q_in_s1,
    kv_in_s0,
    kv_in_s1,
    k_pe_s0,
    pos_s0,
    cs_s0,
    q_out_s0,
    q_out_s1,
    k_out_s0,
    k_out_s1,
    v_out_s0,
    v_out_s1,
    NOPE: tl.constexpr,
    ROPE: tl.constexpr,
    HALF: tl.constexpr,
    V_DIM: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    IS_NEOX: tl.constexpr,
    HAS_Q: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)

    pos = tl.load(pos_ptr + t * pos_s0).to(tl.int64)
    half_offs = tl.arange(0, HALF)
    cs_base = cs_ptr + pos * cs_s0
    cos = tl.load(cs_base + half_offs).to(tl.float32)
    sin = tl.load(cs_base + HALF + half_offs).to(tl.float32)

    nope_offs = tl.arange(0, NOPE)
    if IS_NEOX:
        idx0 = half_offs
        idx1 = HALF + half_offs
    else:
        idx0 = half_offs * 2
        idx1 = idx0 + 1

    # K: [k_nope | rope(k_pe)]
    kv_row = kv_in_ptr + t * kv_in_s0 + h * kv_in_s1
    k_out_row = k_out_ptr + t * k_out_s0 + h * k_out_s1
    k_nope = tl.load(kv_row + nope_offs)
    tl.store(k_out_row + nope_offs, k_nope)

    k_pe_row = k_pe_ptr + t * k_pe_s0
    kp0 = tl.load(k_pe_row + idx0).to(tl.float32)
    kp1 = tl.load(k_pe_row + idx1).to(tl.float32)
    k_out_dtype = k_out_ptr.dtype.element_ty
    tl.store(k_out_row + NOPE + idx0, (kp0 * cos - kp1 * sin).to(k_out_dtype))
    tl.store(k_out_row + NOPE + idx1, (kp1 * cos + kp0 * sin).to(k_out_dtype))

    # V: copy V_DIM and zero-pad [V_DIM : HEAD_DIM] when V_DIM < HEAD_DIM.
    v_offs = tl.arange(0, HEAD_DIM)
    v_out_row = v_out_ptr + t * v_out_s0 + h * v_out_s1
    v_val = tl.load(kv_row + NOPE + v_offs, mask=v_offs < V_DIM, other=0.0)
    tl.store(v_out_row + v_offs, v_val)

    if HAS_Q:
        q_row = q_in_ptr + t * q_in_s0 + h * q_in_s1
        q_out_row = q_out_ptr + t * q_out_s0 + h * q_out_s1
        q_nope = tl.load(q_row + nope_offs)
        tl.store(q_out_row + nope_offs, q_nope)

        qp0 = tl.load(q_row + NOPE + idx0).to(tl.float32)
        qp1 = tl.load(q_row + NOPE + idx1).to(tl.float32)
        q_out_dtype = q_out_ptr.dtype.element_ty
        tl.store(q_out_row + NOPE + idx0, (qp0 * cos - qp1 * sin).to(q_out_dtype))
        tl.store(q_out_row + NOPE + idx1, (qp1 * cos + qp0 * sin).to(q_out_dtype))


def fused_dspark_mla_qkv_prep(
    q_in: Optional[torch.Tensor],
    kv_in: torch.Tensor,
    k_pe_in: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    *,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    v_head_dim: int,
    is_neox_style: bool,
) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Fuse RoPE, k_pe head broadcast, Q/K concat, and V padding in one Triton launch.

    - ``q_in``: optional ``[T, H, NOPE + ROPE]`` (stride(-1) == 1)
    - ``kv_in``: ``[T, H, NOPE + V]`` (stride(-1) == 1)
    - ``k_pe_in``: ``[T, ROPE]`` (stride(-1) == 1)
    """
    num_tokens, num_heads, _ = kv_in.shape
    head_dim = qk_nope_head_dim + qk_rope_head_dim
    has_q = q_in is not None
    k_out = torch.empty(
        (num_tokens, num_heads, head_dim), dtype=kv_in.dtype, device=kv_in.device
    )
    v_out = torch.empty(
        (num_tokens, num_heads, head_dim), dtype=kv_in.dtype, device=kv_in.device
    )
    q_out = (
        torch.empty(
            (num_tokens, num_heads, head_dim), dtype=q_in.dtype, device=q_in.device
        )
        if has_q
        else None
    )
    if num_tokens == 0 or num_heads == 0:
        return q_out, k_out, v_out
    positions = positions.reshape(-1)
    _dspark_mla_qkv_prep_kernel[(num_tokens, num_heads)](
        q_in if has_q else kv_in,
        kv_in,
        k_pe_in,
        positions,
        cos_sin_cache,
        q_out if has_q else k_out,
        k_out,
        v_out,
        q_in.stride(0) if has_q else 0,
        q_in.stride(1) if has_q else 0,
        kv_in.stride(0),
        kv_in.stride(1),
        k_pe_in.stride(0),
        positions.stride(0),
        cos_sin_cache.stride(0),
        q_out.stride(0) if has_q else 0,
        q_out.stride(1) if has_q else 0,
        k_out.stride(0),
        k_out.stride(1),
        v_out.stride(0),
        v_out.stride(1),
        NOPE=qk_nope_head_dim,
        ROPE=qk_rope_head_dim,
        HALF=qk_rope_head_dim // 2,
        V_DIM=v_head_dim,
        HEAD_DIM=head_dim,
        IS_NEOX=is_neox_style,
        HAS_Q=has_q,
        num_warps=2 if head_dim <= 128 else 4,
    )
    return q_out, k_out, v_out


@triton.jit
def _strided_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    x_s0,
    out_s0,
    eps,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < DIM
    x = tl.load(x_ptr + t * x_s0 + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) * (1.0 / DIM)
    rstd = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = (x * rstd * w).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + t * out_s0 + cols, y, mask=mask)


def strided_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """RMSNorm on a 2D row-strided tensor without materializing a contiguous copy."""
    num_tokens, dim = x.shape
    out = torch.empty((num_tokens, dim), dtype=x.dtype, device=x.device)
    if num_tokens == 0:
        return out
    block = triton.next_power_of_2(dim)
    _strided_rmsnorm_kernel[(num_tokens,)](
        x,
        weight,
        out,
        x.stride(0),
        out.stride(0),
        float(eps),
        DIM=dim,
        BLOCK=block,
        num_warps=4 if block >= 512 else 2,
    )
    return out
