"""Fused LayerNorm + 1x128 UE8M0 FP8 block quantization for SM100 DeepGEMM."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _layernorm_fp8_quant_ue8m0_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    q_out_ptr,
    s_out_ptr,
    stride_x_m,
    stride_q_m,
    aligned_m,
    eps,
    K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    PACKED_GROUPS: tl.constexpr,
):
    row = tl.program_id(0)
    x_row_ptr = x_ptr + row * stride_x_m
    q_row_ptr = q_out_ptr + row * stride_q_m
    offs_g = tl.arange(0, 128)

    # Pass 1: mean and variance in FP32 over the full row.
    sum_x = tl.zeros((), dtype=tl.float32)
    sum_x2 = tl.zeros((), dtype=tl.float32)
    num_groups: tl.constexpr = K // 128
    for g in tl.static_range(0, num_groups):
        cols = g * 128 + offs_g
        vals = tl.load(x_row_ptr + cols).to(tl.float32)
        sum_x += tl.sum(vals, axis=0)
        sum_x2 += tl.sum(vals * vals, axis=0)

    mean = sum_x / K
    var = tl.maximum(sum_x2 / K - mean * mean, 0.0)
    rstd = tl.rsqrt(var + eps)

    # Pass 2: normalize, quantize each 128-wide group to E4M3 with UE8M0 scale,
    # and pack 4 consecutive group exponents per int32 in TMA column-major order.
    for p in tl.static_range(0, PACKED_GROUPS):
        packed = tl.zeros((), dtype=tl.int32)
        for sub in tl.static_range(0, 4):
            g = p * 4 + sub
            if g < num_groups:
                cols = g * 128 + offs_g
                vals = tl.load(x_row_ptr + cols).to(tl.float32)
                y = (vals - mean) * rstd
                if HAS_WEIGHT:
                    y = y * tl.load(w_ptr + cols).to(tl.float32)
                if HAS_BIAS:
                    y = y + tl.load(b_ptr + cols).to(tl.float32)

                amax = tl.maximum(tl.max(tl.abs(y), axis=0), 1e-4)
                sf = amax / 448.0
                sf_bits = sf.to(tl.int32, bitcast=True)
                exp_u8 = tl.minimum(
                    tl.maximum(((sf_bits + 0x7FFFFF) >> 23) & 0xFF, 1), 254
                )
                scale_f32 = (exp_u8 << 23).to(tl.float32, bitcast=True)
                q_vals = tl.clamp(y / scale_f32, -448.0, 448.0).to(tl.float8e4nv)
                tl.store(q_row_ptr + cols, q_vals)
                packed = packed | (exp_u8 << (sub * 8))
        tl.store(s_out_ptr + p * aligned_m + row, packed)


def fused_layernorm_fp8_quant_ue8m0(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute LayerNorm(x, weight, bias, eps) and quantize to 1x128 UE8M0 FP8.

    Returns ``(q_fp8 [M, K] float8_e4m3fn, packed_scales [M, ceil(K/512)] int32)``
    with TMA-aligned column-major scale stride ``(1, ceil_align(M, 4))`` for SM100
    DeepGEMM block-FP8 GEMM.
    """
    m, k = x.shape
    assert k % 128 == 0, f"K must be divisible by 128, got {k}"
    packed_groups = (k // 128 + 3) // 4
    aligned_m = ((m + 3) // 4) * 4

    q_out = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    s_buf = torch.empty((packed_groups, aligned_m), dtype=torch.int32, device=x.device)
    if m > 0:
        _layernorm_fp8_quant_ue8m0_kernel[(m,)](
            x,
            weight if weight is not None else x,
            bias if bias is not None else x,
            q_out,
            s_buf,
            x.stride(0),
            q_out.stride(0),
            aligned_m,
            eps,
            K=k,
            HAS_WEIGHT=weight is not None,
            HAS_BIAS=bias is not None,
            PACKED_GROUPS=packed_groups,
            num_warps=4,
        )
    return q_out, s_buf.transpose(-1, -2)[:m, :]
