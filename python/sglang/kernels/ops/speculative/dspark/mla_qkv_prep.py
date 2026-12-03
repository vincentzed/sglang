"""Strided RMSNorm for the latent slice of an MLA DSpark kv_a projection."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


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
