from typing import Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _gdn_gating_values(
    A_log, a, b, dt_bias, beta: tl.constexpr, threshold: tl.constexpr
):
    x = a.to(tl.float32) + dt_bias.to(tl.float32)
    softplus_x = tl.where(
        beta * x <= threshold, (1 / beta) * tl.log(1 + tl.exp(beta * x)), x
    )
    return -tl.exp(A_log.to(tl.float32)) * softplus_x, tl.sigmoid(b.to(tl.float32))


# g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
# beta_output = b.sigmoid()
@triton.jit
def fused_gdn_gating_kernel(
    g,
    beta_output,
    A_log,
    a,
    b,
    dt_bias,
    batch,
    seq_len,
    stride_a_m,
    stride_a_h,
    stride_b_m,
    stride_b_h,
    NUM_HEADS: tl.constexpr,
    beta: tl.constexpr,
    threshold: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLK_HEADS: tl.constexpr,
    EXP_G: tl.constexpr = False,
):
    i_b, i_s, i_d = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row_off = (i_b * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    head_off = i_d * BLK_HEADS + tl.arange(0, BLK_HEADS)
    row_mask = row_off < batch
    head_mask = head_off < NUM_HEADS
    mask = row_mask[:, None] & head_mask[None, :]
    blk_A_log = tl.load(A_log + head_off, mask=head_mask, other=0.0)[None, :]
    blk_bias = tl.load(dt_bias + head_off, mask=head_mask, other=0.0)[None, :]
    blk_a = tl.load(
        a + row_off[:, None] * stride_a_m + head_off[None, :] * stride_a_h,
        mask=mask,
        other=0.0,
    )
    blk_b = tl.load(
        b + row_off[:, None] * stride_b_m + head_off[None, :] * stride_b_h,
        mask=mask,
        other=0.0,
    )
    blk_g, blk_beta_output = _gdn_gating_values(
        blk_A_log, blk_a, blk_b, blk_bias, beta, threshold
    )
    if EXP_G:
        blk_g = tl.exp(blk_g)
    out_off = row_off[:, None] * (seq_len * NUM_HEADS) + i_s * NUM_HEADS + head_off[None, :]
    tl.store(g + out_off, blk_g.to(g.dtype.element_ty), mask=mask)
    tl.store(
        beta_output + out_off,
        blk_beta_output.to(beta_output.dtype.element_ty),
        mask=mask,
    )


def fused_gdn_gating(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    beta: float = 1.0,
    threshold: float = 20.0,
    exp_g: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    batch, num_heads = a.shape
    seq_len = 1
    if batch <= 256:
        block_m = 1
        blk_heads = min(triton.next_power_of_2(num_heads), 16 if batch <= 64 else 32)
        num_warps = 1
    elif batch <= 1024:
        block_m = 4
        blk_heads = min(triton.next_power_of_2(num_heads), 64)
        num_warps = 2
    else:
        block_m = 32
        blk_heads = min(triton.next_power_of_2(num_heads), 64)
        num_warps = 4
    grid = (triton.cdiv(batch, block_m), seq_len, triton.cdiv(num_heads, blk_heads))
    g = torch.empty(1, batch, num_heads, dtype=torch.float32, device=a.device)
    beta_output = torch.empty(1, batch, num_heads, dtype=torch.float32, device=b.device)
    fused_gdn_gating_kernel[grid](
        g,
        beta_output,
        A_log,
        a,
        b,
        dt_bias,
        batch,
        seq_len,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        num_heads,
        beta,
        threshold,
        BLOCK_M=block_m,
        BLK_HEADS=blk_heads,
        EXP_G=exp_g,
        num_warps=num_warps,
        num_stages=1,
    )
    return g, beta_output
