"""Fused Triton step kernel for DSpark RNNHead."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _fused_rnn_head_gates_kernel(
    sp_ptr,
    hp_ptr,
    st_ptr,
    new_st_ptr,
    lat_ptr,
    sp_s0,
    hp_s0,
    st_s0,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_STATE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < R

    sp_row = sp_ptr + row * sp_s0
    hp_row = hp_ptr + row * hp_s0
    gate_raw = (
        tl.load(sp_row + cols, mask=mask, other=0.0).to(tl.float32)
        + tl.load(hp_row + cols, mask=mask, other=0.0).to(tl.float32)
    )
    cand_raw = (
        tl.load(sp_row + R + cols, mask=mask, other=0.0).to(tl.float32)
        + tl.load(hp_row + R + cols, mask=mask, other=0.0).to(tl.float32)
    )
    out_raw = (
        tl.load(sp_row + 2 * R + cols, mask=mask, other=0.0).to(tl.float32)
        + tl.load(hp_row + 2 * R + cols, mask=mask, other=0.0).to(tl.float32)
    )

    gate = tl.sigmoid(gate_raw)
    cand = libdevice.tanh(cand_raw)
    if HAS_STATE:
        st = tl.load(st_ptr + row * st_s0 + cols, mask=mask, other=0.0).to(tl.float32)
        new_st = gate * st + (1.0 - gate) * cand
    else:
        new_st = (1.0 - gate) * cand
    latent = libdevice.tanh(out_raw)

    out_dtype = new_st_ptr.dtype.element_ty
    tl.store(new_st_ptr + row * R + cols, new_st.to(out_dtype), mask=mask)
    tl.store(lat_ptr + row * R + cols, latent.to(out_dtype), mask=mask)


def fused_rnn_head_gates(
    sp_proj: torch.Tensor,
    h_proj: torch.Tensor,
    state: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute (new_state, tanh(output_raw)) from sp_proj + h_proj in one launch."""
    rows, width = sp_proj.shape
    rank = width // 3
    assert width == 3 * rank and h_proj.shape == sp_proj.shape
    assert sp_proj.stride(-1) == 1 and h_proj.stride(-1) == 1
    has_state = state is not None
    if has_state:
        assert state.shape == (rows, rank) and state.stride(-1) == 1
    new_state = torch.empty((rows, rank), dtype=sp_proj.dtype, device=sp_proj.device)
    latent = torch.empty((rows, rank), dtype=sp_proj.dtype, device=sp_proj.device)
    if rows == 0:
        return new_state, latent
    block = triton.next_power_of_2(rank)
    _fused_rnn_head_gates_kernel[(rows,)](
        sp_proj,
        h_proj,
        state if has_state else sp_proj,
        new_state,
        latent,
        sp_proj.stride(0),
        h_proj.stride(0),
        state.stride(0) if has_state else 0,
        R=rank,
        BLOCK=block,
        HAS_STATE=has_state,
        num_warps=2 if block >= 512 else 1,
    )
    return new_state, latent
