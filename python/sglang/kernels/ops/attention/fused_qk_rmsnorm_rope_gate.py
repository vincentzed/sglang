"""Fused Q/K GemmaRMSNorm + NeoX RoPE + gate deinterleave (Triton).

Single kernel launch fusing per-head GemmaRMSNorm, partial NeoX RoPE over 1-D or
mrope positions, and gate deinterleave for Qwen3.5's interleaved Q+Gate layout.

2D grid (T, num_q_heads + num_kv_heads) — each program handles one
(token, head) pair. Q programs also copy the gate slice.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.quantization.fp4_compressed_kv import fp4_quant_blocks
from sglang.kernels.ops.quantization.fp4_fake_quant import (
    FP4_AMAX_FLOOR as _FP4_AMAX_FLOOR,
)
from sglang.srt.environ import envs

FP4_AMAX_FLOOR = tl.constexpr(_FP4_AMAX_FLOOR)

QK_NORM_ROWS_BLOCK_T = 16
_qk_norm_rows = envs.SGLANG_OPT_NORM_ROW_TILES.get()


def fused_kv_fp4_supported(head_dim: int, rotary_dim: int) -> bool:
    """Return True if K/V compressed-KV block-16 FP4 round-trip can fuse directly."""
    half_rotary = rotary_dim // 2
    return (
        head_dim > 0
        and head_dim % 16 == 0
        and head_dim == triton.next_power_of_2(head_dim)
        and half_rotary > 0
        and half_rotary % 16 == 0
        and half_rotary == triton.next_power_of_2(half_rotary)
    )


@triton.jit
def _fused_qk_rmsnorm_rope_gate_body(
    q_gate_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    gate_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    mrope_axis_map_ptr,
    token,
    head,
    stride_qg_t,
    stride_k_t,
    stride_qo_t,
    stride_ko_t,
    stride_gate_t,
    stride_cos_t,
    stride_pos_axis,
    NUM_Q_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HALF_ROTARY: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROT_HALF_BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    FP16: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HAS_GATE: tl.constexpr,
    MROPE: tl.constexpr,
    WEIGHT_SHIFT: tl.constexpr,
    EXPLICIT_ROPE_FMA: tl.constexpr,
    APPLY_KV_FP4_FAKE_QUANT: tl.constexpr,
):
    is_k = head >= NUM_Q_HEADS
    local_head = tl.where(is_k, head - NUM_Q_HEADS, head)
    out_dtype = tl.float16 if FP16 else tl.bfloat16

    if is_k:
        in_base = k_ptr + token * stride_k_t + local_head * HEAD_DIM
        w_ptr = k_weight_ptr
        out_base = k_out_ptr + token * stride_ko_t + local_head * HEAD_DIM
    else:
        if HAS_GATE:
            in_base = q_gate_ptr + token * stride_qg_t + local_head * 2 * HEAD_DIM
        else:
            in_base = q_gate_ptr + token * stride_qg_t + local_head * HEAD_DIM
        w_ptr = q_weight_ptr
        out_base = q_out_ptr + token * stride_qo_t + local_head * HEAD_DIM

    # Full load -> RMSNorm variance
    head_offs = tl.arange(0, HEAD_BLOCK)
    head_mask = head_offs < HEAD_DIM
    x = tl.load(in_base + head_offs, mask=head_mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + head_offs, mask=head_mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / HEAD_DIM
    inv_rms = tl.rsqrt(var + EPS)
    x_norm = (x * inv_rms * (w + WEIGHT_SHIFT)).to(out_dtype).to(tl.float32)

    # Pass-through tail [rotary_dim, head_dim)
    if HAS_PASS:
        pass_mask = head_mask & (head_offs >= ROTARY_DIM)
        if APPLY_KV_FP4_FAKE_QUANT:
            if is_k:
                qx, sx = fp4_quant_blocks(x_norm, HEAD_DIM, 16, FP4_AMAX_FLOOR, True)
                x_pass = tl.reshape(qx * sx[:, None], (HEAD_DIM,)).to(out_dtype)
            else:
                x_pass = x_norm.to(out_dtype)
            tl.store(out_base + head_offs, x_pass, mask=pass_mask)
        else:
            tl.store(out_base + head_offs, x_norm, mask=pass_mask)

    # Reload rotary portion from L1 -> re-norm -> RoPE
    rot_offs = tl.arange(0, ROT_HALF_BLOCK)
    rot_mask = rot_offs < HALF_ROTARY
    xr1 = tl.load(in_base + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
    xr2 = tl.load(in_base + HALF_ROTARY + rot_offs, mask=rot_mask, other=0.0).to(
        tl.float32
    )
    wr1 = tl.load(w_ptr + rot_offs, mask=rot_mask, other=0.0).to(tl.float32)
    wr2 = tl.load(w_ptr + HALF_ROTARY + rot_offs, mask=rot_mask, other=0.0).to(
        tl.float32
    )
    xr1 = (xr1 * inv_rms * (wr1 + WEIGHT_SHIFT)).to(out_dtype).to(tl.float32)
    xr2 = (xr2 * inv_rms * (wr2 + WEIGHT_SHIFT)).to(out_dtype).to(tl.float32)

    if MROPE:
        axis = tl.load(mrope_axis_map_ptr + rot_offs, mask=rot_mask, other=0)
        pos = tl.load(
            positions_ptr + axis * stride_pos_axis + token, mask=rot_mask, other=0
        )
    else:
        pos = tl.load(positions_ptr + token)
    cache_off = pos.to(tl.int64) * stride_cos_t
    cos = tl.load(
        cos_sin_cache_ptr + cache_off + rot_offs, mask=rot_mask, other=0.0
    ).to(tl.float32)
    sin = tl.load(
        cos_sin_cache_ptr + cache_off + HALF_ROTARY + rot_offs, mask=rot_mask, other=0.0
    ).to(tl.float32)
    if EXPLICIT_ROPE_FMA:
        first = tl.fma(xr1, cos, -libdevice.mul_rn(xr2, sin))
        second = tl.fma(xr2, cos, libdevice.mul_rn(xr1, sin))
    else:
        first = xr1 * cos - xr2 * sin
        second = xr2 * cos + xr1 * sin

    if APPLY_KV_FP4_FAKE_QUANT:
        if is_k:
            first_f32 = first.to(out_dtype).to(tl.float32)
            second_f32 = second.to(out_dtype).to(tl.float32)
            qf, sf = fp4_quant_blocks(first_f32, HALF_ROTARY, 16, FP4_AMAX_FLOOR, True)
            qs, ss = fp4_quant_blocks(
                second_f32, HALF_ROTARY, 16, FP4_AMAX_FLOOR, True
            )
            first_out = tl.reshape(qf * sf[:, None], (HALF_ROTARY,)).to(out_dtype)
            second_out = tl.reshape(qs * ss[:, None], (HALF_ROTARY,)).to(out_dtype)
            tl.store(out_base + rot_offs, first_out, mask=rot_mask)
            tl.store(out_base + HALF_ROTARY + rot_offs, second_out, mask=rot_mask)
        else:
            tl.store(out_base + rot_offs, first, mask=rot_mask)
            tl.store(out_base + HALF_ROTARY + rot_offs, second, mask=rot_mask)
    else:
        tl.store(out_base + rot_offs, first, mask=rot_mask)
        tl.store(out_base + HALF_ROTARY + rot_offs, second, mask=rot_mask)

    # Gate copy (Q heads only)
    if HAS_GATE and not is_k:
        gate_in = in_base + HEAD_DIM
        gate_out = gate_out_ptr + token * stride_gate_t + local_head * HEAD_DIM
        g = tl.load(gate_in + head_offs, mask=head_mask, other=0.0)
        tl.store(gate_out + head_offs, g, mask=head_mask)


@triton.jit
def _fused_qk_rmsnorm_rope_gate_kernel(
    q_gate_ptr,
    k_ptr,
    v_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    gate_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    mrope_axis_map_ptr,
    stride_qg_t,
    stride_k_t,
    stride_v_t,
    stride_qo_t,
    stride_ko_t,
    stride_vo_t,
    stride_gate_t,
    stride_cos_t,
    stride_pos_axis,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HALF_ROTARY: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROT_HALF_BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    FP16: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HAS_GATE: tl.constexpr,
    MROPE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
    WEIGHT_SHIFT: tl.constexpr = 1.0,
    EXPLICIT_ROPE_FMA: tl.constexpr = False,
    APPLY_KV_FP4_FAKE_QUANT: tl.constexpr = False,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    token = tl.program_id(0)
    head = tl.program_id(1)
    if APPLY_KV_FP4_FAKE_QUANT:
        if head >= NUM_Q_HEADS + NUM_KV_HEADS:
            v_head = head - NUM_Q_HEADS - NUM_KV_HEADS
            out_dtype = tl.float16 if FP16 else tl.bfloat16
            head_offs = tl.arange(0, HEAD_BLOCK)
            head_mask = head_offs < HEAD_DIM
            v = tl.load(
                v_ptr + token * stride_v_t + v_head * HEAD_DIM + head_offs,
                mask=head_mask,
                other=0.0,
            ).to(tl.float32)
            qv, sv = fp4_quant_blocks(v, HEAD_DIM, 16, FP4_AMAX_FLOOR, True)
            v_fq = tl.reshape(qv * sv[:, None], (HEAD_DIM,)).to(out_dtype)
            tl.store(
                v_out_ptr + token * stride_vo_t + v_head * HEAD_DIM + head_offs,
                v_fq,
                mask=head_mask,
            )
        else:
            _fused_qk_rmsnorm_rope_gate_body(
                q_gate_ptr,
                k_ptr,
                q_out_ptr,
                k_out_ptr,
                gate_out_ptr,
                q_weight_ptr,
                k_weight_ptr,
                cos_sin_cache_ptr,
                positions_ptr,
                mrope_axis_map_ptr,
                token,
                head,
                stride_qg_t,
                stride_k_t,
                stride_qo_t,
                stride_ko_t,
                stride_gate_t,
                stride_cos_t,
                stride_pos_axis,
                NUM_Q_HEADS=NUM_Q_HEADS,
                HEAD_DIM=HEAD_DIM,
                ROTARY_DIM=ROTARY_DIM,
                HALF_ROTARY=HALF_ROTARY,
                HEAD_BLOCK=HEAD_BLOCK,
                ROT_HALF_BLOCK=ROT_HALF_BLOCK,
                EPS=EPS,
                FP16=FP16,
                HAS_PASS=HAS_PASS,
                HAS_GATE=HAS_GATE,
                MROPE=MROPE,
                WEIGHT_SHIFT=WEIGHT_SHIFT,
                EXPLICIT_ROPE_FMA=EXPLICIT_ROPE_FMA,
                APPLY_KV_FP4_FAKE_QUANT=True,
            )
    else:
        _fused_qk_rmsnorm_rope_gate_body(
            q_gate_ptr,
            k_ptr,
            q_out_ptr,
            k_out_ptr,
            gate_out_ptr,
            q_weight_ptr,
            k_weight_ptr,
            cos_sin_cache_ptr,
            positions_ptr,
            mrope_axis_map_ptr,
            token,
            head,
            stride_qg_t,
            stride_k_t,
            stride_qo_t,
            stride_ko_t,
            stride_gate_t,
            stride_cos_t,
            stride_pos_axis,
            NUM_Q_HEADS=NUM_Q_HEADS,
            HEAD_DIM=HEAD_DIM,
            ROTARY_DIM=ROTARY_DIM,
            HALF_ROTARY=HALF_ROTARY,
            HEAD_BLOCK=HEAD_BLOCK,
            ROT_HALF_BLOCK=ROT_HALF_BLOCK,
            EPS=EPS,
            FP16=FP16,
            HAS_PASS=HAS_PASS,
            HAS_GATE=HAS_GATE,
            MROPE=MROPE,
            WEIGHT_SHIFT=WEIGHT_SHIFT,
            EXPLICIT_ROPE_FMA=EXPLICIT_ROPE_FMA,
            APPLY_KV_FP4_FAKE_QUANT=False,
        )

    # PDL: signal dependent kernels (attention/allreduce) can start early.
    # Only available on NVIDIA Hopper+ (sm_90+); guarded for AMD/other backends.
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _fused_qk_rmsnorm_rope_gate_rows_body(
    q_gate_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    gate_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    mrope_axis_map_ptr,
    tokens,
    token_ok,
    head,
    stride_qg_t,
    stride_k_t,
    stride_qo_t,
    stride_ko_t,
    stride_gate_t,
    stride_cos_t,
    stride_pos_axis,
    NUM_Q_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HALF_ROTARY: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROT_HALF_BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    FP16: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HAS_GATE: tl.constexpr,
    MROPE: tl.constexpr,
    BLOCK_T: tl.constexpr,
    APPLY_KV_FP4_FAKE_QUANT: tl.constexpr,
):
    is_k = head >= NUM_Q_HEADS
    out_dtype = tl.float16 if FP16 else tl.bfloat16
    if is_k:
        in_base = k_ptr + tokens * stride_k_t + (head - NUM_Q_HEADS) * HEAD_DIM
        w_ptr = k_weight_ptr
        out_base = k_out_ptr + tokens * stride_ko_t + (head - NUM_Q_HEADS) * HEAD_DIM
    else:
        if HAS_GATE:
            in_base = q_gate_ptr + tokens * stride_qg_t + head * 2 * HEAD_DIM
        else:
            in_base = q_gate_ptr + tokens * stride_qg_t + head * HEAD_DIM
        w_ptr = q_weight_ptr
        out_base = q_out_ptr + tokens * stride_qo_t + head * HEAD_DIM

    cols = tl.arange(0, HEAD_BLOCK)
    col_ok = cols < HEAD_DIM
    mask = token_ok[:, None] & col_ok[None, :]
    x = tl.load(in_base[:, None] + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=col_ok, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=1) / HEAD_DIM + EPS)
    if HAS_PASS:
        x_norm = (x * inv_rms[:, None] * (w[None, :] + 1.0)).to(out_dtype)
        if APPLY_KV_FP4_FAKE_QUANT:
            if is_k:
                qx, sx = fp4_quant_blocks(
                    tl.reshape(x_norm.to(tl.float32), (BLOCK_T * HEAD_DIM,)),
                    BLOCK_T * HEAD_DIM,
                    16,
                    FP4_AMAX_FLOOR,
                    True,
                )
                x_pass = tl.reshape(qx * sx[:, None], (BLOCK_T, HEAD_DIM)).to(
                    out_dtype
                )
            else:
                x_pass = x_norm
            tl.store(
                out_base[:, None] + cols[None, :],
                x_pass,
                mask=mask & (cols >= ROTARY_DIM)[None, :],
            )
        else:
            tl.store(
                out_base[:, None] + cols[None, :],
                x_norm,
                mask=mask & (cols >= ROTARY_DIM)[None, :],
            )

    rot = tl.arange(0, ROT_HALF_BLOCK)
    rot_ok = rot < HALF_ROTARY
    rmask = token_ok[:, None] & rot_ok[None, :]
    xr1 = tl.load(in_base[:, None] + rot[None, :], mask=rmask, other=0.0).to(tl.float32)
    xr2 = tl.load(
        in_base[:, None] + HALF_ROTARY + rot[None, :], mask=rmask, other=0.0
    ).to(tl.float32)
    wr1 = tl.load(w_ptr + rot, mask=rot_ok, other=0.0).to(tl.float32)
    wr2 = tl.load(w_ptr + HALF_ROTARY + rot, mask=rot_ok, other=0.0).to(tl.float32)
    xr1 = (xr1 * inv_rms[:, None] * (wr1[None, :] + 1.0)).to(out_dtype).to(tl.float32)
    xr2 = (xr2 * inv_rms[:, None] * (wr2[None, :] + 1.0)).to(out_dtype).to(tl.float32)
    if MROPE:
        axis = tl.load(mrope_axis_map_ptr + rot, mask=rot_ok, other=0)
        pos = tl.load(
            positions_ptr + axis[None, :] * stride_pos_axis + tokens[:, None],
            mask=rmask,
            other=0,
        )
    else:
        pos = tl.load(positions_ptr + tokens, mask=token_ok, other=0)[:, None]
    cache_off = pos.to(tl.int64) * stride_cos_t
    cos = tl.load(
        cos_sin_cache_ptr + cache_off + rot[None, :], mask=rmask, other=0.0
    ).to(tl.float32)
    sin = tl.load(
        cos_sin_cache_ptr + cache_off + HALF_ROTARY + rot[None, :],
        mask=rmask,
        other=0.0,
    ).to(tl.float32)
    first = xr1 * cos - xr2 * sin
    second = xr2 * cos + xr1 * sin
    if APPLY_KV_FP4_FAKE_QUANT:
        if is_k:
            first_f32 = first.to(out_dtype).to(tl.float32)
            second_f32 = second.to(out_dtype).to(tl.float32)
            qf, sf = fp4_quant_blocks(
                tl.reshape(first_f32, (BLOCK_T * HALF_ROTARY,)),
                BLOCK_T * HALF_ROTARY,
                16,
                FP4_AMAX_FLOOR,
                True,
            )
            qs, ss = fp4_quant_blocks(
                tl.reshape(second_f32, (BLOCK_T * HALF_ROTARY,)),
                BLOCK_T * HALF_ROTARY,
                16,
                FP4_AMAX_FLOOR,
                True,
            )
            first_out = tl.reshape(qf * sf[:, None], (BLOCK_T, HALF_ROTARY)).to(
                out_dtype
            )
            second_out = tl.reshape(qs * ss[:, None], (BLOCK_T, HALF_ROTARY)).to(
                out_dtype
            )
            tl.store(out_base[:, None] + rot[None, :], first_out, mask=rmask)
            tl.store(
                out_base[:, None] + HALF_ROTARY + rot[None, :],
                second_out,
                mask=rmask,
            )
        else:
            tl.store(out_base[:, None] + rot[None, :], first, mask=rmask)
            tl.store(
                out_base[:, None] + HALF_ROTARY + rot[None, :], second, mask=rmask
            )
    else:
        tl.store(out_base[:, None] + rot[None, :], first, mask=rmask)
        tl.store(out_base[:, None] + HALF_ROTARY + rot[None, :], second, mask=rmask)

    if HAS_GATE and not is_k:
        g = tl.load(in_base[:, None] + HEAD_DIM + cols[None, :], mask=mask, other=0.0)
        tl.store(
            gate_out_ptr
            + tokens[:, None] * stride_gate_t
            + head * HEAD_DIM
            + cols[None, :],
            g,
            mask=mask,
        )


@triton.jit(do_not_specialize=["num_tokens"])
def _fused_qk_rmsnorm_rope_gate_rows_kernel(
    q_gate_ptr,
    k_ptr,
    v_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    gate_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_cache_ptr,
    positions_ptr,
    mrope_axis_map_ptr,
    num_tokens,
    stride_qg_t,
    stride_k_t,
    stride_v_t,
    stride_qo_t,
    stride_ko_t,
    stride_vo_t,
    stride_gate_t,
    stride_cos_t,
    stride_pos_axis,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROTARY_DIM: tl.constexpr,
    HALF_ROTARY: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    ROT_HALF_BLOCK: tl.constexpr,
    EPS: tl.constexpr,
    FP16: tl.constexpr,
    HAS_PASS: tl.constexpr,
    HAS_GATE: tl.constexpr,
    MROPE: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
    BLOCK_T: tl.constexpr,
    APPLY_KV_FP4_FAKE_QUANT: tl.constexpr = False,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
    tokens = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    head = tl.program_id(1)
    token_ok = tokens < num_tokens
    if APPLY_KV_FP4_FAKE_QUANT:
        if head >= NUM_Q_HEADS + NUM_KV_HEADS:
            v_head = head - NUM_Q_HEADS - NUM_KV_HEADS
            out_dtype = tl.float16 if FP16 else tl.bfloat16
            cols = tl.arange(0, HEAD_BLOCK)
            col_ok = cols < HEAD_DIM
            mask = token_ok[:, None] & col_ok[None, :]
            v = tl.load(
                v_ptr
                + tokens[:, None] * stride_v_t
                + v_head * HEAD_DIM
                + cols[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            qv, sv = fp4_quant_blocks(
                tl.reshape(v, (BLOCK_T * HEAD_DIM,)),
                BLOCK_T * HEAD_DIM,
                16,
                FP4_AMAX_FLOOR,
                True,
            )
            v_fq = tl.reshape(qv * sv[:, None], (BLOCK_T, HEAD_DIM)).to(out_dtype)
            tl.store(
                v_out_ptr
                + tokens[:, None] * stride_vo_t
                + v_head * HEAD_DIM
                + cols[None, :],
                v_fq,
                mask=mask,
            )
        else:
            _fused_qk_rmsnorm_rope_gate_rows_body(
                q_gate_ptr,
                k_ptr,
                q_out_ptr,
                k_out_ptr,
                gate_out_ptr,
                q_weight_ptr,
                k_weight_ptr,
                cos_sin_cache_ptr,
                positions_ptr,
                mrope_axis_map_ptr,
                tokens,
                token_ok,
                head,
                stride_qg_t,
                stride_k_t,
                stride_qo_t,
                stride_ko_t,
                stride_gate_t,
                stride_cos_t,
                stride_pos_axis,
                NUM_Q_HEADS=NUM_Q_HEADS,
                HEAD_DIM=HEAD_DIM,
                ROTARY_DIM=ROTARY_DIM,
                HALF_ROTARY=HALF_ROTARY,
                HEAD_BLOCK=HEAD_BLOCK,
                ROT_HALF_BLOCK=ROT_HALF_BLOCK,
                EPS=EPS,
                FP16=FP16,
                HAS_PASS=HAS_PASS,
                HAS_GATE=HAS_GATE,
                MROPE=MROPE,
                BLOCK_T=BLOCK_T,
                APPLY_KV_FP4_FAKE_QUANT=True,
            )
    else:
        _fused_qk_rmsnorm_rope_gate_rows_body(
            q_gate_ptr,
            k_ptr,
            q_out_ptr,
            k_out_ptr,
            gate_out_ptr,
            q_weight_ptr,
            k_weight_ptr,
            cos_sin_cache_ptr,
            positions_ptr,
            mrope_axis_map_ptr,
            tokens,
            token_ok,
            head,
            stride_qg_t,
            stride_k_t,
            stride_qo_t,
            stride_ko_t,
            stride_gate_t,
            stride_cos_t,
            stride_pos_axis,
            NUM_Q_HEADS=NUM_Q_HEADS,
            HEAD_DIM=HEAD_DIM,
            ROTARY_DIM=ROTARY_DIM,
            HALF_ROTARY=HALF_ROTARY,
            HEAD_BLOCK=HEAD_BLOCK,
            ROT_HALF_BLOCK=ROT_HALF_BLOCK,
            EPS=EPS,
            FP16=FP16,
            HAS_PASS=HAS_PASS,
            HAS_GATE=HAS_GATE,
            MROPE=MROPE,
            BLOCK_T=BLOCK_T,
            APPLY_KV_FP4_FAKE_QUANT=False,
        )
    if ENABLE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def fused_qk_gemma_rmsnorm_rope_gate(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    has_gate: bool = True,
    mrope_axis_map: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    kv_fp4_quant: bool = False,
):
    """Fused QK GemmaRMSNorm + NeoX RoPE + gate deinterleave.

    Args:
        q_gate: [T, num_q_heads * (1 + has_gate) * head_dim] — interleaved Q+Gate if has_gate
        k: [T, num_kv_heads * head_dim]
        q_weight, k_weight: [head_dim] — raw GemmaRMSNorm weights (kernel adds +1.0)
        cos_sin_cache: [max_seq_len, rotary_dim] — [cos..., sin...]
        positions: [T] token positions, or [3, T] mrope rows (temporal, height, width)
        mrope_axis_map: [rotary_dim // 2] — the axis owning each rotary lane, from
            MRotaryEmbedding
        v: optional [T, num_kv_heads * head_dim] value tensor (may be strided)
        kv_fp4_quant: when True, also apply compressed-KV block-16 E4M3 FP4 round-trip
            to K and V in the same launch and return (q_out, k_out, gate_out, v_out).
    """
    assert positions.dim() in (1, 2), f"want [T] or [3, T], got {positions.shape}"
    mrope = positions.dim() == 2
    assert mrope == (mrope_axis_map is not None), "mrope_axis_map needs [3, T]"
    if mrope:
        assert positions.shape[0] == 3 and positions.stride(1) == 1, (
            f"want [3, T] contiguous over T, got {positions.shape} "
            f"stride {positions.stride()}"
        )
        lanes = rotary_dim // 2
        assert mrope_axis_map.shape == (lanes,), f"want one axis per lane ({lanes})"
    T = q_gate.shape[0]
    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim

    q_out = torch.empty(T, q_size, dtype=q_gate.dtype, device=q_gate.device)
    k_out = torch.empty(T, kv_size, dtype=k.dtype, device=k.device)
    gate_out = (
        torch.empty(T, num_q_heads, head_dim, dtype=q_gate.dtype, device=q_gate.device)
        if has_gate
        else q_out
    )

    if kv_fp4_quant:
        assert v is not None, "v is required when kv_fp4_quant=True"
        assert v.shape == (T, kv_size), f"want v shape {(T, kv_size)}, got {v.shape}"
        assert v.dtype == k.dtype and v.stride(-1) == 1
        assert fused_kv_fp4_supported(
            head_dim, rotary_dim
        ), f"unsupported head_dim={head_dim}, rotary_dim={rotary_dim} for fused kv fp4"
        v_in = v
        v_out = torch.empty(T, kv_size, dtype=v.dtype, device=v.device)
        grid_heads = num_q_heads + 2 * num_kv_heads
    else:
        v_in = k
        v_out = k_out
        grid_heads = num_q_heads + num_kv_heads

    half_rotary = rotary_dim // 2
    head_block = triton.next_power_of_2(head_dim)
    rot_half_block = triton.next_power_of_2(half_rotary)

    use_pdl = current_arch().supports_pdl
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    if _qk_norm_rows:
        _fused_qk_rmsnorm_rope_gate_rows_kernel[
            (triton.cdiv(T, QK_NORM_ROWS_BLOCK_T), grid_heads)
        ](
            q_gate,
            k,
            v_in,
            q_out,
            k_out,
            v_out,
            gate_out,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
            mrope_axis_map,
            T,
            q_gate.stride(0),
            k.stride(0),
            v_in.stride(0),
            q_out.stride(0),
            k_out.stride(0),
            v_out.stride(0),
            gate_out.stride(0),
            cos_sin_cache.stride(0),
            positions.stride(0),
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            ROTARY_DIM=rotary_dim,
            HALF_ROTARY=half_rotary,
            HEAD_BLOCK=head_block,
            ROT_HALF_BLOCK=rot_half_block,
            EPS=eps,
            FP16=q_gate.dtype == torch.float16,
            HAS_PASS=rotary_dim < head_dim,
            HAS_GATE=has_gate,
            MROPE=mrope,
            ENABLE_PDL=use_pdl,
            BLOCK_T=QK_NORM_ROWS_BLOCK_T,
            APPLY_KV_FP4_FAKE_QUANT=kv_fp4_quant,
            num_warps=4,
            **pdl_kwargs,
        )
    else:
        grid = (T, grid_heads)
        _fused_qk_rmsnorm_rope_gate_kernel[grid](
            q_gate,
            k,
            v_in,
            q_out,
            k_out,
            v_out,
            gate_out,
            q_weight,
            k_weight,
            cos_sin_cache,
            positions,
            mrope_axis_map,
            q_gate.stride(0),
            k.stride(0),
            v_in.stride(0),
            q_out.stride(0),
            k_out.stride(0),
            v_out.stride(0),
            gate_out.stride(0),
            cos_sin_cache.stride(0),
            positions.stride(0),
            NUM_Q_HEADS=num_q_heads,
            NUM_KV_HEADS=num_kv_heads,
            HEAD_DIM=head_dim,
            ROTARY_DIM=rotary_dim,
            HALF_ROTARY=half_rotary,
            HEAD_BLOCK=head_block,
            ROT_HALF_BLOCK=rot_half_block,
            EPS=eps,
            FP16=q_gate.dtype == torch.float16,
            HAS_PASS=rotary_dim < head_dim,
            HAS_GATE=has_gate,
            MROPE=mrope,
            ENABLE_PDL=use_pdl,
            APPLY_KV_FP4_FAKE_QUANT=kv_fp4_quant,
            **pdl_kwargs,
        )

    if kv_fp4_quant:
        return q_out, k_out, gate_out if has_gate else None, v_out
    return q_out, k_out, gate_out if has_gate else None
