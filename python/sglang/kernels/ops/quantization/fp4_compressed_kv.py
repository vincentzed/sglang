from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def fp4_quant_blocks(
    v,
    D: tl.constexpr,
    BLK: tl.constexpr,
    AMAX_FLOOR: tl.constexpr,
    COMPRESSED_KV: tl.constexpr,
):
    vb = tl.reshape(v, (D // BLK, BLK))
    amax = tl.max(tl.abs(vb), axis=1)
    if COMPRESSED_KV:
        scale = tl.minimum(tl.maximum(amax * (1.0 / 6.0), 2.0**-9), 448.0)
        scale = scale.to(tl.float8e4nv).to(tl.float32)
        s = tl.div_rn(vb, scale[:, None])
    else:
        amax = tl.maximum(amax, AMAX_FLOOR) * (1.0 / 6.0)
        # ceil_pow2 on the IEEE bits, exact at powers of two
        bits = amax.to(tl.int32, bitcast=True)
        expo = ((bits >> 23) & 0xFF) - 127
        expo = expo + ((bits & 0x7FFFFF) != 0).to(tl.int32)
        scale = ((expo + 127) << 23).to(tl.float32, bitcast=True)
        s = vb / scale[:, None]
    s = tl.minimum(tl.maximum(s, -6.0), 6.0)
    mag = tl.abs(s)
    step = tl.where(mag < 2.0, 0.5, tl.where(mag < 4.0, 1.0, 2.0))
    # torch.round is round-half-to-even; torch.sign(0) is 0
    sgn = tl.where(s > 0, 1.0, tl.where(s < 0, -1.0, 0.0))
    q = libdevice.rint(mag / step) * step * sgn
    return q, scale


@triton.jit
def _store_fp4_chunk(
    x_ptr,
    codes_ptr,
    scales_ptr,
    src,
    dst,
    chunk_d_off,
    D: tl.constexpr,
    CHUNK_D: tl.constexpr,
):
    v = tl.load(x_ptr + src + chunk_d_off + tl.arange(0, CHUNK_D))
    q, scale = fp4_quant_blocks(v.to(tl.float32), CHUNK_D, 16, 0.0, True)
    a = tl.abs(q)
    mag = tl.where(a < 2.0, a * 2.0, tl.where(a < 4.0, a + 2.0, a * 0.5 + 4.0))
    code = mag.to(tl.int32) | tl.where(q < 0, 8, 0)
    lo, hi = tl.split(tl.reshape(code, (CHUNK_D // 2, 2)))
    tl.store(
        codes_ptr + dst * (D // 2) + (chunk_d_off // 2) + tl.arange(0, CHUNK_D // 2),
        (lo | (hi << 4)).to(tl.uint8),
    )
    tl.store(
        scales_ptr + dst * (D // 16) + (chunk_d_off // 16) + tl.arange(0, CHUNK_D // 16),
        scale.to(tl.float8e4nv).to(tl.uint8, bitcast=True),
    )


@triton.jit(do_not_specialize=["k_stride_t", "k_stride_h", "v_stride_t", "v_stride_h"])
def _store_compressed_kv_fp4_kernel(
    k_ptr,
    v_ptr,
    loc_ptr,
    k_codes_ptr,
    k_scales_ptr,
    v_codes_ptr,
    v_scales_ptr,
    k_stride_t,
    k_stride_h,
    v_stride_t,
    v_stride_h,
    H: tl.constexpr,
    D: tl.constexpr,
    CHUNK_D: tl.constexpr,
    HAS_V: tl.constexpr,
):
    NUM_CHUNKS: tl.constexpr = D // CHUNK_D
    pid = tl.program_id(0)
    chunk_idx = pid % NUM_CHUNKS
    rem = pid // NUM_CHUNKS
    if HAS_V:
        is_v = rem & 1
        r = rem >> 1
    else:
        is_v = 0
        r = rem
    t = (r // H).to(tl.int64)
    h = r % H
    dst = tl.load(loc_ptr + t).to(tl.int64) * H + h
    chunk_d_off = chunk_idx * CHUNK_D
    if is_v == 0:
        _store_fp4_chunk(
            k_ptr,
            k_codes_ptr,
            k_scales_ptr,
            t * k_stride_t + h * k_stride_h,
            dst,
            chunk_d_off,
            D,
            CHUNK_D,
        )
    else:
        _store_fp4_chunk(
            v_ptr,
            v_codes_ptr,
            v_scales_ptr,
            t * v_stride_t + h * v_stride_h,
            dst,
            chunk_d_off,
            D,
            CHUNK_D,
        )


def _check_store(x, loc, codes, scales):
    t, h, d = x.shape
    assert x.stride(2) == 1 and d % 16 == 0 and d & (d - 1) == 0
    assert loc.numel() == t and codes.dtype == scales.dtype == torch.uint8
    assert codes.is_contiguous() and scales.is_contiguous()
    assert codes.shape[1:] == (h, d // 2) and scales.shape[1:] == (h, d // 16)


def _store_launch_params(t: int, h: int, d: int, has_v: bool) -> tuple[int, int, int]:
    # Split along D=256 for small decode/verify batches so B=1..32 saturate SMs;
    # keep full-D per CTA for large prefills with 2 warps/CTA.
    chunk_d = min(d, 32) if t * h <= 64 else d
    num_chunks = d // chunk_d
    grid = t * h * (2 if has_v else 1) * num_chunks
    num_warps = 1 if chunk_d <= 32 else 2
    return grid, chunk_d, num_warps


def store_compressed_kv_fp4(
    x: torch.Tensor, loc: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor
) -> None:
    _check_store(x, loc, codes, scales)
    t, h, d = x.shape
    if t == 0:
        return
    grid, chunk_d, num_warps = _store_launch_params(t, h, d, has_v=False)
    _store_compressed_kv_fp4_kernel[(grid,)](
        x,
        x,
        loc,
        codes,
        scales,
        codes,
        scales,
        x.stride(0),
        x.stride(1),
        x.stride(0),
        x.stride(1),
        H=h,
        D=d,
        CHUNK_D=chunk_d,
        HAS_V=False,
        num_warps=num_warps,
    )


def store_compressed_kv_fp4_pair(
    k: torch.Tensor,
    v: torch.Tensor,
    loc: torch.Tensor,
    k_codes: torch.Tensor,
    k_scales: torch.Tensor,
    v_codes: torch.Tensor,
    v_scales: torch.Tensor,
) -> None:
    _check_store(k, loc, k_codes, k_scales)
    _check_store(v, loc, v_codes, v_scales)
    assert k.shape == v.shape
    t, h, d = k.shape
    if t == 0:
        return
    grid, chunk_d, num_warps = _store_launch_params(t, h, d, has_v=True)
    _store_compressed_kv_fp4_kernel[(grid,)](
        k,
        v,
        loc,
        k_codes,
        k_scales,
        v_codes,
        v_scales,
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        H=h,
        D=d,
        CHUNK_D=chunk_d,
        HAS_V=True,
        num_warps=num_warps,
    )


@triton.jit
def dequant_compressed_kv_fp4(byte, high, scale_byte):
    nib = tl.where(high, byte >> 4, byte & 15).to(tl.int32)
    e = (nib >> 1) & 3
    man = (nib & 1).to(tl.float32)
    mag = tl.where(
        e == 0, man * 0.5, (1.0 + man * 0.5) * tl.exp2((e - 1).to(tl.float32))
    )
    scale = scale_byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    return tl.where((nib & 8) != 0, -mag, mag) * scale


_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def dequantize_compressed_kv_fp4(
    codes: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    codes = codes.view(torch.uint8)
    nibbles = torch.stack([codes & 15, codes >> 4], dim=-1).flatten(-2).long()
    table = torch.tensor(_E2M1_VALUES, dtype=torch.float32, device=codes.device)
    values = table[nibbles & 7] * torch.where(nibbles >= 8, -1.0, 1.0)
    scale = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return (values * scale).to(dtype)
