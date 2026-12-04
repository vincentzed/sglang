"""QSA (Qwen4-Exp) direct-pool sparse decode / verify attention on SM100 / SM103
over ``fp4_e4m3_block16`` KV buffers (zero gather scratch)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HEAD_DIM = 256
_TILE = 128
_MAX_REAL_HEADS = 64
_MAX_HEADS_PER_KV_HEAD = 16


@cache_once
def _jit_qsa_fp4_decode_sm100_module(rows_per_cta: int, heads: int) -> Module:
    args = make_cpp_args(rows_per_cta, heads, is_arch_support_pdl())
    return load_jit(
        "qsa_fp4_decode_sm100",
        *args,
        cuda_files=["attention/qsa_fp4_decode_sm100.cuh"],
        cuda_wrappers=[("run", f"QsaFp4DecodeSm100<{args}>::run")],
        cuda_arch_policy="specific",
    )


@cache_once
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def qsa_fp4_decode_sm100(
    q: torch.Tensor,
    k_codes: torch.Tensor,
    v_codes: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    req_to_token: torch.Tensor,
    row_req_pool_indices: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
    rows_per_request: int = 1,
    rows_per_cta: int | None = None,
) -> torch.Tensor:
    """Direct-pool SM100/SM103 FP4 sparse decode / verify attention.

    Consecutive rows of a request (e.g. 4 for MTP verify, 8 for DFlash2 verify)
    share a CTA per KV head and merge their selected blocks via a shared-memory
    union kernel, reading directly from ``(k_codes, k_scales, v_codes, v_scales)``
    with zero temporary paged KV gather scratch.
    """
    rows, q_heads, head_dim = q.shape
    kv_heads = k_codes.shape[1]
    heads = q_heads // kv_heads
    if (
        head_dim != _HEAD_DIM
        or q.dtype != torch.bfloat16
        or k_codes.dtype != torch.uint8
        or v_codes.dtype != torch.uint8
        or k_codes.shape[2] != _HEAD_DIM // 2
        or v_codes.shape[2] != _HEAD_DIM // 2
        or k_scales.shape[2] != _HEAD_DIM // 16
        or v_scales.shape[2] != _HEAD_DIM // 16
    ):
        raise ValueError(
            "qsa_fp4_decode_sm100 requires bf16 q with head_dim=256 and uint8 FP4 "
            f"KV buffers [S, H_kv, 128] / scales [S, H_kv, 16]; got q={q.dtype} "
            f"{tuple(q.shape)}, k={k_codes.dtype} {tuple(k_codes.shape)}, "
            f"ks={tuple(k_scales.shape)}."
        )
    if heads == 0 or q_heads != heads * kv_heads or heads > _MAX_HEADS_PER_KV_HEAD:
        raise ValueError(
            f"qsa_fp4_decode_sm100 requires 1 <= q_heads / kv_heads <= "
            f"{_MAX_HEADS_PER_KV_HEAD}; got q_heads={q_heads}, kv_heads={kv_heads}."
        )
    out = torch.empty_like(q)
    if rows == 0:
        return out
    sms = _sm_count(q.device.index or 0)
    max_rows_per_cta = _MAX_REAL_HEADS // heads
    if rows_per_cta is None:
        rows_per_cta = 1
        if rows_per_request > 1 and rows % rows_per_request == 0:
            for size in range(2, min(8, max_rows_per_cta) + 1):
                if rows * kv_heads <= rows_per_cta * sms:
                    break
                if rows_per_request % size == 0:
                    rows_per_cta = size
    elif rows_per_cta < 1 or rows_per_cta > min(8, max_rows_per_cta) or rows % rows_per_cta != 0:
        raise ValueError(
            f"Unsupported rows_per_cta={rows_per_cta} for rows={rows}, heads={heads}."
        )
    groups = rows // rows_per_cta
    capacity = -(-rows_per_cta * indices.shape[1] // _TILE) * _TILE
    slots = torch.empty((groups, capacity), dtype=torch.int32, device=q.device)
    masks = torch.empty((groups, capacity), dtype=torch.uint8, device=q.device)
    counts = torch.empty(groups, dtype=torch.int32, device=q.device)
    _jit_qsa_fp4_decode_sm100_module(rows_per_cta, heads).run(
        q,
        k_codes,
        v_codes,
        k_scales.view(torch.uint8),
        v_scales.view(torch.uint8),
        req_to_token,
        row_req_pool_indices,
        indices,
        seq_lens,
        slots,
        masks,
        counts,
        out,
        float(sm_scale),
    )
    return out


__all__ = ["qsa_fp4_decode_sm100"]
