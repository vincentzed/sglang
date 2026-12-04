"""QSA (Qwen4-Exp) direct-pool chunked-prefill sparse attention on SM100 / SM103
over ``fp4_e4m3_block16`` KV buffers (no full-sequence BF16 dequant scratch)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HEAD_DIM = 256
_TILE = 128
MAX_HEADS_PER_KV_HEAD = 16
# A row mask byte per position of the longest sequence fits in SM100 shared memory.
MAX_KV_LEN = 230_000


@cache_once
def _jit_qsa_fp4_prefill_sm100_module(rows_per_group: int, heads: int) -> Module:
    args = make_cpp_args(rows_per_group, heads)
    return load_jit(
        "qsa_fp4_prefill_sm100",
        *args,
        cuda_files=["attention/qsa_fp4_prefill_sm100.cuh"],
        cuda_wrappers=[("run", f"QsaFp4PrefillSm100<{args}>::run")],
        cuda_arch_policy="specific",
    )


def qsa_fp4_prefill_sm100(
    q: torch.Tensor,
    k_codes: torch.Tensor,
    v_codes: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    slot_table: torch.Tensor,
    indices: torch.Tensor,
    cu_q: torch.Tensor,
    seq_lens: torch.Tensor,
    sm_scale: float,
    *,
    extend_lens: Sequence[int],
    max_seq_len: int,
    rows_per_group: int | None = None,
) -> torch.Tensor:
    """``[rows, q_heads, 256]`` bf16 attention reading directly from FP4 KV buffers.

    Unions each group of ``rows_per_group`` consecutive query rows per entry,
    resolves logical positions through ``slot_table``, unpacks E2M1 + E4M3
    block-16 scales on-the-fly in SMEM/registers, and runs ``tcgen05::mma_f16_ss``.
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
            "qsa_fp4_prefill_sm100 requires bf16 q with head_dim=256 and uint8 FP4 "
            f"KV buffers [S, H_kv, 128] / scales [S, H_kv, 16]; got q={q.dtype} "
            f"{tuple(q.shape)}, k={k_codes.dtype} {tuple(k_codes.shape)}, "
            f"ks={tuple(k_scales.shape)}."
        )
    if heads % 4 != 0 or heads > MAX_HEADS_PER_KV_HEAD:
        raise ValueError(
            f"qsa_fp4_prefill_sm100 requires q_heads/kv_heads a multiple of 4 "
            f"and <= {MAX_HEADS_PER_KV_HEAD}; got {heads}."
        )
    out = torch.empty_like(q)
    if rows == 0:
        return out
    if rows_per_group is None:
        rows_per_group = 4 if (rows < 512 or heads > 8) else 8
    if rows_per_group not in (4, 8) or rows_per_group * heads > 64:
        raise ValueError(
            f"Unsupported rows_per_group={rows_per_group} for heads={heads} "
            "(requires rows_per_group in {4, 8} and rows_per_group * heads <= 64)."
        )
    device = q.device
    groups = sum(-(-int(n) // rows_per_group) for n in extend_lens)
    capacity = -(-rows_per_group * indices.shape[1] // _TILE) * _TILE
    slots = torch.empty((groups, capacity), dtype=torch.int32, device=device)
    masks = torch.empty((groups, capacity), dtype=torch.uint8, device=device)
    meta = torch.empty((groups, 4), dtype=torch.int32, device=device)
    _jit_qsa_fp4_prefill_sm100_module(rows_per_group, heads).run(
        q,
        k_codes,
        v_codes,
        k_scales.view(torch.uint8),
        v_scales.view(torch.uint8),
        slot_table.to(torch.int32),
        indices,
        cu_q.to(torch.int32),
        seq_lens.to(torch.int32),
        slots,
        masks,
        meta,
        out,
        float(sm_scale),
        int(max_seq_len),
    )
    return out


__all__ = [
    "MAX_HEADS_PER_KV_HEAD",
    "MAX_KV_LEN",
    "qsa_fp4_prefill_sm100",
]
