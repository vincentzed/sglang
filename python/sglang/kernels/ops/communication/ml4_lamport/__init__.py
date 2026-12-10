# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL Lamport TP4/TP8 AllReduce + Residual Add + RMSNorm for SM100/SM103.

Adapted from TensorRT-LLM's ``mistral_large4/kernels/_lamport.py`` and
``_tp4_allreduce_fused_rms_kernel.py`` (https://github.com/NVIDIA/TensorRT-LLM/pull/21693) for
decode and DSpark verify steps: one-shot up to ``MAX_ONESHOT_ROWS`` rows, two-shot up to
``MAX_LAMPORT_ROWS``. Larger batches fall back to FlashInfer (``<= 2048``) and NCCL (``> 2048``).
On one-shot rows the kernel can also emit the NVFP4 quant of its norm output for a
registered consumer (the routed MoE input), in place of the consumer's own quant.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Protocol, Set, Tuple

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)

# One-shot rows, the size of each rank's one-shot region; above this two-shot runs,
# moving 2(W-1)/W of the batch per rank instead of W-1. The old one-shot-only ceiling,
# not a measured crossover (TRT-LLM switches at 3072 on GB300).
MAX_ONESHOT_ROWS = 48
# The largest two-shot batch: DSpark verify at 128 requests x 4 rows. Arbitrary beyond
# covering the c16-c64 decode steps (64-256 rows).
MAX_LAMPORT_ROWS = 512
# Mistral-Large-4's hidden size; only the TP groups ML4 warms up take the path.
_LAMPORT_HIDDEN = 6144
_LAMPORT_WORLD_SIZES = (4, 8)
_PING_PONG = 3
_NEG_ZERO_BF16 = -32768
# flashinfer's fp4_quantize leaves the recipe the out-quant kernel reproduces when one is "1".
_FP4_RECIPE_ENVS = (
    "FLASHINFER_NVFP4_4OVER6",
    "FLASHINFER_DISABLE_FP4_QUANT_FAST_MATH",
    "TRTLLM_DISABLE_FP4_QUANT_FAST_MATH",
)


class _LamportWorkspace(msgspec.Struct, frozen=True, kw_only=True):
    hidden: int
    eps: float
    max_rows: int
    rank: int
    world: int
    buffer: torch.Tensor
    flags: torch.Tensor
    peer_buffers: list
    peer_flags: list
    state: torch.Tensor
    multicast_base: int
    fused: object
    fused_quant: object
    fused_twoshot: object


class Nvfp4OutQuantConsumer(Protocol):
    def lamport_nvfp4_global_scale(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """The fp32 global scale to quantize this norm output with, or None for no quant."""

    def accept_lamport_nvfp4(
        self, normed: torch.Tensor, x_fp4: torch.Tensor, x_sf: torch.Tensor
    ) -> None:
        """``x_fp4`` uint8 ``[rows, hidden/2]`` and ``x_sf`` e4m3 ``[rows, hidden/16]``
        (linear layout) quantize ``normed`` as flashinfer ``fp4_quantize`` would."""


# (group_id, hidden, eps) -> _LamportWorkspace | None (None = unavailable/failed)
_WORKSPACES: Dict[Tuple[int, int, float], Optional[_LamportWorkspace]] = {}
# (group_id, hidden) a model opted into through warmup_ml4_lamport_workspace.
_WARMED: Set[Tuple[int, int]] = set()
# id(norm weight) -> (that weight, the consumer of the norm's output).
_NVFP4_CONSUMERS: Dict[int, Tuple[torch.Tensor, Nvfp4OutQuantConsumer]] = {}


def _lamport_supported(*, hidden: int, world_size: int) -> bool:
    return (
        hidden == _LAMPORT_HIDDEN
        and world_size in _LAMPORT_WORLD_SIZES
        and envs.SGLANG_ML4_LAMPORT_AR.get()
        and get_platform().is_sm100
    )


def lamport_applicable(x: torch.Tensor, *, world_size: int) -> bool:
    """Whether a ``[rows, hidden]`` all-reduce input over ``world_size`` ranks can take this path."""
    return (
        x.ndim == 2
        and 0 < x.shape[0] <= MAX_LAMPORT_ROWS
        and _lamport_supported(hidden=x.shape[1], world_size=world_size)
    )


def _slot_rows(*, world: int, max_rows: int) -> int:
    """A slot's rows: the world one-shot regions, or the two-shot staged rows, in its
    first half and the two-shot sums in its second, so the sums never overlap a region."""
    return 2 * max(world * MAX_ONESHOT_ROWS, max_rows)


def _all_ranks(flags: list, *, pg, dev) -> list:
    """Each flag ANDed over the group."""
    agreed = torch.tensor([int(flag) for flag in flags], dtype=torch.int32, device=dev)
    dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=pg)
    return [bool(flag) for flag in agreed.tolist()]


def _compile_kernels(
    kernel_module,
    *,
    rank: int,
    world: int,
    device_id: int,
    hidden: int,
    eps: float,
    multicast_publish: bool,
) -> dict:
    common = dict(
        local_rank=rank,
        world_size=world,
        device_id=device_id,
        n=hidden,
        eps=eps,
        oneshot_rows=MAX_ONESHOT_ROWS,
    )
    return dict(
        fused=kernel_module.compile_fused_for_rank(
            multicast_publish=multicast_publish, **common
        ),
        fused_quant=kernel_module.compile_fused_out_quant_for_rank(
            multicast_publish=multicast_publish, **common
        ),
        fused_twoshot=kernel_module.compile_fused_twoshot_for_rank(**common),
    )


def _build_workspace(
    *,
    hidden: int,
    eps: float,
    tp_group,
    max_rows: int = MAX_LAMPORT_ROWS,
) -> Optional[_LamportWorkspace]:
    """Collective over tp_group: the ranks build or fall back together, since a rank that
    falls back alone hangs the peers polling for it. A rendezvous that raises on some ranks
    only still strands the others in the next one."""
    world = tp_group.world_size
    rank = tp_group.rank_in_group
    pg = tp_group.device_group
    if pg is None:
        return None
    dev = torch.device("cuda", torch.cuda.current_device())
    buffer = flags = None
    try:
        import torch.distributed._symmetric_memory as symm_mem

        from . import _tp4_allreduce_fused_rms_kernel as _ar

        buffer = symm_mem.empty(
            (_PING_PONG, _slot_rows(world=world, max_rows=max_rows) * hidden),
            dtype=torch.bfloat16,
            device=dev,
        )
        buffer.view(torch.int16).fill_(_NEG_ZERO_BF16)
        flags = symm_mem.empty(
            (_PING_PONG, _ar.TWOSHOT_FLAG_REGIONS, max_rows),
            dtype=torch.int32,
            device=dev,
        ).zero_()
    except ImportError as exc:
        logger.debug("ML4 Lamport AR unavailable: %s", exc)
    except Exception as exc:  # noqa: BLE001
        logger.warning("ML4 Lamport AR workspace allocation failed: %s", exc)
    if not _all_ranks([flags is not None], pg=pg, dev=dev)[0]:
        return None

    peer_buffers = peer_flags = None
    mc = 0
    try:
        bh = symm_mem.rendezvous(buffer, group=pg)
        fh = symm_mem.rendezvous(flags, group=pg)
        peer_buffers = [
            bh.get_buffer(peer, buffer.shape, buffer.dtype) for peer in range(world)
        ]
        peer_flags = [
            fh.get_buffer(peer, flags.shape, flags.dtype) for peer in range(world)
        ]
        try:
            mc = int(bh.multicast_ptr)
        except Exception:  # noqa: BLE001
            mc = 0
    except Exception as exc:  # noqa: BLE001
        logger.warning("ML4 Lamport AR rendezvous failed: %s", exc)
    # A multicast store reaches only the ranks whose buffer has the mapping: all or none.
    mapped, use_mc = _all_ranks([peer_flags is not None, mc != 0], pg=pg, dev=dev)
    if not mapped:
        return None

    kernels = None
    try:
        kernels = _compile_kernels(
            _ar,
            rank=rank,
            world=world,
            device_id=dev.index,
            hidden=hidden,
            eps=eps,
            multicast_publish=use_mc,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("ML4 Lamport AR kernel compile failed, falling back: %s", exc)
    if not _all_ranks([kernels is not None], pg=pg, dev=dev)[0]:
        return None

    logger.info(
        "ML4 Lamport AR+RMSNorm ready (world=%d, hidden=%d, one-shot rows<=%d, "
        "two-shot rows<=%d, multicast=%s).",
        world,
        hidden,
        MAX_ONESHOT_ROWS,
        max_rows,
        use_mc,
    )
    return _LamportWorkspace(
        hidden=hidden,
        eps=eps,
        max_rows=max_rows,
        rank=rank,
        world=world,
        buffer=buffer,
        flags=flags,
        peer_buffers=peer_buffers,
        peer_flags=peer_flags,
        state=torch.zeros(_ar._SIGNAL_STATE_SIZE, dtype=torch.int32, device=dev),
        multicast_base=mc if use_mc else 0,
        **kernels,
    )


def _get_workspace(*, hidden: int, eps: float, tp_group) -> Optional[_LamportWorkspace]:
    if (id(tp_group), hidden) not in _WARMED:
        return None
    key = (id(tp_group), hidden, eps)
    if key not in _WORKSPACES:
        if torch.cuda.is_current_stream_capturing():
            return None
        _WORKSPACES[key] = _build_workspace(hidden=hidden, eps=eps, tp_group=tp_group)
    return _WORKSPACES[key]


def warmup_ml4_lamport_workspace(
    *, hidden: int, eps: float, tp_group
) -> Optional[_LamportWorkspace]:
    """Opt tp_group in and build the Lamport workspace now, outside CUDA graph capture;
    a no-op when the path does not apply (hidden size, TP size, flag or GPU)."""
    if tp_group is None or not _lamport_supported(
        hidden=int(hidden), world_size=tp_group.world_size
    ):
        return None
    _WARMED.add((id(tp_group), int(hidden)))
    return _get_workspace(hidden=int(hidden), eps=float(eps), tp_group=tp_group)


def register_nvfp4_out_quant_consumer(
    *, norm_weight: torch.Tensor, consumer: Nvfp4OutQuantConsumer
) -> None:
    """Let the one-shot calls whose RMSNorm weight is ``norm_weight`` emit the NVFP4 quant
    of their output for ``consumer`` whenever it returns a global scale."""
    if any(os.environ.get(name) == "1" for name in _FP4_RECIPE_ENVS):
        return
    _NVFP4_CONSUMERS[id(norm_weight)] = (norm_weight, consumer)


def _nvfp4_consumer(weight: torch.Tensor) -> Optional[Nvfp4OutQuantConsumer]:
    entry = _NVFP4_CONSUMERS.get(id(weight))
    return entry[1] if entry is not None and entry[0] is weight else None


def maybe_lamport_allreduce_add_rmsnorm(
    partial: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    tp_group,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Run Lamport AR + Residual Add + RMSNorm when applicable, else None.
    Returns ``(normed, residual)`` with the new residual written into ``residual``;
    the two-shot rows round the reduced sum to BF16 before the residual add."""
    if (
        tp_group is None
        or not lamport_applicable(partial, world_size=tp_group.world_size)
        or partial.shape != residual.shape
        or partial.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not partial.is_cuda
        or not partial.is_contiguous()
        or not residual.is_contiguous()
        or not weight.is_contiguous()
    ):
        return None
    ws = _get_workspace(hidden=int(partial.shape[1]), eps=float(eps), tp_group=tp_group)
    if ws is None:
        return None

    import cutlass

    out = torch.empty_like(partial)
    stream = torch.cuda.current_stream().cuda_stream
    if partial.shape[0] > MAX_ONESHOT_ROWS:
        ws.fused_twoshot(
            partial,
            residual,
            weight,
            out,
            residual,
            ws.peer_buffers,
            ws.peer_flags,
            ws.state,
            stream,
        )
        return out, residual
    consumer = _nvfp4_consumer(weight)
    global_scale = (
        None if consumer is None else consumer.lamport_nvfp4_global_scale(partial)
    )
    if global_scale is None:
        ws.fused(
            partial,
            residual,
            weight,
            out,
            residual,
            ws.peer_buffers,
            ws.state,
            cutlass.Int64(ws.multicast_base),
            stream,
        )
        return out, residual
    rows, hidden = partial.shape
    x_fp4 = torch.empty((rows, hidden // 2), dtype=torch.uint8, device=partial.device)
    x_sf = torch.empty(
        (rows, hidden // 16), dtype=torch.float8_e4m3fn, device=partial.device
    )
    ws.fused_quant(
        partial,
        residual,
        weight,
        global_scale.reshape(1),
        out,
        x_fp4.view(torch.int8),
        x_sf.view(torch.int8),
        residual,
        ws.peer_buffers,
        ws.state,
        cutlass.Int64(ws.multicast_base),
        stream,
    )
    consumer.accept_lamport_nvfp4(out, x_fp4, x_sf)
    return out, residual
