# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CuTe DSL 1-shot Lamport TP4/TP8 AllReduce + Residual Add + RMSNorm for SM100/SM103.

Adapted from TensorRT-LLM's ``mistral_large4/kernels/_lamport.py`` and
``_tp4_allreduce_fused_rms_kernel.py`` (https://github.com/NVIDIA/TensorRT-LLM/pull/21693) for low-M decode
and DSpark verify steps (``rows <= 48``, where 1-shot Lamport beats FlashInfer
``trtllm_allreduce_fusion`` by 1.34x-1.74x on 4x B300). Larger batches fall back to
FlashInfer (``<= 2048``) and NCCL (``> 2048``).
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Set, Tuple

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)

MAX_LAMPORT_ROWS = 48
# Mistral-Large-4's hidden size; only the TP groups ML4 warms up take the path.
_LAMPORT_HIDDEN = 6144
_LAMPORT_WORLD_SIZES = (4, 8)
_PING_PONG = 3
_NEG_ZERO_BF16 = -32768


class _LamportWorkspace(msgspec.Struct, frozen=True, kw_only=True):
    hidden: int
    eps: float
    max_rows: int
    rank: int
    world: int
    buffer: torch.Tensor
    peer_buffers: list
    state: torch.Tensor
    multicast_base: int
    fused: object


# (group_id, hidden, eps) -> _LamportWorkspace | None (None = unavailable/failed)
_WORKSPACES: Dict[Tuple[int, int, float], Optional[_LamportWorkspace]] = {}
# (group_id, hidden) a model opted into through warmup_ml4_lamport_workspace.
_WARMED: Set[Tuple[int, int]] = set()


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


def _build_workspace(
    *,
    hidden: int,
    eps: float,
    tp_group,
    max_rows: int = MAX_LAMPORT_ROWS,
) -> Optional[_LamportWorkspace]:
    world = tp_group.world_size
    rank = tp_group.rank_in_group
    pg = tp_group.device_group
    if pg is None:
        return None
    try:
        import torch.distributed._symmetric_memory as symm_mem

        from . import _tp4_allreduce_fused_rms_kernel as _ar
    except Exception as exc:  # noqa: BLE001
        logger.debug("ML4 Lamport AR unavailable: %s", exc)
        return None

    dev = torch.device("cuda", torch.cuda.current_device())
    numel = max_rows * hidden
    try:
        buffer = symm_mem.empty(
            (_PING_PONG, world, numel), dtype=torch.bfloat16, device=dev
        )
        buffer.view(torch.int16).fill_(_NEG_ZERO_BF16)
        bh = symm_mem.rendezvous(buffer, group=pg)
        peer_buffers = [
            bh.get_buffer(peer, buffer.shape, buffer.dtype) for peer in range(world)
        ]
        state = torch.zeros(_ar._SIGNAL_STATE_SIZE, dtype=torch.int32, device=dev)
        try:
            mc = int(bh.multicast_ptr)
        except Exception:  # noqa: BLE001
            mc = 0
        agreed = torch.tensor([1 if mc != 0 else 0], dtype=torch.int32, device=dev)
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=pg)
        use_mc = bool(agreed.item())

        fused = _ar.compile_fused_for_rank(
            local_rank=rank,
            world_size=world,
            device_id=dev.index,
            n=hidden,
            eps=eps,
            multicast_publish=use_mc,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("ML4 Lamport AR workspace init failed, falling back: %s", exc)
        return None

    logger.info(
        "ML4 Lamport 1-shot AR+RMSNorm ready (world=%d, hidden=%d, max_rows=%d, multicast=%s).",
        world,
        hidden,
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
        peer_buffers=peer_buffers,
        state=state,
        multicast_base=mc if use_mc else 0,
        fused=fused,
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
    """Opt tp_group in and build the Lamport workspace eagerly (outside CUDA graph
    capture); a no-op when the path does not apply (hidden size, TP size, flag or GPU)."""
    if tp_group is None or not _lamport_supported(
        hidden=int(hidden), world_size=tp_group.world_size
    ):
        return None
    _WARMED.add((id(tp_group), int(hidden)))
    return _get_workspace(hidden=int(hidden), eps=float(eps), tp_group=tp_group)


def maybe_lamport_allreduce_add_rmsnorm(
    partial: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    tp_group,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Run 1-shot Lamport AR + Residual Add + RMSNorm when applicable, else None.
    Returns ``(normed, residual)`` with the new residual written into ``residual``."""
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
    ws.fused(
        partial,
        residual,
        weight,
        out,
        residual,
        ws.peer_buffers,
        ws.state,
        cutlass.Int64(ws.multicast_base),
        torch.cuda.current_stream().cuda_stream,
    )
    return out, residual
