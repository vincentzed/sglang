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
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform

logger = logging.getLogger(__name__)

MAX_LAMPORT_ROWS = 48
_PING_PONG = 3
_SIGNAL_STATE = 6
_NEG_ZERO_BF16 = -32768
_FUSED_PDL_POLICY = "entry"
_FUSED_OPTIONS = dict(
    all_to_all_cluster_reduction=True,
    last_cta_signal_advance=True,
    elide_self_rank=True,
    rotate_peer_order=True,
    rotated_poll_order=True,
)


@dataclass
class _LamportWorkspace:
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


# (group_id, hidden, eps) -> _LamportWorkspace | None (None = unavailable/failed)
_WORKSPACES: Dict[Tuple[int, int, float], Optional[_LamportWorkspace]] = {}


def _lamport_enabled() -> bool:
    return envs.SGLANG_ML4_LAMPORT_AR.get() and get_platform().is_sm100


def _build_workspace(
    *,
    hidden: int,
    eps: float,
    tp_group,
    max_rows: int = MAX_LAMPORT_ROWS,
) -> Optional[_LamportWorkspace]:
    world = tp_group.world_size
    if world not in (4, 8):
        return None
    rank = tp_group.rank_in_group
    pg = tp_group.device_group
    if pg is None:
        return None
    try:
        import cutlass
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
        flags = symm_mem.empty(
            (_PING_PONG, _ar._TWOSHOT_FLAG_REGIONS, 1), dtype=torch.int32, device=dev
        ).zero_()
        group_name = getattr(pg, "group_name", pg)
        bh = symm_mem.rendezvous(buffer, group=group_name)
        fh = symm_mem.rendezvous(flags, group=group_name)
        peer_buffers = [
            bh.get_buffer(peer, buffer.shape, buffer.dtype) for peer in range(world)
        ]
        peer_flags = [
            fh.get_buffer(peer, flags.shape, flags.dtype) for peer in range(world)
        ]
        state = torch.zeros(_SIGNAL_STATE, dtype=torch.int32, device=dev)
        try:
            mc = int(getattr(bh, "multicast_ptr", 0) or 0)
        except Exception:  # noqa: BLE001
            mc = 0
        agreed = torch.tensor([1 if mc != 0 else 0], dtype=torch.int32, device=dev)
        dist.all_reduce(agreed, op=dist.ReduceOp.MIN, group=pg)
        use_mc = bool(agreed.item())

        fused = _ar.compile_fused_for_rank(
            rank,
            world,
            dev.index,
            hidden,
            eps=eps,
            use_ready_flags=False,
            use_pdl=True,
            pdl_release_policy=_FUSED_PDL_POLICY,
            prefetch_fused_inputs=True,
            multicast_publish=use_mc,
            **_FUSED_OPTIONS,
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
        flags=flags,
        peer_buffers=peer_buffers,
        peer_flags=peer_flags,
        state=state,
        multicast_base=mc if use_mc else 0,
        fused=fused,
    )


def warmup_ml4_lamport_workspace(
    *, hidden: int, eps: float, tp_group
) -> Optional[_LamportWorkspace]:
    """Build and compile the Lamport workspace eagerly (outside CUDA graph capture)."""
    if not _lamport_enabled() or tp_group is None or tp_group.world_size not in (4, 8):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None
    key = (id(tp_group), int(hidden), float(eps))
    if key not in _WORKSPACES:
        _WORKSPACES[key] = _build_workspace(
            hidden=int(hidden), eps=float(eps), tp_group=tp_group
        )
    return _WORKSPACES[key]


def maybe_lamport_allreduce_add_rmsnorm(
    partial: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    tp_group,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Run 1-shot Lamport AR + Residual Add + RMSNorm when applicable, else None."""
    if (
        not _lamport_enabled()
        or tp_group is None
        or tp_group.world_size not in (4, 8)
        or partial.ndim != 2
        or residual.ndim != 2
        or partial.shape != residual.shape
        or partial.shape[0] <= 0
        or partial.shape[0] > MAX_LAMPORT_ROWS
        or partial.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not partial.is_cuda
        or not partial.is_contiguous()
        or not residual.is_contiguous()
        or not weight.is_contiguous()
    ):
        return None
    key = (id(tp_group), int(partial.shape[1]), float(eps))
    ws = _WORKSPACES.get(key)
    if ws is None:
        if key in _WORKSPACES or torch.cuda.is_current_stream_capturing():
            return None
        ws = _build_workspace(
            hidden=int(partial.shape[1]), eps=float(eps), tp_group=tp_group
        )
        _WORKSPACES[key] = ws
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
        ws.peer_flags,
        ws.state,
        cutlass.Int64(ws.multicast_base),
        cutlass.Int64(0),
        torch.cuda.current_stream().cuda_stream,
    )
    return out, residual
