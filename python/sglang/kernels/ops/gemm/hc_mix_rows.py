"""HC low-rank mix for 25..128 rows: split-K down, fixed-order reduce + SiLU, up + gate/mix epilogue.

Covers BF16, HC = 4, lowrank 256, HC * H a multiple of 256 and H a multiple of 16 (Qwen4-35B-A3B: H = 2048);
mma.sync, tested on SM103 only, so callers gate on the architecture. Deterministic (no atomics); not bit-equal
to the cuBLAS path it replaces, whose split-K order is opaque. Callers keep hc_mix_splitk below 25 rows
and the torch.compile path above 128.
"""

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

MIN_ROWS = 25
MAX_ROWS = 128
_K_SLICE = 256


@cache_once
def _jit_module(hc_count: int, hidden_size: int, lowrank: int) -> Module:
    args = make_cpp_args(hc_count, hidden_size, lowrank, is_arch_support_pdl())
    return load_jit(
        "hc_mix_rows",
        *args,
        cuda_files=["gemm/hc_mix_rows.cuh"],
        cuda_wrappers=[("run", f"HcMixRows<{args}>::run")],
    )


def hc_mix_rows_supported(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
) -> bool:
    rows, width = hyper_input_normed.shape if hyper_input_normed.dim() == 2 else (0, 0)
    return (
        MIN_ROWS <= rows <= MAX_ROWS
        and hyper_input_normed.is_cuda
        and hc_count == 4
        and width % _K_SLICE == 0
        and (width // hc_count) % 16 == 0
        and w_down.shape == (_K_SLICE, width)
        and w_up.shape == (width, _K_SLICE)
        and hyper_input_normed.dtype == w_down.dtype == w_up.dtype == torch.bfloat16
        and hyper_input_normed.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


_workspace_cache = {}


def _workspace(width: int, lowrank: int, device: torch.device):
    key = (device, width, lowrank)
    ws = _workspace_cache.get(key)
    if ws is None:
        splits = width // _K_SLICE
        ws = (
            torch.empty(
                splits * MAX_ROWS * lowrank, dtype=torch.float32, device=device
            ),
            torch.empty(MAX_ROWS * lowrank, dtype=torch.bfloat16, device=device),
        )
        _workspace_cache[key] = ws
    return ws


def hc_mix_rows(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    rows, width = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    out = torch.empty(
        (rows, hidden_size),
        dtype=hyper_input_normed.dtype,
        device=hyper_input_normed.device,
    )
    partial, h = _workspace(width, lowrank, hyper_input_normed.device)
    _jit_module(hc_count, hidden_size, lowrank).run(
        hyper_input_normed, w_down, w_up, partial, h, out
    )
    return out
