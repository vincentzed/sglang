"""ML4 Lamport all-reduce + residual add + RMSNorm against torch all-reduce, add and RMSNorm.

Usage::

python test/registered/kernels/ops/communication/test_ml4_lamport.py --num-gpu 4   # relaunches under torchrun
python test/registered/kernels/ops/communication/test_ml4_lamport.py --num-gpu 8
"""

from __future__ import annotations

import atexit
import logging
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.communication.ml4_lamport import (
    MAX_LAMPORT_ROWS,
    MAX_ONESHOT_ROWS,
    maybe_lamport_allreduce_add_rmsnorm,
    warmup_ml4_lamport_workspace,
)
from sglang.srt.runtime_context import get_parallel, get_platform
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import assert_max_ulp, multigpu_pytest_main

register_cuda_ci(est_time=240, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

HIDDEN = 6144  # Mistral-Large-4
EPS = 1e-5
# Launch i's slot is re-armed by launch i + 2 and reused by launch i + 3. The row counts
# and paths change between launches so every (user, re-armer, next user) mix of one-shot
# (<= 48 rows) and two-shot launches of other sizes occurs, the next user also one-shot.
ROW_SEQUENCE = [1, 4, 48, 4, 1, 48, 48, 1, 64, 3, 48, 512, 1, 48, 49, 256, 2, 100]
ROW_SEQUENCE += [48, 5, 512, 512, 1, 64, 2, 300, 1, 2, 48]

pytestmark = pytest.mark.skipif(
    not get_platform().is_sm100, reason="the Lamport kernel is SM100-only"
)


def _device() -> torch.device:
    return torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")


@cache_once
def _init_world():
    torch.cuda.set_device(_device())
    dist.init_process_group(backend="gloo")
    world_size = int(os.environ["WORLD_SIZE"])
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(world_size)),
        local_rank=int(os.environ["LOCAL_RANK"]),
        backend="nccl",
    )
    get_parallel().override_permanently(world_group=coord)
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    torch.cuda.set_stream(torch.cuda.Stream())
    return coord


@cache_once
def _weight() -> torch.Tensor:
    _init_world()
    g = torch.Generator(device=_device()).manual_seed(0)
    return 1.0 + 0.1 * torch.randn(
        HIDDEN, generator=g, device=_device(), dtype=torch.bfloat16
    )


def _inputs(rows: int, step: int) -> tuple[torch.Tensor, torch.Tensor]:
    rank = dist.get_rank()
    g = torch.Generator(device=_device()).manual_seed(1000 * step + rank)
    partial = torch.randn(rows, HIDDEN, generator=g, device=_device()).bfloat16()
    # -0.0 is the not-ready sentinel; a real -0.0 input must not stall the peers.
    partial.view(-1)[::101] = -0.0
    # The residual is replicated across TP ranks.
    g.manual_seed(1000 * step + 999)
    residual = torch.randn(rows, HIDDEN, generator=g, device=_device()).bfloat16()
    return partial, residual


def _reference(partial, residual, weight, group):
    parts = [torch.empty_like(partial) for _ in range(dist.get_world_size(group))]
    dist.all_gather(parts, partial, group=group)
    acc = torch.zeros_like(partial, dtype=torch.float32)
    for part in parts:
        acc = acc + part.float()
    if partial.shape[0] > MAX_ONESHOT_ROWS:
        # Two-shot gathers the reduced rows as BF16, so the residual add rounds twice.
        acc = acc.bfloat16().float()
    new_residual = (acc + residual.float()).bfloat16()
    x = new_residual.float()
    normed = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS)
    return (normed * weight.float()).bfloat16(), new_residual


def _assert_matches(got, want) -> None:
    """The residual is exact (fp32 rank-order sum, rounded as the path rounds); the
    norm differs from torch by the kernel's fast rsqrt."""
    torch.testing.assert_close(got[0], want[0], rtol=1.6e-2, atol=1e-2)
    assert_max_ulp(got[1], want[1], max_ulp=0)


def _assert_same_on_all_ranks(tensors, group) -> None:
    """TP ranks must hold bit-identical residuals and norm outputs, or they diverge."""
    for tensor in tensors:
        copies = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group))]
        dist.all_gather(copies, tensor, group=group)
        for copy in copies[1:]:
            assert torch.equal(copy.view(torch.int16), copies[0].view(torch.int16))


@torch.inference_mode()
def test_lamport_matches_torch_eager() -> None:
    """Back-to-back one-shot and two-shot calls of changing sizes on one workspace: a
    slot re-armed short of what its last launch wrote hands the next one-shot a stale
    payload (a residual mismatch) or a missing one (a hang)."""
    coord = _init_world()
    ws = warmup_ml4_lamport_workspace(hidden=HIDDEN, eps=EPS, tp_group=coord)
    assert ws is not None, "Lamport workspace did not build"
    for step, rows in enumerate(ROW_SEQUENCE):
        partial, residual = _inputs(rows, step)
        want = _reference(partial, residual, _weight(), coord.device_group)
        got = maybe_lamport_allreduce_add_rmsnorm(
            partial, residual, _weight(), EPS, tp_group=coord
        )
        assert got is not None, f"Lamport declined rows={rows}"
        _assert_matches(got, want)
        _assert_same_on_all_ranks(got, coord.device_group)


@torch.inference_mode()
def test_lamport_matches_torch_cuda_graph() -> None:
    """The same sequence replayed from one captured graph per row count: the slot comes
    from the device signal state, not from capture."""
    coord = _init_world()
    assert warmup_ml4_lamport_workspace(hidden=HIDDEN, eps=EPS, tp_group=coord)
    graphs = {}
    for rows in sorted(set(ROW_SEQUENCE)):
        partial, residual = _inputs(rows, step=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = maybe_lamport_allreduce_add_rmsnorm(
                partial, residual, _weight(), EPS, tp_group=coord
            )
        assert out is not None, f"Lamport declined rows={rows} under capture"
        graphs[rows] = (graph, partial, residual, out[0])

    for step, rows in enumerate(ROW_SEQUENCE, start=1):
        graph, partial, residual, normed = graphs[rows]
        new_partial, new_residual = _inputs(rows, step)
        want = _reference(new_partial, new_residual, _weight(), coord.device_group)
        partial.copy_(new_partial)
        residual.copy_(new_residual)
        graph.replay()
        _assert_matches((normed, residual), want)


@torch.inference_mode()
def test_lamport_twoshot_nvls_matches_torch() -> None:
    """The NVLS two-shot variant (switch-reduced, in no fixed rank order) on the same
    workspace, interleaved with the one-shot launches."""
    import cutlass

    from sglang.kernels.ops.communication.ml4_lamport import (
        _tp4_allreduce_fused_rms_kernel as _ar,
    )

    coord = _init_world()
    ws = warmup_ml4_lamport_workspace(hidden=HIDDEN, eps=EPS, tp_group=coord)
    if ws.multicast_base == 0:
        pytest.skip("no multicast address on this fabric")
    nvls = _ar.compile_fused_twoshot_for_rank(
        local_rank=ws.rank,
        world_size=ws.world,
        device_id=torch.cuda.current_device(),
        n=HIDDEN,
        eps=EPS,
        nvls=True,
    )
    for step, rows in enumerate([49, 1, 512, 64, 48, 300, 2]):
        partial, residual = _inputs(rows, step)
        want = _reference(partial, residual, _weight(), coord.device_group)
        if rows <= MAX_ONESHOT_ROWS:
            got = maybe_lamport_allreduce_add_rmsnorm(
                partial, residual, _weight(), EPS, tp_group=coord
            )
        else:
            out = torch.empty_like(partial)
            nvls(
                partial,
                residual,
                _weight(),
                out,
                residual,
                ws.peer_buffers,
                ws.peer_flags,
                ws.state,
                cutlass.Int64(ws.multicast_base),
                torch.cuda.current_stream().cuda_stream,
            )
            got = (out, residual)
        for g, w in zip(got, want):
            torch.testing.assert_close(g, w, rtol=1.6e-2, atol=1e-2)
        _assert_same_on_all_ranks(got, coord.device_group)


@cache_once
def _nvfp4_global_scale() -> torch.Tensor:
    # 0-d fp32, as the MoE's w13_input_scale_quant.
    return torch.tensor(64.0, dtype=torch.float32, device=_device())


class _Nvfp4Sink:
    """A routed-MoE stand-in that asks for the NVFP4 quant of every norm output."""

    def __init__(self, global_scale: torch.Tensor):
        self.global_scale = global_scale
        self.received = None

    def lamport_nvfp4_global_scale(self, x: torch.Tensor) -> torch.Tensor:
        return self.global_scale

    def accept_lamport_nvfp4(self, normed, x_fp4, x_sf) -> None:
        self.received = (normed, x_fp4, x_sf)


def _nvfp4_inputs(rows: int, step: int) -> tuple[torch.Tensor, torch.Tensor]:
    partial, residual = _inputs(rows, step)
    # Row 0, every rank: an all-zero scale block, one whose e4m3 scale rounds to zero
    # and one with a subnormal scale (global scale 64, row rms about 2.2).
    partial[0, :48] = 0
    residual[0, :16] = 0
    residual[0, 16:32] = 1e-4
    residual[0, 32:48] = 1e-3
    return partial, residual


def _assert_fp4_quantize_matches(received) -> None:
    from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
        quantize_hidden_states_fp4,
    )

    normed, x_fp4, x_sf = received
    want_fp4, want_sf = quantize_hidden_states_fp4(normed, _nvfp4_global_scale())
    assert x_fp4.dtype == want_fp4.dtype and x_fp4.shape == want_fp4.shape
    assert x_sf.dtype == want_sf.dtype and x_sf.shape == want_sf.shape
    assert torch.equal(x_fp4, want_fp4)
    assert torch.equal(x_sf.view(torch.uint8), want_sf.view(torch.uint8))


@torch.inference_mode()
def test_lamport_nvfp4_out_quant_matches_fp4_quantize() -> None:
    """The out-quant one-shot kernel's codes and scales are flashinfer fp4_quantize's
    (the separate routed-input quant) on its own norm output, bit for bit, eager and
    replayed from a graph; two-shot rows and other norm weights emit no quant."""
    from sglang.kernels.ops.communication.ml4_lamport import (
        register_nvfp4_out_quant_consumer,
    )

    coord = _init_world()
    assert warmup_ml4_lamport_workspace(hidden=HIDDEN, eps=EPS, tp_group=coord)
    weight = _weight().clone()
    sink = _Nvfp4Sink(_nvfp4_global_scale())
    register_nvfp4_out_quant_consumer(norm_weight=weight, consumer=sink)
    for step, rows in enumerate([1, 7, 48, 64, 3]):
        partial, residual = _nvfp4_inputs(rows, step)
        want = _reference(partial, residual, weight, coord.device_group)
        sink.received = None
        got = maybe_lamport_allreduce_add_rmsnorm(
            partial, residual, weight, EPS, tp_group=coord
        )
        _assert_matches(got, want)
        if rows > MAX_ONESHOT_ROWS:
            assert sink.received is None
            continue
        assert sink.received[0] is got[0]
        _assert_fp4_quantize_matches(sink.received)
        sink.received = None
        other_partial, other_residual = _inputs(rows, step + 100)
        maybe_lamport_allreduce_add_rmsnorm(
            other_partial, other_residual, _weight(), EPS, tp_group=coord
        )
        assert sink.received is None

    partial, residual = _nvfp4_inputs(32, step=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        normed, _ = maybe_lamport_allreduce_add_rmsnorm(
            partial, residual, weight, EPS, tp_group=coord
        )
    captured = sink.received
    for step in (1, 2):
        new_partial, new_residual = _nvfp4_inputs(32, step)
        want = _reference(new_partial, new_residual, weight, coord.device_group)
        partial.copy_(new_partial)
        residual.copy_(new_residual)
        graph.replay()
        _assert_matches((normed, residual), want)
        _assert_fp4_quantize_matches(captured)


@torch.inference_mode()
def test_lamport_workspace_falls_back_on_every_rank(monkeypatch) -> None:
    """A kernel compile failing on one rank makes every rank fall back: a rank falling
    back alone leaves its peers polling forever for the data it never publishes."""
    from sglang.kernels.ops.communication import ml4_lamport
    from sglang.kernels.ops.communication.ml4_lamport import (
        _tp4_allreduce_fused_rms_kernel as _ar,
    )

    coord = _init_world()
    compile_twoshot = _ar.compile_fused_twoshot_for_rank

    def fails_on_rank_1(**kwargs):
        if kwargs["local_rank"] == 1:
            raise RuntimeError("compile failed on rank 1 only")
        return compile_twoshot(**kwargs)

    monkeypatch.setattr(_ar, "compile_fused_twoshot_for_rank", fails_on_rank_1)
    assert (
        ml4_lamport._build_workspace(hidden=HIDDEN, eps=EPS, tp_group=coord, max_rows=4)
        is None
    )


@torch.inference_mode()
def test_lamport_declines_other_shapes() -> None:
    """Non-ML4 hidden sizes and batches above MAX_LAMPORT_ROWS take the generic path."""
    coord = _init_world()
    assert warmup_ml4_lamport_workspace(hidden=7168, eps=EPS, tp_group=coord) is None
    weight = torch.ones(7168, device=_device(), dtype=torch.bfloat16)
    x = torch.randn(4, 7168, device=_device()).bfloat16()
    assert (
        maybe_lamport_allreduce_add_rmsnorm(x, x.clone(), weight, EPS, tp_group=coord)
        is None
    )
    x = torch.randn(MAX_LAMPORT_ROWS + 1, HIDDEN, device=_device()).bfloat16()
    assert (
        maybe_lamport_allreduce_add_rmsnorm(
            x, x.clone(), _weight(), EPS, tp_group=coord
        )
        is None
    )


@torch.inference_mode()
def test_lamport_declines_unwarmed_group() -> None:
    """A TP group no model warmed up (every model but ML4) takes the generic path at ML4's shape."""
    coord = _init_world()
    # The real group's ranks and process group under another identity: only the opt-in differs.
    unwarmed = SimpleNamespace(
        rank_in_group=coord.rank_in_group,
        world_size=coord.world_size,
        device_group=coord.device_group,
    )
    partial, residual = _inputs(4, step=0)
    assert (
        maybe_lamport_allreduce_add_rmsnorm(
            partial, residual, _weight(), EPS, tp_group=unwarmed
        )
        is None
    )


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4, 8))
