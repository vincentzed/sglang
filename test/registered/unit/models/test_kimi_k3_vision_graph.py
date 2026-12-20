import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.models.kimi_k3_vl import KimiK3VisionTower, _resolve_grid_thw_list
from sglang.srt.multimodal.kimi_k3_vit_cuda_graph_runner import (
    KimiK3ViTCudaGraphRunner,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

# Kimi-K3.1-Pro's tower structure at a size a unit test can check tightly.
TINY_VISION = dict(
    patch_size=14,
    init_pos_emb_height=64,
    init_pos_emb_width=64,
    init_pos_emb_time=4,
    pos_emb_type="divided_fixed",
    pos_emb_interpolation_mode="bilinear",
    patch_embed_proj_bias=False,
    merge_kernel_size=(2, 2),
    merge_type="sd2_tpool",
    vt_hidden_size=128,
    vt_num_attention_heads=2,
    vt_num_hidden_layers=3,
    num_hidden_layers=3,
    vt_intermediate_size=256,
    qkv_hidden_size=192,
    norm_type="rmsnorm",
    activation_func="gelu_pytorch_tanh",
    attn_bias=False,
    linear_bias=False,
)


KIMI_K3_SIZES = dict(
    vt_hidden_size=1024,
    vt_num_attention_heads=12,
    vt_num_hidden_layers=27,
    num_hidden_layers=27,
    vt_intermediate_size=4096,
    qkv_hidden_size=1536,
)


@pytest.fixture(autouse=True)
def runtime_context():
    with (
        get_context().override_server_args(),
        get_parallel().override(tp_group=None),
    ):
        yield


def _build_tower(config):
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        tower = KimiK3VisionTower(SimpleNamespace(**config)).cuda().eval()
    finally:
        torch.set_default_dtype(dtype)
    with torch.no_grad():
        for name, parameter in tower.named_parameters():
            if "norm" in name:
                parameter.fill_(1)
            else:
                parameter.normal_(std=0.02)
    return tower


def _inputs(grids):
    pixel_values = torch.cat(
        [
            torch.randn(t * h * w, 3, 14, 14, device="cuda", dtype=torch.bfloat16)
            for t, h, w in grids
        ]
    )
    grid_thws = torch.tensor(grids, dtype=torch.int64, device="cuda")
    return pixel_values, grid_thws


def _eager_encode(tower, pixel_values, grid_thws):
    grid_thw_list = _resolve_grid_thw_list(grid_thws)
    metadata = tower.prepare_forward_metadata(
        grid_thws,
        grid_thw_list=grid_thw_list,
        total_tokens=pixel_values.shape[0],
        dtype=pixel_values.dtype,
    )
    return tower._encode(
        pixel_values,
        grid_thws,
        grid_thw_list=grid_thw_list,
        forward_metadata=metadata,
    )


def _assert_equivalent(actual, expected, rtol, atol):
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    cosine = torch.nn.functional.cosine_similarity(
        actual.float().flatten(), expected.float().flatten(), dim=0
    )
    assert cosine > 0.999


@pytest.mark.parametrize("grid", [(1, 18, 18), (1, 36, 36)])
@torch.inference_mode()
def test_graph_replay_matches_eager(grid) -> None:
    torch.manual_seed(0)
    # A graph resolves FA4 for every bucket; pin both sides to one kernel so
    # this case measures capture and replay, not FA4-vs-Triton rounding.
    with get_context().override_server_args(mm_attention_backend="triton_attn"):
        tower = _build_tower(TINY_VISION)
        pixel_values, grid_thws = _inputs([grid])
        grid_thw_list = _resolve_grid_thw_list(grid_thws)
        expected = _eager_encode(tower, pixel_values, grid_thws)
        runner = KimiK3ViTCudaGraphRunner(
            tower, capacity=4, min_hits=1, max_seqlen=6144
        )
        actual = runner.run(pixel_values, grid_thws, grid_thw_list)
        torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.01)

    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ]
    ) as profile:
        runner.run(pixel_values, grid_thws, grid_thw_list)
        torch.cuda.synchronize()
    events = {event.key: event.count for event in profile.key_averages()}
    assert events["cudaGraphLaunch"] == 1
    assert "aten::linear" not in events


@torch.inference_mode()
def test_graph_replay_repacks_mixed_grids() -> None:
    torch.manual_seed(0)
    tower = _build_tower(TINY_VISION)
    grids = [(1, 18, 18), (1, 36, 36), (1, 18, 36)]
    pixel_values, grid_thws = _inputs(grids)
    expected = _eager_encode(tower, pixel_values, grid_thws)
    runner = KimiK3ViTCudaGraphRunner(tower, capacity=4, min_hits=1, max_seqlen=6144)
    actual = runner.run(pixel_values, grid_thws, _resolve_grid_thw_list(grid_thws))
    # The bucket's max_seqlen can pick FA4 where the eager shape picks Triton.
    _assert_equivalent(actual, expected, rtol=0.05, atol=0.05)


@torch.inference_mode()
def test_graph_chunking_overflow_and_output_stability() -> None:
    torch.manual_seed(0)
    tower = _build_tower(TINY_VISION)
    runner = KimiK3ViTCudaGraphRunner(tower, capacity=4, min_hits=1, max_seqlen=1536)
    # Nine images exceed the image count and token budget of one replay.
    grids = [(1, 18, 18)] * 9
    pixel_values, grid_thws = _inputs(grids)
    expected = _eager_encode(tower, pixel_values, grid_thws)
    actual = runner.run(pixel_values, grid_thws, _resolve_grid_thw_list(grid_thws))
    _assert_equivalent(actual, expected, rtol=0.05, atol=0.05)

    # Later replays must not overwrite outputs already handed to the caller.
    snapshot = actual.clone()
    other_pixel_values, other_grid_thws = _inputs([(1, 36, 36)])
    runner.run(
        other_pixel_values, other_grid_thws, _resolve_grid_thw_list(other_grid_thws)
    )
    torch.testing.assert_close(actual, snapshot, rtol=0, atol=0)

    # Above the largest bucket the runner stays eager.
    overflow_pixel_values, overflow_grid_thws = _inputs([(1, 40, 40)])
    overflow_expected = _eager_encode(tower, overflow_pixel_values, overflow_grid_thws)
    overflow_actual = runner.run(
        overflow_pixel_values,
        overflow_grid_thws,
        _resolve_grid_thw_list(overflow_grid_thws),
    )
    torch.testing.assert_close(overflow_actual, overflow_expected, rtol=0, atol=0)


@torch.inference_mode()
def test_graph_matches_eager_at_kimi_k3_shapes() -> None:
    torch.manual_seed(0)
    tower = _build_tower({**TINY_VISION, **KIMI_K3_SIZES})
    grids = [(1, 18, 18), (1, 36, 36)]
    pixel_values, grid_thws = _inputs(grids)
    expected = _eager_encode(tower, pixel_values, grid_thws)
    runner = KimiK3ViTCudaGraphRunner(tower, capacity=4, min_hits=1, max_seqlen=6144)
    actual = runner.run(pixel_values, grid_thws, _resolve_grid_thw_list(grid_thws))
    # Real widths: bf16 GEMM tiles change with the padded row count, so a 27-layer
    # tower drifts by ~1% of the output std while wrong boundaries drift by ~38%.
    _assert_equivalent(actual, expected, rtol=0.2, atol=0.2)


def test_graphs_stay_off_when_auto_resolves_to_sdpa(monkeypatch) -> None:
    # SDPA reads Python segment bounds that capture bakes and replay cannot
    # rewrite, so auto must only enable graphs where the resolver picks FA4.
    tower = SimpleNamespace(
        encoder=SimpleNamespace(attention_backend="auto"), device=torch.device("cuda")
    )
    runner = KimiK3ViTCudaGraphRunner(tower, capacity=4, min_hits=1, max_seqlen=6144)
    monkeypatch.setattr("sglang.srt.models.kimi_k3_vl._is_fa4_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))
    assert not runner.enabled
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=None: (10, 3)
    )
    assert runner.enabled


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
