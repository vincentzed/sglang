from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels import KernelBackend, get_fused_op_backend, set_fused_op_backend
from sglang.srt.layers.attention import vision
from sglang.srt.models import deepseek_v41_vit
from sglang.srt.models.deepseek_v41_vit import Aligner, ViT, encode_images
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _native_fused_ops():
    # These cases run on CPU; the fused kernels are CUDA-only.
    previous = get_fused_op_backend()
    set_fused_op_backend(KernelBackend.TORCH)
    yield
    set_fused_op_backend(previous)


class _VarlenSdpa(torch.nn.Module):
    """CPU stand-in for the varlen GPU kernels: attention stays inside each
    forward_metadata.cu_seqlens block."""

    def __init__(self, **_kwargs):
        super().__init__()

    def forward(self, q, k, v, *, forward_metadata, softmax_scale=None, **_kwargs):
        # [tokens, heads, head_dim] -> [heads, tokens, head_dim] per sequence.
        bounds = forward_metadata.cu_seqlens.tolist()
        outputs = [
            F.scaled_dot_product_attention(
                q[start:end].transpose(0, 1),
                k[start:end].transpose(0, 1),
                v[start:end].transpose(0, 1),
                scale=softmax_scale,
            ).transpose(0, 1)
            for start, end in zip(bounds[:-1], bounds[1:])
        ]
        return torch.cat(outputs)


def test_packed_images_match_per_image_encoding(monkeypatch, request):
    """A packed pass must keep each image's attention, RoPE positions and 2x2
    merge to itself, across pass boundaries, including grids that need padding."""
    override = get_context().override_server_args(mm_attention_backend="sdpa")
    override.install()
    request.addfinalizer(override.restore)
    monkeypatch.setitem(vision.QKV_BACKEND_IMPL, "sdpa", _VarlenSdpa)
    monkeypatch.setattr(
        deepseek_v41_vit, "_PACKED_ATTENTION_BACKENDS", frozenset({"sdpa"})
    )
    monkeypatch.setattr(deepseek_v41_vit, "_MAX_IMAGES_PER_PASS", 2)

    args = SimpleNamespace(
        vision_dim=32,
        vision_n_heads=2,
        vision_patch_size=2,
        vision_inter_dim=16,
        vision_n_layers=2,
        vision_rope_theta=10000.0,
        vision_downsample_ratio=2,
        dim=24,
    )
    torch.manual_seed(0)
    grids = [(3, 5), (4, 4), (1, 2)]
    patches = [torch.randn(h * w, 3, 2, 2) for h, w in grids]

    with (
        torch.no_grad(),
        get_parallel().override(
            tp_size=1, tp_rank=0, tp_group=None, attn_tp_size=1, attn_tp_rank=0
        ),
    ):
        vit, aligner = ViT(args).float(), Aligner(args).float()
        # Parallel linears allocate with torch.empty.
        for param in [*vit.parameters(), *aligner.parameters()]:
            param.normal_(std=0.1)
        packed = encode_images(
            vision=vit, aligner=aligner, patches=patches, grids=grids
        )
        per_image = [aligner(vit(p, h, w), h, w) for p, (h, w) in zip(patches, grids)]

    assert [t.shape for t in packed] == [t.shape for t in per_image]
    for got, want in zip(packed, per_image):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_encode_images_chunks_by_patch_budget(monkeypatch, request):
    """A pass stays within the largest captured bucket; an image larger than the
    whole budget still gets a pass of its own rather than an empty one."""
    override = get_context().override_server_args(mm_attention_backend="sdpa")
    override.install()
    request.addfinalizer(override.restore)
    monkeypatch.setitem(vision.QKV_BACKEND_IMPL, "sdpa", _VarlenSdpa)
    monkeypatch.setattr(
        deepseek_v41_vit, "_PACKED_ATTENTION_BACKENDS", frozenset({"sdpa"})
    )

    args = SimpleNamespace(
        vision_dim=32,
        vision_n_heads=2,
        vision_patch_size=2,
        vision_inter_dim=16,
        vision_n_layers=2,
        vision_rope_theta=10000.0,
        vision_downsample_ratio=2,
        dim=24,
    )
    torch.manual_seed(0)
    grids = [(3, 5), (4, 4), (1, 2)]
    patches = [torch.randn(h * w, 3, 2, 2) for h, w in grids]

    with (
        torch.no_grad(),
        get_parallel().override(
            tp_size=1, tp_rank=0, tp_group=None, attn_tp_size=1, attn_tp_rank=0
        ),
    ):
        vit, aligner = ViT(args).float(), Aligner(args).float()
        for param in [*vit.parameters(), *aligner.parameters()]:
            param.normal_(std=0.1)
        # The graph runner declines every replay, so passes run eagerly but
        # still carry the bucket sizes that cap their patch count.
        vit.cuda_graph_runner = SimpleNamespace(graphs={20: None}, run=lambda *a: None)
        packed_forward = vit.forward_packed
        per_image = [aligner(vit(p, h, w), h, w) for p, (h, w) in zip(patches, grids)]
        passes = []

        def spy(pass_patches, *, grids):
            passes.append(list(grids))
            return packed_forward(pass_patches, grids=grids)

        monkeypatch.setattr(vit, "forward_packed", spy)
        packed = encode_images(
            vision=vit, aligner=aligner, patches=patches, grids=grids
        )
        assert passes == [[(3, 5)], [(4, 4), (1, 2)]]

        vit.cuda_graph_runner = SimpleNamespace(graphs={10: None}, run=lambda *a: None)
        passes.clear()
        encode_images(vision=vit, aligner=aligner, patches=patches, grids=grids)
        assert passes == [[(3, 5)], [(4, 4)], [(1, 2)]]

    for got, want in zip(packed, per_image):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
