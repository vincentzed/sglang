"""Bucketed CUDA graphs for the rank-local DeepSeek V4.1 vision encoder."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.srt.layers.attention.vision import (
    VisionAttentionMetadata,
    prepare_vision_attention_metadata,
)
from sglang.srt.model_executor.runner_utils.pool import (
    get_or_create_global_graph_capture_stream,
    get_or_create_global_graph_memory_pool,
    graph_pool_capture_scope,
    graph_pool_replay_scope,
)

if TYPE_CHECKING:
    from sglang.srt.models.deepseek_v41_vit import ViT


class _CapturedVisionGraph(msgspec.Struct, frozen=True):
    graph: torch.cuda.CUDAGraph
    patches: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor
    metadata: VisionAttentionMetadata
    output: torch.Tensor


class DeepseekV41ViTCudaGraphRunner:
    """Replays one graph per patch-count bucket for any packing of images.

    A graph is captured with ``max_images`` image sequences plus one trailing
    padding sequence, all sized to the bucket. ``run`` rewrites the sequence
    boundaries, 2D RoPE tables and input rows in place, so an image of any grid
    that fits the bucket reuses the same graph.
    """

    def __init__(
        self,
        vit: ViT,
        num_patch_buckets: Sequence[int],
        *,
        max_images: int,
    ) -> None:
        assert not vit.training
        weight = vit.patch_embed.proj.weight
        assert weight.is_cuda
        assert num_patch_buckets and min(num_patch_buckets) > 0
        assert max_images > 0
        assert all(
            block.attn.qkv_backend_name in ("fa3", "fa4", "triton_attn")
            for block in vit.blocks
        ), "DeepSeek vision graphs require device-side sequence lengths"
        self.vit = vit
        self.max_images = max_images
        self.graphs: dict[int, _CapturedVisionGraph] = {}
        pool = get_or_create_global_graph_memory_pool(torch.cuda)
        stream = get_or_create_global_graph_capture_stream()
        with graph_pool_capture_scope():
            for bucket in sorted(set(num_patch_buckets)):
                patches = weight.new_zeros((bucket, weight.shape[1]))
                cos = torch.ones(
                    (bucket, 1, vit.rope_dim),
                    dtype=torch.float32,
                    device=weight.device,
                )
                sin = torch.zeros_like(cos)
                cu_seqlens = torch.zeros(
                    self.max_images + 2, dtype=torch.int32, device=weight.device
                )
                cu_seqlens[1] = bucket
                metadata = prepare_vision_attention_metadata(
                    cu_seqlens, weight.device, max_seqlen=bucket
                )
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(2):
                        vit.forward_with_metadata(patches, cos, sin, metadata)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool, stream=stream):
                    output = vit.forward_with_metadata(patches, cos, sin, metadata)
                self.graphs[bucket] = _CapturedVisionGraph(
                    graph, patches, cos, sin, metadata, output
                )

    def run(
        self, patches: torch.Tensor, grids: list[tuple[int, int]]
    ) -> torch.Tensor | None:
        from sglang.srt.models.deepseek_v41_vit import get_vision_cos_sin

        assert not self.vit.training
        if len(grids) > self.max_images:
            return None
        n = patches.shape[0]
        bucket = next((size for size in self.graphs if n <= size), None)
        if bucket is None:
            return None
        entry = self.graphs[bucket]
        entry.patches[:n].copy_(patches.flatten(1))
        entry.patches[n:].zero_()
        cos_sin = [
            get_vision_cos_sin(n_h, n_w, self.vit.rope_dim, self.vit.rope_theta)
            for n_h, n_w in grids
        ]
        entry.cos[:n].copy_(torch.cat([c for c, _ in cos_sin]))
        entry.sin[:n].copy_(torch.cat([s for _, s in cos_sin]))
        lengths = [n_h * n_w for n_h, n_w in grids]
        # The tail after the last image is one padding sequence; the remaining
        # sequence slots are empty and read nothing.
        seq_lens = lengths + [bucket - n] + [0] * (self.max_images - len(grids))
        entry.metadata.seq_lens.copy_(torch.tensor(seq_lens, dtype=torch.int32))
        entry.metadata.cu_seqlens.copy_(
            torch.tensor([0, *torch.tensor(seq_lens).cumsum(0).tolist()], dtype=torch.int32)
        )
        with graph_pool_replay_scope():
            entry.graph.replay()
            # Image embeddings outlive this call in the multimodal cache.
            return entry.output[:n].clone()
