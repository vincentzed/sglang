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
    """One graph per patch-count bucket; replay rewrites sequence boundaries,
    2D RoPE tables and input rows in place for any packing that fits."""

    def __init__(
        self,
        vit: ViT,
        num_patch_buckets: Sequence[int],
        *,
        max_images: int,
    ) -> None:
        from sglang.srt.models.deepseek_v41_vit import PACKED_ATTENTION_BACKENDS

        assert not vit.training
        weight = vit.patch_embed.proj.weight
        assert weight.is_cuda
        assert num_patch_buckets and min(num_patch_buckets) > 0
        assert max_images > 0
        assert all(
            block.attn.qkv_backend_name in PACKED_ATTENTION_BACKENDS
            for block in vit.blocks
        ), "DeepSeek vision graphs require device-side sequence lengths"
        self.vit = vit
        self.max_images = max_images
        self.graphs: dict[int, _CapturedVisionGraph] = {}
        self._device = weight.device
        self._seqlens_cache: dict[
            tuple[int, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor]
        ] = {}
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
                cu_seqlens[1:] = bucket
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

    def _get_device_seqlens(
        self, bucket: int, lengths: tuple[int, ...]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (bucket, lengths)
        cached = self._seqlens_cache.get(key)
        if cached is not None:
            return cached
        # The tail after the last image is one padding sequence; remaining
        # sequence slots are empty and read nothing.
        n = sum(lengths)
        seq_lens_list = [
            *lengths,
            bucket - n,
            *([0] * (self.max_images - len(lengths))),
        ]
        cu = [0]
        for length in seq_lens_list:
            cu.append(cu[-1] + length)
        pair = (
            torch.tensor(seq_lens_list, dtype=torch.int32, device=self._device),
            torch.tensor(cu, dtype=torch.int32, device=self._device),
        )
        if len(self._seqlens_cache) >= 256:
            self._seqlens_cache.clear()
        self._seqlens_cache[key] = pair
        return pair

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
        if n < bucket:
            entry.patches[n:].zero_()
        offset = 0
        lengths: list[int] = []
        for n_h, n_w in grids:
            cos, sin = get_vision_cos_sin(
                n_h, n_w, self.vit.rope_dim, self.vit.rope_theta, self._device
            )
            length = n_h * n_w
            entry.cos[offset : offset + length].copy_(cos)
            entry.sin[offset : offset + length].copy_(sin)
            offset += length
            lengths.append(length)
        seq_lens, cu_seqlens = self._get_device_seqlens(bucket, tuple(lengths))
        entry.metadata.seq_lens.copy_(seq_lens)
        entry.metadata.cu_seqlens.copy_(cu_seqlens)
        with graph_pool_replay_scope():
            entry.graph.replay()
            # Image embeddings outlive this call in the multimodal cache.
            return entry.output[:n].clone()
