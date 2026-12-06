"""Bucketed full-tower CUDA graphs for the Kimi K3 vision encoder."""

from __future__ import annotations

import logging
from collections import OrderedDict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import msgspec
import torch

from sglang.srt.layers.attention.vision import VisionAttentionMetadata
from sglang.srt.model_executor.runner_utils.pool import (
    get_or_create_global_graph_capture_stream,
    get_or_create_global_graph_memory_pool,
    graph_pool_capture_scope,
    graph_pool_replay_scope,
)

if TYPE_CHECKING:
    from sglang.srt.models.kimi_k3_vl import (
        GridTHW,
        KimiK3VisionForwardMetadata,
        KimiK3VisionTower,
    )

logger = logging.getLogger(__name__)

# Patch counts of common even grids, spaced so a bucket adds under ~25% padding.
_BUCKETS = (
    256,
    320,
    400,
    484,
    576,
    720,
    900,
    1024,
    1296,
    1600,
    1936,
    2304,
    2916,
    3600,
    4096,
    5184,
    6400,
    8192,
    10240,
    12288,
    16384,
)
# Bounds the attention metadata buffers and the staged pixels of one replay.
_MAX_IMAGES_PER_GRAPH = 8


class _CapturedVisionGraph(msgspec.Struct, frozen=True):
    graph: torch.cuda.CUDAGraph
    pixels: torch.Tensor
    position_embeddings: torch.Tensor
    rope_freqs_cis: torch.Tensor
    attention: VisionAttentionMetadata
    metadata: KimiK3VisionForwardMetadata
    output: torch.Tensor


class KimiK3ViTCudaGraphRunner:
    """One graph per (patch-count bucket, image count); replay rewrites the
    sequence boundaries, position embeddings and 2D RoPE tables in place."""

    def __init__(
        self,
        tower: KimiK3VisionTower,
        *,
        capacity: int,
        min_hits: int,
        max_seqlen: int | None = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        if min_hits <= 0:
            raise ValueError(f"min_hits must be positive, got {min_hits}")
        if max_seqlen is not None and max_seqlen <= 0:
            raise ValueError(f"max_seqlen must be positive, got {max_seqlen}")
        self.tower = tower
        self.capacity = capacity
        self.min_hits = min_hits
        self.max_seqlen = max_seqlen
        self.buckets = tuple(
            bucket for bucket in _BUCKETS if max_seqlen is None or bucket <= max_seqlen
        )
        self.graphs: dict[tuple[int, int], _CapturedVisionGraph] = {}
        self.seen: OrderedDict[tuple[int, int], int] = OrderedDict()
        self.failed_buckets: set[tuple[int, int]] = set()
        self._graph_memory_pool: Any = None
        self._capacity_logged = False
        self._unsupported_logged = False
        self._seqlens_cache: dict[
            tuple[int, int, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor]
        ] = {}
        logger.info(
            "Kimi-K3 ViT CUDA graph: buckets=%s capacity=%d min_hits=%d max_seqlen=%s",
            self.buckets,
            capacity,
            min_hits,
            max_seqlen,
        )

    @property
    def enabled(self) -> bool:
        from sglang.srt.models.kimi_k3_vl import _resolve_mm_attention_backend

        # SDPA reads Python segment bounds that a shared bucket cannot rewrite.
        resolved = _resolve_mm_attention_backend(
            self.tower.encoder.attention_backend,
            max_seqlen=1,
            total_tokens=1,
            device=self.tower.device,
            cuda_graph=True,
        )
        return resolved in ("triton_attn", "fa4")

    def _bucket_for(self, tokens: int) -> int | None:
        return next((bucket for bucket in self.buckets if tokens <= bucket), None)

    def _record_hit(self, key: tuple[int, int]) -> int:
        count = self.seen.pop(key, 0) + 1
        self.seen[key] = count
        seen_capacity = max(self.capacity * 8, self.capacity)
        if len(self.seen) > seen_capacity:
            self.seen.popitem(last=False)
        return count

    def _run_eager(
        self,
        pixel_values: torch.Tensor,
        grid_thws: torch.Tensor,
        grid_thw_list: Sequence[Sequence[int]],
    ) -> torch.Tensor:
        metadata = self.tower.prepare_forward_metadata(
            grid_thws,
            grid_thw_list=grid_thw_list,
            total_tokens=pixel_values.shape[0],
            dtype=pixel_values.dtype,
        )
        return self.tower._encode(
            pixel_values,
            grid_thws,
            grid_thw_list=grid_thw_list,
            forward_metadata=metadata,
        )

    def _capture(self, bucket: int, slots: int) -> _CapturedVisionGraph:
        from sglang.kernels.ops.attention.vision_rope import (
            can_use_fused_qk_complex_rope,
        )
        from sglang.srt.models.kimi_k3_vl import (
            KimiK3VisionForwardMetadata,
            _resolve_mm_attention_backend,
        )

        tower = self.tower
        weight = tower.patch_embed.proj.weight
        device = weight.device
        patch = tower.patch_size
        hidden = weight.shape[0]
        rope_dim = tower.encoder.rope_2d.dim
        pixels = torch.zeros(
            (bucket, 3, patch, patch), dtype=weight.dtype, device=device
        )
        position_embeddings = torch.zeros(
            (bucket, hidden), dtype=weight.dtype, device=device
        )
        rope_freqs_cis = torch.zeros(
            (bucket, rope_dim // 2), dtype=torch.complex64, device=device
        )
        use_fused_rope = can_use_fused_qk_complex_rope(
            dtype=weight.dtype, device=device, freqs_cis=rope_freqs_cis
        )
        cu_seqlens = torch.zeros(slots + 1, dtype=torch.int32, device=device)
        cu_seqlens[1:] = bucket
        seq_lens = torch.zeros(slots, dtype=torch.int32, device=device)
        seq_lens[0] = bucket
        attention = VisionAttentionMetadata(
            cu_seqlens=cu_seqlens, seq_lens=seq_lens, max_seqlen=bucket
        )
        metadata = KimiK3VisionForwardMetadata(
            grid_thw_list=((1, bucket, 1),),
            segment_bounds=((0, bucket),),
            rope_freqs_cis=rope_freqs_cis,
            attention=attention,
            use_fused_rope=use_fused_rope,
            selected_attention_backend=_resolve_mm_attention_backend(
                tower.encoder.attention_backend,
                max_seqlen=bucket,
                total_tokens=bucket,
                device=device,
                cuda_graph=True,
            ),
            position_embeddings=position_embeddings,
        )
        grid_thws = torch.zeros((1, 3), dtype=torch.int64, device=device)

        def encode() -> torch.Tensor:
            return tower._encode(
                pixels,
                grid_thws,
                grid_thw_list=metadata.grid_thw_list,
                forward_metadata=metadata,
            )

        allocated_before = torch.cuda.memory_allocated(device)
        if self._graph_memory_pool is None:
            self._graph_memory_pool = get_or_create_global_graph_memory_pool(torch.cuda)
        stream = get_or_create_global_graph_capture_stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                encode()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_memory_pool, stream=stream):
            output = encode()
        torch.cuda.synchronize(device)
        entry = _CapturedVisionGraph(
            graph=graph,
            pixels=pixels,
            position_embeddings=position_embeddings,
            rope_freqs_cis=rope_freqs_cis,
            attention=attention,
            metadata=metadata,
            output=output,
        )
        logger.info(
            "Captured Kimi-K3 ViT CUDA graph: bucket=%d slots=%d graphs=%d/%d "
            "allocated_delta_mib=%.1f allocated_total_mib=%.1f",
            bucket,
            slots,
            len(self.graphs) + 1,
            self.capacity,
            (torch.cuda.memory_allocated(device) - allocated_before) / 2**20,
            torch.cuda.memory_allocated(device) / 2**20,
        )
        return entry

    def _get_device_seqlens(
        self,
        bucket: int,
        slots: int,
        lengths: tuple[int, ...],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = (bucket, slots, lengths)
        cached = self._seqlens_cache.get(key)
        if cached is not None:
            return cached
        # The tail after the last image is one padding sequence; remaining
        # sequence slots are empty and read nothing.
        n = sum(lengths)
        seq_lens_list = [*lengths, bucket - n, *([0] * (slots - len(lengths) - 1))]
        cu = [0]
        for length in seq_lens_list:
            cu.append(cu[-1] + length)
        pair = (
            torch.tensor(seq_lens_list, dtype=torch.int32, device=device),
            torch.tensor(cu, dtype=torch.int32, device=device),
        )
        if len(self._seqlens_cache) >= 256:
            self._seqlens_cache.clear()
        self._seqlens_cache[key] = pair
        return pair

    def _run_graph(
        self,
        entry: _CapturedVisionGraph,
        pixels: torch.Tensor,
        grid_thws: torch.Tensor,
        grids: Sequence[GridTHW],
    ) -> torch.Tensor:
        tower = self.tower
        n = pixels.shape[0]
        bucket = entry.pixels.shape[0]
        device = entry.pixels.device
        entry.pixels[:n].copy_(pixels)
        if n < bucket:
            entry.pixels[n:].zero_()
            entry.position_embeddings[n:].zero_()

        pos_emb = tower.patch_embed.pos_emb
        rope_2d = tower.encoder.rope_2d
        lengths: list[int] = []
        offset = 0
        for t, h, w in grids:
            length = t * h * w
            entry.position_embeddings[offset : offset + length].copy_(
                pos_emb._position_embedding(t, h, w)
            )
            entry.rope_freqs_cis[offset : offset + length].copy_(
                rope_2d.freqs_cis_for_grid(t, h, w, device)
            )
            offset += length
            lengths.append(length)

        slots = entry.attention.seq_lens.shape[0]
        seq_lens, cu_seqlens = self._get_device_seqlens(
            bucket, slots, tuple(lengths), device
        )
        entry.attention.seq_lens.copy_(seq_lens)
        entry.attention.cu_seqlens.copy_(cu_seqlens)
        with graph_pool_replay_scope():
            entry.graph.replay()
            # Hidden states outlive this call: the merger runs on them and the
            # next replay overwrites the graph's output buffer.
            return entry.output[:n].clone()

    def _run_chunk(
        self,
        pixels: torch.Tensor,
        grid_thws: torch.Tensor,
        grids: Sequence[GridTHW],
    ) -> torch.Tensor:
        bucket = self._bucket_for(pixels.shape[0])
        # An empty sequence slot still launches a full attention grid, so a
        # single image must not replay a graph captured for eight.
        key = None if bucket is None else (bucket, len(grids) + 1)
        entry = None if key is None else self.graphs.get(key)
        if entry is None:
            if key is None:
                # Larger than every bucket: the eager path owns the fallback.
                return self._run_eager(pixels, grid_thws, grids)
            if key in self.failed_buckets or self._record_hit(key) < self.min_hits:
                return self._run_eager(pixels, grid_thws, grids)
            if len(self.graphs) >= self.capacity:
                if not self._capacity_logged:
                    logger.warning(
                        "Kimi-K3 ViT CUDA graph cache reached capacity=%d; "
                        "new buckets use eager fallback to bound HBM",
                        self.capacity,
                    )
                    self._capacity_logged = True
                return self._run_eager(pixels, grid_thws, grids)
            with graph_pool_capture_scope():
                try:
                    entry = self._capture(bucket, key[1])
                except Exception:
                    self.failed_buckets.add(key)
                    logger.exception(
                        "Kimi-K3 ViT CUDA graph capture failed for bucket=%d "
                        "slots=%d; using eager fallback",
                        bucket,
                        key[1],
                    )
                    return self._run_eager(pixels, grid_thws, grids)
            self.graphs[key] = entry
        return self._run_graph(entry, pixels, grid_thws, grids)

    def run(
        self,
        pixel_values: torch.Tensor,
        grid_thws: torch.Tensor,
        grid_thw_list: Sequence[Sequence[int]],
    ) -> torch.Tensor:
        if not self.enabled or not self.buckets:
            if not self._unsupported_logged:
                logger.info(
                    "Kimi-K3 ViT CUDA graph needs triton_attn or fa4; %s uses eager",
                    self.tower.encoder.attention_backend,
                )
                self._unsupported_logged = True
            return self._run_eager(pixel_values, grid_thws, grid_thw_list)

        grids = [(int(t), int(h), int(w)) for t, h, w in grid_thw_list]
        max_bucket = self.buckets[-1]
        outputs = []
        start = 0
        first = 0
        chunk: list[GridTHW] = []
        chunk_tokens = 0
        for index, grid in enumerate(grids):
            tokens = grid[0] * grid[1] * grid[2]
            if chunk and (
                len(chunk) >= _MAX_IMAGES_PER_GRAPH
                or chunk_tokens + tokens > max_bucket
            ):
                outputs.append(
                    self._run_chunk(
                        pixel_values[start : start + chunk_tokens],
                        grid_thws[first:index],
                        chunk,
                    )
                )
                start += chunk_tokens
                first = index
                chunk = []
                chunk_tokens = 0
            chunk.append(grid)
            chunk_tokens += tokens
        if chunk:
            outputs.append(
                self._run_chunk(
                    pixel_values[start : start + chunk_tokens],
                    grid_thws[first:],
                    chunk,
                )
            )
        if not outputs:
            return self._run_eager(pixel_values, grid_thws, grids)
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
