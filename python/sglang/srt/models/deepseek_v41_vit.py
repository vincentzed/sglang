"""DeepSeek-V4.1 vision tower and aligner."""

from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.attention.vision import (
    VisionAttention,
    VisionAttentionMetadata,
    prepare_vision_attention_metadata,
)
from sglang.srt.layers.layernorm import RMSNorm

if TYPE_CHECKING:
    from sglang.srt.multimodal.deepseek_v41_vit_cuda_graph_runner import (
        DeepseekV41ViTCudaGraphRunner,
    )

# Backends that split attention by forward_metadata.cu_seqlens; SDPA ignores it.
PACKED_ATTENTION_BACKENDS = frozenset({"fa3", "fa4", "triton_attn"})
# Bounds peak memory on many-image calls; small-image speedup levels off by 8.
_MAX_IMAGES_PER_PASS = 8


def _rms_norm(dim: int) -> RMSNorm:
    # The checkpoint stores these weights in bf16, and the fused kernel needs the
    # weight in the input dtype; the model dtype gives exactly that.
    return RMSNorm(dim, eps=1e-6)


@lru_cache(16)
def get_vision_cos_sin(
    n_h: int,
    n_w: int,
    dim: int,
    theta: float,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    hpos = torch.arange(n_h).unsqueeze(1).expand(n_h, n_w)
    wpos = torch.arange(n_w).unsqueeze(0).expand(n_h, n_w)
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    freqs = freqs.flatten(1)
    cos = freqs.cos().unsqueeze(1)
    sin = freqs.sin().unsqueeze(1)
    if device is not None:
        cos = cos.to(device).contiguous()
        sin = sin.to(device).contiguous()
    return cos, sin


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    dtype = x.dtype
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)


class PatchEmbed(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.proj = nn.Linear(3 * args.vision_patch_size**2, args.vision_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.flatten(1))


def _fused_rope_supported(q, k, cos, sin) -> bool:
    # The fused kernel assumes 64-wide heads and [tokens, 1, 32] fp32 tables.
    return (
        q.is_cuda
        and torch.version.hip is None
        and q.ndim == k.ndim == 3
        and q.shape == k.shape
        and q.shape[0] > 0
        and q.shape[1] > 0
        and not any(t.requires_grad for t in (q, k, cos, sin))
        and q.device == k.device == cos.device == sin.device
        and q.shape[-1] == 64
        and q.stride(-1) == k.stride(-1) == 1
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.dtype == k.dtype
        and cos.dtype == sin.dtype == torch.float32
        and cos.is_contiguous()
        and sin.is_contiguous()
        and cos.shape == sin.shape == (q.shape[0], 1, 32)
    )


def apply_vision_rotary(q, k, position_embeddings, x_shape):
    # The reference pairs the two halves of each head, with FP32 arithmetic.
    cos, sin = position_embeddings
    if _fused_rope_supported(q, k, cos, sin):
        from sglang.srt.models.dsv41_vision_rope import apply_fused_vision_rope

        return apply_fused_vision_rope(q, k, cos, sin)
    return apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)


class Attention(VisionAttention):
    def __init__(self, args):
        super().__init__(
            embed_dim=args.vision_dim,
            num_heads=args.vision_n_heads,
            projection_size=args.vision_dim,
            use_qkv_parallel=True,
            use_data_parallel=True,
            customized_position_embedding_applier=apply_vision_rotary,
            allow_strided_qkv=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        metadata: VisionAttentionMetadata,
    ) -> torch.Tensor:
        return (
            super()
            .forward(
                x,
                position_embeddings=(cos, sin),
                forward_metadata=metadata,
            )
            .squeeze(0)
        )


class MLP(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.w1 = nn.Linear(args.vision_dim, 2 * args.vision_inter_dim, bias=False)
        self.w2 = nn.Linear(args.vision_inter_dim, args.vision_dim, bias=False)
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(self.act_fn(self.w1(x)))


class Block(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.norm1 = _rms_norm(args.vision_dim)
        self.attn = Attention(args)
        self.norm2 = _rms_norm(args.vision_dim)
        self.mlp = MLP(args)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        metadata: VisionAttentionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            x, residual = self.norm1(x), x
        else:
            x, residual = self.norm1(x, residual)
        x = self.attn(x, cos, sin, metadata)
        x, residual = self.norm2(x, residual)
        return self.mlp(x), residual


class ViT(nn.Module):
    """DeepSeek ViT: full bidirectional attention within each image, with 2D RoPE."""

    def __init__(self, args):
        super().__init__()
        self.rope_dim = args.vision_dim // args.vision_n_heads // 2
        self.rope_theta = args.vision_rope_theta
        self.patch_embed = PatchEmbed(args)
        self.blocks = nn.ModuleList([Block(args) for _ in range(args.vision_n_layers)])
        self.norm = _rms_norm(args.vision_dim)
        self.cuda_graph_runner: DeepseekV41ViTCudaGraphRunner | None = None

    def capture_cuda_graphs(self, num_patch_buckets: Sequence[int]) -> None:
        from sglang.srt.multimodal.deepseek_v41_vit_cuda_graph_runner import (
            DeepseekV41ViTCudaGraphRunner,
        )

        self.cuda_graph_runner = DeepseekV41ViTCudaGraphRunner(
            self, num_patch_buckets, max_images=_MAX_IMAGES_PER_PASS
        )

    @property
    def attention_backend(self) -> str:
        return self.blocks[0].attn.qkv_backend_name

    @property
    def max_pack_patches(self) -> int | None:
        """Largest patch count a captured graph replays; None without graphs."""
        if self.cuda_graph_runner is None:
            return None
        return max(self.cuda_graph_runner.graphs, default=None)

    def forward(self, patches: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        assert patches.shape[0] == n_h * n_w
        return self.forward_packed(patches, grids=[(n_h, n_w)])

    def forward_packed(
        self, patches: torch.Tensor, grids: list[tuple[int, int]]
    ) -> torch.Tensor:
        """Encode images whose patches are concatenated row-wise in ``grids`` order."""
        assert patches.shape[0] == sum(n_h * n_w for n_h, n_w in grids)
        if self.cuda_graph_runner is not None:
            output = self.cuda_graph_runner.run(patches, grids)
            if output is not None:
                return output
        cos, sin, metadata = self._prepare_attention(patches.device, grids)
        return self.forward_with_metadata(patches, cos, sin, metadata)

    def _prepare_attention(
        self, device: torch.device, grids: list[tuple[int, int]]
    ) -> tuple[torch.Tensor, torch.Tensor, VisionAttentionMetadata]:
        tables = [
            get_vision_cos_sin(n_h, n_w, self.rope_dim, self.rope_theta, device)
            for n_h, n_w in grids
        ]
        if len(tables) == 1:
            cos, sin = tables[0]
        else:
            cos = torch.cat([c for c, _ in tables])
            sin = torch.cat([s for _, s in tables])
        lengths = [n_h * n_w for n_h, n_w in grids]
        cu_seqlens = torch.zeros(len(lengths) + 1, dtype=torch.int32)
        cu_seqlens[1:] = torch.tensor(lengths, dtype=torch.int32).cumsum(0)
        # Passing the known length avoids device-to-host length discovery per layer.
        metadata = prepare_vision_attention_metadata(
            cu_seqlens, device, max_seqlen=max(lengths)
        )
        return cos, sin, metadata

    def forward_with_metadata(
        self,
        patches: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        metadata: VisionAttentionMetadata,
    ) -> torch.Tensor:
        x = self.patch_embed(patches)
        residual: torch.Tensor | None = None
        for block in self.blocks:
            x, residual = block(x, residual, cos, sin, metadata)
        if residual is None:
            return self.norm(x)
        return self.norm(x, residual)[0]


class Aligner(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.downsample_ratio = args.vision_downsample_ratio
        in_dim = args.vision_dim * self.downsample_ratio**2
        self.w1 = nn.Linear(in_dim, args.dim)
        self.w2 = nn.Linear(args.dim, args.dim)

    def forward(self, x: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        return self.forward_packed(x, grids=[(n_h, n_w)])[0]

    def forward_packed(
        self, x: torch.Tensor, grids: list[tuple[int, int]]
    ) -> list[torch.Tensor]:
        """Merge and project each image's ViT rows; returns one tensor per image."""
        rows = x.split([n_h * n_w for n_h, n_w in grids])
        merged = [
            self._merge(rows=image_rows, n_h=n_h, n_w=n_w)
            for image_rows, (n_h, n_w) in zip(rows, grids, strict=True)
        ]
        packed = merged[0] if len(merged) == 1 else torch.cat(merged)
        out = self.w2(F.gelu(self.w1(packed)))
        return list(out.split([len(m) for m in merged]))

    def _merge(self, rows: torch.Tensor, n_h: int, n_w: int) -> torch.Tensor:
        r = self.downsample_ratio
        c = rows.shape[-1]
        pad_h = -n_h % r
        pad_w = -n_w % r
        x = rows.view(n_h, n_w, c)
        if pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        gh = (n_h + pad_h) // r
        gw = (n_w + pad_w) // r
        return (
            x.view(gh, r, gw, r, c).permute(0, 2, 4, 1, 3).reshape(gh * gw, c * r * r)
        )


def encode_images(
    vision: ViT,
    aligner: Aligner,
    patches: list[torch.Tensor],
    grids: list[tuple[int, int]],
) -> list[torch.Tensor]:
    """Aligner rows per image; calls are split into passes of at most 8 images."""
    if vision.attention_backend not in PACKED_ATTENTION_BACKENDS:
        return [
            aligner(vision(p, n_h, n_w), n_h, n_w)
            for p, (n_h, n_w) in zip(patches, grids, strict=True)
        ]
    # A pass above the largest captured bucket replays eagerly, which is far
    # slower, so split on the bucket's patch count as well as the image count.
    max_pack = vision.max_pack_patches
    features = []
    start = 0
    while start < len(grids):
        stop, tokens = start, 0
        while stop < len(grids) and stop - start < _MAX_IMAGES_PER_PASS:
            patches_here = grids[stop][0] * grids[stop][1]
            if (
                max_pack is not None
                and stop > start
                and tokens + patches_here > max_pack
            ):
                break
            tokens += patches_here
            stop += 1
        chunk = grids[start:stop]
        chunk_patches = (
            patches[start] if stop - start == 1 else torch.cat(patches[start:stop])
        )
        hidden = vision.forward_packed(chunk_patches, grids=chunk)
        features.extend(aligner.forward_packed(hidden, grids=chunk))
        start = stop
    return features
