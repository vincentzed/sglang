"""A draft-private NVFP4 copy of the lm_head for EAGLE/MTP drafts on SM100 / SM103.

The draft reads its whole lm_head once per draft step. The target keeps its own
BF16 head for verification, so only the acceptance length can change.
"""

import copy
import logging

import torch
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.layers.quantization.base_config import QuantizeMethodBase

logger = logging.getLogger(__name__)

_FP4_MAX = 6.0
_E4M3_MAX = 448.0
# CUPTI on SM103, [131072, 2048] head, 1 to 64 rows: cute-dsl ~30 us; the other
# W4A16 backends and Marlin were slower than the 81 us BF16 GEMM or close to it.
_BACKEND = "cute-dsl"


def nvfp4_draft_lm_head_applies(head: nn.Module) -> bool:
    """A BF16 ParallelLMHead of a draft on SM 10.x, when the flag is on."""
    from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

    return (
        envs.SGLANG_ENABLE_DRAFT_LM_HEAD_NVFP4.get()
        and isinstance(head, ParallelLMHead)
        and head.weight.dtype == torch.bfloat16
        and head.weight.is_cuda
        and torch.cuda.get_device_capability(head.weight.device)[0] == 10
    )


class Nvfp4DraftLmHeadMethod(QuantizeMethodBase):
    """BF16 activations times the packed NVFP4 copy (W4A16); the load hooks are no-ops."""

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from flashinfer import mm_bf16_fp4

        out = mm_bf16_fp4(
            x, layer.weight, layer.weight_scale, layer.alpha, backend=_BACKEND
        )
        return out if bias is None else out + bias


@torch.no_grad()
def make_nvfp4_draft_lm_head(source: nn.Module) -> nn.Module:
    """A copy of `source` (a BF16 ParallelLMHead) whose GEMM reads an NVFP4 weight."""
    from flashinfer import SfLayout, nvfp4_quantize, prepare_bf16_fp4_weights

    weight = source.weight.data
    global_scale = (_E4M3_MAX * _FP4_MAX / weight.abs().amax().float()).reshape(1)
    packed, block_scales = nvfp4_quantize(
        weight, global_scale, sfLayout=SfLayout.layout_128x4, do_shuffle=False
    )
    packed, block_scales, alpha = prepare_bf16_fp4_weights(
        packed, block_scales, 1.0 / global_scale, backend=_BACKEND
    )
    head = copy.copy(source)
    # Fresh registries so the copy never writes into the (possibly shared) source.
    head._parameters = {}
    head._buffers = dict(source._buffers)
    head._modules = {}
    head.quant_config = None
    head.weight = nn.Parameter(packed, requires_grad=False)
    head.weight_scale = nn.Parameter(block_scales, requires_grad=False)
    head.alpha = alpha
    head.quant_method = Nvfp4DraftLmHeadMethod()
    logger.info(
        "Draft lm_head quantized to NVFP4 for the draft: %s rows, %.2f GB -> %.2f GB.",
        weight.shape[0],
        weight.nbytes / 1e9,
        (packed.nbytes + block_scales.nbytes) / 1e9,
    )
    return head
