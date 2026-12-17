"""SM100 tests of the draft-private NVFP4 lm_head: parity with the dequantized weight and dispatch."""

import pytest
import torch
from torch import nn

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
from sglang.srt.speculative.draft_lm_head_nvfp4 import make_nvfp4_draft_lm_head

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="SM100 / SM103 only",
)

_E2M1 = (0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6)


def _head(rows=4096, cols=2048, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    head = nn.Module()
    weight = torch.randn(rows, cols, device="cuda", generator=gen) * 0.02
    weight[7] = 0  # an all-zero row must stay zero
    head.weight = nn.Parameter(weight.to(torch.bfloat16), requires_grad=False)
    head.quant_config = object()
    return head


def _dequantized(weight):
    """The NVFP4 weight the draft reads, via flashinfer's quantizer in the linear layout."""
    from flashinfer import SfLayout, nvfp4_quantize

    global_scale = (448.0 * 6.0 / weight.abs().amax().float()).reshape(1)
    packed, scales = nvfp4_quantize(
        weight, global_scale, sfLayout=SfLayout.layout_linear, do_shuffle=False
    )
    rows = weight.shape[0]
    lut = torch.tensor(_E2M1, device=weight.device)
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).view(rows, -1).long()
    scales = scales.view(torch.float8_e4m3fn).view(rows, -1).float() / global_scale
    return (lut[codes].view(rows, -1, 16) * scales.unsqueeze(-1)).view(rows, -1)


@pytest.mark.parametrize("rows", [1, 4, 16, 64])
def test_matches_dequantized_weight(rows):
    source = _head()
    head = make_nvfp4_draft_lm_head(source)
    deq = _dequantized(source.weight.data)
    assert deq[7].abs().max().item() == 0.0
    x = torch.randn(rows, 2048, device="cuda").to(torch.bfloat16)
    out = head.quant_method.apply(head, x)
    assert out.shape == (rows, 4096) and out.dtype == torch.bfloat16
    ref = x.float() @ deq.T
    rel = (out.float() - ref).norm() / ref.norm()
    assert rel.item() < 1e-2


def test_logits_processor_routes_to_the_copy_and_source_is_unchanged():
    source = _head()
    before = source.weight.data.clone()
    head = make_nvfp4_draft_lm_head(source)
    assert should_apply_lm_head_quant_method(head, head.quant_method)
    assert source.weight.dtype == torch.bfloat16
    assert torch.equal(source.weight.data, before)
    assert head.weight is not source.weight and head.quant_config is None
