"""Kernel and GatedResidual parity tests for hc_mix_up_gate and M>32 HC combine/norm."""

import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.elementwise.hc_mix import hc_mix_up_gate, pack_hc_up_weight
from sglang.srt.layers.hyperconnection import (
    GatedResidual,
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")

HC_COUNT = 4
HIDDEN_SIZE = 2560
LOWRANK = 320
FUSED_DOWN_WIDTH = 336

_MIX_MS = (1, 16, 32, 33, 64, 214, 339, 473, 512, 520, 801, 1993)
_GATED_RESIDUAL_MS = (1, 16, 32, 64, 214, 512, 520, 1993)

_TOLERANCES = {
    torch.bfloat16: dict(rtol=1e-2, atol=5e-3),
    torch.float16: dict(rtol=1e-3, atol=1e-3),
}


def _reference_hc_mix_up_gate(
    x: torch.Tensor,
    down_proj: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    lowrank: int,
) -> torch.Tensor:
    t = F.silu(down_proj[:, :lowrank].float() / hc_count).to(x.dtype)
    gate = torch.sigmoid(F.linear(t, w_up).float())
    gate = gate.unflatten(-1, (hc_count, hidden_size))
    return (gate * x.float().unflatten(-1, (hc_count, hidden_size))).mean(dim=-2).to(
        x.dtype
    )


def _reference_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    down = F.linear(hyper_input_normed, w_down)
    t = F.silu(down / hc_count)
    gate = torch.sigmoid(F.linear(t, w_up))
    gate = gate.unflatten(-1, (hc_count, hidden_size))
    return (gate * hyper_input_normed.unflatten(-1, (hc_count, hidden_size))).mean(
        dim=-2
    )


def _reference_combine(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    hc_count: int,
    hidden_size: int,
) -> torch.Tensor:
    r = residual.unflatten(-1, (hc_count, hidden_size))
    gates = 2 * torch.sigmoid(F.linear(normed_residual, inject_weight) / hc_count)
    return (r + block_output.unsqueeze(-2) * gates.unsqueeze(-1)).flatten(-2)


def _reference_norm(
    norm: GroupedGemmaRMSNorm,
    combined: torch.Tensor,
    hc_count: int,
    hidden_size: int,
    per_branch_norm: bool,
) -> torch.Tensor:
    x = combined if per_branch_norm else combined.unflatten(-1, (hc_count, hidden_size))
    x_f = x.float()
    if norm.group_size is None:
        var = x_f.pow(2).mean(dim=-1, keepdim=True)
        normed = x_f * torch.rsqrt(var + norm.variance_epsilon)
    else:
        grouped = x_f.reshape(
            *x_f.shape[:-1], x_f.shape[-1] // norm.group_size, norm.group_size
        )
        var = grouped.pow(2).mean(dim=-1, keepdim=True)
        normed = (grouped * torch.rsqrt(var + norm.variance_epsilon)).flatten(-2)
    out = (normed * (1.0 + norm.weight.float())).to(combined.dtype)
    return out if per_branch_norm else out.flatten(-2)


@pytest.mark.skipif(torch.version.hip is not None, reason="CUDA-only Triton HC mix")
@pytest.mark.parametrize("packed_up", [True, False])
@pytest.mark.parametrize("down_width", [LOWRANK, FUSED_DOWN_WIDTH])
@pytest.mark.parametrize("num_tokens", _MIX_MS)
def test_hc_mix_up_gate_correctness(packed_up, down_width, num_tokens):
    """Covers both single-kernel (M<=512) and split-kernel (M>512) hc_mix_up_gate
    with packed/unpacked up-weights and contiguous/sliced fused down-projections."""
    dtype = torch.bfloat16
    torch.manual_seed(0)
    x = torch.randn(num_tokens, HC_COUNT * HIDDEN_SIZE, device="cuda", dtype=dtype)
    down_proj = torch.randn(num_tokens, down_width, device="cuda", dtype=dtype)
    w_up = torch.randn(HC_COUNT * HIDDEN_SIZE, LOWRANK, device="cuda", dtype=dtype) * 0.02
    w_up_packed = pack_hc_up_weight(w_up, HC_COUNT) if packed_up else None

    out = hc_mix_up_gate(
        x,
        down_proj,
        w_up,
        HC_COUNT,
        HIDDEN_SIZE,
        LOWRANK,
        w_up_packed=w_up_packed,
    )
    ref = _reference_hc_mix_up_gate(
        x, down_proj, w_up, HC_COUNT, HIDDEN_SIZE, LOWRANK
    )
    torch.testing.assert_close(out, ref, **_TOLERANCES[dtype])


@pytest.mark.skipif(torch.version.hip is not None, reason="CUDA GatedResidual path")
@pytest.mark.parametrize("per_branch_norm", [True, False])
@pytest.mark.parametrize("num_tokens", _GATED_RESIDUAL_MS)
def test_gated_residual_mix_combine_and_normalize_parity(
    per_branch_norm, num_tokens
):
    """Guards GatedResidual.mix(), combine(), and combine_and_normalize() across M<=32
    and M>32 (including M<=512 and M>512) against the PyTorch reference."""
    dtype = torch.bfloat16
    cfg = HyperConnectionConfig(
        hc_count=HC_COUNT,
        hidden_size=HIDDEN_SIZE,
        params_dtype=dtype,
        hc_lowrank=LOWRANK,
        hc_per_branch_norm=per_branch_norm,
    )
    torch.manual_seed(7)
    hc1 = GatedResidual(cfg).to(device="cuda", dtype=dtype)
    hc2 = GatedResidual(cfg).to(device="cuda", dtype=dtype)
    for m in (hc1, hc2):
        for p in m.parameters():
            p.data.normal_(0, 0.02)

    w1_down = hc1.input_mix_weight_down.weight.detach().clone()
    w1_up = hc1.input_mix_weight_up.weight.detach().clone()
    w1_inj = hc1.block_inject_weight.weight.detach().clone()
    w2_down = hc2.input_mix_weight_down.weight.detach().clone()
    w2_up = hc2.input_mix_weight_up.weight.detach().clone()

    x = torch.randn(num_tokens, HC_COUNT * HIDDEN_SIZE, device="cuda", dtype=dtype)
    block_out = torch.randn(num_tokens, HIDDEN_SIZE, device="cuda", dtype=dtype)

    mixed, res = hc1.mix(x)
    combined_only = hc1.combine(block_out, res)
    combined, prepared_norm = hc1.combine_and_normalize(
        block_out, res, next_norm=hc2.hc_norm
    )
    mixed2, _ = hc2.mix(combined, prepared_norm=prepared_norm)

    x_norm_ref = _reference_norm(
        hc1.hc_norm, x, HC_COUNT, HIDDEN_SIZE, per_branch_norm
    )
    mixed_ref = _reference_mix(x_norm_ref, w1_down, w1_up, HC_COUNT, HIDDEN_SIZE)
    combined_ref = _reference_combine(
        block_out, x, x_norm_ref, w1_inj, HC_COUNT, HIDDEN_SIZE
    )
    norm_next_ref = _reference_norm(
        hc2.hc_norm, combined_ref, HC_COUNT, HIDDEN_SIZE, per_branch_norm
    )
    mixed2_ref = _reference_mix(norm_next_ref, w2_down, w2_up, HC_COUNT, HIDDEN_SIZE)

    torch.testing.assert_close(mixed, mixed_ref, **_TOLERANCES[dtype])
    torch.testing.assert_close(combined_only, combined_ref, **_TOLERANCES[dtype])
    torch.testing.assert_close(combined, combined_ref, **_TOLERANCES[dtype])
    if prepared_norm is not None:
        norm_from_combined = _reference_norm(
            hc2.hc_norm, combined, HC_COUNT, HIDDEN_SIZE, per_branch_norm
        )
        torch.testing.assert_close(
            prepared_norm, norm_from_combined, **_TOLERANCES[dtype]
        )
    torch.testing.assert_close(mixed2, mixed2_ref, **_TOLERANCES[dtype])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
