import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.hc_mix_rows import (
    MAX_ROWS,
    MIN_ROWS,
    hc_mix_rows,
    hc_mix_rows_supported,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

HC_COUNT = 4
HIDDEN_SIZE = 2048
LOWRANK = 256

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="hc_mix_rows targets SM100/SM103",
)


def _reference_mix(x, w_down, w_up, rounded: bool):
    """GatedResidual._mix_compute in FP64; `rounded` keeps its BF16 GEMM-output roundings."""
    cast = (lambda t: t.to(torch.bfloat16).double()) if rounded else (lambda t: t)
    xd = x.double()
    t = cast(F.linear(xd, w_down.double())) / HC_COUNT
    t = cast(F.silu(t)) if rounded else F.silu(t)
    u = torch.sigmoid(cast(F.linear(t, w_up.double())))
    shape = (HC_COUNT, HIDDEN_SIZE)
    return (u.unflatten(-1, shape) * xd.unflatten(-1, shape)).mean(dim=-2)


def _make_inputs(num_tokens: int):
    torch.manual_seed(0)
    x = torch.randn(num_tokens, HC_COUNT * HIDDEN_SIZE, device="cuda").bfloat16()
    w_down = (
        torch.randn(LOWRANK, HC_COUNT * HIDDEN_SIZE, device="cuda") * 0.02
    ).bfloat16()
    w_up = (
        torch.randn(HC_COUNT * HIDDEN_SIZE, LOWRANK, device="cuda") * 0.02
    ).bfloat16()
    return x, w_down, w_up


@pytest.mark.parametrize("num_tokens", [MIN_ROWS, 32, 40, 64, 97, MAX_ROWS])
def test_hc_mix_rows_matches_reference(num_tokens):
    x, w_down, w_up = _make_inputs(num_tokens)
    assert hc_mix_rows_supported(x, w_down, w_up, HC_COUNT)
    out = hc_mix_rows(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE).double()
    ref = _reference_mix(x, w_down, w_up, rounded=True)
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=5e-3)


@pytest.mark.parametrize("num_tokens", [MIN_ROWS, MAX_ROWS])
def test_hc_mix_rows_deterministic(num_tokens):
    x, w_down, w_up = _make_inputs(num_tokens)
    first = hc_mix_rows(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    for _ in range(3):
        assert torch.equal(hc_mix_rows(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE), first)


def test_hc_mix_rows_no_less_accurate_than_cublas_chain():
    """Not bit-equal to the cuBLAS chain it replaces; it must be no farther from FP64."""
    x, w_down, w_up = _make_inputs(64)
    ref = _reference_mix(x, w_down, w_up, rounded=False)
    t = F.silu(F.linear(x, w_down) / HC_COUNT)
    u = torch.sigmoid(F.linear(t, w_up)).float().unflatten(-1, (HC_COUNT, HIDDEN_SIZE))
    chain = (
        (u * x.float().unflatten(-1, (HC_COUNT, HIDDEN_SIZE))).mean(dim=-2).bfloat16()
    )
    new = hc_mix_rows(x, w_down, w_up, HC_COUNT, HIDDEN_SIZE)
    new_err = (new.double() - ref).abs().mean()
    chain_err = (chain.double() - ref).abs().mean()
    assert new_err <= chain_err * 1.1 + 1e-6


@pytest.mark.parametrize("num_tokens", [MIN_ROWS - 1, MAX_ROWS + 1])
def test_hc_mix_rows_gate_rejects_rows_outside_its_range(num_tokens):
    x, w_down, w_up = _make_inputs(num_tokens)
    assert not hc_mix_rows_supported(x, w_down, w_up, HC_COUNT)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
