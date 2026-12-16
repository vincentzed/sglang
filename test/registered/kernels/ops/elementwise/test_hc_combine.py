import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.elementwise.hc_combine import hc_combine, hc_combine_split
from sglang.kernels.ops.elementwise.hc_combine_decode import (
    hc_combine_apply,
    hc_combine_apply_norm,
    hc_combine_gate,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

HC_COUNT = 4
HIDDEN_SIZE = 2560


def _reference_hc_combine(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    inject_weight: torch.Tensor,
    hc: int,
    hs: int,
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Eager reference mirroring ``GatedResidual._combine_compute``;
    ``compute_dtype=torch.float64`` is the near-exact reference."""
    R = residual.to(compute_dtype).unflatten(-1, (hc, hs))
    gates = 2 * torch.sigmoid(
        F.linear(normed_residual.to(compute_dtype), inject_weight.to(compute_dtype))
        / hc
    )
    injection = block_output.to(compute_dtype).unsqueeze(-2) * gates.unsqueeze(-1)
    return (R + injection).flatten(-2)


def _make_inputs(
    num_tokens: int, dtype: torch.dtype, hc: int = HC_COUNT, hs: int = HIDDEN_SIZE
):
    torch.manual_seed(0)
    block_output = torch.randn(num_tokens, hs, dtype=dtype, device="cuda")
    residual = torch.randn(num_tokens, hc * hs, dtype=dtype, device="cuda")
    normed_residual = torch.randn(num_tokens, hc * hs, dtype=dtype, device="cuda")
    inject_weight = torch.randn(hc, hc * hs, dtype=dtype, device="cuda") * 0.02
    return block_output, residual, normed_residual, inject_weight


# Worst case over M in {1, 7, 128, 8192} against the fp64 reference on B300 (sm103):
# bf16 max rel err 7.8e-3 (1 ulp at a binade edge), fp16 below 1e-3 (1 ulp = 9.8e-4);
# the residual is fp32 reordering flipping the final rounding.
_TOLERANCES = {
    torch.bfloat16: dict(rtol=1e-2, atol=5e-3),
    torch.float16: dict(rtol=1e-3, atol=1e-3),
}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_tokens", [1, 7, 128, 8192])
def test_hc_combine_correctness(dtype, num_tokens):
    block_output, residual, normed_residual, inject_weight = _make_inputs(
        num_tokens, dtype
    )

    out = hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
    )
    expected = _reference_hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
        compute_dtype=torch.float64,
    ).to(dtype)

    torch.testing.assert_close(out, expected, **_TOLERANCES[dtype])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_hc_combine_out_param(dtype):
    block_output, residual, normed_residual, inject_weight = _make_inputs(64, dtype)
    out = torch.empty_like(residual)

    result = hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
        out=out,
    )
    expected = _reference_hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
        compute_dtype=torch.float64,
    ).to(dtype)

    assert result.data_ptr() == out.data_ptr()
    torch.testing.assert_close(result, expected, **_TOLERANCES[dtype])


@pytest.mark.parametrize("hidden_size", [2048, 2560])
@pytest.mark.parametrize("num_tokens", [1, 4, 16, 32])
def test_hc_combine_split_matches_hc_combine_bits(hidden_size, num_tokens):
    """The split combine replays the one-CTA kernel's accumulation order exactly."""
    inputs = _make_inputs(num_tokens, torch.bfloat16, hs=hidden_size)
    expected = hc_combine(*inputs, HC_COUNT, hidden_size)
    out = hc_combine_split(*inputs, HC_COUNT, hidden_size)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_hc_combine_3d_input():
    dtype = torch.bfloat16
    block_output, residual, normed_residual, inject_weight = _make_inputs(32, dtype)
    block_output = block_output.reshape(4, 8, HIDDEN_SIZE)
    residual = residual.reshape(4, 8, HC_COUNT * HIDDEN_SIZE)
    normed_residual = normed_residual.reshape(4, 8, HC_COUNT * HIDDEN_SIZE)

    out = hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
    )
    expected = _reference_hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        HIDDEN_SIZE,
        compute_dtype=torch.float64,
    ).to(dtype)

    assert out.shape == residual.shape
    torch.testing.assert_close(out, expected, **_TOLERANCES[dtype])


_IS_CUDA_SM90_PLUS = (
    torch.version.hip is None
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability()[0] >= 9
)


@pytest.mark.skipif(
    torch.version.hip is not None, reason="hc_combine_split is CUDA-only"
)
@pytest.mark.parametrize("hidden_size", [2048, 2560])
@pytest.mark.parametrize("num_tokens", [1, 4, 8, 32])
def test_hc_combine_split(hidden_size, num_tokens):
    dtype = torch.bfloat16
    block_output, residual, normed_residual, inject_weight = _make_inputs(
        num_tokens, dtype, hc=HC_COUNT, hs=hidden_size
    )

    ref = hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        hidden_size,
    )
    split_out = hc_combine_split(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        hidden_size,
    )
    torch.testing.assert_close(split_out, ref, rtol=0, atol=0)


@pytest.mark.skipif(
    not _IS_CUDA_SM90_PLUS, reason="hc_combine_decode requires CUDA SM90+ (PDL)"
)
@pytest.mark.parametrize("hidden_size", [2048, 2560])
@pytest.mark.parametrize("num_tokens", [1, 4, 8, 32, 33, 64, 128])
def test_hc_combine_decode_apply(hidden_size, num_tokens):
    dtype = torch.bfloat16
    block_output, residual, normed_residual, inject_weight = _make_inputs(
        num_tokens, dtype, hc=HC_COUNT, hs=hidden_size
    )

    ref = hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        hidden_size,
    )
    partials = hc_combine_gate(normed_residual, inject_weight)
    decode_out = hc_combine_apply(block_output, residual, partials)
    torch.testing.assert_close(decode_out, ref, rtol=0, atol=0)


@pytest.mark.skipif(
    not _IS_CUDA_SM90_PLUS, reason="hc_combine_decode requires CUDA SM90+ (PDL)"
)
@pytest.mark.parametrize("hidden_size", [2048, 2560])
@pytest.mark.parametrize("per_branch_norm", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 4, 5, 16, 32, 48, 128])
def test_hc_combine_apply_norm_decode(hidden_size, per_branch_norm, num_tokens):
    from sglang.srt.layers.hyperconnection import GroupedGemmaRMSNorm

    dtype = torch.bfloat16
    eps = 1e-6
    block_output, residual, normed_residual, inject_weight = _make_inputs(
        num_tokens, dtype, hc=HC_COUNT, hs=hidden_size
    )
    norm_dim = HC_COUNT * hidden_size if per_branch_norm else hidden_size
    group_size = hidden_size if per_branch_norm else None
    norm = GroupedGemmaRMSNorm(norm_dim, eps=eps, group_size=group_size).to(
        device="cuda", dtype=dtype
    )
    torch.manual_seed(1)
    norm.weight.data.copy_(torch.randn(norm_dim, device="cuda", dtype=dtype) * 0.1)

    partials = hc_combine_gate(normed_residual, inject_weight)
    combined, normalized = hc_combine_apply_norm(
        block_output, residual, partials, norm.weight, eps
    )

    ref_combined = hc_combine(
        block_output,
        residual,
        normed_residual,
        inject_weight,
        HC_COUNT,
        hidden_size,
    )
    if per_branch_norm:
        ref_normalized = norm(ref_combined)
    else:
        ref_normalized = norm(
            ref_combined.unflatten(-1, (HC_COUNT, hidden_size))
        ).flatten(-2)

    torch.testing.assert_close(combined, ref_combined, rtol=0, atol=0)
    torch.testing.assert_close(normalized, ref_normalized, rtol=0, atol=0)


@pytest.mark.skipif(
    torch.version.hip is not None, reason="CUDA GatedResidual decode path test"
)
@pytest.mark.parametrize("hidden_size", [2048, 2560])
@pytest.mark.parametrize("per_branch_norm", [False, True])
@pytest.mark.parametrize("num_tokens", [1, 4, 8, 32, 48, 128])
def test_gated_residual_decode_combine_and_normalize(
    hidden_size, per_branch_norm, num_tokens
):
    from sglang.srt.layers.hyperconnection import (
        GatedResidual,
        HyperConnectionConfig,
    )

    dtype = torch.bfloat16
    lowrank = 256 if hidden_size == 2048 else 320
    cfg = HyperConnectionConfig(
        hc_count=HC_COUNT,
        hidden_size=hidden_size,
        params_dtype=dtype,
        hc_lowrank=lowrank,
        hc_per_branch_norm=per_branch_norm,
    )
    torch.manual_seed(2)
    hc1 = GatedResidual(cfg).to(device="cuda", dtype=dtype)
    hc2 = GatedResidual(cfg).to(device="cuda", dtype=dtype)
    for m in (hc1, hc2):
        for p in m.parameters():
            p.data.normal_(0, 0.02)

    x = torch.randn(num_tokens, HC_COUNT * hidden_size, device="cuda", dtype=dtype)
    block_out = torch.randn(num_tokens, hidden_size, device="cuda", dtype=dtype)

    mixed, res = hc1.mix(x)
    combined, prepared_norm = hc1.combine_and_normalize(
        block_out, res, next_norm=hc2.hc_norm
    )
    if torch.cuda.get_device_capability()[0] == 10:
        assert prepared_norm is not None
    mixed2, _ = hc2.mix(combined, prepared_norm=prepared_norm)

    # Compare against reference without gate stream / prepared_norm
    hc1._gate_stream = None
    mixed_ref, res_ref = hc1.mix(x)
    combined_ref = hc1.combine(block_out, res_ref)
    mixed2_ref, _ = hc2.mix(combined_ref, prepared_norm=None)

    torch.testing.assert_close(mixed, mixed_ref, **_TOLERANCES[dtype])
    torch.testing.assert_close(combined, combined_ref, rtol=0, atol=0)
    torch.testing.assert_close(mixed2, mixed2_ref, **_TOLERANCES[dtype])


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA-only early gate JIT kernel",
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("hs", [2048, 2560])
@pytest.mark.parametrize("num_tokens", [33, 64, 512])
def test_hc_early_gate_exact_matches_hc_combine_bitwise(dtype, hs, num_tokens):
    from sglang.kernels.ops.elementwise.hc_early_gate_exact import (
        hc_combine_apply_exact,
        hc_inject_gate_exact,
    )

    block_output, residual, normed_residual, inject_weight = _make_inputs(
        num_tokens, dtype, hc=HC_COUNT, hs=hs
    )
    want = hc_combine(
        block_output, residual, normed_residual, inject_weight, HC_COUNT, hs
    )
    gates = hc_inject_gate_exact(normed_residual, inject_weight)
    got = hc_combine_apply_exact(block_output, residual, gates, HC_COUNT, hs)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA-only early gate JIT kernel",
)
def test_hc_early_gate_exact_unaligned_ptr_and_mutated_cuda_graph():
    from sglang.kernels.ops.elementwise.hc_early_gate_exact import (
        hc_combine_apply_exact,
        hc_inject_gate_exact,
    )

    hs, rows = 2048, 64
    torch.manual_seed(7)
    # 1-element flat-view offset forces data_ptr() % 32 == 2 (not 16B/32B aligned).
    y_buf = torch.randn(rows * hs + 1, dtype=torch.bfloat16, device="cuda")
    r_buf = torch.randn(rows * HC_COUNT * hs + 1, dtype=torch.bfloat16, device="cuda")
    n_buf = torch.randn(rows * HC_COUNT * hs + 1, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(HC_COUNT, HC_COUNT * hs, dtype=torch.bfloat16, device="cuda") * 0.02
    y = y_buf[1:].view(rows, hs)
    r = r_buf[1:].view(rows, HC_COUNT * hs)
    n = n_buf[1:].view(rows, HC_COUNT * hs)
    assert y.data_ptr() % 32 == 2 and r.data_ptr() % 32 == 2 and n.data_ptr() % 32 == 2

    # Capture aligned clones so stock hc_combine (unprotected 16B AlignedVector loads)
    # receives aligned reference inputs while hc_early_gate_exact handles data_ptr % 32 == 2.
    yc, rc, nc = y.clone(), r.clone(), n.clone()
    warm_g = hc_inject_gate_exact(n, w)
    warm_o = hc_combine_apply_exact(y, r, warm_g, HC_COUNT, hs)
    want0 = hc_combine(yc, rc, nc, w, HC_COUNT, hs)
    assert torch.equal(warm_o.view(torch.int16), want0.view(torch.int16))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gates = hc_inject_gate_exact(nc, w)
        out = hc_combine_apply_exact(yc, rc, gates, HC_COUNT, hs)
    for seed in (11, 13):
        torch.manual_seed(seed)
        yc.normal_()
        rc.normal_()
        nc.normal_()
        want = hc_combine(yc, rc, nc, w, HC_COUNT, hs)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out.view(torch.int16), want.view(torch.int16))


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA-only early gate JIT kernel",
)
def test_gated_residual_early_gate_integration():
    from sglang.srt.layers.hyperconnection import (
        GatedResidual,
        GroupedGemmaRMSNorm,
        HyperConnectionConfig,
        _EarlyExactGate,
    )

    hs = 2048
    cfg = HyperConnectionConfig(
        hc_count=HC_COUNT,
        hidden_size=hs,
        params_dtype=torch.bfloat16,
        hc_per_branch_norm=True,
    )
    hc = GatedResidual(cfg).cuda().to(torch.bfloat16)
    next_norm = (
        GroupedGemmaRMSNorm(HC_COUNT * hs, group_size=hs).cuda().to(torch.bfloat16)
    )

    # M=128 stays on the decode combine (no _EarlyExactGate).
    x_dec = torch.randn(128, HC_COUNT * hs, dtype=torch.bfloat16, device="cuda")
    _, res_dec = hc.mix(x_dec)
    assert not isinstance(res_dec[2], _EarlyExactGate)

    # M=129 activates _EarlyExactGate and matches hc_combine bit-for-bit across
    # combine(), combine_and_normalize(), non-contiguous block_output, and 3D views.
    x_exact = torch.randn(129, HC_COUNT * hs, dtype=torch.bfloat16, device="cuda")
    x_exact_normed = hc.hc_norm(x_exact)
    _, res_exact = hc.mix(x_exact)
    assert isinstance(res_exact[2], _EarlyExactGate)

    y_exact = torch.randn(129, hs, dtype=torch.bfloat16, device="cuda")
    want_exact = hc_combine(
        y_exact, x_exact, x_exact_normed, hc.block_inject_weight.weight, HC_COUNT, hs
    )
    got_exact = hc.combine(y_exact, res_exact)
    assert torch.equal(got_exact.view(torch.int16), want_exact.view(torch.int16))

    got_exact_cn, prep = hc.combine_and_normalize(y_exact, res_exact, next_norm)
    assert prep is None
    assert torch.equal(got_exact_cn.view(torch.int16), want_exact.view(torch.int16))

    # Non-contiguous block_output retains exact CUDA parity.
    y_exact_nc = y_exact.t().contiguous().t()
    assert not y_exact_nc.is_contiguous()
    got_exact_nc = hc.combine(y_exact_nc, res_exact)
    assert torch.equal(got_exact_nc.view(torch.int16), want_exact.view(torch.int16))

    # 3D view [129, 1, H] flattens cleanly without broadcast corruption.
    res_exact_3d = (res_exact[0].unsqueeze(1), res_exact[1].unsqueeze(1), res_exact[2])
    got_exact_3d = hc.combine(y_exact.unsqueeze(1), res_exact_3d)
    assert got_exact_3d.shape == (129, 1, HC_COUNT * hs)
    assert torch.equal(
        got_exact_3d.squeeze(1).view(torch.int16), want_exact.view(torch.int16)
    )

    # Empty TP shard (M=0) returns empty residual cleanly.
    empty_gate = res_exact[2].tensor_split(40)[-1]
    empty_r = x_exact[:0]
    empty_y = y_exact[:0]
    out_empty = hc.combine(empty_y, (empty_r, empty_r, empty_gate))
    assert out_empty.shape == (0, HC_COUNT * hs)
    assert out_empty.dtype == torch.bfloat16

    # Under torch.compile, skip early-gate capture cleanly.
    from unittest.mock import patch

    with patch("torch.compiler.is_compiling", return_value=True):
        _, res_compiled = hc.mix(x_exact)
    assert not isinstance(res_compiled[2], _EarlyExactGate)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
