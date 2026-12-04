"""SM100 tcgen05 GDN ReplaySSM verify CUDA support for DFlash2 (max_spec_len <= 8)."""

import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available()
        or torch.version.hip is not None
        or torch.cuda.get_device_capability()[0] != 10,
        reason="the CUDA verify needs tcgen05 (SM100)",
    ),
]

DEVICE = "cuda"
SLOTS, H, HV, D, RING = 12, 2, 4, 128, 16
STATE_ROWS = [3, 7, -1, 1]
RING_ROWS = [0, 5, 9, 2]
WRITE_POS = [0, 3, 5, 8]


def _case(seed, spec_len=8):
    gen = torch.Generator(device=DEVICE).manual_seed(seed)

    def rand(*shape, scale=1.0):
        return (torch.randn(*shape, device=DEVICE, generator=gen) * scale).to(
            torch.bfloat16
        )

    B = len(STATE_ROWS)
    T = B * spec_len
    write_pos = [0] * SLOTS
    for ring, pos in zip(RING_ROWS, WRITE_POS):
        write_pos[ring] = pos
    mixed = rand(T, 2 * H * D + HV * D)
    q, k, v = torch.split(mixed, [H * D, H * D, HV * D], dim=-1)
    return dict(
        q=q.reshape(T, H, D),
        k=k.reshape(T, H, D),
        v=v.reshape(T, HV, D),
        a=rand(T, HV),
        b=rand(T, HV),
        A_log=(torch.randn(HV, device=DEVICE, generator=gen) * 0.5 - 2.0).to(
            torch.float32
        ),
        dt_bias=(torch.randn(HV, device=DEVICE, generator=gen) * 0.5).to(
            torch.bfloat16
        ),
        checkpoint_state=rand(SLOTS, HV, D, D, scale=0.05),
        d_cache=rand(SLOTS, HV, RING, D, scale=0.05),
        k_cache=rand(SLOTS, H, RING, D, scale=0.09),
        g_cache=-torch.rand(SLOTS, HV, RING, device=DEVICE, generator=gen) * 0.5,
        d_residual_cache=rand(SLOTS, HV, RING, D, scale=1e-4),
        k_residual_cache=rand(SLOTS, H, RING, D, scale=2e-4),
        query_start_loc=torch.arange(
            0, T + 1, spec_len, dtype=torch.int32, device=DEVICE
        ),
        ssm_state_indices=torch.tensor(STATE_ROWS, dtype=torch.int64, device=DEVICE),
        replay_indices=torch.tensor(RING_ROWS, dtype=torch.int64, device=DEVICE),
        write_pos=torch.tensor(write_pos, dtype=torch.int32, device=DEVICE),
        cache_base=torch.randint(
            0, RING, (SLOTS,), generator=gen, device=DEVICE, dtype=torch.int32
        ),
        is_flush=torch.zeros((SLOTS,), dtype=torch.int8, device=DEVICE),
    )


def _clone(case):
    return {
        k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in case.items()
    }


@pytest.mark.parametrize("overlap", [False, True])
def test_width8_matches_triton_verify(overlap):
    from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
        gdn_replayssm_spec_decode,
    )
    from sglang.kernels.ops.attention.linear.gdn_replayssm_verify_cuda import (
        gdn_replayssm_verify_cuda,
        gdn_replayssm_verify_cuda_supported,
    )

    spec_len = 8
    ref_case = _case(11, spec_len=spec_len)
    cuda_case = _clone(ref_case)
    assert gdn_replayssm_verify_cuda_supported(
        **cuda_case, beta_cache=None, max_spec_len=spec_len
    )
    assert not gdn_replayssm_verify_cuda_supported(
        **cuda_case, beta_cache=None, max_spec_len=9
    )

    ref_out = torch.empty_like(ref_case["v"])
    ref_rawv = ref_case.pop("d_residual_cache")
    ref_rawk = ref_case.pop("k_residual_cache")
    gdn_replayssm_spec_decode(
        **ref_case,
        rawv_cache=ref_rawv,
        rawk_cache=ref_rawk,
        beta_cache=None,
        out=ref_out,
        max_cache_len=RING,
        max_spec_len=spec_len,
        scale=D**-0.5,
        null_block_id=-1,
        launch_mode="verify",
    )

    cuda_out = torch.empty_like(cuda_case["v"])
    gdn_replayssm_verify_cuda(
        **cuda_case,
        out=cuda_out,
        scale=D**-0.5,
        null_block_id=-1,
        overlap=overlap,
        max_spec_len=spec_len,
    )
    torch.cuda.synchronize()
    ref_out_f = ref_out.float()
    cuda_out_f = cuda_out.float()
    out_bound = 1e-2 * ref_out_f.abs().max().item()
    max_diff = (cuda_out_f - ref_out_f).abs().max().item()
    assert max_diff <= out_bound, f"cuda_out max_diff={max_diff} > 1e-2*max={out_bound}"

    null_mask = (cuda_case["ssm_state_indices"] == -1).repeat_interleave(spec_len)
    if null_mask.any():
        torch.testing.assert_close(
            cuda_out[null_mask],
            torch.zeros_like(cuda_out[null_mask]),
            rtol=0,
            atol=0,
        )

    d_cuda = cuda_case["d_cache"].float() + cuda_case["d_residual_cache"].float()
    d_ref = ref_case["d_cache"].float() + ref_case["rawv_cache"].float()
    torch.testing.assert_close(d_cuda, d_ref, rtol=2e-3, atol=2e-3)

    k_cuda = cuda_case["k_cache"].float() + cuda_case["k_residual_cache"].float()
    k_ref = ref_case["k_cache"].float() + ref_case["rawk_cache"].float()
    torch.testing.assert_close(k_cuda, k_ref, rtol=1e-5, atol=1e-5)

    torch.testing.assert_close(
        cuda_case["g_cache"].float(), ref_case["g_cache"].float(), rtol=1e-6, atol=1e-6
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
