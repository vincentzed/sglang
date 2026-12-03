"""Correctness tests for the DSpark RNNHead fused gates Triton kernel."""

import unittest

import torch

from sglang.kernels.ops.speculative.dspark.rnn_head import fused_rnn_head_gates
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")

DEV = "cuda"


class TestDsparkRnnHead(CustomTestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        torch.manual_seed(42)

    def test_fused_rnn_head_gates_matches_reference(self):
        block = 4
        for rank in (256, 96):
            for rows in (0, 1, 7, 2048):
                for has_state in (False, True):
                    sp_proj = (
                        torch.randn(rows, 3 * rank, device=DEV, dtype=torch.bfloat16)
                        * 1.5
                    )
                    # Strided slice: h_proj_all[:, step] from the per-block hidden projection.
                    h_all = (
                        torch.randn(
                            rows, block, 3 * rank, device=DEV, dtype=torch.bfloat16
                        )
                        * 1.5
                    )
                    h_proj = h_all[:, 1]
                    state = (
                        (torch.rand(rows, rank, device=DEV) * 2 - 1).to(torch.bfloat16)
                        if has_state
                        else None
                    )

                    new_state, latent = fused_rnn_head_gates(sp_proj, h_proj, state)

                    # Exact e0e103bf6a eager bf16 reference (dspark.py RNNHead._rnn_step).
                    gate_raw, cand_raw, out_raw = (sp_proj + h_proj).chunk(3, dim=-1)
                    gate = torch.sigmoid(gate_raw)
                    cand = torch.tanh(cand_raw)
                    st = (
                        state
                        if has_state
                        else torch.zeros(rows, rank, device=DEV, dtype=torch.bfloat16)
                    )
                    ns_ref = gate * st + (1.0 - gate) * cand
                    lat_ref = torch.tanh(out_raw)

                    torch.testing.assert_close(
                        new_state.float(), ns_ref.float(), atol=2**-6, rtol=0.0
                    )
                    torch.testing.assert_close(
                        latent.float(), lat_ref.float(), atol=2**-7, rtol=0.0
                    )

                    # Single-rounding fp32 reference tightly checks indexing and formulas.
                    x = sp_proj.float() + h_proj.float()
                    g, c, o = x.chunk(3, dim=-1)
                    g, c = torch.sigmoid(g), torch.tanh(c)
                    ns32 = (g * st.float() + (1.0 - g) * c).to(torch.bfloat16)
                    lat32 = torch.tanh(o).to(torch.bfloat16)
                    torch.testing.assert_close(
                        new_state.float(), ns32.float(), atol=2**-8, rtol=0.0
                    )
                    torch.testing.assert_close(
                        latent.float(), lat32.float(), atol=2**-8, rtol=0.0
                    )


if __name__ == "__main__":
    unittest.main()
