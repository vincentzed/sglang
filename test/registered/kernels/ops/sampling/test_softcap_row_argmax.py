"""Correctness tests for softcap_row_argmax and merge_row_argmax_shards."""

import unittest

import torch

from sglang.kernels.ops.sampling.softcap_row_argmax import (
    merge_row_argmax_shards,
    softcap_row_argmax,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")

DEV = "cuda"
SOFTCAP = 30.0
VOCAB = 204800
TP_WORLD = 4
SHARD = VOCAB // TP_WORLD


class TestSoftcapRowArgmax(CustomTestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        torch.manual_seed(42)

    def test_merge_row_argmax_shards_matches_reference_and_tie_breaks_low_rank(self):
        for world in (2, 3, 4, 8):
            for tokens in (1, 7, 2048):
                vals = torch.randn(world, tokens, device=DEV) * 5
                idx = (
                    torch.arange(world, device=DEV)[:, None] * SHARD
                    + torch.randint(0, SHARD, (world, tokens), device=DEV)
                ).float()
                # Force exact ties between the top two ranks on even rows: lowest rank must win.
                tie_rows = torch.arange(0, tokens, 2, device=DEV)
                top = vals.max(dim=0).values + 1.0
                low_rank, high_rank = world - 2, world - 1
                vals[low_rank, tie_rows] = top[tie_rows]
                vals[high_rank, tie_rows] = top[tie_rows]

                gathered = torch.stack([vals, idx], dim=-1).contiguous()
                out = merge_row_argmax_shards(gathered)

                # Reference: torch argmax over ranks, which keeps the lowest rank on ties.
                best_rank = gathered[..., 0].argmax(dim=0, keepdim=True)
                ref = gathered[..., 1].gather(0, best_rank).squeeze(0).long()
                self.assertTrue(torch.equal(out, ref))
                # Explicit tie-break check: even rows must resolve to low_rank's index.
                self.assertTrue(
                    torch.equal(out[tie_rows], idx[low_rank, tie_rows].long())
                )

                # CPU fallback must match the GPU kernel identically.
                out_cpu = merge_row_argmax_shards(gathered.cpu())
                self.assertTrue(torch.equal(out_cpu, ref.cpu()))

    def test_deferred_softcap_row_argmax_end_to_end(self):
        for dtype in (torch.float32, torch.bfloat16):
            for tokens in (1, 7, 512):
                full = (torch.randn(tokens, TP_WORLD * SHARD, device=DEV) * 12).to(
                    dtype
                )
                local = [
                    softcap_row_argmax(
                        full[:, r * SHARD : (r + 1) * SHARD],
                        SOFTCAP,
                        SHARD,
                        r * SHARD,
                    )
                    for r in range(TP_WORLD)
                ]
                gathered = torch.stack(local, dim=0).contiguous()
                out = merge_row_argmax_shards(gathered)

                # Full-gather + fp32 softcap + greedy argmax reference.
                capped = SOFTCAP * torch.tanh(full.float() / SOFTCAP)
                ref = capped.argmax(dim=-1)
                v_out = capped.gather(1, out.view(-1, 1)).squeeze(1)
                v_ref = capped.gather(1, ref.view(-1, 1)).squeeze(1)
                near_tie = (v_ref - v_out).abs() <= 4e-6 * v_ref.abs()
                bad = int(((out != ref) & ~near_tie).sum())
                self.assertEqual(bad, 0)

    def test_softcap_row_argmax_valid_width_masks_padding_and_no_softcap(self):
        tokens = 13
        valid_width = SHARD - 137
        col_offset = 3 * SHARD
        for dtype in (torch.float32, torch.bfloat16):
            for cap in (SOFTCAP, None):
                big = (torch.randn(tokens, SHARD + 32, device=DEV) * 12).to(dtype)
                logits = big[:, :SHARD]
                # Poison padded vocab tail so any masking bug selects out-of-range ids.
                logits[:, valid_width:] = 1e4
                res = softcap_row_argmax(logits, cap, valid_width, col_offset)
                idx = res[:, 1].long()
                self.assertTrue((idx >= col_offset).all())
                self.assertTrue((idx < col_offset + valid_width).all())

                valid = logits[:, :valid_width].float()
                ref_vals = cap * torch.tanh(valid / cap) if cap is not None else valid
                ref_idx = ref_vals.argmax(dim=-1) + col_offset
                if cap is None:
                    self.assertTrue(torch.equal(idx, ref_idx))
                else:
                    v_out = ref_vals.gather(1, (idx - col_offset).view(-1, 1)).squeeze(
                        1
                    )
                    v_ref = ref_vals.gather(
                        1, (ref_idx - col_offset).view(-1, 1)
                    ).squeeze(1)
                    near_tie = (v_ref - v_out).abs() <= 4e-6 * v_ref.abs().clamp_min(
                        1.0
                    )
                    bad = int(((idx != ref_idx) & ~near_tie).sum())
                    self.assertEqual(bad, 0)


if __name__ == "__main__":
    unittest.main()
