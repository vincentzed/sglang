from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

import math
import unittest

import torch

from sglang.kernels.ops.speculative.dspark.sharded_accept import (
    accept_sampling_sharded,
)
from sglang.test.test_utils import CustomTestCase

DEVICE = torch.device("cuda")
# Shard width past one 4096-token block, so each shard ends on a partial block.
WIDTH = 5000
BS = 8192
X, A, B, C = 10, 20, WIDTH + 30, WIDTH + 40


class _Pending(Exception):
    pass


def _run_ranks(world: int, run_rank):
    """Runs ``run_rank(rank, gather_stacked)`` on each rank of an emulated TP group,
    rerunning the deterministic ranks until every collective can be answered."""
    resolved: list[torch.Tensor] = []
    while True:
        pending, results = [], []
        for rank in range(world):
            calls = iter(resolved)

            def gather_stacked(local: torch.Tensor) -> torch.Tensor:
                stacked = next(calls, None)
                if stacked is None:
                    pending.append(local.clone())
                    raise _Pending
                return stacked

            try:
                results.append(run_rank(rank, gather_stacked))
            except _Pending:
                pass
        if not pending:
            return results
        assert len(pending) == world
        resolved.append(torch.cat(pending))


def _inputs():
    """p(X, A, B) = (0.4, 0.3, 0.3) and q(X, A) = (0.8, 0.2): X is accepted at 0.5,
    a rejection draws A at 0.25 and B at 0.75, and the bonus row is all C."""
    vocab = 2 * WIDTH
    target = torch.full((BS * 2, vocab), -math.inf, device=DEVICE)
    target[0::2, X] = math.log(0.4)
    target[0::2, A] = math.log(0.3)
    target[0::2, B] = math.log(0.3)
    target[1::2, C] = 0.0
    draft = torch.full((BS, 1, vocab), -math.inf, device=DEVICE)
    draft[:, 0, X] = math.log(0.8)
    draft[:, 0, A] = math.log(0.2)
    candidates = torch.zeros((BS, 2), dtype=torch.int64, device=DEVICE)
    candidates[:, 1] = X
    temperatures = torch.ones(BS, device=DEVICE)
    return candidates, target.to(torch.bfloat16), draft.to(torch.bfloat16), temperatures


def _accept(world: int):
    candidates, target, draft, temperatures = _inputs()
    offset = torch.tensor([3], dtype=torch.int64, device=DEVICE)
    shard = 2 * WIDTH // world

    def run_rank(rank, gather_stacked):
        start = rank * shard
        return accept_sampling_sharded(
            candidates=candidates,
            target_logits=target,
            draft_logits=draft[:, :, start : start + shard].contiguous(),
            temperatures=temperatures,
            vocab_start=start,
            width=shard,
            gather_stacked=gather_stacked,
            key=1234,
            offset=offset,
        )

    return _run_ranks(world, run_rank)


class TestDsparkShardedAccept(CustomTestCase):
    def test_ranks_agree_with_one_rank(self):
        one = _accept(1)[0]
        for rank_result in _accept(2):
            for got, expected in zip(rank_result, one):
                self.assertTrue(torch.equal(got, expected))

    def test_accept_and_residual_draws(self):
        correct_len, bonus, cap_trim_lens = _accept(2)[0]
        self.assertTrue((cap_trim_lens == 0).all())
        accepted = correct_len == 1
        self.assertTrue(((correct_len == 0) | accepted).all())
        self.assertTrue((bonus[accepted] == C).all())
        rejected = bonus[~accepted]
        self.assertTrue(((rejected == A) | (rejected == B)).all())
        # Five standard deviations of each binomial share.
        rate = accepted.float().mean().item()
        self.assertLess(abs(rate - 0.5), 5 * math.sqrt(0.25 / BS))
        share_b = (rejected == B).float().mean().item()
        self.assertLess(abs(share_b - 0.75), 5 * math.sqrt(0.1875 / rejected.numel()))


if __name__ == "__main__":
    unittest.main()
