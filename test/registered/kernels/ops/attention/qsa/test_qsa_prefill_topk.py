"""SM100 tests of the tcgen05 QSA prefill scoring kernel (score-only and fused exact top-512)."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

from sglang.srt.environ import envs
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

HEAD_DIM = 128
NUM_Q_HEADS = 4
RATIO = 4


def _packed_prefill_case(
    lengths, rows_per_block, device, dtype, seed, empty_rows=False
):
    """Packed keys for requests of ``lengths`` blocks and CP-ordered rows (all prev
    halves, then all next halves), so 64-row kernel tiles mix requests; ``empty_rows``
    gives each request's first row no block, as a fresh request's first tokens see."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    offsets = [0]
    for n in lengths:
        offsets.append(offsets[-1] + n)
    k = torch.randn(offsets[-1], 1, HEAD_DIM, generator=gen).to(device).to(dtype)
    starts, ends = [], []
    for half in range(2):
        for req, n in enumerate(lengths):
            for i in range(rows_per_block):
                frac = (half * rows_per_block + i + 1) / (2 * rows_per_block)
                starts.append(offsets[req])
                empty = empty_rows and half == 0 and i == 0
                ends.append(offsets[req] + (0 if empty else max(1, int(n * frac))))
    rows = len(starts)
    q = torch.randn(rows, NUM_Q_HEADS, HEAD_DIM, generator=gen).to(device).to(dtype)
    as_tensor = lambda x: torch.tensor(x, dtype=torch.int32, device=device)
    return q, k, as_tensor(starts), as_tensor(ends), max(lengths)


def _case(device):
    q, k, starts, ends, width = _packed_prefill_case(
        [704, 3008, 1504, 9008],
        37,
        device,
        torch.float8_e4m3fn,
        seed=7,
        empty_rows=True,
    )
    q.view(torch.uint8)[::5] = 0
    k.view(torch.uint8)[100:2000:3] = k.view(torch.uint8)[99]
    return q, k, starts, ends, width


def test_cuda_prefill_topk_is_exact_topk_of_its_scores():
    """Each row gets the 512 best of the kernel's raw head sums at any split count,
    ties to the lower key index; sums match fp64; short rows get 0..len-1, then -1."""
    from sglang.kernels.ops.attention import qsa_prefill_topk as topk_module
    from sglang.srt.utils.device import is_sm100_supported

    if not is_sm100_supported():
        pytest.skip("needs an SM100 GPU")
    device = torch.device("cuda")
    q, k, starts, ends, width = _case(device)
    lengths = (ends - starts).long()
    cuda_topk = topk_module.qsa_prefill_topk
    own = torch.zeros(q.shape[0], width, dtype=torch.float32, device=device)
    blocks = cuda_topk(q, k, starts, ends, 0, own)
    for splits in (1, 7):
        again = cuda_topk(q, k, starts, ends, splits)
        assert torch.equal(blocks.sort(1).values, again.sort(1).values)

    over_topk = 0
    for row in range(q.shape[0]):
        length = int(lengths[row])
        if length <= 512:
            expect = torch.arange(512, device=device, dtype=torch.int32)
            assert torch.equal(blocks[row], torch.where(expect < length, expect, -1))
            continue
        row_scores = own[row, :length]
        start = int(starts[row])
        dots = q[row, :4].double() @ k[start : start + length, 0].double().T
        expected = dots.relu().sum(0).float()
        torch.testing.assert_close(row_scores, expected, rtol=1e-5, atol=1e-4)
        cut = torch.topk(row_scores, 512).values[-1]
        above = torch.nonzero(row_scores > cut).flatten()
        ties = torch.nonzero(row_scores == cut).flatten()
        expect = torch.cat([above, ties[: 512 - above.numel()]])
        assert torch.equal(blocks[row].long().sort().values, expect.sort().values), row
        over_topk += 1
    assert over_topk > 0, "no row exercises the top-k cut"


def test_cuda_prefill_scores_match_tilelang_and_keep_the_selection(monkeypatch):
    """With the flag the indexer scores with tcgen05 and keeps its top-k: the logits are
    TileLang's for rows over 512 keys, and every row whose rank-512 score is not tied
    selects the same blocks as without the flag."""
    import math

    from sglang.kernels.ops.attention import qsa_prefill_topk as topk_module
    from sglang.srt.layers.attention.qsa import qsa_indexer as qsa_indexer_module
    from sglang.srt.layers.attention.qsa.mqa import qsa_mqa_prefill_relative
    from sglang.srt.utils.device import is_sm100_supported

    if not is_sm100_supported():
        pytest.skip("needs an SM100 GPU")
    device = torch.device("cuda")
    q, k, starts, ends, width = _case(device)
    lengths = (ends - starts).long()
    padded = (width + 3) // 4 * 4
    ours = topk_module.qsa_prefill_scores(
        q, k, starts, ends, padded, math.sqrt(HEAD_DIM)
    )
    reference = qsa_mqa_prefill_relative(q, k, starts, ends, padded, None, 512)
    cols = torch.arange(padded, device=device)
    valid = (cols[None, :] < lengths[:, None]) & (lengths[:, None] > 512)
    assert bool(valid.any())
    assert (ours[valid] == reference[valid]).float().mean().item() > 0.999
    torch.testing.assert_close(ours[valid], reference[valid], rtol=1e-5, atol=1e-6)

    indexer = SimpleNamespace(token_topk=2048, compress_ratio=RATIO, block_topk=512)
    seq_lens = torch.where(lengths > 0, lengths * RATIO, 2).to(torch.int32)
    args = (indexer, q, k, starts, ends, (seq_lens - 1).long(), seq_lens)
    base = QSAIndexer.select_prefill_tokens(
        *args, max_row_keys=width, defer_expansion=True
    )
    monkeypatch.setattr(qsa_indexer_module, "_QSA_PREFILL_TOPK_MIN_SCORES", 1)
    calls = []
    scores = topk_module.qsa_prefill_scores
    monkeypatch.setattr(
        topk_module,
        "qsa_prefill_scores",
        lambda *a, **kw: calls.append(1) or scores(*a, **kw),
    )
    with envs.SGLANG_ENABLE_QSA_PREFILL_TOPK_CUDA.override(True):
        flagged = QSAIndexer.select_prefill_tokens(
            *args, max_row_keys=width, defer_expansion=True
        )
    assert len(calls) == 1
    top = torch.topk(
        torch.where(valid, reference, torch.full_like(reference, -float("inf"))),
        513,
        dim=1,
    ).values
    untied = (lengths > 512) & (top[:, 511] != top[:, 512])
    short = lengths <= 512
    assert bool(untied.any()) and bool(short.any())
    assert torch.equal(base[short], flagged[short])
    assert torch.equal(base[untied].sort(1).values, flagged[untied].sort(1).values)


def _prefill_topk_with_cap(q, k, starts, ends, wide_splits):
    from sglang.kernels.ops.attention import qsa_prefill_topk as topk_module

    rows = q.shape[0]
    k2 = k.view(torch.uint8).view(k.shape[0], -1)
    splits = topk_module.qsa_prefill_topk_splits(rows, k2.shape[0], q.device)
    cap = (
        topk_module._wide_split_cap(rows, splits)
        if wide_splits
        else topk_module._split_cap(splits)
    )
    stride = max(topk_module._CAPACITY, splits * cap)
    out = torch.empty((rows, 512), dtype=torch.int32, device=q.device)
    cand = torch.empty((rows, stride), dtype=torch.int64, device=q.device)
    work = torch.zeros(
        (rows, topk_module._WORK_STRIDE), dtype=torch.int32, device=q.device
    )
    topk_module._jit_qsa_prefill_topk_module().select(
        q.view(torch.uint8),
        k2,
        starts,
        ends,
        out,
        cand,
        work,
        torch.empty((rows, 0), dtype=torch.float32, device=q.device),
        splits,
    )
    return out, int((work[:, 257] != 0).sum())


def test_cuda_prefill_topk_wide_splits_keep_crowded_rows_off_the_fallback():
    """Rows whose high scores sit in two key tiles of the same split overflow a
    split-sized candidate region and are redone by the exact fallback; with regions
    sized for the row no row falls back and the selection is the same set."""
    from sglang.kernels.ops.attention import qsa_prefill_topk as topk_module
    from sglang.srt.utils.device import is_sm100_supported

    if not is_sm100_supported():
        pytest.skip("needs an SM100 GPU")
    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(11)
    rows, keys = 1408, 25000
    base = torch.randn(HEAD_DIM, generator=gen)
    q = base + 0.5 * torch.randn(rows, NUM_Q_HEADS, HEAD_DIM, generator=gen)
    k = 0.5 * torch.randn(keys, 1, HEAD_DIM, generator=gen)
    splits = topk_module.qsa_prefill_topk_splits(rows, keys, device)
    assert splits > 2
    for tile in (0, splits):
        k[tile * 128 : (tile + 1) * 128, 0] = base + 0.1 * torch.randn(
            128, HEAD_DIM, generator=gen
        )
    q = q.to(device).to(torch.float8_e4m3fn)
    k = k.to(device).to(torch.float8_e4m3fn)
    starts = torch.zeros(rows, dtype=torch.int32, device=device)
    ends = torch.full((rows,), keys, dtype=torch.int32, device=device)

    stock, stock_fallbacks = _prefill_topk_with_cap(q, k, starts, ends, False)
    wide, wide_fallbacks = _prefill_topk_with_cap(q, k, starts, ends, True)
    assert stock_fallbacks > 0
    assert wide_fallbacks == 0
    assert torch.equal(stock.sort(1).values, wide.sort(1).values)
    assert torch.equal(
        topk_module.qsa_prefill_topk(q, k, starts, ends).sort(1).values,
        wide.sort(1).values,
    )
    own = torch.zeros(rows, keys, dtype=torch.float32, device=device)
    topk_module.qsa_prefill_topk(q, k, starts, ends, 0, own)
    cut = torch.topk(own, 512, dim=1).values[:, -1:]
    picked = own.gather(1, wide.long())
    assert torch.equal((own > cut).sum(1), (picked > cut).sum(1))
    assert bool((picked >= cut).all())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
