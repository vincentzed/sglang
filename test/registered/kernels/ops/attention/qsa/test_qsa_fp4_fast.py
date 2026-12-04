"""Unit tests for fast native FP4 (fp4_e4m3_block16) QSA prefill, decode & KV store."""

import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 256
BLOCK_SIZE = 4
BLOCK_TOPK = 512
TOPK_TOKENS = BLOCK_TOPK * BLOCK_SIZE  # 2048
PAGE_SIZE = 64


def _ref_quantize_fp4_e4m3_block16(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference PyTorch implementation of fp4_quant_blocks(..., COMPRESSED_KV=True)."""
    t, h, d = x.shape
    xf = x.float().reshape(t, h, d // 16, 16)
    amax = xf.abs().amax(dim=-1)
    scale_f32 = (
        (amax * (1.0 / 6.0))
        .clamp(min=2.0**-9, max=448.0)
        .to(torch.float8_e4m3fn)
        .float()
    )
    scales_u8 = scale_f32.to(torch.float8_e4m3fn).view(torch.uint8)
    s = (xf / scale_f32.unsqueeze(-1)).clamp(-6.0, 6.0)
    mag = s.abs()
    step = torch.where(
        mag < 2.0,
        torch.full_like(mag, 0.5),
        torch.where(
            mag < 4.0, torch.full_like(mag, 1.0), torch.full_like(mag, 2.0)
        ),
    )
    sgn = torch.where(s > 0, 1.0, torch.where(s < 0, -1.0, 0.0))
    q = torch.round(mag / step) * step * sgn
    a = q.abs()
    mag_code = torch.where(
        a < 2.0, a * 2.0, torch.where(a < 4.0, a + 2.0, a * 0.5 + 4.0)
    )
    code = mag_code.to(torch.int32) | torch.where(
        q < 0, torch.full_like(mag_code, 8, dtype=torch.int32), 0
    )
    code = code.reshape(t, h, d // 2, 2)
    packed = (code[..., 0] | (code[..., 1] << 4)).to(torch.uint8)
    return packed, scales_u8


def _make_sparse_block_indices(
    row_lengths: torch.Tensor,
    num_blocks: int = BLOCK_TOPK,
    block_size: int = BLOCK_SIZE,
    seed: int = 123,
    shared_prefix_frac: float = 0.0,
) -> torch.Tensor:
    """Build sorted causal 4-token block selections expanded to token positions."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    rows = row_lengths.numel()
    topk_tokens = num_blocks * block_size
    out = torch.full(
        (rows, topk_tokens), -1, dtype=torch.int32, device=row_lengths.device
    )
    prev_blocks = None
    for r in range(rows):
        seq_len = int(row_lengths[r].item())
        avail_blocks = max(1, (seq_len + block_size - 1) // block_size)
        if avail_blocks <= num_blocks:
            chosen = torch.arange(avail_blocks, dtype=torch.int32)
        elif prev_blocks is not None and shared_prefix_frac > 0.0:
            keep = min(int(num_blocks * shared_prefix_frac), prev_blocks.numel())
            kept = prev_blocks[:keep]
            kept = kept[kept < avail_blocks]
            pool = torch.randperm(avail_blocks, generator=gen, dtype=torch.int32)
            mask = ~torch.isin(pool, kept)
            extra = pool[mask][: num_blocks - kept.numel()]
            chosen = torch.cat([kept, extra]).sort().values
        else:
            chosen = (
                torch.randperm(avail_blocks, generator=gen, dtype=torch.int32)[
                    :num_blocks
                ]
                .sort()
                .values
            )
        prev_blocks = chosen
        tokens = (
            chosen[:, None] * block_size
            + torch.arange(block_size, dtype=torch.int32)[None, :]
        ).reshape(-1)
        valid = tokens < seq_len
        tokens = tokens[valid]
        out[r, : tokens.numel()] = tokens.to(row_lengths.device)
    return out


def _torch_fp4_sparse_attn_ref(
    q: torch.Tensor,
    k_codes: torch.Tensor,
    v_codes: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    req_to_token: torch.Tensor,
    row_req_indices: torch.Tensor,
    indices: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Pure-PyTorch float32 reference over FP4 KV pool."""
    from sglang.kernels.ops.quantization.fp4_compressed_kv import (
        dequantize_compressed_kv_fp4,
    )

    k_deq = dequantize_compressed_kv_fp4(k_codes, k_scales, dtype=torch.bfloat16).float()
    v_deq = dequantize_compressed_kv_fp4(v_codes, v_scales, dtype=torch.bfloat16).float()
    rows, q_heads, head_dim = q.shape
    kv_heads = k_codes.shape[1]
    group = q_heads // kv_heads
    out = torch.zeros((rows, q_heads, head_dim), dtype=torch.float32, device=q.device)
    for r in range(rows):
        req = int(row_req_indices[r].item())
        slen = int(seq_lens[r].item())
        pos = indices[r]
        valid = pos[(pos >= 0) & (pos < slen)].long()
        if valid.numel() == 0:
            continue
        slots = req_to_token[req, valid].long()
        k_sel = k_deq[slots].repeat_interleave(group, dim=1)  # [N, HQ, D]
        v_sel = v_deq[slots].repeat_interleave(group, dim=1)
        qr = q[r].float()  # [HQ, D]
        scores = torch.einsum("hd,nhd->hn", qr, k_sel) * scale
        probs = torch.softmax(scores, dim=-1)
        out[r] = torch.einsum("hn,nhd->hd", probs, v_sel)
    return out.to(torch.bfloat16)


@pytest.mark.parametrize("num_tokens", [1, 4, 8, 16, 32, 64, 512, 4096])
@pytest.mark.parametrize("non_contiguous", [False, True])
def test_store_compressed_kv_fp4_pair_bit_exact(num_tokens, non_contiguous):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from sglang.kernels.ops.quantization.fp4_compressed_kv import (
        dequantize_compressed_kv_fp4,
        store_compressed_kv_fp4,
        store_compressed_kv_fp4_pair,
    )

    device = torch.device("cuda")
    torch.manual_seed(42 + num_tokens)
    pool_size = max(num_tokens * 2 + 17, 128)
    if non_contiguous:
        qkv = torch.randn(
            num_tokens, NUM_KV_HEADS * 3, HEAD_DIM, dtype=torch.bfloat16, device=device
        )
        k = qkv[:, :NUM_KV_HEADS]
        v = qkv[:, NUM_KV_HEADS : 2 * NUM_KV_HEADS]
    else:
        k = torch.randn(
            num_tokens, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device
        )
        v = torch.randn(
            num_tokens, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device
        )
    # Include boundary values near 0, subnormals, and large magnitudes.
    if num_tokens >= 4:
        k[0, 0, :16] = 0.0
        k[1, 1, :16] = torch.linspace(-1e-3, 1e-3, 16, dtype=torch.bfloat16, device=device)
        v[0, 1, :16] = torch.linspace(-500.0, 500.0, 16, dtype=torch.bfloat16, device=device)

    loc = torch.randperm(pool_size, device=device, dtype=torch.int64)[:num_tokens]
    k_codes = torch.zeros(
        (pool_size, NUM_KV_HEADS, HEAD_DIM // 2), dtype=torch.uint8, device=device
    )
    v_codes = torch.zeros_like(k_codes)
    k_scales = torch.zeros(
        (pool_size, NUM_KV_HEADS, HEAD_DIM // 16), dtype=torch.uint8, device=device
    )
    v_scales = torch.zeros_like(k_scales)

    store_compressed_kv_fp4_pair(k, v, loc, k_codes, k_scales, v_codes, v_scales)

    ref_kc, ref_ks = _ref_quantize_fp4_e4m3_block16(k)
    ref_vc, ref_vs = _ref_quantize_fp4_e4m3_block16(v)
    assert torch.equal(k_codes[loc], ref_kc)
    assert torch.equal(k_scales[loc], ref_ks)
    assert torch.equal(v_codes[loc], ref_vc)
    assert torch.equal(v_scales[loc], ref_vs)

    # Also verify single-tensor store_compressed_kv_fp4 bit-identity.
    k_codes_single = torch.zeros_like(k_codes)
    k_scales_single = torch.zeros_like(k_scales)
    store_compressed_kv_fp4(k, loc, k_codes_single, k_scales_single)
    assert torch.equal(k_codes_single[loc], ref_kc)
    assert torch.equal(k_scales_single[loc], ref_ks)

    # Verify round-trip dequantization fidelity.
    k_deq = dequantize_compressed_kv_fp4(k_codes[loc], k_scales[loc])
    cos = F.cosine_similarity(k.float().flatten(), k_deq.float().flatten(), dim=0)
    assert cos > 0.985


@pytest.mark.parametrize(
    "case",
    [
        # (prefix_lens, extend_lens)
        ([0], [2048]),
        ([0, 0], [512, 1024]),
        ([4096], [512]),
        ([1024, 8192], [256, 1024]),
        ([32000], [768]),
    ],
)
def test_sparse_gqa_paged_prefill_fp4_triton(case):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from sglang.kernels.ops.quantization.fp4_compressed_kv import (
        store_compressed_kv_fp4_pair,
    )
    from sglang.srt.layers.attention.qsa.sparse_attn import (
        pack_qsa_prefill_kv,
        sparse_gqa_fwd_interface_triton_ck,
        sparse_gqa_paged_prefill_fp4_triton,
    )

    device = torch.device("cuda")
    torch.manual_seed(77)
    prefix_lens, extend_lens = case
    seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
    bs = len(seq_lens)
    total_k = sum(seq_lens)
    total_q = sum(extend_lens)
    max_k = max(seq_lens)
    max_q = max(extend_lens)
    pool_size = total_k + 64

    k_raw = torch.randn(
        total_k, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    v_raw = torch.randn(
        total_k, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    loc = torch.randperm(pool_size, device=device, dtype=torch.int64)[:total_k]

    k_codes = torch.zeros(
        (pool_size, NUM_KV_HEADS, HEAD_DIM // 2), dtype=torch.uint8, device=device
    )
    v_codes = torch.zeros_like(k_codes)
    k_scales = torch.zeros(
        (pool_size, NUM_KV_HEADS, HEAD_DIM // 16), dtype=torch.uint8, device=device
    )
    v_scales = torch.zeros_like(k_scales)
    store_compressed_kv_fp4_pair(
        k_raw, v_raw, loc, k_codes, k_scales, v_codes, v_scales
    )

    req_to_token = torch.full(
        (bs, max_k), -1, dtype=torch.int32, device=device
    )
    offset = 0
    row_vis_lens = []
    for b in range(bs):
        slen = seq_lens[b]
        elen = extend_lens[b]
        plen = prefix_lens[b]
        req_to_token[b, :slen] = loc[offset : offset + slen].to(torch.int32)
        offset += slen
        for qi in range(elen):
            row_vis_lens.append(plen + qi + 1)

    indices = _make_sparse_block_indices(
        torch.tensor(row_vis_lens, dtype=torch.int32),
        num_blocks=BLOCK_TOPK,
        block_size=BLOCK_SIZE,
        seed=91 + total_k,
    ).to(device)

    q = torch.randn(total_q, NUM_Q_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device)
    cu_q = torch.tensor(
        [0] + list(torch.tensor(extend_lens).cumsum(0).tolist()),
        dtype=torch.int32,
        device=device,
    )
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    cu_k = F.pad(seq_lens_t.cumsum(0, dtype=torch.int32), (1, 0)).contiguous()
    req_indices = torch.arange(bs, dtype=torch.int32, device=device)
    scale = HEAD_DIM**-0.5

    # Reference: pack_qsa_prefill_kv + sparse_gqa_fwd_interface_triton_ck
    packed_k, packed_v = pack_qsa_prefill_kv(
        k=k_codes,
        v=v_codes,
        req_to_token=req_to_token,
        req_indices=req_indices,
        cu_k=cu_k,
        total_k=total_k,
        max_k=max_k,
        output_dtype=torch.bfloat16,
        k_scales=k_scales,
        v_scales=v_scales,
    )
    ref = sparse_gqa_fwd_interface_triton_ck(
        q, packed_k, packed_v, indices, cu_q, cu_k, seq_lens_t, scale, max_q=max_q
    )

    out = sparse_gqa_paged_prefill_fp4_triton(
        q,
        k_codes,
        v_codes,
        k_scales,
        v_scales,
        req_to_token,
        indices,
        cu_q,
        seq_lens_t,
        scale,
        max_q=max_q,
    )

    max_diff = (out.float() - ref.float()).abs().max().item()
    cos_sim = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    assert max_diff < 2e-2, f"max_diff={max_diff} too large"
    assert cos_sim > 0.99999, f"cos_sim={cos_sim} too low"


@pytest.mark.parametrize(
    "case",
    [
        ([0], [512]),
        ([4096], [512]),
        ([2048, 8192], [512, 1024]),
    ],
)
def test_qsa_fp4_prefill_sm100(case):
    from sglang.srt.utils import is_sm100_supported

    if not torch.cuda.is_available() or not is_sm100_supported():
        pytest.skip("requires SM100/SM103 GPU")
    from sglang.kernels.ops.attention.qsa_fp4_prefill import qsa_fp4_prefill_sm100
    from sglang.kernels.ops.quantization.fp4_compressed_kv import (
        store_compressed_kv_fp4_pair,
    )
    from sglang.srt.layers.attention.qsa.sparse_attn import (
        sparse_gqa_paged_prefill_fp4_triton,
    )

    device = torch.device("cuda")
    torch.manual_seed(133)
    prefix_lens, extend_lens = case
    seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
    bs = len(seq_lens)
    total_k = sum(seq_lens)
    total_q = sum(extend_lens)
    max_k = max(seq_lens)
    max_q = max(extend_lens)
    pool_size = total_k + 64

    k_raw = torch.randn(
        total_k, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    v_raw = torch.randn(
        total_k, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    loc = torch.randperm(pool_size, device=device, dtype=torch.int64)[:total_k]
    k_codes = torch.zeros(
        (pool_size, NUM_KV_HEADS, HEAD_DIM // 2), dtype=torch.uint8, device=device
    )
    v_codes = torch.zeros_like(k_codes)
    k_scales = torch.zeros(
        (pool_size, NUM_KV_HEADS, HEAD_DIM // 16), dtype=torch.uint8, device=device
    )
    v_scales = torch.zeros_like(k_scales)
    store_compressed_kv_fp4_pair(
        k_raw, v_raw, loc, k_codes, k_scales, v_codes, v_scales
    )

    req_to_token = torch.full((bs, max_k), -1, dtype=torch.int32, device=device)
    offset = 0
    row_vis_lens = []
    for b in range(bs):
        slen = seq_lens[b]
        elen = extend_lens[b]
        plen = prefix_lens[b]
        req_to_token[b, :slen] = loc[offset : offset + slen].to(torch.int32)
        offset += slen
        for qi in range(elen):
            row_vis_lens.append(plen + qi + 1)

    indices = _make_sparse_block_indices(
        torch.tensor(row_vis_lens, dtype=torch.int32),
        num_blocks=BLOCK_TOPK,
        block_size=BLOCK_SIZE,
        seed=55,
        shared_prefix_frac=0.9,
    ).to(device)

    q = torch.randn(total_q, NUM_Q_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device)
    cu_q = torch.tensor(
        [0] + list(torch.tensor(extend_lens).cumsum(0).tolist()),
        dtype=torch.int32,
        device=device,
    )
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    scale = HEAD_DIM**-0.5

    ref = sparse_gqa_paged_prefill_fp4_triton(
        q,
        k_codes,
        v_codes,
        k_scales,
        v_scales,
        req_to_token,
        indices,
        cu_q,
        seq_lens_t,
        scale,
        max_q=max_q,
    )
    out = qsa_fp4_prefill_sm100(
        q,
        k_codes,
        v_codes,
        k_scales,
        v_scales,
        req_to_token,
        indices,
        cu_q,
        seq_lens_t,
        scale,
        extend_lens=extend_lens,
        max_seq_len=max_k,
    )
    max_diff = (out.float() - ref.float()).abs().max().item()
    cos_sim = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    assert max_diff < 2e-2, f"max_diff={max_diff}"
    assert cos_sim > 0.9999, f"cos_sim={cos_sim}"


@pytest.mark.parametrize("batch", [1, 16, 64])
@pytest.mark.parametrize("rows_per_req", [1, 4, 8])
def test_qsa_fp4_decode_sm100_matches_trtllm(batch, rows_per_req):
    from sglang.srt.utils import is_sm100_supported

    if not torch.cuda.is_available() or not is_sm100_supported():
        pytest.skip("requires SM100/SM103 GPU")
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache
    from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

    from sglang.kernels.ops.attention.qsa_fp4_decode import qsa_fp4_decode_sm100
    from sglang.kernels.ops.quantization.fp4_compressed_kv import (
        store_compressed_kv_fp4_pair,
    )
    from sglang.srt.layers.attention.qsa.sparse_attn import (
        qwen_sparse_fp4_kv_gather_paged_triton,
    )

    device = torch.device("cuda")
    torch.manual_seed(2026 + batch * 17 + rows_per_req)
    rows = batch * rows_per_req
    max_ctx = 8192
    pool_size = batch * 4096 + 128

    base_lens = torch.randint(256, max_ctx - rows_per_req, (batch,), dtype=torch.int32)
    if batch >= 2:
        # Include short (< topk) and long (> topk) sequences.
        base_lens[0] = 64
        base_lens[-1] = max_ctx - rows_per_req - 1
    seq_lens_cpu = (
        base_lens[:, None] + torch.arange(1, rows_per_req + 1, dtype=torch.int32)[None, :]
    ).reshape(-1)
    seq_lens = seq_lens_cpu.to(device)

    # Allocate unique pool slots for every request's context.
    req_to_token = torch.full((batch, max_ctx), -1, dtype=torch.int32, device=device)
    needed_slots = int(seq_lens_cpu.view(batch, rows_per_req)[:, -1].sum().item())
    if needed_slots > pool_size:
        pool_size = needed_slots + 64
    all_slots = torch.randperm(pool_size, device=device, dtype=torch.int32)[:needed_slots]
    off = 0
    for b in range(batch):
        slen = int(seq_lens_cpu.view(batch, rows_per_req)[b, -1].item())
        req_to_token[b, :slen] = all_slots[off : off + slen]
        off += slen

    k_raw = torch.randn(
        needed_slots, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    v_raw = torch.randn(
        needed_slots, NUM_KV_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    k_codes = torch.zeros(
        (pool_size, NUM_KV_HEADS, HEAD_DIM // 2), dtype=torch.uint8, device=device
    )
    v_codes = torch.zeros_like(k_codes)
    k_scales = torch.zeros(
        (pool_size, NUM_KV_HEADS, HEAD_DIM // 16), dtype=torch.uint8, device=device
    )
    v_scales = torch.zeros_like(k_scales)
    store_compressed_kv_fp4_pair(
        k_raw, v_raw, all_slots.long(), k_codes, k_scales, v_codes, v_scales
    )

    row_req = (
        torch.arange(batch, dtype=torch.int32, device=device)
        .repeat_interleave(rows_per_req)
    )
    indices = _make_sparse_block_indices(
        seq_lens_cpu,
        num_blocks=BLOCK_TOPK,
        block_size=BLOCK_SIZE,
        seed=303 + batch + rows_per_req,
        shared_prefix_frac=0.9,
    ).to(device)
    q = torch.randn(rows, NUM_Q_HEADS, HEAD_DIM, dtype=torch.bfloat16, device=device)
    scale = HEAD_DIM**-0.5

    # Reference 1: existing native_fp4 TRT-LLM gather + decode path.
    topk = indices.shape[1]
    pages_per_row = (topk + PAGE_SIZE - 1) // PAGE_SIZE
    stride = pages_per_row * PAGE_SIZE
    packed_k = torch.zeros(
        (rows * stride, NUM_KV_HEADS, HEAD_DIM // 2), dtype=torch.uint8, device=device
    )
    packed_v = torch.zeros_like(packed_k)
    packed_ks = torch.zeros(
        (rows * stride, NUM_KV_HEADS, HEAD_DIM // 16), dtype=torch.uint8, device=device
    )
    packed_vs = torch.zeros_like(packed_ks)
    query_fp8 = torch.empty(q.shape, dtype=torch.float8_e4m3fn, device=device)
    valid_counts = torch.empty(rows, dtype=torch.int32, device=device)
    qwen_sparse_fp4_kv_gather_paged_triton(
        k_codes,
        v_codes,
        k_scales,
        v_scales,
        req_to_token,
        row_req,
        indices,
        seq_lens,
        packed_k,
        packed_v,
        packed_ks,
        packed_vs,
        q,
        query_fp8,
        valid_counts,
        rows,
        topk,
        stride,
        PAGE_SIZE,
    )
    block_tables = (
        torch.arange(rows, dtype=torch.int32, device=device)[:, None] * pages_per_row
        + torch.arange(pages_per_row, dtype=torch.int32, device=device)[None, :]
    ).contiguous()
    kc = packed_k.view(-1, NUM_KV_HEADS, PAGE_SIZE, HEAD_DIM // 2)
    vc = packed_v.view(-1, NUM_KV_HEADS, PAGE_SIZE, HEAD_DIM // 2)
    ksc = packed_ks.view(-1, NUM_KV_HEADS, PAGE_SIZE, HEAD_DIM // 16).view(
        torch.float8_e4m3fn
    )
    vsc = packed_vs.view(-1, NUM_KV_HEADS, PAGE_SIZE, HEAD_DIM // 16).view(
        torch.float8_e4m3fn
    )
    ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    cnt_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
        rows, NUM_Q_HEADS, torch.cuda.get_device_properties(device).multi_processor_count
    )
    cnt = torch.zeros(cnt_bytes, dtype=torch.uint8, device=device)
    trt_out = trtllm_batch_decode_with_kv_cache(
        query=query_fp8,
        kv_cache=(kc, vc),
        workspace_buffer=ws,
        block_tables=block_tables,
        seq_lens=valid_counts,
        max_seq_len=stride,
        bmm1_scale=scale,
        bmm2_scale=1.0,
        out_dtype=torch.float8_e4m3fn,
        kv_cache_sf=(ksc, vsc),
        multi_ctas_kv_counter_buffer=cnt,
    )

    out = qsa_fp4_decode_sm100(
        q,
        k_codes,
        v_codes,
        k_scales,
        v_scales,
        req_to_token,
        row_req,
        indices,
        seq_lens,
        scale,
        rows_per_request=rows_per_req,
    )

    # Check against TRT-LLM FP8-output decode.
    cos_trt = F.cosine_similarity(
        out.float().flatten(), trt_out.float().flatten(), dim=0
    ).item()
    assert cos_trt > 0.99, f"cos_trt={cos_trt}"

    # Check against exact PyTorch float32 dequantized reference on B=1 (and small B)
    # and explicitly force rows_per_cta=rows_per_req to exercise union paths.
    if batch == 1:
        ref_f32 = _torch_fp4_sparse_attn_ref(
            q, k_codes, v_codes, k_scales, v_scales, req_to_token, row_req, indices, seq_lens, scale
        )
        max_diff_ref = (out.float() - ref_f32.float()).abs().max().item()
        cos_ref = F.cosine_similarity(
            out.float().flatten(), ref_f32.float().flatten(), dim=0
        ).item()
        assert max_diff_ref < 5e-3, f"max_diff_ref={max_diff_ref}"
        assert cos_ref > 0.9999, f"cos_ref={cos_ref}"

        if rows_per_req in (4, 8):
            out_union = qsa_fp4_decode_sm100(
                q,
                k_codes,
                v_codes,
                k_scales,
                v_scales,
                req_to_token,
                row_req,
                indices,
                seq_lens,
                scale,
                rows_per_request=rows_per_req,
                rows_per_cta=rows_per_req,
            )
            max_diff_union = (out_union.float() - ref_f32.float()).abs().max().item()
            assert max_diff_union < 5e-3, f"max_diff_union={max_diff_union}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
