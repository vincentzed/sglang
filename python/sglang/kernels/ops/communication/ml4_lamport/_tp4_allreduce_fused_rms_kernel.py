# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TP one-shot and two-shot Lamport allreduce fused with residual add and RMSNorm, CuTe DSL kernel.

From TensorRT-LLM ``mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py``
(https://github.com/NVIDIA/TensorRT-LLM/pull/21693).

One split-row kernel, specialized to the options ``ml4_lamport`` compiles: the
one-shot all-reduce (also in a variant that emits the NVFP4 quant of its norm
output) and, with ``TWO_SHOT``, the two-shot one; the upstream pure kernel and its
flag-based two-shot are dropped. Each TP rank owns a BF16 partial hidden vector
for the same token rows, and the kernel computes, per rank:

    input_local[M, N]
      -> allreduce across the TP ranks
      -> + residual[M, N]
      -> residual_output[M, N]
      -> per-row RMSNorm with norm_weight[N]
      -> norm_output[M, N]
      (-> fp4_output[M, N/2] + scale_output[M, N/16], one-shot out-quant only)

Each row is split across a cluster of ``_FUSED_CTAS_PER_ROW`` CTAs that combine
their sum-of-squares partials through distributed shared memory. Readiness is
in-band: bitwise BF16 ``-0.0`` in the symmetric payload buffer marks a vector
that has not arrived. One-shot: every rank pushes its partial to every peer and
sums all of them. Two-shot: every rank pushes its partial of row ``t`` only to the
row's owner ``t % W``, which sums it and pushes the bf16 sum to every rank. With
``multicast_publish`` one NVLS multicast store per vector replaces the per-peer
stores of a push to every peer.

The signal state picks the ping-pong slot, the last CTA to enter advances it,
each launch re-arms the slot the next launch uses with ``-0.0`` over what its
last launch wrote, and PDL releases dependents at kernel entry. A slot is one
flat range of ``S`` elements: one-shot region ``p`` (rank p's rows) at
``p * ONESHOT_ROWS * N``, two-shot scatter region ``p`` at ``p * ceil(TWOSHOT_ROWS
/ W) * N`` and the broadcast rows from ``S / 2``.

Runs on SM100+ (Blackwell) GPUs with symmetric peer memory and compiles through
TVM FFI, so the environment needs ``apache-tvm-ffi`` installed.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.experimental import primitives as prims

try:
    from cutlass._mlir.dialects import llvm as _llvm
    from cutlass.cutlass_dsl import T as _T
    from cutlass.cutlass_dsl import dsl_user_op as _dsl_user_op
except ImportError:  # pragma: no cover - older DSL packages
    _llvm = None
    _T = None
    _dsl_user_op = None


_FUSED_CTAS_PER_ROW = 4
_SPLIT_ROW_THREADS_PER_BLOCK = 192
_PING_PONG_SIZE = 3
_BF16_VEC_SIZE = 8
_SCALE_BLOCK = 16
_ALIGNMENT_BYTES = 16
_SIGNAL_STATE_ALIGNMENT_BYTES = 4
_NEGATIVE_ZERO_BF16_BITS = -32768
_SIGNAL_COUNTER_INDEX = 0
_SIGNAL_VALUE_INDEX = 1
_SIGNAL_SLOT_COUNTS_INDEX = 2
_SIGNAL_STATE_SIZE = _SIGNAL_SLOT_COUNTS_INDEX + _PING_PONG_SIZE


@cute.jit
def _warp_sum_f32(value):
    value = value + cute.arch.shuffle_sync_bfly(value, 16)
    value = value + cute.arch.shuffle_sync_bfly(value, 8)
    value = value + cute.arch.shuffle_sync_bfly(value, 4)
    value = value + cute.arch.shuffle_sync_bfly(value, 2)
    return value + cute.arch.shuffle_sync_bfly(value, 1)


@cute.jit
def _advance_signal_if_last_cta(
    state_counter_ptr,
    state_signal_ptr,
    signal_state,
    signal_i32,
    ping_slot,
    active_vectors,
    grid_x,
):
    """Last-arrival Lamport state advance.

    Every CTA reads ``signal`` before calling this, then one thread per CTA
    performs a returning ``atom.add`` on the entry counter.  The CTA that
    observes ``grid_x - 1`` is the last one to enter, so every CTA of this
    launch has already snapshotted the current signal and the slot state can
    be advanced immediately.  No CTA ever spins on the counter and the scheme
    is independent of the launch grid size (M may change between launches).
    """
    entered_before = prims.atomicrmw(
        prims.AtomicOp.ADD,
        state_counter_ptr,
        cutlass.Int32(1),
        mem_order=prims.MemOrder.ACQ_REL,
        syncscope=prims.MemScope.GPU,
    )
    if entered_before == grid_x - cutlass.Int32(1):
        ping_count_ptr = (
            signal_state.iterator
            + cutlass.Int64(_SIGNAL_SLOT_COUNTS_INDEX)
            + cutlass.Int64(ping_slot)
        ).llvm_ptr
        next_signal = (signal_i32 + cutlass.Int32(1)) % cutlass.Int32(_PING_PONG_SIZE)
        cute.arch.store(
            ping_count_ptr,
            active_vectors,
            sem="release",
            scope="gpu",
        )
        cute.arch.store(
            state_counter_ptr,
            cutlass.Int32(0),
            sem="release",
            scope="gpu",
        )
        cute.arch.store(
            state_signal_ptr,
            next_signal,
            sem="release",
            scope="gpu",
        )


@cute.jit
def _rearm_slot(
    local_buffer,
    signal_state,
    clear_slot,
    clear_base,
    slot_half,
    first_vector,
    vector_stride,
    N: cutlass.Constexpr[int],
    ONESHOT_ROWS: cutlass.Constexpr[int],
    SCATTER_ROWS: cutlass.Constexpr[int],
    WORLD_SIZE: cutlass.Constexpr[int],
):
    """Write -0.0 over what the last launch on ``clear_slot`` wrote: ``rows`` rows of
    every one-shot region, or for a negative (two-shot) count the owned rows of every
    scatter region and the broadcast rows from the slot's midpoint."""
    rows = cute.arch.load(
        (
            signal_state.iterator
            + cutlass.Int64(_SIGNAL_SLOT_COUNTS_INDEX)
            + cutlass.Int64(clear_slot)
        ).llvm_ptr,
        cutlass.Int32,
        sem="acquire",
        scope="gpu",
    )
    neg_zero_vec = cutlass.Array(
        cutlass.BFloat16,
        _BF16_VEC_SIZE,
        alignment=_ALIGNMENT_BYTES,
    )
    neg_zero_bits = cutlass.Int16(_NEGATIVE_ZERO_BF16_BITS)
    for lane in cutlass.range_constexpr(_BF16_VEC_SIZE):
        neg_zero_vec[lane] = neg_zero_bits.bitcast(cutlass.BFloat16)
    row_vectors = cutlass.Int32(N // _BF16_VEC_SIZE)
    region_rows = cutlass.Int32(ONESHOT_ROWS)
    region_vectors = rows
    if rows < cutlass.Int32(0):
        region_rows = cutlass.Int32(SCATTER_ROWS)
        region_vectors = (
            cutlass.Int32(0) - rows + cutlass.Int32(WORLD_SIZE - 1)
        ) // cutlass.Int32(WORLD_SIZE)
    region_vectors = region_vectors * row_vectors
    idx = first_vector
    while idx < region_vectors:
        offset = clear_base + cutlass.Int64(idx) * cutlass.Int64(_BF16_VEC_SIZE)
        for region in cutlass.range_constexpr(WORLD_SIZE):
            local_buffer.store(
                neg_zero_vec[0:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)],
                offset
                + cutlass.Int64(region) * cutlass.Int64(region_rows) * cutlass.Int64(N),
                _BF16_VEC_SIZE,
                alignment=_ALIGNMENT_BYTES,
                is_volatile=True,
            )
        idx = idx + vector_stride
    if rows < cutlass.Int32(0):
        idx = first_vector
        while idx < (cutlass.Int32(0) - rows) * row_vectors:
            local_buffer.store(
                neg_zero_vec[0:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)],
                clear_base
                + slot_half
                + cutlass.Int64(idx) * cutlass.Int64(_BF16_VEC_SIZE),
                _BF16_VEC_SIZE,
                alignment=_ALIGNMENT_BYTES,
                is_volatile=True,
            )
            idx = idx + vector_stride


@cute.jit
def _publish_cta_partial_to_cluster(cluster_partials, cta_sum, cta_rank, CTAS_PER_ROW):
    """Store this CTA's sum-of-squares partial into slot ``cta_rank`` of every
    CTA in the cluster (including itself) through distributed shared memory.

    Each slot has exactly one writer, so no zero-initialisation or atomics are
    needed and a single release/acquire cluster barrier afterwards makes all
    partials visible everywhere.
    """
    for peer_cta_rank in cutlass.range_constexpr(CTAS_PER_ROW):
        for slot in cutlass.range_constexpr(CTAS_PER_ROW):
            if cta_rank == slot:
                peer_slot = prims.mapa(
                    cluster_partials.data_ptr() + slot,
                    cutlass.Int32(peer_cta_rank),
                )
                peer_slot.store(cta_sum)


@cute.jit
def _cluster_inv_rms_from_partials(cluster_partials, CTAS_PER_ROW, N, eps):
    """Every CTA sums the CTAS_PER_ROW partials in the same fixed order, so all
    CTAs of a row compute a bit-identical inverse RMS without a broadcast."""
    cluster_sum = cutlass.Float32(0.0)
    for slot in cutlass.range_constexpr(CTAS_PER_ROW):
        cluster_sum = cluster_sum + cluster_partials[slot]
    return cute.math.rsqrt(
        cluster_sum * (1.0 / cutlass.Float32(N)) + eps,
        fastmath=True,
    )


if _dsl_user_op is not None:

    @_dsl_user_op
    def _multimem_st_v4_b32(mc_addr, word0, word1, word2, word3, *, loc=None, ip=None):
        """``multimem.st.weak.global.v4`` of four b32 words to a multicast address.

        ``mc_addr`` is the 64-bit multicast virtual address (an ``Int64``); the
        NVSwitch fabric replicates the 16 B store into every rank's copy of the
        symmetric buffer, so one instruction replaces WORLD_SIZE-1 unicast
        remote stores. Register bits are moved as-is (``.f32`` is a bit carrier).
        """
        mc_ptr_int = mc_addr.ir_value(loc=loc, ip=ip)
        _llvm.inline_asm(
            None,
            [
                mc_ptr_int,
                word0.ir_value(loc=loc, ip=ip),
                word1.ir_value(loc=loc, ip=ip),
                word2.ir_value(loc=loc, ip=ip),
                word3.ir_value(loc=loc, ip=ip),
            ],
            "multimem.st.weak.global.v4.f32 [$0], {$1, $2, $3, $4};",
            "l,r,r,r,r,~{memory}",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )

    @_dsl_user_op
    def _rcp_approx_ftz_volatile(value, *, loc=None, ip=None):
        """``rcp.approx.ftz.f32`` that a constant operand cannot fold to the correctly
        rounded reciprocal, as flashinfer's ``reciprocal_approximate_ftz`` (asm volatile)."""
        return cutlass.Float32(
            _llvm.inline_asm(
                _T.f32(),
                [cutlass.Float32(value).ir_value(loc=loc, ip=ip)],
                "rcp.approx.ftz.f32 $0, $1;",
                "=f,f",
                has_side_effects=True,
                asm_dialect=0,
                loc=loc,
                ip=ip,
            )
        )

else:  # pragma: no cover - older DSL packages

    def _multimem_st_v4_b32(*args, **kwargs):
        raise RuntimeError("multimem store requires cutlass._mlir.dialects.llvm")

    def _rcp_approx_ftz_volatile(*args, **kwargs):
        raise RuntimeError("inline rcp requires cutlass._mlir.dialects.llvm")


@cute.jit
def _multicast_publish_bf16x8(mc_addr, values):
    """Pack eight BF16 lanes into four b32 words and multicast-store them."""
    mask = cutlass.Int32(0xFFFF)
    words = [cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0)]
    for pair in cutlass.range_constexpr(_BF16_VEC_SIZE // 2):
        low = values[2 * pair].bitcast(cutlass.Int16).to(cutlass.Int32) & mask
        high = values[2 * pair + 1].bitcast(cutlass.Int16).to(cutlass.Int32) & mask
        words[pair] = low | (high << cutlass.Int32(16))
    _multimem_st_v4_b32(mc_addr, words[0], words[1], words[2], words[3])


@cute.jit
def _all_bf16x8_lanes_ready(values):
    ready = cutlass.Boolean(True)
    neg_zero_bits = cutlass.Int16(_NEGATIVE_ZERO_BF16_BITS)
    for lane in cutlass.range_constexpr(_BF16_VEC_SIZE):
        ready = ready & (values[lane].bitcast(cutlass.Int16) != neg_zero_bits)
    return ready


@cute.jit
def _sanitize_bf16x8(values, dst):
    """Copy with -0.0 written as +0.0: a real -0.0 would read as not-ready."""
    neg_zero_bits = cutlass.Int16(_NEGATIVE_ZERO_BF16_BITS)
    for lane in cutlass.range_constexpr(_BF16_VEC_SIZE):
        lane_value = values[lane]
        if lane_value.bitcast(cutlass.Int16) == neg_zero_bits:
            lane_value = cutlass.BFloat16(0.0)
        dst[lane] = lane_value


@cute.jit
def _poll_bf16x8(local_buffer, offset):
    """Spin on one vector of the local payload buffer until no lane is -0.0."""
    values = local_buffer.load(
        offset, _BF16_VEC_SIZE, alignment=_ALIGNMENT_BYTES, is_volatile=True
    )
    while not _all_bf16x8_lanes_ready(values):
        values = local_buffer.load(
            offset, _BF16_VEC_SIZE, alignment=_ALIGNMENT_BYTES, is_volatile=True
        )
    return values


@cute.jit
def _publish_to_peers(
    buffer_arrays,
    multicast_base,
    offset,
    values,
    LOCAL_RANK: cutlass.Constexpr[int],
    WORLD_SIZE: cutlass.Constexpr[int],
    PEER_ORDER: cutlass.Constexpr[tuple[int, ...]],
    MULTICAST_PUBLISH: cutlass.Constexpr[bool],
):
    """Store one vector at ``offset`` of every peer's buffer: one NVLS multicast store
    (the fabric replicates it to every rank, this one included) or a store per peer."""
    if cutlass.const_expr(MULTICAST_PUBLISH):
        _multicast_publish_bf16x8(
            multicast_base + offset * cutlass.Int64(2),
            values[0:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)],
        )
    else:
        for peer_ordinal in cutlass.range_constexpr(WORLD_SIZE):
            target_rank = PEER_ORDER[peer_ordinal]
            if cutlass.const_expr(target_rank != LOCAL_RANK):
                buffer_arrays[target_rank].store(
                    values[0:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)],
                    offset,
                    _BF16_VEC_SIZE,
                    alignment=_ALIGNMENT_BYTES,
                    is_volatile=True,
                )


@cute.jit
def _sum_partials(
    local_buffer,
    base_offset,
    region_numel,
    input_values,
    LOCAL_RANK: cutlass.Constexpr[int],
    WORLD_SIZE: cutlass.Constexpr[int],
    PEER_ORDER: cutlass.Constexpr[tuple[int, ...]],
):
    """fp32 sum of every rank's vector: the peers' polled at ``base_offset + rank *
    region_numel`` in PEER_ORDER (latency), summed in absolute rank order (numerics)
    with this rank's own ``input_values`` at its position, as TRT-LLM."""
    peer_values_all = cutlass.Array(
        cutlass.BFloat16,
        WORLD_SIZE * _BF16_VEC_SIZE,
        alignment=_ALIGNMENT_BYTES,
    )
    for peer_ordinal in cutlass.range_constexpr(WORLD_SIZE):
        source_rank = PEER_ORDER[peer_ordinal]
        if cutlass.const_expr(source_rank != LOCAL_RANK):
            peer_values_all[
                source_rank * _BF16_VEC_SIZE : _BF16_VEC_SIZE,
                cutlass.align(_ALIGNMENT_BYTES),
            ] = _poll_bf16x8(
                local_buffer, base_offset + cutlass.Int64(source_rank) * region_numel
            )
    acc_f32 = cutlass.full((_BF16_VEC_SIZE,), 0.0, dtype=cutlass.Float32)
    for source_rank in cutlass.range_constexpr(WORLD_SIZE):
        if cutlass.const_expr(source_rank != LOCAL_RANK):
            acc_f32 = acc_f32 + peer_values_all[
                source_rank * _BF16_VEC_SIZE : _BF16_VEC_SIZE,
                cutlass.align(_ALIGNMENT_BYTES),
            ].to(cutlass.Float32)
        else:
            acc_f32 = acc_f32 + input_values.to(cutlass.Float32)
    return acc_f32


@cute.jit
def _decode_positive_e4m3(code: cutlass.Int32) -> cutlass.Float32:
    """Decode a finite non-negative E4M3 byte to FP32."""
    exponent = (code >> cutlass.Int32(3)) & cutlass.Int32(0xF)
    mantissa = code & cutlass.Int32(0x7)
    value = cutlass.Float32(mantissa) * cutlass.Float32(1.0 / 512.0)
    if exponent != cutlass.Int32(0):
        power = cutlass.Int32(exponent + cutlass.Int32(120)) << cutlass.Int32(23)
        value = power.bitcast(cutlass.Float32) * (
            cutlass.Float32(1.0) + cutlass.Float32(mantissa) * cutlass.Float32(0.125)
        )
    return value


@cute.jit
def _store_nvfp4_bf16x8(
    values,
    row,
    col,
    global_scale,
    fp4_output_tensor,
    scale_output_tensor,
    N: cutlass.Constexpr[int],
):
    """NVFP4 quant of 8 BF16 columns into the linear ``[M, N/2]`` codes and ``[M, N/16]``
    e4m3 scales; lanes tidx and tidx ^ 1 hold the two halves of one 16-column block.

    The arithmetic is flashinfer ``fp4_quantize``'s default recipe (4over6 off, fast
    math on): ``sf = gs * (amax * rcp(6))``, codes scaled by ``rcp(e4m3(sf) * rcp(gs))``,
    a block whose scale rounds to zero quantized to zero."""
    quant_f32 = values.to(cutlass.Float32)
    block_max = cutlass.Float32(0.0)
    for lane in cutlass.range_constexpr(_BF16_VEC_SIZE):
        magnitude = cute.math.abs(quant_f32[lane])
        if magnitude > block_max:
            block_max = magnitude
    peer_max = cute.arch.shuffle_sync_bfly(block_max, 1)
    if peer_max > block_max:
        block_max = peer_max
    sf_unquantized = global_scale * (
        block_max * _rcp_approx_ftz_volatile(cutlass.Float32(6.0))
    )
    sf_packed = prims.cvt_f32x2_to_f8x2(
        sf_unquantized,
        sf_unquantized,
        cutlass.Float8E4M3FN,
        rnd=prims.FPRoundingMode.RN,
        sat=prims.SaturationMode.SATFINITE,
    )
    sf_code = cutlass.Int32(sf_packed) & cutlass.Int32(0xFF)
    half_block = (col // cutlass.Int32(_BF16_VEC_SIZE)) & cutlass.Int32(1)
    if half_block == cutlass.Int32(0):
        prims.store_ext(
            cutlass.Int8(sf_code),
            scale_output_tensor.iterator.raw_ptr()
            + (
                row * cutlass.Int32(N // _SCALE_BLOCK)
                + col // cutlass.Int32(_SCALE_BLOCK)
            ),
        )
    output_scale = cutlass.Float32(0.0)
    if sf_code != cutlass.Int32(0):
        output_scale = cute.arch.rcp_approx(
            _decode_positive_e4m3(sf_code) * cute.arch.rcp_approx(global_scale)
        )
    packed_word = cutlass.Int32(0)
    for pair in cutlass.range_constexpr(_BF16_VEC_SIZE // 2):
        # The first operand lands in the high nibble: element 2 * pair in the low one.
        packed_byte = prims.cvt_f32x2_to_f4x2(
            quant_f32[2 * pair + 1] * output_scale,
            quant_f32[2 * pair] * output_scale,
            cutlass.Float4E2M1FN,
            rnd=prims.FPRoundingMode.RN,
        ) & cutlass.Int32(0xFF)
        packed_word = packed_word | (packed_byte << cutlass.Int32(pair * 8))
    prims.store_ext(
        packed_word,
        fp4_output_tensor.iterator.raw_ptr()
        + (row * cutlass.Int32(N // 2) + col // cutlass.Int32(2)),
    )


@cute.kernel
def _tp_allreduce_residual_rms_norm_bf16_oneshot_lamport_split_row_kernel(
    input_tensor: cute.Tensor,
    residual_tensor: cute.Tensor,
    norm_weight_tensor: cute.Tensor,
    global_scale_tensor: cute.Tensor,
    norm_output_tensor: cute.Tensor,
    fp4_output_tensor: cute.Tensor,
    scale_output_tensor: cute.Tensor,
    residual_output_tensor: cute.Tensor,
    buffers: list[cute.Tensor],
    signal_state: cute.Tensor,
    multicast_base: cutlass.Int64,
    eps: cutlass.Constexpr[cutlass.Float32],
    N: cutlass.Constexpr[int],
    LOCAL_RANK: cutlass.Constexpr[int],
    WORLD_SIZE: cutlass.Constexpr[int],
    CTAS_PER_ROW: cutlass.Constexpr[int],
    THREADS_PER_BLOCK: cutlass.Constexpr[int],
    PEER_ORDER: cutlass.Constexpr[tuple[int, ...]],
    MULTICAST_PUBLISH: cutlass.Constexpr[bool],
    EMIT_NVFP4: cutlass.Constexpr[bool],
    TWO_SHOT: cutlass.Constexpr[bool],
    ONESHOT_ROWS: cutlass.Constexpr[int],
    TWOSHOT_ROWS: cutlass.Constexpr[int],
):
    # One-shot: rank p's rows in region p. Two-shot: rank p's partials of the rows
    # rank o owns (row % W == o) in scatter region p on rank o, sums from the midpoint.
    SCATTER_ROWS = (TWOSHOT_ROWS + WORLD_SIZE - 1) // WORLD_SIZE
    REGION_NUMEL = ONESHOT_ROWS * N
    if cutlass.const_expr(TWO_SHOT):
        REGION_NUMEL = SCATTER_ROWS * N
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    grid_x, _, _ = cute.arch.grid_dim()
    cta_rank = cute.arch.block_idx_in_cluster()
    row = bidx // CTAS_PER_ROW

    input_array = cutlass.make_array_view(input_tensor)
    residual_array = cutlass.make_array_view(residual_tensor)
    norm_weight_array = cutlass.make_array_view(norm_weight_tensor)
    norm_output_array = cutlass.make_array_view(norm_output_tensor)
    residual_output_array = cutlass.make_array_view(residual_output_tensor)
    buffer_arrays = [cutlass.make_array_view(buffer) for buffer in buffers]
    local_buffer = buffer_arrays[LOCAL_RANK]

    cols_per_cta = N // CTAS_PER_ROW
    chunk_values_per_thread = (
        cols_per_cta + THREADS_PER_BLOCK - 1
    ) // THREADS_PER_BLOCK
    chunk_values_padded = (
        (chunk_values_per_thread + _BF16_VEC_SIZE - 1) // _BF16_VEC_SIZE
    ) * _BF16_VEC_SIZE
    residual_values = cutlass.Array(
        cutlass.BFloat16,
        chunk_values_padded,
        alignment=_ALIGNMENT_BYTES,
    )
    weight_values = cutlass.Array(
        cutlass.BFloat16,
        chunk_values_padded,
        alignment=_ALIGNMENT_BYTES,
    )
    norm_values = cutlass.Array(
        cutlass.BFloat16,
        _BF16_VEC_SIZE,
        alignment=_ALIGNMENT_BYTES,
    )
    warp_sums = cutlass.Array(
        cutlass.Float32,
        THREADS_PER_BLOCK // 32,
        space=cutlass.AddressSpace.smem,
        alignment=_ALIGNMENT_BYTES,
    )
    # One slot per CTA of the cluster; written remotely via DSMEM by the
    # all-to-all reduction (each slot has exactly one writer).
    cluster_partials = cutlass.Array(
        cutlass.Float32,
        CTAS_PER_ROW,
        space=cutlass.AddressSpace.smem,
        alignment=_ALIGNMENT_BYTES,
    )

    lane_id = tidx % 32
    warp_id = tidx // 32
    numel = cute.size(buffers[0], mode=[1])
    row_base = row * N
    cta_col_base = cta_rank * cutlass.Int32(cols_per_cta)
    state_counter_ptr = (
        signal_state.iterator + cutlass.Int64(_SIGNAL_COUNTER_INDEX)
    ).llvm_ptr
    state_signal_ptr = (
        signal_state.iterator + cutlass.Int64(_SIGNAL_VALUE_INDEX)
    ).llvm_ptr
    cute.arch.griddepcontrol_wait()
    signal_i32 = cute.arch.load(
        state_signal_ptr,
        cutlass.Int32,
        sem="acquire",
        scope="gpu",
    )
    signal_i64 = cutlass.Int64(signal_i32)
    global_scale = cutlass.Float32(0.0)
    if cutlass.const_expr(EMIT_NVFP4):
        global_scale = prims.load_ext(
            global_scale_tensor.iterator.raw_ptr(), dtype=cutlass.Float32
        )

    # This is deliberately after the device signal snapshot: a PDL successor
    # may start immediately, but its entry wait cannot observe stale slot state.
    if tidx == 0:
        cute.arch.griddepcontrol_launch_dependents()
    ping_slot = signal_i64 % _PING_PONG_SIZE
    clear_slot = (signal_i64 + cutlass.Int64(1)) % _PING_PONG_SIZE
    numel_i64 = cutlass.Int64(numel)
    ping_base = cutlass.Int64(ping_slot) * numel_i64
    clear_base = cutlass.Int64(clear_slot) * numel_i64
    broadcast_base = ping_base + numel_i64 // cutlass.Int64(2)

    local_sum_sq = cutlass.Float32(0.0)

    # Every CTA re-arms its share before its publish, which every peer waits for
    # (directly, or through the row's owner) before it can write the re-armed slot.
    _rearm_slot(
        local_buffer,
        signal_state,
        clear_slot,
        clear_base,
        numel_i64 // cutlass.Int64(2),
        bidx * THREADS_PER_BLOCK + tidx,
        grid_x * THREADS_PER_BLOCK,
        N,
        ONESHOT_ROWS,
        SCATTER_ROWS,
        WORLD_SIZE,
    )

    for j in cutlass.range_constexpr(0, chunk_values_per_thread, _BF16_VEC_SIZE):
        col_in_cta = tidx * _BF16_VEC_SIZE + j * THREADS_PER_BLOCK
        if col_in_cta + _BF16_VEC_SIZE <= cols_per_cta:
            col = cta_col_base + col_in_cta
            base_idx = row_base + col

            input_values = input_array[row, :].load(
                col,
                _BF16_VEC_SIZE,
                alignment=_ALIGNMENT_BYTES,
            )
            sanitized_input_values = cutlass.Array(
                cutlass.BFloat16,
                _BF16_VEC_SIZE,
                alignment=_ALIGNMENT_BYTES,
            )
            _sanitize_bf16x8(input_values, sanitized_input_values)
            # The row this rank's partial lands in, inside its own region.
            region_row = row
            if cutlass.const_expr(TWO_SHOT):
                region_row = row // cutlass.Int32(WORLD_SIZE)
            own_offset = (
                ping_base
                + cutlass.Int64(LOCAL_RANK * REGION_NUMEL)
                + cutlass.Int64(region_row * cutlass.Int32(N) + col)
            )
            if cutlass.const_expr(TWO_SHOT):
                owner = row % cutlass.Int32(WORLD_SIZE)
                for target_rank in cutlass.range_constexpr(WORLD_SIZE):
                    if cutlass.const_expr(target_rank != LOCAL_RANK):
                        if owner == cutlass.Int32(target_rank):
                            buffer_arrays[target_rank].store(
                                sanitized_input_values[
                                    0:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)
                                ],
                                own_offset,
                                _BF16_VEC_SIZE,
                                alignment=_ALIGNMENT_BYTES,
                                is_volatile=True,
                            )
            else:
                _publish_to_peers(
                    buffer_arrays,
                    multicast_base,
                    own_offset,
                    sanitized_input_values,
                    LOCAL_RANK,
                    WORLD_SIZE,
                    PEER_ORDER,
                    MULTICAST_PUBLISH,
                )

            # Counter atomic is issued after publication so its round trip
            # overlaps NVLink propagation instead of delaying the publish.
            if j == 0:
                if tidx == 0:
                    # Negative: a two-shot launch, which the re-armer clears differently.
                    slot_rows = cutlass.Int32(cute.size(input_tensor, mode=[0]))
                    if cutlass.const_expr(TWO_SHOT):
                        slot_rows = cutlass.Int32(0) - slot_rows
                    _advance_signal_if_last_cta(
                        state_counter_ptr,
                        state_signal_ptr,
                        signal_state,
                        signal_i32,
                        ping_slot,
                        slot_rows,
                        grid_x,
                    )

            # Issue independent local loads after publication and before
            # polling peers so their latency overlaps NVLink propagation.
            residual_vec = residual_array[row, :].load(
                col,
                _BF16_VEC_SIZE,
                alignment=_ALIGNMENT_BYTES,
            )
            weight_vec = norm_weight_array.load(
                col,
                _BF16_VEC_SIZE,
                alignment=_ALIGNMENT_BYTES,
            )

            region_offset = ping_base + cutlass.Int64(
                region_row * cutlass.Int32(N) + col
            )
            if cutlass.const_expr(TWO_SHOT):
                # The owner sums the row and broadcasts it as bf16; every rank reads it back.
                reduced = cutlass.Array(
                    cutlass.BFloat16,
                    _BF16_VEC_SIZE,
                    alignment=_ALIGNMENT_BYTES,
                )
                broadcast_offset = broadcast_base + cutlass.Int64(base_idx)
                if owner == cutlass.Int32(LOCAL_RANK):
                    _sanitize_bf16x8(
                        _sum_partials(
                            local_buffer,
                            region_offset,
                            cutlass.Int64(REGION_NUMEL),
                            input_values,
                            LOCAL_RANK,
                            WORLD_SIZE,
                            PEER_ORDER,
                        ).to(cutlass.BFloat16),
                        reduced,
                    )
                    _publish_to_peers(
                        buffer_arrays,
                        multicast_base,
                        broadcast_offset,
                        reduced,
                        LOCAL_RANK,
                        WORLD_SIZE,
                        PEER_ORDER,
                        MULTICAST_PUBLISH,
                    )
                else:
                    reduced[0:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)] = (
                        _poll_bf16x8(local_buffer, broadcast_offset)
                    )
                acc_f32 = reduced[0:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)].to(
                    cutlass.Float32
                )
            else:
                acc_f32 = _sum_partials(
                    local_buffer,
                    region_offset,
                    cutlass.Int64(REGION_NUMEL),
                    input_values,
                    LOCAL_RANK,
                    WORLD_SIZE,
                    PEER_ORDER,
                )
            residual_out_vec = (acc_f32 + residual_vec.to(cutlass.Float32)).to(
                cutlass.BFloat16
            )
            residual_output_array[row, :].store(
                residual_out_vec,
                col,
                _BF16_VEC_SIZE,
                alignment=_ALIGNMENT_BYTES,
            )
            residual_values[j:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)] = (
                residual_out_vec
            )
            weight_values[j:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)] = (
                weight_vec
            )

            residual_f32 = residual_out_vec.to(cutlass.Float32)
            local_sum_sq = local_sum_sq + (residual_f32 * residual_f32).reduce("add")

    warp_sum = _warp_sum_f32(local_sum_sq)
    if lane_id == 0:
        warp_sums[warp_id] = warp_sum

    prims.barrier_cta_sync(0)

    cta_sum = cutlass.Float32(0.0)
    if tidx == 0:
        for warp_idx in cutlass.range_constexpr(THREADS_PER_BLOCK // 32):
            cta_sum = cta_sum + warp_sums[warp_idx]
        _publish_cta_partial_to_cluster(
            cluster_partials, cta_sum, cta_rank, CTAS_PER_ROW
        )

    # Single cluster rendezvous: arrive.release publishes the DSMEM partial
    # stores, wait.acquire makes every slot visible; afterwards no CTA
    # touches another CTA's shared memory, so no lifetime barrier is needed.
    prims.barrier_cluster_arrive()
    prims.barrier_cluster_wait()
    inv_rms = _cluster_inv_rms_from_partials(cluster_partials, CTAS_PER_ROW, N, eps)

    for j in cutlass.range_constexpr(0, chunk_values_per_thread, _BF16_VEC_SIZE):
        col_in_cta = tidx * _BF16_VEC_SIZE + j * THREADS_PER_BLOCK
        if col_in_cta + _BF16_VEC_SIZE <= cols_per_cta:
            col = cta_col_base + col_in_cta
            residual_vec = residual_values[
                j:_BF16_VEC_SIZE,
                cutlass.align(_ALIGNMENT_BYTES),
            ]
            weight_vec = weight_values[
                j:_BF16_VEC_SIZE,
                cutlass.align(_ALIGNMENT_BYTES),
            ]
            norm_f32 = residual_vec.to(cutlass.Float32) * inv_rms
            norm_f32 = norm_f32 * weight_vec.to(cutlass.Float32)
            norm_values[0:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)] = (
                norm_f32.to(cutlass.BFloat16)
            )
            norm_output_array[row, :].store(
                norm_values[0:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)],
                col,
                _BF16_VEC_SIZE,
                alignment=_ALIGNMENT_BYTES,
            )
            if cutlass.const_expr(EMIT_NVFP4):
                _store_nvfp4_bf16x8(
                    norm_values[0:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)],
                    row,
                    col,
                    global_scale,
                    fp4_output_tensor,
                    scale_output_tensor,
                    N,
                )


@cute.jit
def _launch_split_row(
    input_tensor: cute.Tensor,
    residual_tensor: cute.Tensor,
    norm_weight_tensor: cute.Tensor,
    global_scale_tensor: cute.Tensor,
    norm_output_tensor: cute.Tensor,
    fp4_output_tensor: cute.Tensor,
    scale_output_tensor: cute.Tensor,
    residual_output_tensor: cute.Tensor,
    buffers: list[cute.Tensor],
    signal_state: cute.Tensor,
    multicast_base: cutlass.Int64,
    stream: cuda.CUstream,
    eps: cutlass.Constexpr[cutlass.Float32],
    N: cutlass.Constexpr[int],
    LOCAL_RANK: cutlass.Constexpr[int],
    WORLD_SIZE: cutlass.Constexpr[int],
    CTAS_PER_ROW: cutlass.Constexpr[int],
    THREADS_PER_BLOCK: cutlass.Constexpr[int],
    PEER_ORDER: cutlass.Constexpr[tuple[int, ...]],
    MULTICAST_PUBLISH: cutlass.Constexpr[bool],
    EMIT_NVFP4: cutlass.Constexpr[bool],
    TWO_SHOT: cutlass.Constexpr[bool],
    ONESHOT_ROWS: cutlass.Constexpr[int],
    TWOSHOT_ROWS: cutlass.Constexpr[int],
) -> None:
    M = input_tensor.shape[0]
    _tp_allreduce_residual_rms_norm_bf16_oneshot_lamport_split_row_kernel(
        input_tensor,
        residual_tensor,
        norm_weight_tensor,
        global_scale_tensor,
        norm_output_tensor,
        fp4_output_tensor,
        scale_output_tensor,
        residual_output_tensor,
        buffers,
        signal_state,
        multicast_base,
        eps,
        N,
        LOCAL_RANK,
        WORLD_SIZE,
        CTAS_PER_ROW,
        THREADS_PER_BLOCK,
        PEER_ORDER,
        MULTICAST_PUBLISH,
        EMIT_NVFP4,
        TWO_SHOT,
        ONESHOT_ROWS,
        TWOSHOT_ROWS,
    ).launch(
        grid=(M * CTAS_PER_ROW, 1, 1),
        block=(THREADS_PER_BLOCK, 1, 1),
        cluster=(CTAS_PER_ROW, 1, 1),
        stream=stream,
        use_pdl=True,
    )


@cute.jit
def _tp_allreduce_residual_rms_norm_bf16_oneshot_lamport_split_row(
    input_tensor: cute.Tensor,
    residual_tensor: cute.Tensor,
    norm_weight_tensor: cute.Tensor,
    norm_output_tensor: cute.Tensor,
    residual_output_tensor: cute.Tensor,
    buffers: list[cute.Tensor],
    signal_state: cute.Tensor,
    multicast_base: cutlass.Int64,
    stream: cuda.CUstream,
    eps: cutlass.Constexpr[cutlass.Float32],
    N: cutlass.Constexpr[int],
    LOCAL_RANK: cutlass.Constexpr[int],
    WORLD_SIZE: cutlass.Constexpr[int],
    CTAS_PER_ROW: cutlass.Constexpr[int],
    THREADS_PER_BLOCK: cutlass.Constexpr[int],
    PEER_ORDER: cutlass.Constexpr[tuple[int, ...]],
    MULTICAST_PUBLISH: cutlass.Constexpr[bool],
    ONESHOT_ROWS: cutlass.Constexpr[int],
    TWOSHOT_ROWS: cutlass.Constexpr[int],
    TWO_SHOT: cutlass.Constexpr[bool],
) -> None:
    # The NVFP4 operands are placeholders: every use sits under EMIT_NVFP4.
    _launch_split_row(
        input_tensor,
        residual_tensor,
        norm_weight_tensor,
        norm_weight_tensor,
        norm_output_tensor,
        norm_output_tensor,
        norm_output_tensor,
        residual_output_tensor,
        buffers,
        signal_state,
        multicast_base,
        stream,
        eps,
        N,
        LOCAL_RANK,
        WORLD_SIZE,
        CTAS_PER_ROW,
        THREADS_PER_BLOCK,
        PEER_ORDER,
        MULTICAST_PUBLISH,
        False,
        TWO_SHOT,
        ONESHOT_ROWS,
        TWOSHOT_ROWS,
    )


@cute.jit
def _tp_allreduce_residual_rms_norm_out_quant_nvfp4_oneshot_lamport_split_row(
    input_tensor: cute.Tensor,
    residual_tensor: cute.Tensor,
    norm_weight_tensor: cute.Tensor,
    global_scale_tensor: cute.Tensor,
    norm_output_tensor: cute.Tensor,
    fp4_output_tensor: cute.Tensor,
    scale_output_tensor: cute.Tensor,
    residual_output_tensor: cute.Tensor,
    buffers: list[cute.Tensor],
    signal_state: cute.Tensor,
    multicast_base: cutlass.Int64,
    stream: cuda.CUstream,
    eps: cutlass.Constexpr[cutlass.Float32],
    N: cutlass.Constexpr[int],
    LOCAL_RANK: cutlass.Constexpr[int],
    WORLD_SIZE: cutlass.Constexpr[int],
    CTAS_PER_ROW: cutlass.Constexpr[int],
    THREADS_PER_BLOCK: cutlass.Constexpr[int],
    PEER_ORDER: cutlass.Constexpr[tuple[int, ...]],
    MULTICAST_PUBLISH: cutlass.Constexpr[bool],
    ONESHOT_ROWS: cutlass.Constexpr[int],
    TWOSHOT_ROWS: cutlass.Constexpr[int],
) -> None:
    _launch_split_row(
        input_tensor,
        residual_tensor,
        norm_weight_tensor,
        global_scale_tensor,
        norm_output_tensor,
        fp4_output_tensor,
        scale_output_tensor,
        residual_output_tensor,
        buffers,
        signal_state,
        multicast_base,
        stream,
        eps,
        N,
        LOCAL_RANK,
        WORLD_SIZE,
        CTAS_PER_ROW,
        THREADS_PER_BLOCK,
        PEER_ORDER,
        MULTICAST_PUBLISH,
        True,
        False,
        ONESHOT_ROWS,
        TWOSHOT_ROWS,
    )


def _fake_rows(sym_m, cols: int):
    return make_fake_compact_tensor(
        cutlass.BFloat16,
        (sym_m, cols),
        stride_order=(1, 0),
        assumed_align=_ALIGNMENT_BYTES,
    )


def _fake_workspace(world_size: int):
    """The payload buffers of every rank and the signal state the kernels share."""
    # Halves of a slot are whole 16 B vectors.
    slot_numel = cute.sym_int32(divisibility=2 * _BF16_VEC_SIZE)
    fake_buffers = [
        make_fake_compact_tensor(
            cutlass.BFloat16,
            (_PING_PONG_SIZE, slot_numel),
            stride_order=(1, 0),
            assumed_align=_ALIGNMENT_BYTES,
        )
        for _ in range(world_size)
    ]
    fake_signal_state = make_fake_compact_tensor(
        cutlass.Int32,
        (_SIGNAL_STATE_SIZE,),
        assumed_align=_SIGNAL_STATE_ALIGNMENT_BYTES,
    )
    return fake_buffers, fake_signal_state


def _compile_split_row(
    *,
    local_rank: int,
    world_size: int,
    device_id: int,
    n: int,
    eps: float,
    multicast_publish: bool,
    oneshot_rows: int,
    twoshot_rows: int,
    emit_nvfp4: bool,
    two_shot: bool,
):
    cutlass.cuda.initialize_cuda_context(device_id)
    split_row_alignment = _FUSED_CTAS_PER_ROW * _BF16_VEC_SIZE
    if emit_nvfp4:
        # The scale-block shuffle needs every lane active in each column chunk.
        split_row_alignment = _FUSED_CTAS_PER_ROW * _SPLIT_ROW_THREADS_PER_BLOCK * 8
    if n % split_row_alignment != 0:
        raise ValueError(
            f"n must be divisible by {split_row_alignment} for split-row fused launch, got {n}"
        )
    if (multicast_publish or emit_nvfp4) and (_dsl_user_op is None or _llvm is None):
        raise RuntimeError(
            "multicast publish and NVFP4 out-quant require cutlass._mlir.dialects.llvm"
        )

    sym_m = cute.sym_int32()
    fake_buffers, fake_signal_state = _fake_workspace(world_size)
    peer_order = tuple(
        (local_rank + peer_ordinal) % world_size for peer_ordinal in range(world_size)
    )
    norm_weight = make_fake_compact_tensor(
        cutlass.BFloat16, (n,), assumed_align=_ALIGNMENT_BYTES
    )
    operands = [_fake_rows(sym_m, n), _fake_rows(sym_m, n), norm_weight]
    if emit_nvfp4:
        operands += [
            make_fake_compact_tensor(cutlass.Float32, (1,), assumed_align=4),
            _fake_rows(sym_m, n),
            make_fake_compact_tensor(
                cutlass.Int8,
                (sym_m, n // 2),
                stride_order=(1, 0),
                assumed_align=_ALIGNMENT_BYTES,
            ),
            make_fake_compact_tensor(
                cutlass.Int8,
                (sym_m, n // _SCALE_BLOCK),
                stride_order=(1, 0),
                assumed_align=_ALIGNMENT_BYTES,
            ),
        ]
    else:
        operands.append(_fake_rows(sym_m, n))
    operands.append(_fake_rows(sym_m, n))
    # The out-quant entry fixes TWO_SHOT off; the plain one takes it.
    mode = () if emit_nvfp4 else (two_shot,)
    return cute.compile(
        _tp_allreduce_residual_rms_norm_out_quant_nvfp4_oneshot_lamport_split_row
        if emit_nvfp4
        else _tp_allreduce_residual_rms_norm_bf16_oneshot_lamport_split_row,
        *operands,
        fake_buffers,
        fake_signal_state,
        cutlass.Int64(0),
        make_fake_stream(),
        cutlass.Float32(eps),
        n,
        local_rank,
        world_size,
        _FUSED_CTAS_PER_ROW,
        _SPLIT_ROW_THREADS_PER_BLOCK,
        peer_order,
        multicast_publish,
        oneshot_rows,
        twoshot_rows,
        *mode,
        options="--enable-tvm-ffi",
    )


def compile_fused_for_rank(**kwargs):
    """One-shot launcher: ``(input, residual, weight, norm_out, residual_out, buffers,
    signal_state, multicast_base, stream)``, rows up to ``oneshot_rows``."""
    return _compile_split_row(emit_nvfp4=False, two_shot=False, **kwargs)


def compile_fused_out_quant_for_rank(**kwargs):
    """One-shot launcher that also writes the NVFP4 quant of its norm output, with
    operands ``(input, residual, weight, global_scale[1] fp32, norm_out,
    fp4_out[M, N/2] int8, scale_out[M, N/16] int8, residual_out, ...)``."""
    return _compile_split_row(emit_nvfp4=True, two_shot=False, **kwargs)


def compile_fused_twoshot_for_rank(**kwargs):
    """Two-shot launcher with the one-shot launcher's operands, rows up to ``twoshot_rows``."""
    return _compile_split_row(emit_nvfp4=False, two_shot=True, **kwargs)
