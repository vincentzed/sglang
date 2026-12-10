# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TP one-shot and two-shot Lamport allreduce fused with residual add and RMSNorm, CuTe DSL kernels.

From TensorRT-LLM ``mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py``
(https://github.com/NVIDIA/TensorRT-LLM/pull/21693).

The split-row one-shot kernel (also in the variant that emits the NVFP4 quant of
its norm output) and the two-shot kernel are kept, specialized to the options
``ml4_lamport`` compiles; the upstream pure kernel is dropped. Each TP rank owns
a BF16 partial hidden vector for the same token rows, and the kernels compute,
per rank:

    input_local[M, N]
      -> allreduce across the TP ranks
      -> + residual[M, N]
      -> residual_output[M, N]
      -> per-row RMSNorm with norm_weight[N]
      -> norm_output[M, N]
      (-> fp4_output[M, N/2] + scale_output[M, N/16], one-shot out-quant only)

One-shot: each row is split across a cluster of ``_FUSED_CTAS_PER_ROW`` CTAs
that combine their sum-of-squares partials through distributed shared memory.
Readiness is in-band: bitwise BF16 ``-0.0`` in the symmetric payload buffer
marks a vector that has not arrived. With ``multicast_publish`` one NVLS
multicast store per vector replaces the unicast peer stores.

Two-shot: rank ``r`` owns rows ``r, r + W, ...``, sums them from every rank's
staged copy and the others read the sums back; int32 ready flags, not the
sentinel, gate its data.

Both kernels share the payload buffer, the slot rotation and the device signal
state: the signal picks the ping-pong slot, the last CTA to enter advances it,
each launch re-arms the slot the next launch uses with ``-0.0``, and PDL
releases dependents at kernel entry. A slot is one flat range of ``S`` elements:
one-shot region ``p`` (rank p's rows) at ``p * ONESHOT_ROWS * N``, two-shot
staged rows at 0 and their sums at ``S / 2``, past every one-shot region.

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
_TWOSHOT_THREADS_PER_BLOCK = 256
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
# Two-shot flag regions of a slot.
_TWOSHOT_FLAG_INPUT_READY = 0
_TWOSHOT_FLAG_SUM_READY = 1
TWOSHOT_FLAG_REGIONS = 2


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
    first_vector,
    vector_stride,
    REGION_NUMEL: cutlass.Constexpr[int],
    LOCAL_RANK: cutlass.Constexpr[int],
    WORLD_SIZE: cutlass.Constexpr[int],
):
    """Write -0.0 over what the last launch on ``clear_slot`` left in the one-shot
    regions: a one-shot count covers that many vectors of every peer region, a negative
    (two-shot) count the staged rows from the slot start."""
    clear_count_ptr = (
        signal_state.iterator
        + cutlass.Int64(_SIGNAL_SLOT_COUNTS_INDEX)
        + cutlass.Int64(clear_slot)
    ).llvm_ptr
    clear_vectors = cute.arch.load(
        clear_count_ptr,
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
    clear_vector_idx = first_vector
    if clear_vectors >= cutlass.Int32(0):
        while clear_vector_idx < clear_vectors:
            clear_vector_idx_i64 = cutlass.Int64(clear_vector_idx)
            for source_rank in cutlass.range_constexpr(WORLD_SIZE):
                if source_rank != LOCAL_RANK:
                    local_buffer.store(
                        neg_zero_vec[0:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)],
                        clear_base
                        + cutlass.Int64(source_rank * REGION_NUMEL)
                        + clear_vector_idx_i64 * cutlass.Int64(_BF16_VEC_SIZE),
                        _BF16_VEC_SIZE,
                        alignment=_ALIGNMENT_BYTES,
                        is_volatile=True,
                    )
            clear_vector_idx = clear_vector_idx + vector_stride
    else:
        staged_vectors = cutlass.min(
            cutlass.Int32(0) - clear_vectors,
            cutlass.Int32(WORLD_SIZE * REGION_NUMEL // _BF16_VEC_SIZE),
        )
        while clear_vector_idx < staged_vectors:
            local_buffer.store(
                neg_zero_vec[0:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)],
                clear_base
                + cutlass.Int64(clear_vector_idx) * cutlass.Int64(_BF16_VEC_SIZE),
                _BF16_VEC_SIZE,
                alignment=_ALIGNMENT_BYTES,
                is_volatile=True,
            )
            clear_vector_idx = clear_vector_idx + vector_stride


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
    ONESHOT_ROWS: cutlass.Constexpr[int],
):
    REGION_NUMEL = ONESHOT_ROWS * N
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
    neg_zero_bits = cutlass.Int16(_NEGATIVE_ZERO_BF16_BITS)

    local_sum_sq = cutlass.Float32(0.0)

    # Every CTA re-arms its share before its publish, which every peer waits for
    # before it can start the launch that writes the re-armed slot.
    _rearm_slot(
        local_buffer,
        signal_state,
        clear_slot,
        clear_base,
        bidx * THREADS_PER_BLOCK + tidx,
        grid_x * THREADS_PER_BLOCK,
        REGION_NUMEL,
        LOCAL_RANK,
        WORLD_SIZE,
    )

    for j in cutlass.range_constexpr(0, chunk_values_per_thread, _BF16_VEC_SIZE):
        col_in_cta = tidx * _BF16_VEC_SIZE + j * THREADS_PER_BLOCK
        if col_in_cta + _BF16_VEC_SIZE <= cols_per_cta:
            col = cta_col_base + col_in_cta
            base_idx = row_base + col
            base_idx_i64 = cutlass.Int64(base_idx)

            input_values = input_array[row, :].load(
                col,
                _BF16_VEC_SIZE,
                alignment=_ALIGNMENT_BYTES,
            )
            # A real -0.0 input would read as not-ready on the peers, so publish it as +0.0.
            sanitized_input_values = cutlass.Array(
                cutlass.BFloat16,
                _BF16_VEC_SIZE,
                alignment=_ALIGNMENT_BYTES,
            )
            for lane in cutlass.range_constexpr(_BF16_VEC_SIZE):
                lane_value = input_values[lane]
                if lane_value.bitcast(cutlass.Int16) == neg_zero_bits:
                    lane_value = cutlass.BFloat16(0.0)
                sanitized_input_values[lane] = lane_value

            if MULTICAST_PUBLISH:
                # One NVLS multicast store lands in slot[LOCAL_RANK] of every
                # rank (including this one); the fabric does the replication,
                # so egress bytes drop from (WORLD_SIZE-1)x to 1x. Sentinel
                # polling on the receiving side is unchanged.
                multicast_offset = (
                    ping_base + cutlass.Int64(LOCAL_RANK * REGION_NUMEL) + base_idx_i64
                )
                _multicast_publish_bf16x8(
                    multicast_base + multicast_offset * cutlass.Int64(2),
                    sanitized_input_values[
                        0:_BF16_VEC_SIZE,
                        cutlass.align(_ALIGNMENT_BYTES),
                    ],
                )
            for peer_ordinal in cutlass.range_constexpr(WORLD_SIZE):
                target_rank = PEER_ORDER[peer_ordinal]
                if (not MULTICAST_PUBLISH) and target_rank != LOCAL_RANK:
                    write_offset = (
                        ping_base
                        + cutlass.Int64(LOCAL_RANK * REGION_NUMEL)
                        + base_idx_i64
                    )
                    buffer_arrays[target_rank].store(
                        sanitized_input_values[
                            0:_BF16_VEC_SIZE,
                            cutlass.align(_ALIGNMENT_BYTES),
                        ],
                        write_offset,
                        _BF16_VEC_SIZE,
                        alignment=_ALIGNMENT_BYTES,
                        is_volatile=True,
                    )

            # Counter atomic is issued after publication so its round trip
            # overlaps NVLink propagation instead of delaying the publish.
            if j == 0:
                if tidx == 0:
                    active_vectors_i32 = (
                        cutlass.Int32(cute.size(input_tensor, mode=[0]))
                        * cutlass.Int32(N)
                    ) // cutlass.Int32(_BF16_VEC_SIZE)
                    _advance_signal_if_last_cta(
                        state_counter_ptr,
                        state_signal_ptr,
                        signal_state,
                        signal_i32,
                        ping_slot,
                        active_vectors_i32,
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

            acc_f32 = cutlass.full((_BF16_VEC_SIZE,), 0.0, dtype=cutlass.Float32)

            peer_values_all = cutlass.Array(
                cutlass.BFloat16,
                WORLD_SIZE * _BF16_VEC_SIZE,
                alignment=_ALIGNMENT_BYTES,
            )
            for peer_ordinal in cutlass.range_constexpr(WORLD_SIZE):
                source_rank = PEER_ORDER[peer_ordinal]
                if source_rank != LOCAL_RANK:
                    read_offset = (
                        ping_base
                        + cutlass.Int64(source_rank * REGION_NUMEL)
                        + base_idx_i64
                    )
                    peer_values = local_buffer.load(
                        read_offset,
                        _BF16_VEC_SIZE,
                        alignment=_ALIGNMENT_BYTES,
                        is_volatile=True,
                    )
                    while not _all_bf16x8_lanes_ready(peer_values):
                        peer_values = local_buffer.load(
                            read_offset,
                            _BF16_VEC_SIZE,
                            alignment=_ALIGNMENT_BYTES,
                            is_volatile=True,
                        )
                    peer_values_all[
                        source_rank * _BF16_VEC_SIZE : _BF16_VEC_SIZE,
                        cutlass.align(_ALIGNMENT_BYTES),
                    ] = peer_values
            # Polled in PEER_ORDER (latency), summed in absolute rank order (numerics);
            # the own partial enters at its rank position, as TRT-LLM.
            for source_rank in cutlass.range_constexpr(WORLD_SIZE):
                if source_rank != LOCAL_RANK:
                    peer_values = peer_values_all[
                        source_rank * _BF16_VEC_SIZE : _BF16_VEC_SIZE,
                        cutlass.align(_ALIGNMENT_BYTES),
                    ]
                    acc_f32 = acc_f32 + peer_values.to(cutlass.Float32)
                else:
                    acc_f32 = acc_f32 + input_values.to(cutlass.Float32)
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
def _launch_oneshot(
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
    ONESHOT_ROWS: cutlass.Constexpr[int],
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
        ONESHOT_ROWS,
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
) -> None:
    # The NVFP4 operands are placeholders: every use sits under EMIT_NVFP4.
    _launch_oneshot(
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
        ONESHOT_ROWS,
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
) -> None:
    _launch_oneshot(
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
        ONESHOT_ROWS,
    )


@cute.jit
def _twoshot_row_epilogue(
    row,
    sum_values,
    residual_array,
    norm_weight_array,
    norm_output_array,
    residual_output_array,
    warp_sums,
    tidx,
    eps: cutlass.Constexpr[cutlass.Float32],
    N: cutlass.Constexpr[int],
    THREADS_PER_BLOCK: cutlass.Constexpr[int],
    VECS_PER_THREAD: cutlass.Constexpr[int],
):
    """Residual add and RMSNorm of one full row; ``sum_values`` holds this thread's
    BF16x8 vectors of the reduced row, vector ``v`` at column ``(tidx + v * THREADS_PER_BLOCK) * 8``."""
    lane_id = tidx % 32
    warp_id = tidx // 32
    residual_out_values = cutlass.Array(
        cutlass.BFloat16,
        VECS_PER_THREAD * _BF16_VEC_SIZE,
        alignment=_ALIGNMENT_BYTES,
    )
    weight_values = cutlass.Array(
        cutlass.BFloat16,
        VECS_PER_THREAD * _BF16_VEC_SIZE,
        alignment=_ALIGNMENT_BYTES,
    )
    local_sum_sq = cutlass.Float32(0.0)
    for v in cutlass.range_constexpr(VECS_PER_THREAD):
        col = (tidx + cutlass.Int32(v * THREADS_PER_BLOCK)) * cutlass.Int32(
            _BF16_VEC_SIZE
        )
        lane_base = v * _BF16_VEC_SIZE
        sum_vec = sum_values[lane_base:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)]
        residual_vec = residual_array[row, :].load(
            col, _BF16_VEC_SIZE, alignment=_ALIGNMENT_BYTES
        )
        weight_vec = norm_weight_array.load(
            col, _BF16_VEC_SIZE, alignment=_ALIGNMENT_BYTES
        )
        residual_out_vec = (
            sum_vec.to(cutlass.Float32) + residual_vec.to(cutlass.Float32)
        ).to(cutlass.BFloat16)
        residual_output_array[row, :].store(
            residual_out_vec, col, _BF16_VEC_SIZE, alignment=_ALIGNMENT_BYTES
        )
        residual_out_values[
            lane_base:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)
        ] = residual_out_vec
        weight_values[lane_base:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)] = (
            weight_vec
        )
        residual_f32 = residual_out_vec.to(cutlass.Float32)
        local_sum_sq = local_sum_sq + (residual_f32 * residual_f32).reduce("add")

    warp_sum = _warp_sum_f32(local_sum_sq)
    if lane_id == 0:
        warp_sums[warp_id] = warp_sum
    prims.barrier_cta_sync(0)
    # Every thread sums the warp partials in the same fixed order, so the row
    # gets one bit-identical inverse RMS without a broadcast.
    cta_sum = cutlass.Float32(0.0)
    for warp_idx in cutlass.range_constexpr(THREADS_PER_BLOCK // 32):
        cta_sum = cta_sum + warp_sums[warp_idx]
    inv_rms = cute.math.rsqrt(cta_sum * (1.0 / cutlass.Float32(N)) + eps, fastmath=True)
    # The next row reuses warp_sums; keep the slow readers from seeing its partials.
    prims.barrier_cta_sync(0)

    for v in cutlass.range_constexpr(VECS_PER_THREAD):
        col = (tidx + cutlass.Int32(v * THREADS_PER_BLOCK)) * cutlass.Int32(
            _BF16_VEC_SIZE
        )
        lane_base = v * _BF16_VEC_SIZE
        residual_vec = residual_out_values[
            lane_base:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)
        ]
        weight_vec = weight_values[
            lane_base:_BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)
        ]
        norm_f32 = residual_vec.to(cutlass.Float32) * inv_rms
        norm_f32 = norm_f32 * weight_vec.to(cutlass.Float32)
        norm_output_array[row, :].store(
            norm_f32.to(cutlass.BFloat16),
            col,
            _BF16_VEC_SIZE,
            alignment=_ALIGNMENT_BYTES,
        )


@cute.jit
def _twoshot_stage_group(
    group,
    tidx,
    m_rows,
    input_array,
    local_buffer,
    ready_flags,
    input_region_base,
    flag_in_base,
    N: cutlass.Constexpr[int],
    WORLD_SIZE: cutlass.Constexpr[int],
    THREADS_PER_BLOCK: cutlass.Constexpr[int],
    VECS_PER_THREAD: cutlass.Constexpr[int],
):
    """Copy this rank's rows ``group * W + r`` into the input region and release each
    row's input-ready flag on its owner, rank ``r``."""
    stage_values = cutlass.Array(
        cutlass.BFloat16,
        VECS_PER_THREAD * _BF16_VEC_SIZE,
        alignment=_ALIGNMENT_BYTES,
    )
    for r in cutlass.range_constexpr(WORLD_SIZE):
        row = group * cutlass.Int32(WORLD_SIZE) + cutlass.Int32(r)
        if row < m_rows:
            for v in cutlass.range_constexpr(VECS_PER_THREAD):
                col = (tidx + cutlass.Int32(v * THREADS_PER_BLOCK)) * cutlass.Int32(
                    _BF16_VEC_SIZE
                )
                stage_values[
                    v * _BF16_VEC_SIZE : _BF16_VEC_SIZE,
                    cutlass.align(_ALIGNMENT_BYTES),
                ] = input_array[row, :].load(
                    col, _BF16_VEC_SIZE, alignment=_ALIGNMENT_BYTES
                )
            row_offset = input_region_base + cutlass.Int64(row) * cutlass.Int64(N)
            for v in cutlass.range_constexpr(VECS_PER_THREAD):
                col = (tidx + cutlass.Int32(v * THREADS_PER_BLOCK)) * cutlass.Int32(
                    _BF16_VEC_SIZE
                )
                local_buffer.store(
                    stage_values[
                        v * _BF16_VEC_SIZE : _BF16_VEC_SIZE,
                        cutlass.align(_ALIGNMENT_BYTES),
                    ],
                    row_offset + cutlass.Int64(col),
                    _BF16_VEC_SIZE,
                    alignment=_ALIGNMENT_BYTES,
                )
    prims.barrier_cta_sync(0)
    if tidx == 0:
        for r in cutlass.range_constexpr(WORLD_SIZE):
            row = group * cutlass.Int32(WORLD_SIZE) + cutlass.Int32(r)
            if row < m_rows:
                prims.red(
                    prims.ReductionOp.ADD,
                    prims.ReductionType.S32,
                    (
                        ready_flags[r].iterator + flag_in_base + cutlass.Int64(row)
                    ).llvm_ptr,
                    cutlass.Int32(1),
                    mem_order=prims.MemOrder.RELEASE,
                    mem_scope=prims.MemScope.SYS,
                )


@cute.jit
def _twoshot_consume_flag(flag_ptr, arrivals_expected: cutlass.Constexpr[int], tidx):
    """Thread 0 waits for the flag's arrivals and takes them back (each flag has one reader,
    so it is zero again for the slot's next use); then the CTA syncs."""
    if tidx == 0:
        arrivals = cute.arch.load(flag_ptr, cutlass.Int32, sem="acquire", scope="sys")
        while arrivals < cutlass.Int32(arrivals_expected):
            arrivals = cute.arch.load(
                flag_ptr, cutlass.Int32, sem="acquire", scope="sys"
            )
        prims.red(
            prims.ReductionOp.ADD,
            prims.ReductionType.S32,
            flag_ptr,
            cutlass.Int32(-arrivals_expected),
            mem_order=prims.MemOrder.RELAXED,
            mem_scope=prims.MemScope.SYS,
        )
    prims.barrier_cta_sync(0)


@cute.jit
def _twoshot_reduce_own_row(
    row,
    tidx,
    buffer_arrays,
    ready_flags,
    warp_sums,
    epilogue_operands,
    input_region_base,
    sum_region_base,
    flag_in_base,
    flag_sum_base,
    eps: cutlass.Constexpr[cutlass.Float32],
    N: cutlass.Constexpr[int],
    LOCAL_RANK: cutlass.Constexpr[int],
    WORLD_SIZE: cutlass.Constexpr[int],
    THREADS_PER_BLOCK: cutlass.Constexpr[int],
    VECS_PER_THREAD: cutlass.Constexpr[int],
):
    """Sum the row this rank owns over every rank's staged copy (fp32 in rank order
    0..W-1, as the one-shot kernel), keep the bf16 sum in the local sum region,
    normalize the row and release its sum-ready flag on every peer."""
    sum_values = cutlass.Array(
        cutlass.BFloat16,
        VECS_PER_THREAD * _BF16_VEC_SIZE,
        alignment=_ALIGNMENT_BYTES,
    )
    _twoshot_consume_flag(
        (ready_flags[LOCAL_RANK].iterator + flag_in_base + cutlass.Int64(row)).llvm_ptr,
        WORLD_SIZE,
        tidx,
    )
    in_row_offset = input_region_base + cutlass.Int64(row) * cutlass.Int64(N)
    sum_row_offset = sum_region_base + cutlass.Int64(row) * cutlass.Int64(N)
    for v in cutlass.range_constexpr(VECS_PER_THREAD):
        col_i64 = cutlass.Int64(
            (tidx + cutlass.Int32(v * THREADS_PER_BLOCK))
            * cutlass.Int32(_BF16_VEC_SIZE)
        )
        acc_f32 = cutlass.full((_BF16_VEC_SIZE,), 0.0, dtype=cutlass.Float32)
        for src in cutlass.range_constexpr(WORLD_SIZE):
            acc_f32 = acc_f32 + buffer_arrays[src].load(
                in_row_offset + col_i64,
                _BF16_VEC_SIZE,
                alignment=_ALIGNMENT_BYTES,
                is_volatile=True,
            ).to(cutlass.Float32)
        sum_values[
            v * _BF16_VEC_SIZE : _BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)
        ] = acc_f32.to(cutlass.BFloat16)
        buffer_arrays[LOCAL_RANK].store(
            sum_values[
                v * _BF16_VEC_SIZE : _BF16_VEC_SIZE, cutlass.align(_ALIGNMENT_BYTES)
            ],
            sum_row_offset + col_i64,
            _BF16_VEC_SIZE,
            alignment=_ALIGNMENT_BYTES,
        )
    _twoshot_row_epilogue(
        row,
        sum_values,
        *epilogue_operands,
        warp_sums,
        tidx,
        eps,
        N,
        THREADS_PER_BLOCK,
        VECS_PER_THREAD,
    )
    # Every thread's sum store precedes the release.
    prims.barrier_cta_sync(0)
    if tidx == 0:
        for target_rank in cutlass.range_constexpr(WORLD_SIZE):
            if cutlass.const_expr(target_rank != LOCAL_RANK):
                prims.red(
                    prims.ReductionOp.ADD,
                    prims.ReductionType.S32,
                    (
                        ready_flags[target_rank].iterator
                        + flag_sum_base
                        + cutlass.Int64(row)
                    ).llvm_ptr,
                    cutlass.Int32(1),
                    mem_order=prims.MemOrder.RELEASE,
                    mem_scope=prims.MemScope.SYS,
                )


@cute.jit
def _twoshot_normalize_peer_rows(
    group,
    tidx,
    m_rows,
    buffer_arrays,
    ready_flags,
    warp_sums,
    epilogue_operands,
    sum_region_base,
    flag_sum_base,
    eps: cutlass.Constexpr[cutlass.Float32],
    N: cutlass.Constexpr[int],
    LOCAL_RANK: cutlass.Constexpr[int],
    WORLD_SIZE: cutlass.Constexpr[int],
    THREADS_PER_BLOCK: cutlass.Constexpr[int],
    VECS_PER_THREAD: cutlass.Constexpr[int],
):
    """Normalize the group's rows other ranks own, each from its owner's sum region once
    the owner releases it; the rotated start keeps the ranks off one owner at a time."""
    sum_values = cutlass.Array(
        cutlass.BFloat16,
        VECS_PER_THREAD * _BF16_VEC_SIZE,
        alignment=_ALIGNMENT_BYTES,
    )
    for peer_ordinal in cutlass.range_constexpr(1, WORLD_SIZE):
        peer_rank = (LOCAL_RANK + peer_ordinal) % WORLD_SIZE
        row = group * cutlass.Int32(WORLD_SIZE) + cutlass.Int32(peer_rank)
        if row < m_rows:
            _twoshot_consume_flag(
                (
                    ready_flags[LOCAL_RANK].iterator
                    + flag_sum_base
                    + cutlass.Int64(row)
                ).llvm_ptr,
                1,
                tidx,
            )
            sum_row_offset = sum_region_base + cutlass.Int64(row) * cutlass.Int64(N)
            for v in cutlass.range_constexpr(VECS_PER_THREAD):
                col_i64 = cutlass.Int64(
                    (tidx + cutlass.Int32(v * THREADS_PER_BLOCK))
                    * cutlass.Int32(_BF16_VEC_SIZE)
                )
                sum_values[
                    v * _BF16_VEC_SIZE : _BF16_VEC_SIZE,
                    cutlass.align(_ALIGNMENT_BYTES),
                ] = buffer_arrays[peer_rank].load(
                    sum_row_offset + col_i64,
                    _BF16_VEC_SIZE,
                    alignment=_ALIGNMENT_BYTES,
                    is_volatile=True,
                )
            _twoshot_row_epilogue(
                row,
                sum_values,
                *epilogue_operands,
                warp_sums,
                tidx,
                eps,
                N,
                THREADS_PER_BLOCK,
                VECS_PER_THREAD,
            )


@cute.jit
def _twoshot_enter(
    signal_state,
    numel_i64,
    flag_rows_i64,
    m_rows,
    tidx,
    grid_x,
    N: cutlass.Constexpr[int],
    WORLD_SIZE: cutlass.Constexpr[int],
):
    """Snapshot the slot, release PDL dependents, count this CTA in; returns the slot to
    re-arm and this launch's staged-row, sum and flag bases."""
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
    # After the signal snapshot, as in the one-shot kernel.
    if tidx == 0:
        cute.arch.griddepcontrol_launch_dependents()
    ping_slot = signal_i64 % _PING_PONG_SIZE
    ping_base = cutlass.Int64(ping_slot) * numel_i64
    flag_base = cutlass.Int64(ping_slot) * cutlass.Int64(TWOSHOT_FLAG_REGIONS)
    if tidx == 0:
        # Negative: the launch that re-arms this slot clears the staged rows, not peer regions.
        _advance_signal_if_last_cta(
            (signal_state.iterator + cutlass.Int64(_SIGNAL_COUNTER_INDEX)).llvm_ptr,
            state_signal_ptr,
            signal_state,
            signal_i32,
            ping_slot,
            cutlass.Int32(0)
            - (m_rows * cutlass.Int32(N)) // cutlass.Int32(_BF16_VEC_SIZE),
            grid_x,
        )
    return (
        (signal_i64 + cutlass.Int64(1)) % _PING_PONG_SIZE,
        ping_base,
        ping_base + numel_i64 // cutlass.Int64(2),
        (flag_base + cutlass.Int64(_TWOSHOT_FLAG_INPUT_READY)) * flag_rows_i64,
        (flag_base + cutlass.Int64(_TWOSHOT_FLAG_SUM_READY)) * flag_rows_i64,
    )


@cute.kernel
def _tp_allreduce_residual_rms_norm_bf16_twoshot_kernel(
    input_tensor: cute.Tensor,
    residual_tensor: cute.Tensor,
    norm_weight_tensor: cute.Tensor,
    norm_output_tensor: cute.Tensor,
    residual_output_tensor: cute.Tensor,
    buffers: list[cute.Tensor],
    ready_flags: list[cute.Tensor],
    signal_state: cute.Tensor,
    eps: cutlass.Constexpr[cutlass.Float32],
    N: cutlass.Constexpr[int],
    LOCAL_RANK: cutlass.Constexpr[int],
    WORLD_SIZE: cutlass.Constexpr[int],
    THREADS_PER_BLOCK: cutlass.Constexpr[int],
    ONESHOT_ROWS: cutlass.Constexpr[int],
):
    """Row ``g * W + r`` is rank r's. CTAs ``[0, G)`` are producers, one per group g of W
    rows: stage the group, reduce and normalize this rank's row, release its sum. CTAs
    ``[G, 2G)`` are consumers: normalize the group's other rows once their owners release them."""
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    grid_x, _, _ = cute.arch.grid_dim()
    VECS_PER_THREAD = N // (_BF16_VEC_SIZE * THREADS_PER_BLOCK)

    m_rows = cutlass.Int32(cute.size(input_tensor, mode=[0]))
    input_array = cutlass.make_array_view(input_tensor)
    residual_array = cutlass.make_array_view(residual_tensor)
    norm_weight_array = cutlass.make_array_view(norm_weight_tensor)
    norm_output_array = cutlass.make_array_view(norm_output_tensor)
    residual_output_array = cutlass.make_array_view(residual_output_tensor)
    buffer_arrays = [cutlass.make_array_view(buffer) for buffer in buffers]
    warp_sums = cutlass.Array(
        cutlass.Float32,
        THREADS_PER_BLOCK // 32,
        space=cutlass.AddressSpace.smem,
        alignment=_ALIGNMENT_BYTES,
    )

    numel_i64 = cutlass.Int64(cute.size(buffers[0], mode=[1]))
    clear_slot, input_region_base, sum_region_base, flag_in_base, flag_sum_base = (
        _twoshot_enter(
            signal_state,
            numel_i64,
            cutlass.Int64(cute.size(ready_flags[0], mode=[2])),
            m_rows,
            tidx,
            grid_x,
            N,
            WORLD_SIZE,
        )
    )
    num_groups = grid_x // cutlass.Int32(2)
    epilogue_operands = (
        residual_array,
        norm_weight_array,
        norm_output_array,
        residual_output_array,
    )
    if bidx < num_groups:
        # Only producers re-arm: every peer waits on flags they release after it, so no
        # peer can finish this launch and write the re-armed slot before they are done.
        _rearm_slot(
            buffer_arrays[LOCAL_RANK],
            signal_state,
            clear_slot,
            cutlass.Int64(clear_slot) * numel_i64,
            bidx * THREADS_PER_BLOCK + tidx,
            num_groups * THREADS_PER_BLOCK,
            ONESHOT_ROWS * N,
            LOCAL_RANK,
            WORLD_SIZE,
        )
        _twoshot_stage_group(
            bidx,
            tidx,
            m_rows,
            input_array,
            buffer_arrays[LOCAL_RANK],
            ready_flags,
            input_region_base,
            flag_in_base,
            N,
            WORLD_SIZE,
            THREADS_PER_BLOCK,
            VECS_PER_THREAD,
        )
        own_row = bidx * cutlass.Int32(WORLD_SIZE) + cutlass.Int32(LOCAL_RANK)
        if own_row < m_rows:
            _twoshot_reduce_own_row(
                own_row,
                tidx,
                buffer_arrays,
                ready_flags,
                warp_sums,
                epilogue_operands,
                input_region_base,
                sum_region_base,
                flag_in_base,
                flag_sum_base,
                eps,
                N,
                LOCAL_RANK,
                WORLD_SIZE,
                THREADS_PER_BLOCK,
                VECS_PER_THREAD,
            )
    else:
        _twoshot_normalize_peer_rows(
            bidx - num_groups,
            tidx,
            m_rows,
            buffer_arrays,
            ready_flags,
            warp_sums,
            epilogue_operands,
            sum_region_base,
            flag_sum_base,
            eps,
            N,
            LOCAL_RANK,
            WORLD_SIZE,
            THREADS_PER_BLOCK,
            VECS_PER_THREAD,
        )


@cute.jit
def _tp_allreduce_residual_rms_norm_bf16_twoshot(
    input_tensor: cute.Tensor,
    residual_tensor: cute.Tensor,
    norm_weight_tensor: cute.Tensor,
    norm_output_tensor: cute.Tensor,
    residual_output_tensor: cute.Tensor,
    buffers: list[cute.Tensor],
    ready_flags: list[cute.Tensor],
    signal_state: cute.Tensor,
    stream: cuda.CUstream,
    eps: cutlass.Constexpr[cutlass.Float32],
    N: cutlass.Constexpr[int],
    LOCAL_RANK: cutlass.Constexpr[int],
    WORLD_SIZE: cutlass.Constexpr[int],
    THREADS_PER_BLOCK: cutlass.Constexpr[int],
    ONESHOT_ROWS: cutlass.Constexpr[int],
) -> None:
    M = input_tensor.shape[0]
    num_groups = (M + WORLD_SIZE - 1) // WORLD_SIZE
    _tp_allreduce_residual_rms_norm_bf16_twoshot_kernel(
        input_tensor,
        residual_tensor,
        norm_weight_tensor,
        norm_output_tensor,
        residual_output_tensor,
        buffers,
        ready_flags,
        signal_state,
        eps,
        N,
        LOCAL_RANK,
        WORLD_SIZE,
        THREADS_PER_BLOCK,
        ONESHOT_ROWS,
    ).launch(
        grid=(2 * num_groups, 1, 1),
        block=(THREADS_PER_BLOCK, 1, 1),
        stream=stream,
        use_pdl=True,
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


def _compile_oneshot(
    *,
    local_rank: int,
    world_size: int,
    device_id: int,
    n: int,
    eps: float,
    multicast_publish: bool,
    emit_nvfp4: bool,
    oneshot_rows: int,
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
        options="--enable-tvm-ffi",
    )


def compile_fused_for_rank(
    *,
    local_rank: int,
    world_size: int,
    device_id: int,
    n: int,
    eps: float,
    multicast_publish: bool,
    oneshot_rows: int,
):
    return _compile_oneshot(
        local_rank=local_rank,
        world_size=world_size,
        device_id=device_id,
        n=n,
        eps=eps,
        multicast_publish=multicast_publish,
        emit_nvfp4=False,
        oneshot_rows=oneshot_rows,
    )


def compile_fused_out_quant_for_rank(
    *,
    local_rank: int,
    world_size: int,
    device_id: int,
    n: int,
    eps: float,
    multicast_publish: bool,
    oneshot_rows: int,
):
    """One-shot launcher that also writes the NVFP4 quant of its norm output, with
    operands ``(input, residual, weight, global_scale[1] fp32, norm_out,
    fp4_out[M, N/2] int8, scale_out[M, N/16] int8, residual_out, ...)``."""
    return _compile_oneshot(
        local_rank=local_rank,
        world_size=world_size,
        device_id=device_id,
        n=n,
        eps=eps,
        multicast_publish=multicast_publish,
        emit_nvfp4=True,
        oneshot_rows=oneshot_rows,
    )


def compile_fused_twoshot_for_rank(
    *,
    local_rank: int,
    world_size: int,
    device_id: int,
    n: int,
    eps: float,
    oneshot_rows: int,
):
    """Two-shot launcher: ``(input, residual, weight, norm_out, residual_out, buffers,
    ready_flags, signal_state, stream)``, ``ready_flags`` every rank's ``[3, 2, max_rows]``
    int32 flags."""
    cutlass.cuda.initialize_cuda_context(device_id)
    if n % (_BF16_VEC_SIZE * _TWOSHOT_THREADS_PER_BLOCK) != 0:
        raise ValueError(
            "two-shot needs n divisible by "
            f"{_BF16_VEC_SIZE * _TWOSHOT_THREADS_PER_BLOCK} (whole 16 B vectors per thread), got {n}"
        )

    sym_m = cute.sym_int32()
    fake_buffers, fake_signal_state = _fake_workspace(world_size)
    flag_rows = cute.sym_int32()
    fake_ready_flags = [
        make_fake_compact_tensor(
            cutlass.Int32,
            (_PING_PONG_SIZE, TWOSHOT_FLAG_REGIONS, flag_rows),
            stride_order=(2, 1, 0),
            assumed_align=_SIGNAL_STATE_ALIGNMENT_BYTES,
        )
        for _ in range(world_size)
    ]
    return cute.compile(
        _tp_allreduce_residual_rms_norm_bf16_twoshot,
        _fake_rows(sym_m, n),
        _fake_rows(sym_m, n),
        make_fake_compact_tensor(
            cutlass.BFloat16, (n,), assumed_align=_ALIGNMENT_BYTES
        ),
        _fake_rows(sym_m, n),
        _fake_rows(sym_m, n),
        fake_buffers,
        fake_ready_flags,
        fake_signal_state,
        make_fake_stream(),
        cutlass.Float32(eps),
        n,
        local_rank,
        world_size,
        _TWOSHOT_THREADS_PER_BLOCK,
        oneshot_rows,
        options="--enable-tvm-ffi",
    )
