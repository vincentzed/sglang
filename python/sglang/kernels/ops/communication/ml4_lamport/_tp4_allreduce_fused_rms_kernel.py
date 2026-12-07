# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TP one-shot Lamport allreduce fused with residual add and RMSNorm, CuTe DSL kernel.

From TensorRT-LLM ``mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py``
(https://github.com/NVIDIA/TensorRT-LLM/pull/21693).

Only the split-row fused kernel is kept, specialized to the options
``ml4_lamport`` compiles; the upstream pure, out-quant and two-shot/NVLS
kernels are dropped. Each TP rank owns a BF16 partial hidden vector for the
same token rows, and the kernel computes, per rank:

    input_local[M, N]
      -> one-shot Lamport allreduce across the TP ranks
      -> + residual[M, N]
      -> residual_output[M, N]
      -> per-row RMSNorm with norm_weight[N]
      -> norm_output[M, N]

Each row is split across a cluster of ``_FUSED_CTAS_PER_ROW`` CTAs that combine
their sum-of-squares partials through distributed shared memory. Readiness is
in-band: bitwise BF16 ``-0.0`` in the symmetric payload buffer marks a vector
that has not arrived. A device signal state picks the ping-pong slot, the last
CTA to enter advances it, and PDL releases dependents at kernel entry. With
``multicast_publish`` one NVLS multicast store per vector replaces the unicast
peer stores.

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
    from cutlass.cutlass_dsl import dsl_user_op as _dsl_user_op
except ImportError:  # pragma: no cover - older DSL packages
    _llvm = None
    _dsl_user_op = None


_FUSED_CTAS_PER_ROW = 4
_SPLIT_ROW_THREADS_PER_BLOCK = 192
_PING_PONG_SIZE = 3
_BF16_VEC_SIZE = 8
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

else:  # pragma: no cover - older DSL packages

    def _multimem_st_v4_b32(*args, **kwargs):
        raise RuntimeError("multimem store requires cutlass._mlir.dialects.llvm")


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


@cute.kernel
def _tp_allreduce_residual_rms_norm_bf16_oneshot_lamport_split_row_kernel(
    input_tensor: cute.Tensor,
    residual_tensor: cute.Tensor,
    norm_weight_tensor: cute.Tensor,
    norm_output_tensor: cute.Tensor,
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
):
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
    numel = cute.size(buffers[0], mode=[2])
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

    # This is deliberately after the device signal snapshot: a PDL successor
    # may start immediately, but its entry wait cannot observe stale slot state.
    if tidx == 0:
        cute.arch.griddepcontrol_launch_dependents()
    ping_slot = signal_i64 % _PING_PONG_SIZE
    clear_slot = (signal_i64 + cutlass.Int64(1)) % _PING_PONG_SIZE
    numel_i64 = cutlass.Int64(numel)
    ping_base = cutlass.Int64(ping_slot) * cutlass.Int64(WORLD_SIZE) * numel_i64
    clear_base = cutlass.Int64(clear_slot) * cutlass.Int64(WORLD_SIZE) * numel_i64
    neg_zero_vec = cutlass.Array(
        cutlass.BFloat16,
        _BF16_VEC_SIZE,
        alignment=_ALIGNMENT_BYTES,
    )
    neg_zero_bits = cutlass.Int16(_NEGATIVE_ZERO_BF16_BITS)
    for lane in cutlass.range_constexpr(_BF16_VEC_SIZE):
        neg_zero_vec[lane] = neg_zero_bits.bitcast(cutlass.BFloat16)

    local_sum_sq = cutlass.Float32(0.0)

    # Re-arm the slot two launches back with -0.0, sized by what that launch published.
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
    clear_vector_idx = bidx * THREADS_PER_BLOCK + tidx
    clear_stride = grid_x * THREADS_PER_BLOCK
    while clear_vector_idx < clear_vectors:
        clear_vector_idx_i64 = cutlass.Int64(clear_vector_idx)
        for source_rank in cutlass.range_constexpr(WORLD_SIZE):
            if source_rank != LOCAL_RANK:
                clear_offset = (
                    clear_base
                    + cutlass.Int64(source_rank) * numel_i64
                    + clear_vector_idx_i64 * cutlass.Int64(_BF16_VEC_SIZE)
                )
                local_buffer.store(
                    neg_zero_vec[
                        0:_BF16_VEC_SIZE,
                        cutlass.align(_ALIGNMENT_BYTES),
                    ],
                    clear_offset,
                    _BF16_VEC_SIZE,
                    alignment=_ALIGNMENT_BYTES,
                    is_volatile=True,
                )
        clear_vector_idx = clear_vector_idx + clear_stride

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
                    ping_base + cutlass.Int64(LOCAL_RANK) * numel_i64 + base_idx_i64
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
                        ping_base + cutlass.Int64(LOCAL_RANK) * numel_i64 + base_idx_i64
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
                        + cutlass.Int64(source_rank) * numel_i64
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
) -> None:
    M = input_tensor.shape[0]
    _tp_allreduce_residual_rms_norm_bf16_oneshot_lamport_split_row_kernel(
        input_tensor,
        residual_tensor,
        norm_weight_tensor,
        norm_output_tensor,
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
    ).launch(
        grid=(M * CTAS_PER_ROW, 1, 1),
        block=(THREADS_PER_BLOCK, 1, 1),
        cluster=(CTAS_PER_ROW, 1, 1),
        stream=stream,
        use_pdl=True,
    )


def compile_fused_for_rank(
    *,
    local_rank: int,
    world_size: int,
    device_id: int,
    n: int,
    eps: float,
    multicast_publish: bool,
):
    cutlass.cuda.initialize_cuda_context(device_id)
    split_row_alignment = _FUSED_CTAS_PER_ROW * _BF16_VEC_SIZE
    if n % split_row_alignment != 0:
        raise ValueError(
            f"n must be divisible by {split_row_alignment} for split-row fused launch, got {n}"
        )
    if multicast_publish and (_dsl_user_op is None or _llvm is None):
        raise RuntimeError("multicast publish requires cutlass._mlir.dialects.llvm")

    sym_m = cute.sym_int32()
    input_tensor = make_fake_compact_tensor(
        cutlass.BFloat16,
        (sym_m, n),
        stride_order=(1, 0),
        assumed_align=_ALIGNMENT_BYTES,
    )
    residual_tensor = make_fake_compact_tensor(
        cutlass.BFloat16,
        (sym_m, n),
        stride_order=(1, 0),
        assumed_align=_ALIGNMENT_BYTES,
    )
    norm_weight_tensor = make_fake_compact_tensor(
        cutlass.BFloat16,
        (n,),
        assumed_align=_ALIGNMENT_BYTES,
    )
    norm_output_tensor = make_fake_compact_tensor(
        cutlass.BFloat16,
        (sym_m, n),
        stride_order=(1, 0),
        assumed_align=_ALIGNMENT_BYTES,
    )
    residual_output_tensor = make_fake_compact_tensor(
        cutlass.BFloat16,
        (sym_m, n),
        stride_order=(1, 0),
        assumed_align=_ALIGNMENT_BYTES,
    )

    workspace_numel = cute.sym_int32(divisibility=_BF16_VEC_SIZE)
    fake_buffers = [
        make_fake_compact_tensor(
            cutlass.BFloat16,
            (_PING_PONG_SIZE, world_size, workspace_numel),
            stride_order=(2, 1, 0),
            assumed_align=_ALIGNMENT_BYTES,
        )
        for _ in range(world_size)
    ]
    fake_signal_state = make_fake_compact_tensor(
        cutlass.Int32,
        (_SIGNAL_STATE_SIZE,),
        assumed_align=_SIGNAL_STATE_ALIGNMENT_BYTES,
    )
    peer_order = tuple(
        (local_rank + peer_ordinal) % world_size for peer_ordinal in range(world_size)
    )

    return cute.compile(
        _tp_allreduce_residual_rms_norm_bf16_oneshot_lamport_split_row,
        input_tensor,
        residual_tensor,
        norm_weight_tensor,
        norm_output_tensor,
        residual_output_tensor,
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
        options="--enable-tvm-ffi",
    )
