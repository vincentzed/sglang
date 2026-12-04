// QSA prefill sparse attention on SM100 / SM103 (tcgen05) reading directly from fp4_e4m3_block16 KV pool
// via slot_table: a union kernel merges the top-k rows of kRows consecutive query rows into one slot list
// with a row mask, and an attention kernel unpacks E2M1 + E4M3 -> F16 on the fly and runs tcgen05::mma_f16_ss.
#include "qsa_fp4_common.cuh"

namespace sglang {

namespace qsa_fp4_prefill_sm100 {

using namespace qsa_fp4;

constexpr int kWorkers = 512;          // four warpgroups; thread & 127 is its TMEM lane
constexpr int kBlock = kWorkers + 64;  // workers + QK issuing warp + PV issuing warp
constexpr int kSync = kWorkers + 32;   // named barrier joining workers and one issuing warp
constexpr int kRing = 8;               // tiles of entries in shared memory
constexpr float kMove = 12.f;          // log2 distance above head reference that rescales O (keeps P <= 2^12 in f16)
constexpr int kUnionThreads = 512;
constexpr int kMeta = 4;               // per group: count, first row, rows, sequence

struct UnionParams {
  const int32_t* idx;         // [R, TOPK] logical positions, -1 = hole
  const int32_t* cu_q;        // [S + 1] first row of each entry
  const int32_t* kv_len;      // [S] visible KV length of each entry
  const int32_t* slot_table;  // [NS_ST, CTX] logical pos -> physical pool slot
  int32_t* slots;             // [G, cap] physical KV pool slots
  uint8_t* masks;             // [G, cap]
  int32_t* meta;              // [G, kMeta]
  int64_t stride_idx, stride_st;
  int32_t topk, cap, nseq, slot_rows, map_words;
};

struct Params {
  const uint16_t* q;         // bf16 [R, HQ, D]
  const uint8_t* k_codes;    // uint8 [slots, HKV, 128]
  const uint8_t* v_codes;    // uint8 [slots, HKV, 128]
  const uint8_t* k_scales;   // uint8 (e4m3fn) [slots, HKV, 16]
  const uint8_t* v_scales;   // uint8 (e4m3fn) [slots, HKV, 16]
  const int32_t* slots;
  const uint8_t* masks;
  const int32_t* meta;
  uint16_t* out;             // bf16 [R, HQ, D]
  int64_t stride_qr, stride_qh;
  int64_t stride_kslot, stride_kh, stride_ksslot, stride_ksh;
  int64_t stride_vslot, stride_vh, stride_vsslot, stride_vsh;
  int64_t stride_or, stride_oh;
  float qk_scale;
  int32_t cap, HKV;
};

SGL_DEVICE bool any_in_warpgroup(const int id, const bool pred) {
  uint32_t r;
  asm volatile(
      "{\n .reg .pred p, q;\n setp.ne.u32 q, %1, 0;\n bar.red.or.pred p, %2, 128, q;\n selp.u32 %0, 1, 0, p;\n}"
      : "=r"(r)
      : "r"(static_cast<uint32_t>(pred)), "r"(id)
      : "memory");
  return r != 0;
}

SGL_DEVICE uint32_t used_bytes(const uint32_t w) {
  return ((((w & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | w) & 0x80808080u) >> 7;
}

template <int kRows>
__global__ void __launch_bounds__(kUnionThreads) union_kernel(const __grid_constant__ UnionParams p) {
  extern __shared__ __align__(16) uint32_t smem_union[];
  const int tid = threadIdx.x;
  const int threads = blockDim.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = blockIdx.x;
  uint32_t* const s_map = smem_union;
  uint32_t* const s_aux = s_map + p.map_words;  // [32] warp sums, twice, count, entry, its first group

  if (tid == 0) {
    int s = 0;
    int g0 = 0;
    while (s + 1 < p.nseq) {
      const int next = g0 + (p.cu_q[s + 1] - p.cu_q[s] + kRows - 1) / kRows;
      if (group < next) break;
      g0 = next;
      ++s;
    }
    s_aux[32] = 0;
    s_aux[33] = 0;
    s_aux[34] = static_cast<uint32_t>(s);
    s_aux[35] = static_cast<uint32_t>(g0);
  }
  __syncthreads();
  const int s = static_cast<int>(s_aux[34]);
  const int q0 = p.cu_q[s];
  const int q1 = p.cu_q[s + 1];
  const int row0 = q0 + (group - static_cast<int>(s_aux[35])) * kRows;
  const int n = min(kRows, q1 - row0);
  const int vis0 = p.kv_len[s] - q1 + row0 + 1;
  const int words = max(0, (vis0 + n + 2) >> 2);
  const int32_t* const st_row = p.slot_table + static_cast<int64_t>(s % p.slot_rows) * p.stride_st;
  int32_t* const out_slot = p.slots + static_cast<int64_t>(group) * p.cap;
  uint8_t* const out_mask = p.masks + static_cast<int64_t>(group) * p.cap;

  bool merged = words <= p.map_words;
  if (merged) {
    for (int w = tid; w < words; w += threads)
      s_map[w] = 0;
    __syncthreads();
    bool twice = false;
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      if (j < n) {
        const int32_t* row = p.idx + (row0 + j) * p.stride_idx;
        for (int c = tid; c < p.topk; c += threads) {
          const int pos = row[c];
          if (pos >= 0 && pos < vis0 + j) {
            const uint32_t bit = 1u << (8 * (pos & 3) + j);
            twice |= (atomicOr(s_map + (pos >> 2), bit) & bit) != 0;
          }
        }
      }
    }
    if (twice) s_aux[32] = 1;
    __syncthreads();
    merged = s_aux[32] == 0;
  }
  if (merged) {
    const int per = (words + threads - 1) / threads;
    const int w0 = min(tid * per, words);
    const int w1 = min(w0 + per, words);
    int cnt = 0;
    for (int w = w0; w < w1; ++w)
      cnt += __popc(used_bytes(s_map[w]));
    const int scan = device::warp::inclusive_sum(cnt);
    if (lane == 31) s_aux[warp] = scan;
    __syncthreads();
    if (warp == 0) {
      const int total = lane < threads / 32 ? static_cast<int>(s_aux[lane]) : 0;
      const int before = device::warp::inclusive_sum(total);
      s_aux[lane] = before - total;
      if (lane == 31) s_aux[33] = before;
    }
    __syncthreads();
    int o = static_cast<int>(s_aux[warp]) + scan - cnt;
    for (int w = w0; w < w1; ++w) {
      const uint32_t word = s_map[w];
      uint32_t used = used_bytes(word);
      while (used != 0) {
        const int b = __ffs(used) - 1;
        used &= used - 1;
        const int pos = 4 * w + (b >> 3);
        const int32_t phys = st_row[pos];
        out_slot[o] = phys >= 0 ? phys : 0;
        out_mask[o] = phys >= 0 ? static_cast<uint8_t>(word >> b) : 0;
        ++o;
      }
    }
  } else {
    int last = 0;
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      if (j < n) {
        const int32_t* row = p.idx + (row0 + j) * p.stride_idx;
        for (int c = tid; c < p.topk; c += threads) {
          const int pos = row[c];
          const bool ok = pos >= 0 && pos < vis0 + j;
          const int32_t phys = ok ? st_row[pos] : -1;
          out_slot[j * p.topk + c] = phys >= 0 ? phys : 0;
          out_mask[j * p.topk + c] = phys >= 0 ? static_cast<uint8_t>(1u << j) : 0;
          if (ok) last = j * p.topk + c + 1;
        }
      }
    }
    last = device::warp::reduce_max(last);
    if (lane == 0) atomicMax(s_aux + 33, static_cast<uint32_t>(last));
  }
  __syncthreads();
  const int count = static_cast<int>(s_aux[33]);
  for (int i = count + tid; i < ((count + kTile - 1) & -kTile); i += threads) {
    out_slot[i] = 0;
    out_mask[i] = 0;
  }
  if (tid == 0) {
    int32_t* meta = p.meta + static_cast<int64_t>(group) * kMeta;
    meta[0] = count;
    meta[1] = row0;
    meta[2] = n;
    meta[3] = s;
  }
}

template <int kRows, int kHeads>
struct Layout {
  static constexpr int kReal = kRows * kHeads;  // <= 64
  static constexpr int kNQ = (kReal + 15) & -16;
  static constexpr int kPer = kReal / 4;
  static constexpr int kQPlane = kNQ * 128;
  static constexpr int kStgBytes = kPlane + kTile * kScales;  // 18432 B
  static constexpr int kTmemCols = 512;                        // S [kNQ], O [kD]
  static constexpr int op_v = 0;                               // f16 V half-D tile, 2 planes [slot][64 d]
  static constexpr int op_k = op_v + 2 * kPlane;               // f16 K full-D tile, 4 planes [slot][64 d]
  static constexpr int stg_k = op_k + 4 * kPlane;              // fp4 K codes + scales
  static constexpr int stg_v = stg_k + kStgBytes;              // fp4 V codes + scales
  static constexpr int q = stg_v + kStgBytes;                  // f16 Q, 4 planes [kNQ][64 d]
  static constexpr int pr = q + 4 * kQPlane;                   // f16 P, 2 planes [slot][64 heads]
  static constexpr int ent = pr + 2 * kPlane;                  // [kRing * kTile] int32
  static constexpr int msk = ent + kRing * kTile * 4;          // [kRing * kTile] u8
  static constexpr int red = msk + kRing * kTile;              // [128][4 warps] f32
  static constexpr int fac = red + 128 * 16;                   // [128] f32
  static constexpr int ref = fac + 128 * 4;                    // [128] f32
  static constexpr int has = ref + 128 * 4;                    // [128] u32
  static constexpr int off = has + 128 * 4;                    // [16] f32: -inf
  static constexpr int flag = off + 64;                        // [2][16 warps] u8, [4 warpgroups] u8
  static constexpr int bar = flag + 40;                        // mbarriers: QK, PV
  static constexpr int tmem = bar + 16;
  static constexpr int bytes = tmem + 8;
};

template <int kRows, int kHeads, typename AfterScan>
SGL_DEVICE float split_q_f16(
    const Params& p,
    const int row0,
    const int rows,
    const int kvh,
    uint8_t* const s_q,
    float* const s_red,
    const AfterScan after_scan) {
  using Lay = Layout<kRows, kHeads>;
  constexpr int kNQ = Lay::kNQ;
  const int tid = threadIdx.x;
  const int real = rows * kHeads;
  const auto head = [&](const int n) {
    return p.q + (row0 + n / kHeads) * p.stride_qr + (kvh * kHeads + n % kHeads) * p.stride_qh;
  };
  uint32_t qtop = 0;
  for (int i = tid; i < real * 32; i += kWorkers) {
    const uint4 raw = *reinterpret_cast<const uint4*>(head(i >> 5) + (i & 31) * 8);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const uint32_t w = e < 2 ? raw.x : e < 4 ? raw.y : e < 6 ? raw.z : raw.w;
      const uint32_t mag = (w >> (16 * (e & 1))) & 0x7FFFu;
      qtop = max(qtop, mag < 0x7F80u ? mag : 0u);
    }
  }
  qtop = device::warp::reduce_max(qtop);
  if ((tid & 31) == 0) s_red[tid >> 5] = __uint_as_float(qtop);
  cp_async_wait<0>();
  device::ptx::bar_sync(3, kWorkers);
  after_scan();
#pragma unroll
  for (int w = 0; w < kWorkers / 32; ++w)
    qtop = max(qtop, __float_as_uint(s_red[w]));
  const int qexp = static_cast<int>(qtop >> 7);
  const int shift = qexp == 0 ? 0 : min(max(134 - qexp, -126), 126);
  const float qmul = __int_as_float((127 + shift) << 23);
  for (int i = real * 32 + tid; i < kNQ * 32; i += kWorkers) {
    uint8_t* dst = s_q + ((i & 31) >> 3) * Lay::kQPlane;
    *reinterpret_cast<uint4*>(dst + tcgen05::sw128_off(i >> 5, i & 7)) = make_uint4(0, 0, 0, 0);
  }
  for (int i = tid; i < real * 32; i += kWorkers) {
    const int n = i >> 5;
    const int c = i & 31;
    const uint4 raw = *reinterpret_cast<const uint4*>(head(n) + c * 8);
    uint8_t* dst = s_q + (c >> 3) * Lay::kQPlane;
    *reinterpret_cast<uint4*>(dst + tcgen05::sw128_off(n, c & 7)) = make_uint4(
        bf16x2_scaled_f16x2(raw.x, qmul),
        bf16x2_scaled_f16x2(raw.y, qmul),
        bf16x2_scaled_f16x2(raw.z, qmul),
        bf16x2_scaled_f16x2(raw.w, qmul));
  }
  return p.qk_scale * __int_as_float(0x3FB8AA3B) * __int_as_float((127 - shift) << 23);
}

template <int kRows, int kHeads>
SGL_DEVICE void issue_mmas(const bool pv_warp, const int tiles, const uint32_t t_s, uint8_t* const smem) {
  using Lay = Layout<kRows, kHeads>;
  uint64_t* const s_bar = reinterpret_cast<uint64_t*>(smem + Lay::bar);
  const bool issuer = (threadIdx.x & 31) == 0;
  const auto kdesc = tcgen05::make_desc_kmajor_sw128(smem + Lay::op_k);
  const auto qdesc = tcgen05::make_desc_kmajor_sw128(smem + Lay::q);
  auto vdesc = tcgen05::make_desc_kmajor_sw128(smem + Lay::op_v);
  vdesc.leading_byte_offset = kPlane >> 4;
  auto pdesc = tcgen05::make_desc_kmajor_sw128(smem + Lay::pr);
  pdesc.leading_byte_offset = kPlane >> 4;
  const uint32_t idesc_qk = tcgen05::make_instr_desc_f16<kTile, Lay::kNQ, false>().bits;
  constexpr uint32_t idesc_pv = make_instr_desc_f16_mn(128, 128, false, true, true);
  const auto qk = [&](const int t) {
    (void)t;
    if (issuer) {
      tcgen05::fence_after_thread_sync();
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        tcgen05::mma_f16_ss(
            t_s,
            kdesc.advance_bytes((i >> 2) * kPlane + (i & 3) * 32).bits,
            qdesc.advance_bytes((i >> 2) * Lay::kQPlane + (i & 3) * 32).bits,
            idesc_qk,
            i > 0);
      }
      tcgen05::commit(s_bar);
    }
  };
  if (pv_warp) {
    for (int t = 0; t < tiles; ++t) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        device::ptx::bar_sync(2, kSync);
        if (issuer) {
          tcgen05::fence_after_thread_sync();
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            tcgen05::mma_f16_ss(
                t_s + Lay::kNQ + half * 128,
                pdesc.advance_bytes(i * 2048).bits,
                vdesc.advance_bytes(i * 2048).bits,
                idesc_pv,
                t > 0 || i > 0);
          }
          tcgen05::commit(s_bar + 1);
        }
      }
    }
    return;
  }
  device::ptx::bar_sync(1, kSync);
  if (tiles > 0) qk(0);
  for (int t = 0; t < tiles; ++t) {
    device::ptx::bar_sync(1, kSync);
    if (t + 1 < tiles) qk(t + 1);
  }
}

template <int kRows, int kHeads>
__global__ void __launch_bounds__(kBlock, 1) attn_kernel(const __grid_constant__ Params p) {
  using Lay = Layout<kRows, kHeads>;
  constexpr int kReal = Lay::kReal;
  constexpr int kPer = Lay::kPer;
  constexpr int kSegs = kRows / 4;
  constexpr int kLdCols = kHeads <= 4 ? 4 : kHeads <= 8 ? 8 : 16;
  static_assert(Lay::bytes <= kMaxSmem && kReal <= 64 && Lay::kNQ + kD <= Lay::kTmemCols);
  static_assert(kRows % 4 == 0 && kHeads % 4 == 0 && kHeads <= 16 && kPer <= 16);
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wg = warp >> 2;
  const int tl = tid & 127;
  const int group = blockIdx.x / p.HKV;
  const int kvh = blockIdx.x % p.HKV;
  uint8_t* const s_opv = smem + Lay::op_v;
  uint8_t* const s_opk = smem + Lay::op_k;
  uint8_t* const s_stgk = smem + Lay::stg_k;
  uint8_t* const s_stgv = smem + Lay::stg_v;
  uint8_t* const s_p = smem + Lay::pr;
  uint32_t* const s_ent = reinterpret_cast<uint32_t*>(smem + Lay::ent);
  uint8_t* const s_msk = smem + Lay::msk;
  float* const s_red = reinterpret_cast<float*>(smem + Lay::red);
  float* const s_fac = reinterpret_cast<float*>(smem + Lay::fac);
  float* const s_ref = reinterpret_cast<float*>(smem + Lay::ref);
  uint32_t* const s_has = reinterpret_cast<uint32_t*>(smem + Lay::has);
  float* const s_off = reinterpret_cast<float*>(smem + Lay::off);
  uint8_t* const s_moved = smem + Lay::flag + 32;
  uint64_t* const s_bar = reinterpret_cast<uint64_t*>(smem + Lay::bar);
  uint32_t* const s_tmem = reinterpret_cast<uint32_t*>(smem + Lay::tmem);
  const float ninf = __int_as_float(0xFF800000);
  const bool worker = warp < kWorkers / 32;
  const bool pv_warp = warp == kWorkers / 32 + 1;
  const int32_t* const meta = p.meta + static_cast<int64_t>(group) * kMeta;
  const int tiles = (meta[0] + kTile - 1) / kTile;
  const int row0 = meta[1];
  const int rows = meta[2];

  if (tid == 0) {
    device::ptx::mbar_init(s_bar, 1);
    device::ptx::mbar_init(s_bar + 1, 1);
    device::ptx::fence_barrier_init();
  }
  const int32_t* const slots = p.slots + static_cast<int64_t>(group) * p.cap;
  const uint8_t* const masks = p.masks + static_cast<int64_t>(group) * p.cap;
  const int gk = tid >> 3;  // 0..63
  const int gc = tid & 7;   // 0..7
  const int first = wg * kPer;
  const int j0 = wg * kSegs;
  uint32_t n_qk = 0;
  uint32_t n_pv = 0;

  const auto load_entries = [&](const int t) {
    if (t < tiles && tid < 32) {
      cp_async16(device::ptx::to_shared(s_ent + (t % kRing) * kTile + tid * 4), slots + t * kTile + tid * 4, 16);
    }
    if (t < tiles && tid < 8) {
      cp_async16(device::ptx::to_shared(s_msk + (t % kRing) * kTile + tid * 16), masks + t * kTile + tid * 16, 16);
    }
  };
  const auto gather_fp4 = [&](const int t,
                              const uint8_t* codes,
                              const uint8_t* scales,
                              const int64_t stride_cslot,
                              const int64_t stride_ch,
                              const int64_t stride_sslot,
                              const int64_t stride_sh,
                              uint8_t* s_stg) {
    if (t < tiles) {
      const uint8_t* c_base = codes + kvh * stride_ch + gc * 16;
      const uint32_t dst_c = device::ptx::to_shared(s_stg);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int s_i = gk + 64 * i;
        const int e = (t % kRing) * kTile + s_i;
        cp_async16(
            dst_c + tcgen05::sw128_off(s_i, gc),
            c_base + static_cast<int64_t>(s_ent[e]) * stride_cslot,
            s_msk[e] != 0 ? 16 : 0);
      }
      if (tid < kTile) {
        const int e = (t % kRing) * kTile + tid;
        cp_async16(
            device::ptx::to_shared(s_stg + kPlane + tid * kScales),
            scales + kvh * stride_sh + static_cast<int64_t>(s_ent[e]) * stride_sslot,
            s_msk[e] != 0 ? 16 : 0);
      }
    }
  };
  const auto gather_k = [&](const int t) {
    gather_fp4(t, p.k_codes, p.k_scales, p.stride_kslot, p.stride_kh, p.stride_ksslot, p.stride_ksh, s_stgk);
  };
  const auto gather_v = [&](const int t) {
    gather_fp4(t, p.v_codes, p.v_scales, p.stride_vslot, p.stride_vh, p.stride_vsslot, p.stride_vsh, s_stgv);
  };
  constexpr int kStore = kPer % 8 == 0 ? 8 : 4;
  uint8_t* p_dst[kPer / kStore];
#pragma unroll
  for (int u = 0; u < kPer / kStore; ++u) {
    const int n = 32 * wg + kStore * u;
    p_dst[u] = s_p + (n >> 6) * kPlane + tl * 128 + ((((n >> 3) & 7) ^ (tl & 7)) << 4) + ((2 * n) & 15);
  }
  const auto wait_pv = [&]() {
    if (n_pv > 0) device::ptx::mbar_wait_parity(s_bar + 1, (n_pv - 1) & 1);
  };

  float sc = 0.f;
  if (worker) {
#pragma unroll
    for (int t = 0; t < 5; ++t)
      load_entries(t);
    cp_async_commit();
    sc = split_q_f16<kRows, kHeads>(p, row0, rows, kvh, smem + Lay::q, s_red, [&]() {
      gather_k(0);
      cp_async_commit();
      gather_v(0);
      cp_async_commit();
    });
    for (int i = tid; i < 16 * kTile; i += kWorkers) {
      const int c = i / kTile;
      *reinterpret_cast<uint4*>(s_p + (c >> 3) * kPlane + tcgen05::sw128_off(i % kTile, c & 7)) =
          make_uint4(0, 0, 0, 0);
    }
    if (tid < 128) {
      s_ref[tid] = 0.f;
      s_has[tid] = 0;
    }
    if (tid < 16) s_off[tid] = ninf;
    cp_async_wait<1>();
    device::ptx::bar_sync(3, kWorkers);
    if (tiles > 0) {
      convert_fp4_tile_full(s_stgk, s_stgk + kPlane, s_opk);
      device::ptx::fence_proxy_async_shared();
      device::ptx::bar_sync(3, kWorkers);
      gather_k(1);
      cp_async_commit();
    }
  } else if (!pv_warp) {
    tcgen05::alloc(s_tmem, Lay::kTmemCols);
    tcgen05::relinquish_alloc_permit();
    tcgen05::fence_before_thread_sync();
  }
  __syncthreads();
  tcgen05::fence_after_thread_sync();

  const uint32_t t_s = *s_tmem + (worker ? static_cast<uint32_t>((warp & 3) * 32) << 16 : 0u);
  const uint32_t t_o = t_s + Lay::kNQ;
  if (!worker) {
    issue_mmas<kRows, kHeads>(pv_warp, tiles, t_s, smem);
    if (!pv_warp) {
      device::ptx::bar_sync(1, kSync);
      tcgen05::dealloc(*s_tmem, Lay::kTmemCols);
    }
    return;
  }
  device::ptx::bar_arrive(1, kSync);

  float ls[kPer];
#pragma unroll
  for (int i = 0; i < kPer; ++i)
    ls[i] = 0.f;
  uint32_t lack = 1;

#pragma unroll 1
  for (int t = 0; t < tiles; ++t) {
    device::ptx::mbar_wait_parity(s_bar, n_qk & 1);
    ++n_qk;
    tcgen05::fence_after_thread_sync();
    const uint32_t mine = s_msk[(t % kRing) * kTile + tl];
    float x[kPer];
#pragma unroll
    for (int r = 0; r < kSegs; ++r) {
      const float* bias = ((mine >> (j0 + r)) & 1u) != 0 ? s_ref + first + r * kHeads : s_off;
      float term[kLdCols];
      tcgen05::ld_32x32b<kLdCols>(t_s + first + r * kHeads, term);
      tcgen05::wait_ld();
#pragma unroll
      for (int i = 0; i < kHeads; i += 4) {
        const float4 b = *reinterpret_cast<const float4*>(bias + i);
        x[r * kHeads + i] = fmaf(term[i], sc, b.x);
        x[r * kHeads + i + 1] = fmaf(term[i + 1], sc, b.y);
        x[r * kHeads + i + 2] = fmaf(term[i + 2], sc, b.z);
        x[r * kHeads + i + 3] = fmaf(term[i + 3], sc, b.w);
      }
    }
    tcgen05::fence_before_thread_sync();
    cp_async_wait<0>();
    device::ptx::bar_sync(3, kWorkers);
    if (t + 1 < tiles) {
      convert_fp4_tile_full(s_stgk, s_stgk + kPlane, s_opk);
      device::ptx::fence_proxy_async_shared();
      device::ptx::bar_arrive(1, kSync);
      device::ptx::bar_sync(3, kWorkers);
      load_entries(t + 5);
      gather_k(t + 2);
      cp_async_commit();
    } else {
      device::ptx::bar_arrive(1, kSync);
    }

    float top = ninf;
#pragma unroll
    for (int i = 0; i < kPer; ++i)
      top = fmaxf(top, x[i]);
    if (any_in_warpgroup(4 + wg, top > kMove || lack != 0)) {
#pragma unroll
      for (int i = 0; i < kPer; ++i) {
        x[i] -= s_ref[first + i];
        const float m = device::warp::reduce_max(x[i]);
        if (lane == 0) s_red[(first + i) * 4 + (warp & 3)] = m;
      }
      device::ptx::bar_sync(4 + wg, 128);
      if (lane == 0 && (warp & 3) == 0) {
        uint32_t state = 0;
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
          const int n = first + i;
          const float4 r4 = *reinterpret_cast<const float4*>(s_red + n * 4);
          const float m = fmaxf(fmaxf(r4.x, r4.y), fmaxf(r4.z, r4.w));
          const float nm = s_ref[n];
          const bool had = s_has[n] != 0;
          const bool move = had ? m > kMove - nm : m > ninf;
          s_fac[n] = move && had ? ex2_approx(-nm - m) : 1.f;
          s_ref[n] = move ? -m : nm;
          s_has[n] = had || move ? 1u : 0u;
          state |= (move && had ? 1u : 0u) | (had || move ? 0u : 2u);
        }
        s_moved[wg] = static_cast<uint8_t>(state);
      }
      device::ptx::bar_sync(4 + wg, 128);
      const uint32_t state = s_moved[wg];
      lack = state & 2u;
#pragma unroll
      for (int i = 0; i < kPer; ++i) {
        ls[i] *= s_fac[first + i];
        x[i] += s_ref[first + i];
      }
      if ((state & 1u) != 0 && t > 0 && (warp & 3) == wg) {
        wait_pv();
        tcgen05::fence_after_thread_sync();
        const float f = lane < kPer ? s_fac[first + lane] : 1.f;
#pragma unroll 4
        for (int b = 0; b < kD / 16; ++b) {
          float o[16];
          tcgen05::ld_32x32b<16>(t_o + 16 * b, o);
          tcgen05::wait_ld();
#pragma unroll
          for (int e = 0; e < 16; ++e)
            o[e] *= f;
          tcgen05::st_32x32b<16>(t_o + 16 * b, o);
        }
        tcgen05::wait_st();
        tcgen05::fence_before_thread_sync();
      }
    }
    uint32_t pp[kPer / 2];
#pragma unroll
    for (int i = 0; i < kPer; i += 2) {
      const float p0 = ex2_ftz(x[i]);
      const float p1 = ex2_ftz(x[i + 1]);
      ls[i] += p0;
      ls[i + 1] += p1;
      pp[i / 2] = f32x2_f16x2(p0, p1);
    }

    wait_pv();
#pragma unroll
    for (int u = 0; u < kPer / kStore; ++u) {
      if constexpr (kStore == 8) {
        *reinterpret_cast<uint4*>(p_dst[u]) = make_uint4(pp[4 * u], pp[4 * u + 1], pp[4 * u + 2], pp[4 * u + 3]);
      } else {
        *reinterpret_cast<uint2*>(p_dst[u]) = make_uint2(pp[2 * u], pp[2 * u + 1]);
      }
    }
    convert_fp4_tile_half(s_stgv, s_stgv + kPlane, s_opv, 0);
    device::ptx::fence_proxy_async_shared();
    ++n_pv;
    device::ptx::bar_arrive(2, kSync);

    wait_pv();
    convert_fp4_tile_half(s_stgv, s_stgv + kPlane, s_opv, 1);
    device::ptx::fence_proxy_async_shared();
    ++n_pv;
    device::ptx::bar_arrive(2, kSync);

    if (t + 1 < tiles) {
      device::ptx::bar_sync(3, kWorkers);
      gather_v(t + 1);
      cp_async_commit();
    }
  }
  cp_async_wait<0>();

  wait_pv();
  tcgen05::fence_after_thread_sync();
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const float sum = device::warp::reduce_sum(ls[i]);
    if (lane == 0) s_red[(first + i) * 4 + (warp & 3)] = sum;
  }
  device::ptx::bar_sync(3, kWorkers);
  if (lane == 0 && (warp & 3) == 0) {
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      const float4 r4 = *reinterpret_cast<const float4*>(s_red + (first + i) * 4);
      const float sum = (r4.x + r4.y) + (r4.z + r4.w);
      s_fac[first + i] = sum > 0.f ? 1.f / sum : 0.f;
    }
  }
  device::ptx::bar_sync(3, kWorkers);
  const int head = (tl >> 5) * kPer + (tl & 31);
  const bool live = (tl & 31) < kPer && head < rows * kHeads;
  const float inv = live ? s_fac[head] : 0.f;
  uint16_t* const dst =
      p.out + (row0 + head / kHeads) * p.stride_or + (kvh * kHeads + head % kHeads) * p.stride_oh + 64 * wg;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    float o[16];
#pragma unroll
    for (int e = 0; e < 16; ++e)
      o[e] = 0.f;
    if (tiles > 0) {
      tcgen05::ld_32x32b<16>(t_o + 64 * wg + 16 * b, o);
      tcgen05::wait_ld();
    }
    if (live) {
      uint32_t w[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        w[e] = static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(o[2 * e] * inv))) |
               (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(o[2 * e + 1] * inv))) << 16);
      }
      *reinterpret_cast<uint4*>(dst + 16 * b) = make_uint4(w[0], w[1], w[2], w[3]);
      *reinterpret_cast<uint4*>(dst + 16 * b + 8) = make_uint4(w[4], w[5], w[6], w[7]);
    }
  }
  tcgen05::fence_before_thread_sync();
  device::ptx::bar_arrive(1, kSync);
}

}  // namespace qsa_fp4_prefill_sm100

template <int kRows, int kHeads>
struct QsaFp4PrefillSm100 {
  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k_codes,
      const tvm::ffi::TensorView v_codes,
      const tvm::ffi::TensorView k_scales,
      const tvm::ffi::TensorView v_scales,
      const tvm::ffi::TensorView slot_table,
      const tvm::ffi::TensorView idx,
      const tvm::ffi::TensorView cu_q,
      const tvm::ffi::TensorView kv_len,
      const tvm::ffi::TensorView slots,
      const tvm::ffi::TensorView masks,
      const tvm::ffi::TensorView meta,
      const tvm::ffi::TensorView out,
      double qk_scale,
      int64_t max_kv_len) {
    using namespace host;
    using namespace qsa_fp4_prefill_sm100;
    auto R_ = SymbolicSize{"rows"};
    auto HQ_ = SymbolicSize{"q_heads"};
    auto S_ = SymbolicSize{"pool_slots"};
    auto HKV_ = SymbolicSize{"kv_heads"};
    auto NS_ST_ = SymbolicSize{"slot_rows"};
    auto CTX_ = SymbolicSize{"ctx"};
    auto TOPK_ = SymbolicSize{"topk"};
    auto NS1_ = SymbolicSize{"nseq1"};
    auto NS_ = SymbolicSize{"nseq"};
    auto NG_ = SymbolicSize{"groups"};
    auto CAP_ = SymbolicSize{"cap"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({R_, HQ_, kD}).with_dtype<bf16_t>().with_device(device).with_strides({-1, -1, 1}).verify(q);
    TensorMatcher({S_, HKV_, kHalfD}).with_dtype<uint8_t>().with_device(device).with_strides({-1, -1, 1}).verify(k_codes);
    TensorMatcher({S_, HKV_, kHalfD}).with_dtype<uint8_t>().with_device(device).with_strides({-1, -1, 1}).verify(v_codes);
    TensorMatcher({S_, HKV_, kScales}).with_dtype<uint8_t>().with_device(device).with_strides({-1, -1, 1}).verify(k_scales);
    TensorMatcher({S_, HKV_, kScales}).with_dtype<uint8_t>().with_device(device).with_strides({-1, -1, 1}).verify(v_scales);
    TensorMatcher({NS_ST_, CTX_}).with_dtype<int32_t>().with_device(device).with_strides({-1, 1}).verify(slot_table);
    TensorMatcher({R_, TOPK_}).with_dtype<int32_t>().with_device(device).with_strides({-1, 1}).verify(idx);
    TensorMatcher({NS1_}).with_dtype<int32_t>().with_device(device).with_strides({1}).verify(cu_q);
    TensorMatcher({NS_}).with_dtype<int32_t>().with_device(device).with_strides({1}).verify(kv_len);
    TensorMatcher({NG_, CAP_}).with_dtype<int32_t>().with_device(device).with_strides({CAP_, 1}).verify(slots);
    TensorMatcher({NG_, CAP_}).with_dtype<uint8_t>().with_device(device).with_strides({CAP_, 1}).verify(masks);
    TensorMatcher({NG_, kMeta}).with_dtype<int32_t>().with_device(device).with_strides({kMeta, 1}).verify(meta);
    TensorMatcher({R_, HQ_, kD}).with_dtype<bf16_t>().with_device(device).with_strides({-1, -1, 1}).verify(out);
    const int64_t hkv = HKV_.unwrap();
    const int64_t topk = TOPK_.unwrap();
    const int64_t groups = NG_.unwrap();
    const int64_t cap = CAP_.unwrap();
    RuntimeCheck(HQ_.unwrap() == hkv * kHeads, "q heads per kv head must match the kernel");
    RuntimeCheck(NS1_.unwrap() == NS_.unwrap() + 1, "cu_q holds one more entry than there are sequences");
    RuntimeCheck(topk > 0 && cap % kTile == 0 && cap >= kRows * topk, "slots must hold every column in whole tiles");
    const auto a16 = [](const void* ptr) { return reinterpret_cast<uintptr_t>(ptr) % 16 == 0; };
    RuntimeCheck(
        a16(k_codes.data_ptr()) && a16(v_codes.data_ptr()) && k_codes.stride(0) % 16 == 0 &&
            k_codes.stride(1) % 16 == 0 && v_codes.stride(0) % 16 == 0 && v_codes.stride(1) % 16 == 0,
        "FP4 K / V code rows must be 16-byte aligned");
    RuntimeCheck(
        a16(k_scales.data_ptr()) && a16(v_scales.data_ptr()) && k_scales.stride(0) % 16 == 0 &&
            k_scales.stride(1) % 16 == 0 && v_scales.stride(0) % 16 == 0 && v_scales.stride(1) % 16 == 0,
        "FP4 K / V scale rows must be 16-byte aligned");
    RuntimeCheck(a16(q.data_ptr()) && q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0, "q rows must be 16-byte aligned");
    RuntimeCheck(
        a16(out.data_ptr()) && out.stride(0) % 8 == 0 && out.stride(1) % 8 == 0, "out rows must be 16-byte aligned");
    RuntimeCheck(a16(slots.data_ptr()) && a16(masks.data_ptr()), "slots and masks must be 16-byte aligned");
    if (groups == 0) return;
    const DLDevice dev = device.unwrap();
    const int64_t map_words = (max_kv_len + 3) / 4 + 4;
    const bool mapped = (map_words + 40) * 4 <= kMaxSmem;
    const auto union_params = UnionParams{
        .idx = static_cast<const int32_t*>(idx.data_ptr()),
        .cu_q = static_cast<const int32_t*>(cu_q.data_ptr()),
        .kv_len = static_cast<const int32_t*>(kv_len.data_ptr()),
        .slot_table = static_cast<const int32_t*>(slot_table.data_ptr()),
        .slots = static_cast<int32_t*>(slots.data_ptr()),
        .masks = static_cast<uint8_t*>(masks.data_ptr()),
        .meta = static_cast<int32_t*>(meta.data_ptr()),
        .stride_idx = idx.stride(0),
        .stride_st = slot_table.stride(0),
        .topk = static_cast<int32_t>(topk),
        .cap = static_cast<int32_t>(cap),
        .nseq = static_cast<int32_t>(NS_.unwrap()),
        .slot_rows = static_cast<int32_t>(NS_ST_.unwrap()),
        .map_words = static_cast<int32_t>(mapped ? map_words : 0),
    };
    const auto params = Params{
        .q = static_cast<const uint16_t*>(q.data_ptr()),
        .k_codes = static_cast<const uint8_t*>(k_codes.data_ptr()),
        .v_codes = static_cast<const uint8_t*>(v_codes.data_ptr()),
        .k_scales = static_cast<const uint8_t*>(k_scales.data_ptr()),
        .v_scales = static_cast<const uint8_t*>(v_scales.data_ptr()),
        .slots = static_cast<const int32_t*>(slots.data_ptr()),
        .masks = static_cast<const uint8_t*>(masks.data_ptr()),
        .meta = static_cast<const int32_t*>(meta.data_ptr()),
        .out = static_cast<uint16_t*>(out.data_ptr()),
        .stride_qr = q.stride(0),
        .stride_qh = q.stride(1),
        .stride_kslot = k_codes.stride(0),
        .stride_kh = k_codes.stride(1),
        .stride_ksslot = k_scales.stride(0),
        .stride_ksh = k_scales.stride(1),
        .stride_vslot = v_codes.stride(0),
        .stride_vh = v_codes.stride(1),
        .stride_vsslot = v_scales.stride(0),
        .stride_vsh = v_scales.stride(1),
        .stride_or = out.stride(0),
        .stride_oh = out.stride(1),
        .qk_scale = static_cast<float>(qk_scale),
        .cap = static_cast<int32_t>(cap),
        .HKV = static_cast<int32_t>(hkv),
    };
    const std::size_t union_smem = static_cast<std::size_t>(union_params.map_words + 40) * 4;
    runtime::set_max_dynamic_smem_per_device<union_kernel<kRows>>(dev, kMaxSmem);
    LaunchKernel(static_cast<uint32_t>(groups), kUnionThreads, dev, union_smem)(union_kernel<kRows>, union_params);
    constexpr int smem = Layout<kRows, kHeads>::bytes;
    runtime::set_max_dynamic_smem_per_device<attn_kernel<kRows, kHeads>>(dev, smem);
    LaunchKernel(static_cast<uint32_t>(groups * hkv), kBlock, dev, smem)(attn_kernel<kRows, kHeads>, params);
  }
};

}  // namespace sglang
