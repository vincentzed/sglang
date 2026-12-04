// QSA decode / target-verify attention over an fp4_e4m3_block16 KV pool on SM100 / SM103 (tcgen05):
// a union kernel merges the top-k rows of kRows consecutive query rows of a request into one slot list
// with a row mask, and an attention kernel unpacks E2M1 + E4M3 -> F16 on the fly and runs tcgen05::mma_f16_ss.
#include "qsa_fp4_common.cuh"

namespace sglang {

namespace qsa_fp4_decode_sm100 {

using namespace qsa_fp4;

constexpr int kWorkers = 512;            // four warpgroups; thread & 127 is its TMEM lane
constexpr int kThreads = kWorkers + 32;  // workers + 1 MMA issuing warp
constexpr int kUnionThreads = 1024;
constexpr float kRescale = 12.f;         // log2 distance above head reference that rescales O

struct UnionParams {
  const int32_t* idx;           // [R, TOPK] logical positions, -1 = hole
  const int32_t* seqlen;        // [R]
  const int32_t* req_to_token;  // [requests, context]
  const void* row_req;          // int32 or int64 [R]
  int32_t* slots;               // [R / kRows, cap] physical pool slots
  uint8_t* masks;               // [R / kRows, cap] row selection bitmask
  int32_t* counts;              // [R / kRows]
  int64_t stride_idx, stride_r2t;
  int32_t topk, cap, map_words;
};

struct Params {
  const uint16_t* q;         // bf16 [R, HQ, D]
  const uint8_t* k_codes;    // uint8 [slots, HKV, 128]
  const uint8_t* v_codes;    // uint8 [slots, HKV, 128]
  const uint8_t* k_scales;   // uint8 (e4m3fn) [slots, HKV, 16]
  const uint8_t* v_scales;   // uint8 (e4m3fn) [slots, HKV, 16]
  const int32_t* slots;      // [R / kRows, cap]
  const uint8_t* masks;      // [R / kRows, cap]
  const int32_t* counts;     // [R / kRows]
  uint16_t* out;             // bf16 [R, HQ, D]
  int64_t stride_qr, stride_qh;
  int64_t stride_kslot, stride_kh, stride_ksslot, stride_ksh;
  int64_t stride_vslot, stride_vh, stride_vsslot, stride_vsh;
  int64_t stride_or, stride_oh;
  float qk_scale;
  int32_t cap, HKV, groups;
};

template <int N>
SGL_DEVICE float select_at(const float (&values)[N], const int i) {
  float v = values[0];
#pragma unroll
  for (int j = 1; j < N; ++j) {
    if (i == j) v = values[j];
  }
  return v;
}

template <int kBits>
SGL_DEVICE uint32_t used_slots(const uint32_t w) {
  if constexpr (kBits == 4) {
    return (w | (w >> 1) | (w >> 2) | (w >> 3)) & 0x11111111u;
  } else {
    return ((((w & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | w) & 0x80808080u) >> 7;
  }
}

constexpr int64_t union_stage_words(const int64_t cap, const int64_t map_words, const int64_t threads) {
  return cap + cap / 4 > map_words / 4 + threads ? cap + cap / 4 : map_words / 4 + threads;
}

// Merge the top-k lists of kRows consecutive rows of one request into ascending physical pool slots + row masks.
template <int kRows, bool kRowReq64, bool kUsePDL>
__global__ void __launch_bounds__(kUnionThreads) union_kernel(const __grid_constant__ UnionParams p) {
  static_assert(kRows >= 1 && kRows <= 8);
  constexpr int kBits = kRows <= 4 ? 4 : 8;
  constexpr int kPosPerWord = 32 / kBits;
  extern __shared__ __align__(16) uint32_t smem_union[];
  const int tid = threadIdx.x;
  const int threads = blockDim.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int group = blockIdx.x;
  const int row0 = group * kRows;
  uint32_t* const s_map = smem_union;
  uint32_t* const s_slot = s_map + p.map_words;
  uint8_t* const s_mask = reinterpret_cast<uint8_t*>(s_slot + p.cap);
  uint32_t* const s_aux = s_slot + union_stage_words(p.cap, p.map_words, threads);  // [32] sums, twice, count, seqlen, row_req
  uint32_t* const s_row[kRows] = {
      s_aux + 44 + 2 * kRows,
      kRows > 1 ? s_aux + 44 + 2 * kRows + p.topk : nullptr,
      kRows > 2 ? s_aux + 44 + 2 * kRows + 2 * p.topk : nullptr,
      kRows > 3 ? s_aux + 44 + 2 * kRows + 3 * p.topk : nullptr,
      kRows > 4 ? s_aux + 44 + 2 * kRows + 4 * p.topk : nullptr,
      kRows > 5 ? s_aux + 44 + 2 * kRows + 5 * p.topk : nullptr,
      kRows > 6 ? s_aux + 44 + 2 * kRows + 6 * p.topk : nullptr,
      kRows > 7 ? s_aux + 44 + 2 * kRows + 7 * p.topk : nullptr,
  };

  device::PDLWaitPrimary<kUsePDL>();
  if (tid < kRows) {
    s_aux[34] = 0;
    s_aux[35 + tid] = static_cast<uint32_t>(p.seqlen[row0 + tid]);
    const int64_t r = load_row_req<kRowReq64>(p.row_req, row0 + tid);
    s_aux[43 + 2 * tid] = static_cast<uint32_t>(r);
    s_aux[44 + 2 * tid] = static_cast<uint32_t>(r >> 32);
  }
  if (tid == 0) {
    s_aux[32] = 0;
    s_aux[33] = 0;
  }
  for (int j = 0; j < kRows; ++j) {
    const int32_t* src = p.idx + (row0 + j) * p.stride_idx;
    for (int c = tid; c < p.topk; c += threads)
      cp_async4(device::ptx::to_shared(s_row[j] + c), src + c);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();

  int seqlen[kRows];
  int maxlen = 0;
#pragma unroll
  for (int j = 0; j < kRows; ++j) {
    seqlen[j] = static_cast<int>(s_aux[35 + j]);
    maxlen = max(maxlen, seqlen[j]);
  }
  const auto request = [&](const int j) {
    const int64_t low = kRowReq64 ? static_cast<int64_t>(s_aux[43 + 2 * j]) : static_cast<int32_t>(s_aux[43 + 2 * j]);
    return kRowReq64 ? low | (static_cast<int64_t>(s_aux[44 + 2 * j]) << 32) : low;
  };
  const int words = (((maxlen + kPosPerWord - 1) / kPosPerWord) + 1) & -2;
  bool merged = kRows > 1 && words <= p.map_words;
#pragma unroll
  for (int j = 1; j < kRows; ++j)
    merged &= request(j) == request(0);
  if (merged) {
    for (int w = tid; w < words; w += threads)
      s_map[w] = 0;
    __syncthreads();
    bool twice = false;
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      for (int c = 4 * tid; c < p.topk; c += 4 * threads) {
        int pos[4];
#pragma unroll
        for (int e = 0; e < 4; ++e)
          pos[e] = c + e < p.topk ? static_cast<int>(s_row[j][c + e]) : -1;
        if (pos[0] >= 0 && (pos[0] & 3) == 0 && pos[1] == pos[0] + 1 && pos[2] == pos[0] + 2 && pos[3] == pos[0] + 3 &&
            pos[3] < seqlen[j]) {
          if constexpr (kBits == 4) {
            const uint32_t bits = 0x1111u << (4 * (pos[0] & 7) + j);
            twice |= (atomicOr(s_map + (pos[0] >> 3), bits) & bits) != 0;
          } else {
            const uint32_t bits = 0x01010101u << j;
            twice |= (atomicOr(s_map + (pos[0] >> 2), bits) & bits) != 0;
          }
        } else {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            if (pos[e] >= 0 && pos[e] < seqlen[j]) {
              const uint32_t bit = 1u << (kBits * (pos[e] & (kPosPerWord - 1)) + j);
              twice |= (atomicOr(s_map + (pos[e] / kPosPerWord), bit) & bit) != 0;
            }
          }
        }
      }
    }
    if (twice) s_aux[32] = 1;
    __syncthreads();
    merged = s_aux[32] == 0;
  }

  int32_t* const out_slot = p.slots + static_cast<int64_t>(group) * p.cap;
  uint8_t* const out_mask = p.masks + static_cast<int64_t>(group) * p.cap;
  if (merged) {
    const int32_t* r2t = p.req_to_token + request(0) * p.stride_r2t;
    uint16_t* const s_pre = reinterpret_cast<uint16_t*>(s_slot);
    uint32_t* const s_first = s_slot + p.map_words / 4;
    const int pairs = words >> 1;
    int shift = 0;
    while ((threads << shift) < pairs)
      ++shift;
    int n = 0;
    for (int q = tid << shift; q < min((tid + 1) << shift, pairs); ++q) {
      s_pre[q] = static_cast<uint16_t>(n);
      n += __popc(used_slots<kBits>(s_map[2 * q])) + __popc(used_slots<kBits>(s_map[2 * q + 1]));
    }
    const int scan = device::warp::inclusive_sum(n);
    if (lane == 31) s_aux[warp] = scan;
    __syncthreads();
    if (warp == 0) {
      const int total = lane < threads / 32 ? static_cast<int>(s_aux[lane]) : 0;
      const int before = device::warp::inclusive_sum(total);
      s_aux[lane] = before - total;
      if (lane == 31) s_aux[33] = before;
    }
    __syncthreads();
    s_first[tid] = s_aux[warp] + static_cast<uint32_t>(scan - n);
    __syncthreads();
    const int count = static_cast<int>(s_aux[33]);
    const auto locate = [&](const int pos, uint32_t& word) {
      const int w = pos / kPosPerWord;
      word = s_map[w];
      int o = static_cast<int>(s_first[w >> (shift + 1)]) + s_pre[w >> 1];
      if ((w & 1) != 0) o += __popc(used_slots<kBits>(s_map[w - 1]));
      const int sub = pos & (kPosPerWord - 1);
      return o + __popc(used_slots<kBits>(word) & ((1u << (kBits * sub)) - 1u));
    };
    const uint32_t row_mask_bits = (1u << kRows) - 1u;
    for (int c = 4 * tid; c < p.topk; c += 4 * threads) {
      int at[kRows][4];
      int slot[kRows][4];
      uint32_t mask[kRows][4];
#pragma unroll
      for (int j = 0; j < kRows; ++j) {
        int pos[4];
#pragma unroll
        for (int e = 0; e < 4; ++e)
          pos[e] = c + e < p.topk ? static_cast<int>(s_row[j][c + e]) : -1;
        const bool block = pos[0] >= 0 && (pos[0] & 3) == 0 && pos[1] == pos[0] + 1 && pos[2] == pos[0] + 2 &&
                           pos[3] == pos[0] + 3 && pos[3] < seqlen[j];
        uint32_t word = 0;
        const int first = block ? locate(pos[0], word) : 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const bool valid = pos[e] >= 0 && pos[e] < seqlen[j];
          at[j][e] = first + e;
          if (!block && valid) at[j][e] = locate(pos[e], word);
          mask[j][e] = valid ? (word >> (kBits * (pos[e] & (kPosPerWord - 1)))) & row_mask_bits : 0u;
          const bool mine = __ffs(mask[j][e]) - 1 == j;
          slot[j][e] = mine ? r2t[pos[e]] : -1;
          mask[j][e] = mine ? mask[j][e] : 0u;
        }
      }
#pragma unroll
      for (int j = 0; j < kRows; ++j) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          if (mask[j][e] != 0) {
            out_slot[at[j][e]] = slot[j][e] >= 0 ? slot[j][e] : 0;
            out_mask[at[j][e]] = slot[j][e] >= 0 ? static_cast<uint8_t>(mask[j][e]) : 0u;
          }
        }
      }
    }
    for (int i = count + tid; i < ((count + kTile - 1) & -kTile); i += threads) {
      out_slot[i] = 0;
      out_mask[i] = 0;
    }
    if (tid == 0) p.counts[group] = count;
    device::PDLTriggerSecondary<kUsePDL>();
    return;
  } else {
    int last = 0;
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      const int32_t* r2t = p.req_to_token + request(j) * p.stride_r2t;
      for (int c = tid; c < p.topk; c += threads) {
        const int pos = static_cast<int>(s_row[j][c]);
        const bool ok = pos >= 0 && pos < seqlen[j];
        if (ok) {
          cp_async4(device::ptx::to_shared(s_slot + j * p.topk + c), r2t + pos);
          last = j * p.topk + c + 1;
        }
        s_mask[j * p.topk + c] = ok ? static_cast<uint8_t>(1u << j) : 0;
      }
    }
    last = device::warp::reduce_max(last);
    if (lane == 0) atomicMax(s_aux + 33, static_cast<uint32_t>(last));
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  const int count = static_cast<int>(s_aux[33]);
  for (int i = tid; i < ((count + kTile - 1) & -kTile); i += threads) {
    const int slot = i < count ? static_cast<int>(s_slot[i]) : -1;
    const uint8_t mask = i < count ? s_mask[i] : 0u;
    const bool valid = mask != 0 && slot >= 0;
    out_slot[i] = valid ? slot : 0;
    out_mask[i] = valid ? mask : 0u;
  }
  if (tid == 0) p.counts[group] = count;
  device::PDLTriggerSecondary<kUsePDL>();
}

template <int kRows, int kHeads>
struct Layout {
  static constexpr int kReal = kRows * kHeads;  // <= 64
  static constexpr int kNQ = (kReal + 15) & -16;
  static constexpr bool kHasNanGuard = (kRows > 1 && kReal < 64);
  static constexpr int kNP = (kReal + (kHasNanGuard ? 1 : 0) + 15) & -16;  // <= 64
  static constexpr int kPer = ((kReal + 3) / 4 + 1) & -2;
  static constexpr int kWin = kPer <= 4 ? 4 : kPer <= 8 ? 8 : 16;
  static constexpr int kQPlane = kNQ * 128;
  static constexpr int kStgBytes = kPlane + kTile * kScales;  // 18432 B
  static constexpr int kCols = kNQ + 2 * kNP;
  static constexpr int kTmemCols = kCols <= 32 ? 32 : kCols <= 64 ? 64 : kCols <= 128 ? 128 : 256;
  static constexpr int op_v = 0;                    // f16 V tile, 4 planes [slot][64 d]
  static constexpr int op_k = op_v + 4 * kPlane;    // f16 K tile, 4 planes [slot][64 d]
  static constexpr int stg_k = op_k + 4 * kPlane;   // fp4 K codes + scales
  static constexpr int stg_v = stg_k + kStgBytes;   // fp4 V codes + scales
  static constexpr int q = stg_v + kStgBytes;       // f16 Q, 4 planes [kNQ][64 d]
  static constexpr int pr = q + 4 * kQPlane;        // f16 P [slot][128 B]
  static constexpr int ent = pr + kTile * 128;      // [8 * kTile] int32 slots
  static constexpr int msk = ent + 8 * kTile * 4;   // [8 * kTile] uint8 masks
  static constexpr int red = msk + 8 * kTile;       // [kNP][4 warps] f32
  static constexpr int fac = red + kNP * 16;        // [kNP] f32
  static constexpr int flag = fac + kNP * 4;        // [16 warps] u8, 2 x u32
  static constexpr int bar = flag + 24;             // mbarriers: QK, PV
  static constexpr int tmem = bar + 16;
  static constexpr int bytes = tmem + 8;
};

template <int kRows, int kHeads>
SGL_DEVICE float split_q_f16(const Params& p, const int row0, const int kvh, uint8_t* const s_q, float* const s_red) {
  using Lay = Layout<kRows, kHeads>;
  constexpr int kReal = Lay::kReal;
  constexpr int kNQ = Lay::kNQ;
  const int tid = threadIdx.x;
  const auto head = [&](const int n) {
    return p.q + (row0 + n / kHeads) * p.stride_qr + (kvh * kHeads + n % kHeads) * p.stride_qh;
  };
  uint32_t qtop = 0;
  for (int i = tid; i < kReal * 32; i += kWorkers) {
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
  device::ptx::bar_sync(3, kWorkers);
#pragma unroll
  for (int w = 0; w < kWorkers / 32; ++w)
    qtop = max(qtop, __float_as_uint(s_red[w]));
  const int qexp = static_cast<int>(qtop >> 7);
  const int shift = qexp == 0 ? 0 : min(max(134 - qexp, -126), 126);
  const float qmul = __int_as_float((127 + shift) << 23);
  for (int i = tid; i < kReal * 32; i += kWorkers) {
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
  for (int i = kReal * 32 + tid; i < kNQ * 32; i += kWorkers) {
    uint8_t* dst = s_q + ((i & 31) >> 3) * Lay::kQPlane;
    *reinterpret_cast<uint4*>(dst + tcgen05::sw128_off(i >> 5, i & 7)) = make_uint4(0, 0, 0, 0);
  }
  return p.qk_scale * __int_as_float(0x3FB8AA3B) * __int_as_float((127 - shift) << 23);
}

template <int kRows, int kHeads>
SGL_DEVICE void issue_mmas(const int tiles, const uint32_t t_s, uint8_t* const smem) {
  using Lay = Layout<kRows, kHeads>;
  uint64_t* const s_bar = reinterpret_cast<uint64_t*>(smem + Lay::bar);
  const uint32_t* const s_more = reinterpret_cast<const uint32_t*>(smem + Lay::flag + 20);
  const bool issuer = (threadIdx.x & 31) == 0;
  const auto kdesc = tcgen05::make_desc_kmajor_sw128(smem + Lay::op_k);
  const auto qdesc = tcgen05::make_desc_kmajor_sw128(smem + Lay::q);
  auto vdesc = tcgen05::make_desc_kmajor_sw128(smem + Lay::op_v);
  vdesc.leading_byte_offset = kPlane >> 4;
  auto pdesc = tcgen05::make_desc_kmajor_sw128(smem + Lay::pr);
  pdesc.leading_byte_offset = 128 >> 4;
  const uint32_t idesc_qk = tcgen05::make_instr_desc_f16<kTile, Lay::kNQ, false>().bits;
  constexpr uint32_t idesc_pv = make_instr_desc_f16_mn(kTile, Lay::kNP, false, true, true);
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
  do {
    device::ptx::bar_sync(1, kThreads);
    if (tiles > 0) qk(0);
    for (int t = 0; t < tiles; ++t) {
      device::ptx::bar_sync(1, kThreads);
      if (t + 1 < tiles) qk(t + 1);
      device::ptx::bar_sync(2, kThreads);
      if (issuer) {
        tcgen05::fence_after_thread_sync();
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          tcgen05::mma_f16_ss(
              t_s + Lay::kNQ + (i >> 3) * Lay::kNP,
              vdesc.advance_bytes((i >> 3) * 2 * kPlane + (i & 7) * 2048).bits,
              pdesc.advance_bytes((i & 7) * 2048).bits,
              idesc_pv,
              t > 0 || (i & 7) > 0);
        }
        tcgen05::commit(s_bar + 1);
      }
    }
    device::ptx::bar_sync(1, kThreads);
  } while (*s_more != 0);
}

SGL_DEVICE int group_of_rank(const Params& p, const int rank, uint32_t* const s_count) {
  const int tid = threadIdx.x;
  for (int g = tid; g < p.groups; g += kThreads)
    cp_async4(device::ptx::to_shared(s_count + g), p.counts + g);
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  for (int g = tid; g < p.groups; g += kThreads) {
    const uint32_t mine = s_count[g];
    int before = 0;
    for (int h = 0; h < p.groups; ++h) {
      const uint32_t other = s_count[h];
      before += other > mine || (other == mine && h < g) ? 1 : 0;
    }
    if (before == rank) s_count[p.groups] = static_cast<uint32_t>(g);
  }
  __syncthreads();
  return static_cast<int>(s_count[p.groups]);
}

template <int kRows, int kHeads, bool kUsePDL, bool kSorted>
__global__ void __launch_bounds__(kThreads, 1) attn_kernel(const __grid_constant__ Params p) {
  using Lay = Layout<kRows, kHeads>;
  static_assert(Lay::bytes <= kMaxSmem && Lay::kPer <= 16 && Lay::kReal <= 64);
  constexpr int kReal = Lay::kReal;
  constexpr int kNP = Lay::kNP;
  constexpr int kPer = Lay::kPer;
  constexpr int kWin = Lay::kWin;
  constexpr int kBlocks = kNP / 8;
  constexpr int kBlocks0 = (kBlocks + 1) / 2;
  extern __shared__ __align__(1024) uint8_t smem[];
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wg = warp >> 2;
  const int tl = tid & 127;
  int group = blockIdx.x / p.HKV;
  const int kvh = blockIdx.x % p.HKV;
  int row0 = group * kRows;
  uint8_t* const s_opv = smem + Lay::op_v;
  uint8_t* const s_opk = smem + Lay::op_k;
  uint8_t* const s_stgk = smem + Lay::stg_k;
  uint8_t* const s_stgv = smem + Lay::stg_v;
  uint8_t* const s_p = smem + Lay::pr;
  uint32_t* const s_slot = reinterpret_cast<uint32_t*>(smem + Lay::ent);
  uint8_t* const s_msk = smem + Lay::msk;
  float* const s_red = reinterpret_cast<float*>(smem + Lay::red);
  float* const s_fac = reinterpret_cast<float*>(smem + Lay::fac);
  uint8_t* const s_flag = smem + Lay::flag;
  uint32_t* const s_any = reinterpret_cast<uint32_t*>(smem + Lay::flag + 16);
  uint32_t* const s_more = reinterpret_cast<uint32_t*>(smem + Lay::flag + 20);
  uint64_t* const s_bar = reinterpret_cast<uint64_t*>(smem + Lay::bar);
  uint32_t* const s_tmem = reinterpret_cast<uint32_t*>(smem + Lay::tmem);
  const float ninf = __int_as_float(0xFF800000);
  const bool worker = warp < kWorkers / 32;

  device::PDLWaitPrimary<kUsePDL>();
  if (tid == 0) {
    device::ptx::mbar_init(s_bar, 1);
    device::ptx::mbar_init(s_bar + 1, 1);
    device::ptx::fence_barrier_init();
  }
  float sc = 0.f;
  if (worker) {
    if (!kSorted) {
      sc = split_q_f16<kRows, kHeads>(p, row0, kvh, smem + Lay::q, s_red);
      device::ptx::fence_proxy_async_shared();
    }
  } else {
    tcgen05::alloc(s_tmem, Lay::kTmemCols);
    tcgen05::relinquish_alloc_permit();
    tcgen05::fence_before_thread_sync();
  }
  __syncthreads();
  tcgen05::fence_after_thread_sync();
  const uint32_t t_s = *s_tmem + (worker ? static_cast<uint32_t>((warp & 3) * 32) << 16 : 0u);
  if (kSorted) {
    group = group_of_rank(p, group, reinterpret_cast<uint32_t*>(s_p));
    row0 = group * kRows;
    if (worker) {
      sc = split_q_f16<kRows, kHeads>(p, row0, kvh, smem + Lay::q, s_red);
      device::ptx::fence_proxy_async_shared();
    }
  }
  const int32_t* const slots = p.slots + static_cast<int64_t>(group) * p.cap;
  const uint8_t* const masks = p.masks + static_cast<int64_t>(group) * p.cap;
  const int tiles = (p.counts[group] + kTile - 1) / kTile;

  if (!worker) {
    issue_mmas<kRows, kHeads>(tiles, t_s, smem);
    tcgen05::dealloc(*s_tmem, Lay::kTmemCols);
    return;
  }

  for (int i = tid; i < 8 * kTile; i += kWorkers) {
    *reinterpret_cast<uint4*>(s_p + tcgen05::sw128_off(i % kTile, i / kTile)) = make_uint4(0, 0, 0, 0);
  }

  const int gk = tid >> 3;
  const int gc = tid & 7;
  const int first = wg * kPer;
  const int heads = min(max(kReal - first, 0), kPer);
  const int j0 = first / kHeads;
  const int split = (j0 + 1) * kHeads - first;
  const int ob = (wg >> 1) * kBlocks0;
  const int blocks = (wg >> 1) == 0 ? kBlocks0 : kBlocks - kBlocks0;
  const uint32_t t_om = t_s + Lay::kNQ + (wg & 1) * kNP + 8 * ob;
  uint32_t n_qk = 0;
  uint32_t n_pv = 0;
  bool repeat = false;
#pragma unroll 1
  for (int pass = 0; pass < (repeat ? 1 + kRows : 1); ++pass) {
    const uint32_t rowmask = pass == 0 ? (1u << kRows) - 1u : 1u << (pass - 1);

    const auto load_entries = [&](const int t) {
      if (t < tiles && tid < 32) {
        cp_async16(device::ptx::to_shared(s_slot + (t & 7) * kTile + tid * 4), slots + t * kTile + tid * 4, 16);
      }
      if (t < tiles && tid < 8) {
        cp_async16(device::ptx::to_shared(s_msk + (t & 7) * kTile + tid * 16), masks + t * kTile + tid * 16, 16);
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
          const int e = (t & 7) * kTile + s_i;
          cp_async16(
              dst_c + tcgen05::sw128_off(s_i, gc),
              c_base + static_cast<int64_t>(s_slot[e]) * stride_cslot,
              (s_msk[e] & rowmask) != 0 ? 16 : 0);
        }
        if (tid < kTile) {
          const int e = (t & 7) * kTile + tid;
          cp_async16(
              device::ptx::to_shared(s_stg + kPlane + tid * kScales),
              scales + kvh * stride_sh + static_cast<int64_t>(s_slot[e]) * stride_sslot,
              (s_msk[e] & rowmask) != 0 ? 16 : 0);
        }
      }
    };
    const auto gather_k = [&](const int t) {
      gather_fp4(t, p.k_codes, p.k_scales, p.stride_kslot, p.stride_kh, p.stride_ksslot, p.stride_ksh, s_stgk);
    };
    const auto gather_v = [&](const int t) {
      gather_fp4(t, p.v_codes, p.v_scales, p.stride_vslot, p.stride_vh, p.stride_vsslot, p.stride_vsh, s_stgv);
    };
    const auto store_p = [&](const float (&pv)[kPer], const uint32_t mine) {
      uint8_t* row = s_p + tl * 128;
#pragma unroll
      for (int i = 0; i < kPer; i += 2) {
        const int n = first + i;
        if (i < heads) {
          *reinterpret_cast<uint32_t*>(row + (((n >> 3) ^ (tl & 7)) << 4) + ((2 * n) & 15)) =
              f32x2_f16x2(pv[i], i + 1 < heads ? pv[i + 1] : 0.f);
        }
      }
      if constexpr (Lay::kHasNanGuard) {
        if (first <= kReal - 1 && kReal - 1 < first + kPer) {
          const float seen = mine != 0 ? 1.f : 0.f;
          constexpr int n = kReal & -2;
          uint32_t pair = f32x2_f16x2(seen, 0.f);
          if constexpr ((kReal & 1) != 0) pair = f32x2_f16x2(select_at(pv, kReal - 1 - first), seen);
          *reinterpret_cast<uint32_t*>(row + (((n >> 3) ^ (tl & 7)) << 4) + ((2 * n) & 15)) = pair;
        }
      }
    };
    const auto load_scores = [&](float (&x)[kPer], const float (&bias)[kPer], const uint32_t mine) {
      const bool on0 = ((mine >> j0) & 1u) != 0;
      const bool on1 = ((mine >> (j0 + 1)) & 1u) != 0;
      float term[kWin];
      if (heads > 0) tcgen05::ld_32x32b<kWin>(t_s + first, term);
      tcgen05::wait_ld();
      tcgen05::fence_before_thread_sync();
#pragma unroll
      for (int i = 0; i < kPer; ++i)
        x[i] = (i < split ? on0 : on1) && i < heads ? fmaf(term[i], sc, bias[i]) : ninf;
    };
    const auto wait_pv = [&]() {
      if (n_pv > 0) device::ptx::mbar_wait_parity(s_bar + 1, (n_pv - 1) & 1);
    };

#pragma unroll
    for (int t = 0; t < 5; ++t)
      load_entries(t);
    cp_async_commit();
    cp_async_wait<0>();
    device::ptx::bar_sync(3, kWorkers);

    if (tiles > 0) {
      gather_k(0);
      cp_async_commit();
      gather_v(0);
      cp_async_commit();
      cp_async_wait<1>();
      device::ptx::bar_sync(3, kWorkers);
      convert_fp4_tile_full(s_stgk, s_stgk + kPlane, s_opk);
      device::ptx::fence_proxy_async_shared();
      device::ptx::bar_sync(3, kWorkers);
      gather_k(1);
      cp_async_commit();
    }
    device::ptx::bar_arrive(1, kThreads);

    float nm[kPer];
    float ls[kPer];
    float zero[kPer];
    bool has_ref[kPer];
    uint32_t lack = heads > 0 ? 1u : 0u;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
      nm[i] = 0.f;
      ls[i] = 0.f;
      zero[i] = 0.f;
      has_ref[i] = false;
    }

#pragma unroll 1
    for (int t = 0; t < tiles; ++t) {
      device::ptx::mbar_wait_parity(s_bar, n_qk & 1);
      ++n_qk;
      tcgen05::fence_after_thread_sync();
      const uint32_t mine = s_msk[(t & 7) * kTile + tl] & rowmask;
      float raw[kPer];
      load_scores(raw, zero, mine);
      cp_async_wait<0>();
      device::ptx::bar_sync(3, kWorkers);
      if (t + 1 < tiles) {
        convert_fp4_tile_full(s_stgk, s_stgk + kPlane, s_opk);
        device::ptx::fence_proxy_async_shared();
        device::ptx::bar_arrive(1, kThreads);
        device::ptx::bar_sync(3, kWorkers);
        load_entries(t + 5);
        gather_k(t + 2);
        cp_async_commit();
      } else {
        device::ptx::bar_arrive(1, kThreads);
      }

      float top = ninf;
#pragma unroll
      for (int i = 0; i < kPer; ++i)
        top = fmaxf(top, raw[i] + nm[i]);
      top = device::warp::reduce_max(top);
      if (lane == 0) s_flag[warp] = (top > kRescale || lack != 0u) ? 1 : 0;
      device::ptx::bar_sync(3, kWorkers);

      const uint2 flags = *reinterpret_cast<const uint2*>(s_flag);
      const uint2 flags2 = *reinterpret_cast<const uint2*>(s_flag + 8);
      if ((flags.x | flags.y | flags2.x | flags2.y) != 0) {
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
          const float m = device::warp::reduce_max(raw[i]);
          if (lane == 0 && i < heads) s_red[(first + i) * 4 + (warp & 3)] = m;
        }
        if (tid == 0) *s_any = 0;
        device::ptx::bar_sync(3, kWorkers);
        bool moved = false;
        uint32_t lack_next = 0u;
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
          if (i < heads) {
            const float4 r4 = *reinterpret_cast<const float4*>(s_red + (first + i) * 4);
            const float m = fmaxf(fmaxf(r4.x, r4.y), fmaxf(r4.z, r4.w));
            const bool had = has_ref[i];
            const float ref = -nm[i];
            const bool move = had ? (m > ref + kRescale) : (m > ninf);
            const float f = (move && had) ? ex2_approx(ref - m) : 1.f;
            if (move) nm[i] = -m;
            has_ref[i] = had || move;
            if (!has_ref[i]) lack_next = 1u;
            ls[i] *= f;
            moved |= move && had;
            if (lane == 0 && (warp & 3) == 0) s_fac[first + i] = f;
          }
        }
        lack = lack_next;
        if (moved && lane == 0 && (warp & 3) == 0) *s_any = 1;
        device::ptx::bar_sync(3, kWorkers);
        if (*s_any != 0 && t > 0) {
          wait_pv();
          tcgen05::fence_after_thread_sync();
#pragma unroll
          for (int b = 0; b < kBlocks0; ++b) {
            if (b < blocks) {
              float o[8];
              tcgen05::ld_32x32b<8>(t_om + 8 * b, o);
              tcgen05::wait_ld();
#pragma unroll
              for (int e = 0; e < 8; ++e) {
                if (8 * (ob + b) + e < kReal) o[e] *= s_fac[8 * (ob + b) + e];
              }
              tcgen05::st_32x32b<8>(t_om + 8 * b, o);
            }
          }
          tcgen05::wait_st();
          tcgen05::fence_before_thread_sync();
        }
      }
      float pv[kPer];
#pragma unroll
      for (int i = 0; i < kPer; ++i) {
        pv[i] = ex2_approx(raw[i] + nm[i]);
        ls[i] += pv[i];
      }

      wait_pv();
      store_p(pv, mine);
      convert_fp4_tile_full(s_stgv, s_stgv + kPlane, s_opv);
      device::ptx::fence_proxy_async_shared();
      ++n_pv;
      device::ptx::bar_arrive(2, kThreads);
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
      if (lane == 0 && i < heads) s_red[(first + i) * 4 + (warp & 3)] = sum;
    }
    if (tid == 0) *s_any = 0;
    device::ptx::bar_sync(3, kWorkers);
    if (lane == 0 && (warp & 3) == 0) {
#pragma unroll
      for (int i = 0; i < kPer; ++i) {
        if (i < heads) {
          const float4 r4 = *reinterpret_cast<const float4*>(s_red + (first + i) * 4);
          const float sum = (r4.x + r4.y) + (r4.z + r4.w);
          s_fac[first + i] = sum > 0.f ? 1.f / sum : 0.f;
        }
      }
    }
    device::ptx::bar_sync(3, kWorkers);
    uint16_t* const s_out = reinterpret_cast<uint16_t*>(s_opv);  // [kReal][256] bf16
    const int d = (wg & 1) * 128 + tl;
    bool poisoned = false;
#pragma unroll
    for (int b = 0; b < kBlocks0; ++b) {
      if (b < blocks) {
        float o[8];
#pragma unroll
        for (int e = 0; e < 8; ++e)
          o[e] = 0.f;
        if (tiles > 0) {
          tcgen05::ld_32x32b<8>(t_om + 8 * b, o);
          tcgen05::wait_ld();
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int n = 8 * (ob + b) + e;
          if (n < kReal) {
            s_out[n * kD + d] = __bfloat16_as_ushort(__float2bfloat16_rn(o[e] * s_fac[n]));
          } else if (Lay::kHasNanGuard && n == kReal && pass == 0) {
            poisoned = o[e] != o[e];
          }
        }
      }
    }
    if (poisoned) *s_any = 1;
    tcgen05::fence_before_thread_sync();
    device::ptx::bar_sync(3, kWorkers);
    if (Lay::kHasNanGuard && pass == 0) repeat = *s_any != 0;
    for (int i = tid; i < kReal * 32; i += kWorkers) {
      const int n = i >> 5;
      const int j = n / kHeads;
      if (((rowmask >> j) & 1u) != 0) {
        uint16_t* dst = p.out + (row0 + j) * p.stride_or + (kvh * kHeads + n % kHeads) * p.stride_oh + (i & 31) * 8;
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(s_out + n * kD + (i & 31) * 8);
      }
    }
    if (tid == 0) *s_more = pass + 1 < (repeat ? 1 + kRows : 1) ? 1 : 0;
    device::ptx::bar_sync(3, kWorkers);
    device::ptx::bar_arrive(1, kThreads);
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace qsa_fp4_decode_sm100

template <int kRows, int kHeads, bool kUsePDL>
struct QsaFp4DecodeSm100 {
  static void
  run(const tvm::ffi::TensorView q,
      const tvm::ffi::TensorView k_codes,
      const tvm::ffi::TensorView v_codes,
      const tvm::ffi::TensorView k_scales,
      const tvm::ffi::TensorView v_scales,
      const tvm::ffi::TensorView req_to_token,
      const tvm::ffi::TensorView row_req,
      const tvm::ffi::TensorView idx,
      const tvm::ffi::TensorView seqlen,
      const tvm::ffi::TensorView slots,
      const tvm::ffi::TensorView masks,
      const tvm::ffi::TensorView counts,
      const tvm::ffi::TensorView out,
      double qk_scale) {
    using namespace host;
    using namespace qsa_fp4_decode_sm100;
    auto R_ = SymbolicSize{"rows"};
    auto HQ_ = SymbolicSize{"q_heads"};
    auto S_ = SymbolicSize{"pool_slots"};
    auto HKV_ = SymbolicSize{"kv_heads"};
    auto NR_ = SymbolicSize{"reqs"};
    auto CTX_ = SymbolicSize{"ctx"};
    auto TOPK_ = SymbolicSize{"topk"};
    auto NG_ = SymbolicSize{"groups"};
    auto CAP_ = SymbolicSize{"cap"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({R_, HQ_, kD}).with_dtype<bf16_t>().with_device(device).with_strides({-1, -1, 1}).verify(q);
    TensorMatcher({S_, HKV_, kHalfD}).with_dtype<uint8_t>().with_device(device).with_strides({-1, -1, 1}).verify(k_codes);
    TensorMatcher({S_, HKV_, kHalfD}).with_dtype<uint8_t>().with_device(device).with_strides({-1, -1, 1}).verify(v_codes);
    TensorMatcher({S_, HKV_, kScales}).with_dtype<uint8_t>().with_device(device).with_strides({-1, -1, 1}).verify(k_scales);
    TensorMatcher({S_, HKV_, kScales}).with_dtype<uint8_t>().with_device(device).with_strides({-1, -1, 1}).verify(v_scales);
    TensorMatcher({NR_, CTX_}).with_dtype<int32_t>().with_device(device).with_strides({-1, 1}).verify(req_to_token);
    TensorMatcher({R_}).with_dtype<int32_t, int64_t>().with_device(device).with_strides({1}).verify(row_req);
    TensorMatcher({R_, TOPK_}).with_dtype<int32_t>().with_device(device).with_strides({-1, 1}).verify(idx);
    TensorMatcher({R_}).with_dtype<int32_t>().with_device(device).with_strides({1}).verify(seqlen);
    TensorMatcher({NG_, CAP_}).with_dtype<int32_t>().with_device(device).with_strides({CAP_, 1}).verify(slots);
    TensorMatcher({NG_, CAP_}).with_dtype<uint8_t>().with_device(device).with_strides({CAP_, 1}).verify(masks);
    TensorMatcher({NG_}).with_dtype<int32_t>().with_device(device).with_strides({1}).verify(counts);
    TensorMatcher({R_, HQ_, kD}).with_dtype<bf16_t>().with_device(device).with_strides({-1, -1, 1}).verify(out);
    const int64_t rows = R_.unwrap();
    const int64_t hkv = HKV_.unwrap();
    const int64_t topk = TOPK_.unwrap();
    const int64_t groups = NG_.unwrap();
    const int64_t cap = CAP_.unwrap();
    RuntimeCheck(HQ_.unwrap() == hkv * kHeads, "q heads per kv head must match the kernel");
    RuntimeCheck(rows == groups * kRows, "rows must be a multiple of the rows per request");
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
    RuntimeCheck(reinterpret_cast<uintptr_t>(idx.data_ptr()) % 4 == 0, "indices must be 4-byte aligned");
    if (rows == 0) return;
    const DLDevice dev = device.unwrap();
    constexpr int kPosPerWord = kRows <= 4 ? 8 : 4;
    const int64_t map_words = kRows > 1 ? ((CTX_.unwrap() + kPosPerWord - 1) / kPosPerWord + 3) & -4 : 0;
    const int union_threads = kRows > 1 ? kUnionThreads : 256;
    const int64_t row_words = kRows * ((topk + 7) & -4) + 64;
    const bool mapped =
        (map_words + row_words + union_stage_words(cap, map_words, union_threads)) * 4 <= kMaxSmem && cap < 65536;
    const auto union_params = UnionParams{
        .idx = static_cast<const int32_t*>(idx.data_ptr()),
        .seqlen = static_cast<const int32_t*>(seqlen.data_ptr()),
        .req_to_token = static_cast<const int32_t*>(req_to_token.data_ptr()),
        .row_req = row_req.data_ptr(),
        .slots = static_cast<int32_t*>(slots.data_ptr()),
        .masks = static_cast<uint8_t*>(masks.data_ptr()),
        .counts = static_cast<int32_t*>(counts.data_ptr()),
        .stride_idx = idx.stride(0),
        .stride_r2t = req_to_token.stride(0),
        .topk = static_cast<int32_t>(topk),
        .cap = static_cast<int32_t>(cap),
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
        .counts = static_cast<const int32_t*>(counts.data_ptr()),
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
        .groups = static_cast<int32_t>(groups),
    };
    const std::size_t union_smem =
        static_cast<std::size_t>(
            union_params.map_words + row_words + union_stage_words(cap, union_params.map_words, union_threads)) *
        4;
    if (is_type<int64_t>(row_req.dtype())) {
      launch_union<true>(groups, union_threads, union_smem, union_params, dev);
    } else {
      launch_union<false>(groups, union_threads, union_smem, union_params, dev);
    }
    if (kRows > 1 && groups * hkv > runtime::get_sm_count(dev.device_id) && groups < kTile * 32) {
      launch_attn<true>(groups * hkv, params, dev);
    } else {
      launch_attn<false>(groups * hkv, params, dev);
    }
  }

 private:
  template <bool kSorted>
  static void launch_attn(const int64_t blocks, const qsa_fp4_decode_sm100::Params& params, const DLDevice dev) {
    using namespace host;
    using namespace qsa_fp4_decode_sm100;
    constexpr int smem = Layout<kRows, kHeads>::bytes;
    runtime::set_max_dynamic_smem_per_device<attn_kernel<kRows, kHeads, kUsePDL, kSorted>>(dev, smem);
    LaunchKernel(static_cast<uint32_t>(blocks), kThreads, dev, smem)
        .enable_pdl(kUsePDL)(attn_kernel<kRows, kHeads, kUsePDL, kSorted>, params);
  }

  template <bool kRowReq64>
  static void launch_union(
      const int64_t groups,
      const int threads,
      const std::size_t smem,
      const qsa_fp4_decode_sm100::UnionParams& params,
      const DLDevice dev) {
    using namespace host;
    using qsa_fp4_decode_sm100::kMaxSmem;
    using qsa_fp4_decode_sm100::union_kernel;
    runtime::set_max_dynamic_smem_per_device<union_kernel<kRows, kRowReq64, kUsePDL>>(dev, kMaxSmem);
    LaunchKernel(static_cast<uint32_t>(groups), threads, dev, smem)
        .enable_pdl(kUsePDL)(union_kernel<kRows, kRowReq64, kUsePDL>, params);
  }
};

}  // namespace sglang
