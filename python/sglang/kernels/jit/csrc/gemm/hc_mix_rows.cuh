#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/mma.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

// Rounding points follow GatedResidual._mix_compute (BF16 GEMM outputs, FP32 pointwise); only GEMM order differs.
// One shared workspace: HC sites run in stream order. Weight tiles are prefetched before griddepcontrol.wait.
namespace hc_mix_rows {

constexpr int kMaxRows = 128;
constexpr int kThreads = 256;           // eight warps: four column groups x two K halves
constexpr int kKSlice = 256;            // down: HC * H columns per CTA
constexpr int kNTile = 64;              // down: lowrank columns per CTA
constexpr int kJTile = 16;              // up: output columns per CTA (x HC branches = 64 Wu rows)
constexpr int kRowBytes = kKSlice * 2;  // one swizzled BF16 smem row: 32 chunks of 16 B
constexpr int kKSteps = kKSlice / 16;   // m16n8k16 steps per tile, split between the two warp halves

// 16 B chunk `c` of row `r` lives at chunk c ^ (r % 8): conflict-free ldmatrix over 8 rows.
SGL_DEVICE uint32_t swz(int row, int chunk) {
  return static_cast<uint32_t>(row * kRowBytes + ((chunk ^ (row & 7)) << 4));
}

SGL_DEVICE float bf16_round(float v) {
  return __bfloat162float(__float2bfloat16(v));
}

SGL_DEVICE float sigmoid(float v) {
  return 1.0f / (1.0f + __expf(-v));
}

// acc[mt][nt] += A[mt rows, k steps ks0..ks0+7] @ B[16 cols at n_base, same k]^T; A and B are swizzled [row][256] tiles.
SGL_DEVICE void warp_mma(const uint8_t* sA, const uint8_t* sB, int num_mt, int n_base, int ks0, float (&acc)[8][2][4]) {
  const int lane = threadIdx.x % 32;
#pragma unroll
  for (int i = 0; i < kKSteps / 2; ++i) {
    const int ks = ks0 + i;
    uint32_t b[4];
    {
      const int n = n_base + (lane % 8) + (lane / 16) * 8;
      const int chunk = ks * 2 + (lane / 8) % 2;
      device::ptx::ldmatrix_x4(sB + swz(n, chunk), b);
    }
    const uint32_t b0[2] = {b[0], b[1]}, b1[2] = {b[2], b[3]};
#pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
      if (mt < num_mt) {
        uint32_t a[4];
        const int row = mt * 16 + lane % 16;
        device::ptx::ldmatrix_x4(sA + swz(row, ks * 2 + lane / 16), a);
        device::ptx::mma_m16n8k16_bf16(acc[mt][0], a, b0);
        device::ptx::mma_m16n8k16_bf16(acc[mt][1], a, b1);
      }
    }
  }
}

// Fragment element (mt, nt, e) of this lane: row and column within the warp's 16 columns.
SGL_DEVICE int frag_row(int mt, int e) {
  return mt * 16 + (threadIdx.x % 32) / 4 + (e / 2) * 8;
}
SGL_DEVICE int frag_col(int nt, int e) {
  return nt * 8 + (threadIdx.x % 4) * 2 + e % 2;
}

// The upper K half's warps hand their sums to the lower half's through `scratch` ([kMaxRows][stride] FP32 per
// column group), so every output is (lower half + upper half): a fixed order. Returns true on the lower half.
SGL_DEVICE bool fold_k_halves(float* scratch, int stride, int rows, float (&acc)[8][2][4]) {
  const bool upper = threadIdx.x / 32 >= 4;
  if (upper) {
#pragma unroll
    for (int mt = 0; mt < 8; ++mt)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int e = 0; e < 4; e += 2)
          if (frag_row(mt, e) < rows)
            *reinterpret_cast<float2*>(scratch + frag_row(mt, e) * stride + frag_col(nt, e)) =
                make_float2(acc[mt][nt][e], acc[mt][nt][e + 1]);
  }
  __syncthreads();
  if (!upper) {
#pragma unroll
    for (int mt = 0; mt < 8; ++mt)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int e = 0; e < 4; e += 2)
          if (frag_row(mt, e) < rows) {
            const float2 v = *reinterpret_cast<const float2*>(scratch + frag_row(mt, e) * stride + frag_col(nt, e));
            acc[mt][nt][e] += v.x;
            acc[mt][nt][e + 1] += v.y;
          }
  }
  return !upper;
}

// Rows [rows, rows_pad) of a swizzled tile are zero so padded MMA rows add nothing.
SGL_DEVICE void load_rows(uint8_t* s, const bf16_t* g, int64_t g_stride, int rows, int rows_pad) {
  for (int q = threadIdx.x; q < rows_pad * 32; q += kThreads) {
    const int r = q / 32, c = q % 32;
    if (r < rows) {
      device::ptx::cp_async_16B(s + swz(r, c), g + r * g_stride + c * 8);
    } else {
      *reinterpret_cast<uint4*>(s + swz(r, c)) = make_uint4(0, 0, 0, 0);
    }
  }
}

struct Params {
  const bf16_t* x;       // [M, HC * H] normalized residual
  const bf16_t* w_down;  // [L, HC * H]
  const bf16_t* w_up;    // [HC * H, L]
  float* partial;        // [HC * H / kKSlice, M, L]
  bf16_t* h;             // [M, L]
  bf16_t* out;           // [M, H]
  uint32_t* sync;        // fused kernel's grid barrier: [arrivals, generation], zero-initialized once
  int rows;
};

template <int64_t kHc, int64_t kHidden, int64_t kLowrank, bool kUsePDL>
__global__ __launch_bounds__(kThreads) void down_kernel(const Params __grid_constant__ p) {
  constexpr int64_t kWidth = kHc * kHidden;
  constexpr int kScratchStride = kNTile + 8;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sX = smem;                         // [kMaxRows][kKSlice], then the K-half scratch
  uint8_t* sW = smem + kMaxRows * kRowBytes;  // [kNTile][kKSlice]
  const int s = blockIdx.x, n0 = blockIdx.y * kNTile;
  const int64_t k0 = static_cast<int64_t>(s) * kKSlice;
  const int rows = p.rows, rows_pad = (rows + 15) / 16 * 16;

  load_rows(sW, p.w_down + n0 * kWidth + k0, kWidth, kNTile, kNTile);
  device::PDLWaitPrimary<kUsePDL>();
  load_rows(sX, p.x + k0, kWidth, rows, rows_pad);
  device::ptx::cp_async_wait_all();
  __syncthreads();
  device::PDLTriggerSecondary<kUsePDL>();

  const int warp = threadIdx.x / 32, group = warp % 4;
  float acc[8][2][4] = {};
  warp_mma(sX, sW, rows_pad / 16, group * 16, (warp / 4) * (kKSteps / 2), acc);
  __syncthreads();  // sX becomes the scratch
  float* scratch = reinterpret_cast<float*>(sX) + group * 16;
  if (!fold_k_halves(scratch, kScratchStride, rows, acc)) return;

  float* out = p.partial + static_cast<int64_t>(s) * rows * kLowrank + n0 + group * 16;
#pragma unroll
  for (int mt = 0; mt < 8; ++mt)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int e = 0; e < 4; e += 2)
        if (frag_row(mt, e) < rows)
          *reinterpret_cast<float2*>(out + frag_row(mt, e) * kLowrank + frag_col(nt, e)) =
              make_float2(acc[mt][nt][e], acc[mt][nt][e + 1]);
}

template <int64_t kHc, int64_t kHidden, int64_t kLowrank, bool kUsePDL>
__global__ __launch_bounds__(256) void reduce_kernel(const Params __grid_constant__ p) {
  constexpr int kSplits = kHc * kHidden / kKSlice;
  device::PDLWaitPrimary<kUsePDL>();
  device::PDLTriggerSecondary<kUsePDL>();
  const int64_t total = static_cast<int64_t>(p.rows) * kLowrank;
  const int64_t e = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) * 2;
  if (e >= total) return;
  float2 v[kSplits];
#pragma unroll
  for (int s = 0; s < kSplits; ++s)
    v[s] = *reinterpret_cast<const float2*>(p.partial + s * total + e);
  float2 sum = v[0];
#pragma unroll
  for (int s = 1; s < kSplits; ++s) {
    sum.x += v[s].x;
    sum.y += v[s].y;
  }
  const float a = bf16_round(sum.x) / kHc, b = bf16_round(sum.y) / kHc;
  *reinterpret_cast<bf16x2_t*>(p.h + e) = __floats2bfloat162_rn(a * sigmoid(a), b * sigmoid(b));
}

template <int64_t kHc, int64_t kHidden, int64_t kLowrank, bool kUsePDL>
__global__ __launch_bounds__(kThreads) void up_kernel(const Params __grid_constant__ p) {
  static_assert(kHc == 4, "one warp column group per branch");
  constexpr int kTileRows = kHc * kJTile;  // Wu rows of this CTA: branch-major
  constexpr int kProdStride = kJTile + 8;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sH = smem;                                                  // [kMaxRows][kLowrank], then the products
  uint8_t* sW = sH + kMaxRows * kRowBytes;                             // [kTileRows][kLowrank]
  bf16_t* sX = reinterpret_cast<bf16_t*>(sW + kTileRows * kRowBytes);  // [kMaxRows][kTileRows]
  const int j0 = blockIdx.x * kJTile;
  const int rows = p.rows, rows_pad = (rows + 15) / 16 * 16;

  for (int q = threadIdx.x; q < kTileRows * 32; q += kThreads) {
    const int r = q / 32, c = q % 32;
    const int64_t g_row = (r / kJTile) * kHidden + j0 + r % kJTile;
    device::ptx::cp_async_16B(sW + swz(r, c), p.w_up + g_row * kLowrank + c * 8);
  }
  // X is complete: the reduce kernel triggered this launch only after its own wait (down -> X's producer).
  for (int q = threadIdx.x; q < rows * kHc * 2; q += kThreads) {
    const int r = q / (kHc * 2), seg = q % (kHc * 2), c = seg / 2, half = seg % 2;
    device::ptx::cp_async_16B(
        sX + r * kTileRows + c * kJTile + half * 8, p.x + r * (kHc * kHidden) + c * kHidden + j0 + half * 8);
  }
  device::PDLWaitPrimary<kUsePDL>();
  load_rows(sH, p.h, kLowrank, rows, rows_pad);
  device::ptx::cp_async_wait_all();
  __syncthreads();
  device::PDLTriggerSecondary<kUsePDL>();

  const int warp = threadIdx.x / 32, branch = warp % 4;
  float acc[8][2][4] = {};
  warp_mma(sH, sW, rows_pad / 16, branch * kJTile, (warp / 4) * (kKSteps / 2), acc);
  __syncthreads();  // sH becomes [kHc][kMaxRows][kProdStride] FP32: the K-half scratch, then the products
  float* prod = reinterpret_cast<float*>(sH) + branch * kMaxRows * kProdStride;
  if (fold_k_halves(prod, kProdStride, rows, acc)) {
#pragma unroll
    for (int mt = 0; mt < 8; ++mt)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int r = frag_row(mt, e), jj = frag_col(nt, e);
          if (r < rows)
            prod[r * kProdStride + jj] =
                sigmoid(bf16_round(acc[mt][nt][e])) * __bfloat162float(sX[r * kTileRows + branch * kJTile + jj]);
        }
  }
  __syncthreads();
  const float* all = reinterpret_cast<const float*>(sH);
  for (int q = threadIdx.x; q < rows * (kJTile / 2); q += kThreads) {
    const int r = q / (kJTile / 2), jj = (q % (kJTile / 2)) * 2;
    float v[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float sum = all[r * kProdStride + jj + i];
#pragma unroll
      for (int c = 1; c < kHc; ++c)
        sum += all[(c * kMaxRows + r) * kProdStride + jj + i];
      v[i] = sum * (1.0f / kHc);
    }
    *reinterpret_cast<bf16x2_t*>(p.out + r * kHidden + j0 + jj) = __floats2bfloat162_rn(v[0], v[1]);
  }
}


SGL_DEVICE uint32_t ld_acquire_gpu(const uint32_t* addr) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
  return v;
}

// Sense-free grid barrier: the last arrival resets the count and bumps the generation, so CUDA graph replays need
// no reset. Every CTA must be resident: one CTA per SM, gridDim.x <= SM count, no PDL trigger before the last barrier.
SGL_DEVICE void grid_barrier(uint32_t* sync) {
  __syncthreads();
  if (threadIdx.x == 0) {
    const uint32_t gen = ld_acquire_gpu(sync + 1);
    __threadfence();
    if (atomicAdd(sync, 1u) == gridDim.x - 1) {
      sync[0] = 0;
      __threadfence();
      atomicAdd(sync + 1, 1u);
    } else {
      while (ld_acquire_gpu(sync + 1) == gen)
        __nanosleep(20);
    }
    __threadfence();
  }
  __syncthreads();
}

// One persistent kernel: CTA b owns down unit b (split b % kSplits, lowrank tile b / kSplits) and output columns
// [16 b, 16 b + 16); two grid barriers separate down, the fixed-order reduce and up.
template <int64_t kHc, int64_t kHidden, int64_t kLowrank, bool kUsePDL>
__global__ __launch_bounds__(kThreads, 1) void fused_kernel(const Params __grid_constant__ p) {
  constexpr int64_t kWidth = kHc * kHidden;
  constexpr int kSplits = kWidth / kKSlice;
  constexpr int kTileRows = kHc * kJTile;
  constexpr int kScratchStride = kNTile + 8;
  constexpr int kProdStride = kJTile + 8;
  static_assert(kHc == 4 && kSplits * (kLowrank / kNTile) == kHidden / kJTile, "one down and one up unit per CTA");
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sA = smem;                                                  // X slice, then h; FP32 scratch after MMAs
  uint8_t* sWd = sA + kMaxRows * kRowBytes;                            // [kNTile][kKSlice]
  uint8_t* sWu = sWd + kNTile * kRowBytes;                             // [kTileRows][kLowrank]
  bf16_t* sX = reinterpret_cast<bf16_t*>(sWu + kTileRows * kRowBytes);  // [kMaxRows][kTileRows]
  const int b = blockIdx.x, s = b % kSplits, n0 = (b / kSplits) * kNTile, j0 = b * kJTile;
  const int64_t k0 = static_cast<int64_t>(s) * kKSlice;
  const int rows = p.rows, rows_pad = (rows + 15) / 16 * 16;
  const int warp = threadIdx.x / 32, group = warp % 4;

  load_rows(sWd, p.w_down + n0 * kWidth + k0, kWidth, kNTile, kNTile);
  for (int q = threadIdx.x; q < kTileRows * 32; q += kThreads) {
    const int r = q / 32, c = q % 32;
    const int64_t g_row = (r / kJTile) * kHidden + j0 + r % kJTile;
    device::ptx::cp_async_16B(sWu + swz(r, c), p.w_up + g_row * kLowrank + c * 8);
  }
  device::PDLWaitPrimary<kUsePDL>();
  load_rows(sA, p.x + k0, kWidth, rows, rows_pad);
  for (int q = threadIdx.x; q < rows * kHc * 2; q += kThreads) {
    const int r = q / (kHc * 2), seg = q % (kHc * 2), c = seg / 2, half = seg % 2;
    device::ptx::cp_async_16B(
        sX + r * kTileRows + c * kJTile + half * 8, p.x + r * kWidth + c * kHidden + j0 + half * 8);
  }
  device::ptx::cp_async_wait_all();
  __syncthreads();

  {  // down: this split's partial of the lowrank tile, written to the workspace
    float acc[8][2][4] = {};
    warp_mma(sA, sWd, rows_pad / 16, group * 16, (warp / 4) * (kKSteps / 2), acc);
    __syncthreads();
    if (fold_k_halves(reinterpret_cast<float*>(sA) + group * 16, kScratchStride, rows, acc)) {
      float* out = p.partial + static_cast<int64_t>(s) * rows * kLowrank + n0 + group * 16;
#pragma unroll
      for (int mt = 0; mt < 8; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int e = 0; e < 4; e += 2)
            if (frag_row(mt, e) < rows)
              *reinterpret_cast<float2*>(out + frag_row(mt, e) * kLowrank + frag_col(nt, e)) =
                  make_float2(acc[mt][nt][e], acc[mt][nt][e + 1]);
    }
  }
  grid_barrier(p.sync);

  {  // reduce: this CTA's slice of h, summing the splits in order
    const int total = rows * kLowrank, per_cta = (total + gridDim.x - 1) / gridDim.x;
    const int e = b * per_cta + threadIdx.x;
    if (threadIdx.x < per_cta && e < total) {
      float v[kSplits];
#pragma unroll
      for (int i = 0; i < kSplits; ++i)
        v[i] = __ldcg(p.partial + i * total + e);
      float sum = v[0];
#pragma unroll
      for (int i = 1; i < kSplits; ++i)
        sum += v[i];
      const float a = bf16_round(sum) / kHc;
      p.h[e] = __float2bfloat16(a * sigmoid(a));
    }
  }
  grid_barrier(p.sync);

  load_rows(sA, p.h, kLowrank, rows, rows_pad);
  device::ptx::cp_async_wait_all();
  __syncthreads();
  {  // up: sigmoid gate times X, averaged over the branches
    const int branch = group;
    float acc[8][2][4] = {};
    warp_mma(sA, sWu, rows_pad / 16, branch * kJTile, (warp / 4) * (kKSteps / 2), acc);
    __syncthreads();
    float* prod = reinterpret_cast<float*>(sA) + branch * kMaxRows * kProdStride;
    if (fold_k_halves(prod, kProdStride, rows, acc)) {
#pragma unroll
      for (int mt = 0; mt < 8; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const int r = frag_row(mt, e), jj = frag_col(nt, e);
            if (r < rows)
              prod[r * kProdStride + jj] =
                  sigmoid(bf16_round(acc[mt][nt][e])) * __bfloat162float(sX[r * kTileRows + branch * kJTile + jj]);
          }
    }
    __syncthreads();
    const float* all = reinterpret_cast<const float*>(sA);
    for (int q = threadIdx.x; q < rows * (kJTile / 2); q += kThreads) {
      const int r = q / (kJTile / 2), jj = (q % (kJTile / 2)) * 2;
      float v[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float sum = all[r * kProdStride + jj + i];
#pragma unroll
        for (int c = 1; c < kHc; ++c)
          sum += all[(c * kMaxRows + r) * kProdStride + jj + i];
        v[i] = sum * (1.0f / kHc);
      }
      *reinterpret_cast<bf16x2_t*>(p.out + r * kHidden + j0 + jj) = __floats2bfloat162_rn(v[0], v[1]);
    }
  }
  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace hc_mix_rows

template <int64_t kHc, int64_t kHidden, int64_t kLowrank, bool kUsePDL>
struct HcMixRows {
  static_assert(kHc == 4 && kHidden % 16 == 0 && kLowrank == hc_mix_rows::kKSlice);
  static_assert((kHc * kHidden) % hc_mix_rows::kKSlice == 0 && kLowrank % hc_mix_rows::kNTile == 0);
  static constexpr int64_t kWidth = kHc * kHidden;
  static constexpr int64_t kSplits = kWidth / hc_mix_rows::kKSlice;
  static constexpr uint32_t kDownSmem = (hc_mix_rows::kMaxRows + hc_mix_rows::kNTile) * hc_mix_rows::kRowBytes;
  static constexpr uint32_t kUpSmem = (hc_mix_rows::kMaxRows + kHc * hc_mix_rows::kJTile) * hc_mix_rows::kRowBytes +
                                      hc_mix_rows::kMaxRows * kHc * hc_mix_rows::kJTile * 2;
  static constexpr uint32_t kFusedSmem = (hc_mix_rows::kMaxRows + hc_mix_rows::kNTile + kHc * hc_mix_rows::kJTile) *
                                             hc_mix_rows::kRowBytes +
                                         hc_mix_rows::kMaxRows * kHc * hc_mix_rows::kJTile * 2;
  using Tensor = tvm::ffi::TensorView;

  static void run(Tensor x, Tensor w_down, Tensor w_up, Tensor partial, Tensor h, Tensor out, Tensor sync, int64_t fused) {
    using namespace host;
    SymbolicSize m{"num_tokens"};
    SymbolicDevice dev;
    dev.set_options<kDLCUDA>();
    TensorMatcher({m, kWidth}).with_dtype<bf16_t>().with_device(dev).verify(x);
    TensorMatcher({kLowrank, kWidth}).with_dtype<bf16_t>().with_device(dev).verify(w_down);
    TensorMatcher({kWidth, kLowrank}).with_dtype<bf16_t>().with_device(dev).verify(w_up);
    TensorMatcher({kSplits * hc_mix_rows::kMaxRows * kLowrank}).with_dtype<fp32_t>().with_device(dev).verify(partial);
    TensorMatcher({hc_mix_rows::kMaxRows * kLowrank}).with_dtype<bf16_t>().with_device(dev).verify(h);
    TensorMatcher({m, kHidden}).with_dtype<bf16_t>().with_device(dev).verify(out);
    TensorMatcher({2}).with_dtype<uint32_t>().with_device(dev).verify(sync);
    const int64_t rows = m.unwrap();
    RuntimeCheck(rows <= hc_mix_rows::kMaxRows, "hc_mix_rows supports at most 128 rows, got ", rows);
    if (rows == 0) return;
    const hc_mix_rows::Params params{
        static_cast<const bf16_t*>(x.data_ptr()),
        static_cast<const bf16_t*>(w_down.data_ptr()),
        static_cast<const bf16_t*>(w_up.data_ptr()),
        static_cast<float*>(partial.data_ptr()),
        static_cast<bf16_t*>(h.data_ptr()),
        static_cast<bf16_t*>(out.data_ptr()),
        static_cast<uint32_t*>(sync.data_ptr()),
        static_cast<int>(rows)};
    const auto device_id = dev.unwrap().device_id;
    if (fused) {
      constexpr auto kernel = hc_mix_rows::fused_kernel<kHc, kHidden, kLowrank, kUsePDL>;
      runtime::set_max_dynamic_smem_per_device<kernel>(device_id, kFusedSmem);
      LaunchKernel(kHidden / hc_mix_rows::kJTile, hc_mix_rows::kThreads, dev.unwrap(), kFusedSmem)
          .enable_pdl(kUsePDL)(kernel, params);
      return;
    }
    constexpr auto down = hc_mix_rows::down_kernel<kHc, kHidden, kLowrank, kUsePDL>;
    constexpr auto reduce = hc_mix_rows::reduce_kernel<kHc, kHidden, kLowrank, kUsePDL>;
    constexpr auto up = hc_mix_rows::up_kernel<kHc, kHidden, kLowrank, kUsePDL>;
    runtime::set_max_dynamic_smem_per_device<down>(device_id, kDownSmem);
    runtime::set_max_dynamic_smem_per_device<up>(device_id, kUpSmem);
    LaunchKernel(dim3(kSplits, kLowrank / hc_mix_rows::kNTile), hc_mix_rows::kThreads, dev.unwrap(), kDownSmem)
        .enable_pdl(kUsePDL)(down, params);
    LaunchKernel((rows * kLowrank / 2 + 255) / 256, 256, dev.unwrap()).enable_pdl(kUsePDL)(reduce, params);
    LaunchKernel(kHidden / hc_mix_rows::kJTile, hc_mix_rows::kThreads, dev.unwrap(), kUpSmem)
        .enable_pdl(kUsePDL)(up, params);
  }
};

}  // namespace sglang
