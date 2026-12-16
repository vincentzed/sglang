#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/mma.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

// HyperConnection low-rank mix for 25..128 rows (verify-sized batches), as three PDL-chained kernels:
//   down:   partial[s] = X[:, slice s] @ Wd[:, slice s]^T          (split-K over HC * H, plain FP32 stores)
//   reduce: h = bf16(silu(bf16(sum_s partial[s]) / HC))             (fixed split order: deterministic)
//   up:     out = bf16(mean_c(sigmoid(bf16(h @ Wu^T))[:, c] * X[:, c]))
// Rounding points follow GatedResidual._mix_compute (BF16 GEMM outputs, FP32 pointwise); only the GEMM
// accumulation order differs. Weights do not depend on the previous kernel, so each kernel prefetches its weight
// tile before griddepcontrol.wait. One shared workspace: HC sites run in stream order.
namespace hc_mix_rows {

constexpr int kMaxRows = 128;
constexpr int kThreads = 128;           // four warps
constexpr int kKSlice = 256;            // down: HC * H columns per CTA
constexpr int kNTile = 64;              // down: lowrank columns per CTA
constexpr int kJTile = 16;              // up: output columns per CTA (x HC branches = 64 Wu rows)
constexpr int kRowBytes = kKSlice * 2;  // one swizzled BF16 smem row: 32 chunks of 16 B

// 16 B chunk `c` of row `r` lives at chunk c ^ (r % 8): conflict-free ldmatrix over 8 rows.
SGL_DEVICE uint32_t swz(int row, int chunk) {
  return static_cast<uint32_t>(row * kRowBytes + ((chunk ^ (row & 7)) << 4));
}

SGL_DEVICE float bf16_round(float v) {
  return __bfloat162float(__float2bfloat16(v));
}

SGL_DEVICE float sigmoid(float v) {
  return 1.0f / (1.0f + expf(-v));
}

// acc[mt][nt] += A[mt rows, 256] @ B[16 cols of this warp, 256]^T, A and B swizzled [row][256] BF16 tiles in smem.
template <int kK>
SGL_DEVICE void warp_mma(const uint8_t* sA, const uint8_t* sB, int num_mt, int n_base, float (&acc)[8][2][4]) {
  const int lane = threadIdx.x % 32;
#pragma unroll
  for (int ks = 0; ks < kK / 16; ++ks) {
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
  int rows;
};

template <int64_t kHc, int64_t kHidden, int64_t kLowrank, bool kUsePDL>
__global__ __launch_bounds__(kThreads) void down_kernel(const Params __grid_constant__ p) {
  constexpr int64_t kWidth = kHc * kHidden;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sX = smem;                         // [kMaxRows][kKSlice]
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

  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  float acc[8][2][4] = {};
  warp_mma<kKSlice>(sX, sW, rows_pad / 16, warp * 16, acc);

  float* out = p.partial + static_cast<int64_t>(s) * rows * kLowrank;
#pragma unroll
  for (int mt = 0; mt < 8; ++mt) {
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const int r = mt * 16 + lane / 4, col = n0 + warp * 16 + nt * 8 + (lane % 4) * 2;
      if (r < rows) {
        *reinterpret_cast<float2*>(out + r * kLowrank + col) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
      }
      if (r + 8 < rows) {
        *reinterpret_cast<float2*>(out + (r + 8) * kLowrank + col) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
      }
    }
  }
}

template <int64_t kHc, int64_t kHidden, int64_t kLowrank, bool kUsePDL>
__global__ __launch_bounds__(256) void reduce_kernel(const Params __grid_constant__ p) {
  constexpr int kSplits = kHc * kHidden / kKSlice;
  device::PDLWaitPrimary<kUsePDL>();
  device::PDLTriggerSecondary<kUsePDL>();
  const int64_t total = static_cast<int64_t>(p.rows) * kLowrank;
  const int64_t e = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) * 2;
  if (e >= total) return;
  float2 sum = make_float2(0.0f, 0.0f);
#pragma unroll 8
  for (int s = 0; s < kSplits; ++s) {
    const float2 v = *reinterpret_cast<const float2*>(p.partial + s * total + e);
    sum.x += v.x;
    sum.y += v.y;
  }
  const float a = bf16_round(sum.x) / kHc, b = bf16_round(sum.y) / kHc;
  *reinterpret_cast<bf16x2_t*>(p.h + e) = __floats2bfloat162_rn(a * sigmoid(a), b * sigmoid(b));
}

template <int64_t kHc, int64_t kHidden, int64_t kLowrank, bool kUsePDL>
__global__ __launch_bounds__(kThreads) void up_kernel(const Params __grid_constant__ p) {
  static_assert(kHc == 4, "one warp per branch");
  constexpr int kTileRows = kHc * kJTile;  // Wu rows of this CTA: branch-major
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sH = smem;                                                  // [kMaxRows][kLowrank], reused for the products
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

  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  float acc[8][2][4] = {};
  warp_mma<kLowrank>(sH, sW, rows_pad / 16, warp * kJTile, acc);
  __syncthreads();

  float* sProd = reinterpret_cast<float*>(sH);  // [kHc][kMaxRows][kJTile]
#pragma unroll
  for (int mt = 0; mt < 8; ++mt) {
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int r = mt * 16 + lane / 4 + half * 8;
        if (r < rows) {
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int jj = nt * 8 + (lane % 4) * 2 + i;
            const float g = sigmoid(bf16_round(acc[mt][nt][half * 2 + i]));
            sProd[(warp * kMaxRows + r) * kJTile + jj] = g * __bfloat162float(sX[r * kTileRows + warp * kJTile + jj]);
          }
        }
      }
    }
  }
  __syncthreads();
  for (int q = threadIdx.x; q < rows * (kJTile / 2); q += kThreads) {
    const int r = q / (kJTile / 2), jj = (q % (kJTile / 2)) * 2;
    float v[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float sum = sProd[(0 * kMaxRows + r) * kJTile + jj + i];
#pragma unroll
      for (int c = 1; c < kHc; ++c)
        sum += sProd[(c * kMaxRows + r) * kJTile + jj + i];
      v[i] = sum * (1.0f / kHc);
    }
    *reinterpret_cast<bf16x2_t*>(p.out + r * kHidden + j0 + jj) = __floats2bfloat162_rn(v[0], v[1]);
  }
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
  using Tensor = tvm::ffi::TensorView;

  static void run(Tensor x, Tensor w_down, Tensor w_up, Tensor partial, Tensor h, Tensor out) {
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
        static_cast<int>(rows)};
    const auto device_id = dev.unwrap().device_id;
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
