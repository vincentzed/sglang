// Shared SM100 / SM103 FP4 (fp4_e4m3_block16) + F16 tcgen05 primitives for QSA prefill and decode kernels.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/tcgen05.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

namespace qsa_fp4 {

using tcgen05 = device::ptx::TCGen05<1>;

constexpr int kD = 256;
constexpr int kHalfD = kD / 2;   // 128 bytes of packed E2M1 nibbles per head
constexpr int kScales = kD / 16; // 16 E4M3 scale bytes per head (block size 16)
constexpr int kTile = 128;       // slots per tile: M of QK, K of PV
constexpr int kPlane = kTile * 128;  // 16384 B: 128 slots x 64 f16 (or 128 slots x 128 u8)
constexpr int kMaxSmem = 232448;

SGL_DEVICE void cp_async4(const uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}

SGL_DEVICE void cp_async16(const uint32_t dst, const void* src, const int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
}

SGL_DEVICE void cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int kPending>
SGL_DEVICE void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kPending) : "memory");
}

SGL_DEVICE float ex2_approx(const float x) {
  float y;
  asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE float ex2_ftz(const float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

SGL_DEVICE uint32_t f32x2_f16x2(const float lo, const float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

// bf16 pair `w` * `mul` -> f16x2 {lo, hi}
SGL_DEVICE uint32_t bf16x2_scaled_f16x2(const uint32_t w, const float mul) {
  const float x0 = __uint_as_float(w << 16) * mul;
  const float x1 = __uint_as_float(w & 0xFFFF0000u) * mul;
  return f32x2_f16x2(x0, x1);
}

// Convert two E4M3 scale bytes packed in `s16` ({s0, s1}) into two broadcast f16x2 scale pairs:
// sf0 = {f16(s0), f16(s0)}, sf1 = {f16(s1), f16(s1)}.
SGL_DEVICE void e4m3x2_to_broadcast_f16x2(const uint16_t s16, uint32_t& sf0, uint32_t& sf1) {
  uint32_t s_f16x2;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(s_f16x2) : "h"(s16));
  asm("prmt.b32 %0, %1, 0, 0x1010;" : "=r"(sf0) : "r"(s_f16x2));
  asm("prmt.b32 %0, %1, 0, 0x3232;" : "=r"(sf1) : "r"(s_f16x2));
}

// Dequantize 8 packed E2M1 nibbles in `packed4` (low nibble = even elem, high nibble = odd elem)
// multiplied by broadcast f16x2 `scale_f16x2` -> 8 f16 elements in a uint4.
SGL_DEVICE uint4 e2m1x8_f16x8(const uint32_t packed4, const uint32_t scale_f16x2) {
  uint4 out;
  asm("{\n\t"
      ".reg .b8 b0, b1, b2, b3;\n\t"
      ".reg .b32 h0, h1, h2, h3;\n\t"
      "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
      "cvt.rn.f16x2.e2m1x2 h0, b0;\n\t"
      "cvt.rn.f16x2.e2m1x2 h1, b1;\n\t"
      "cvt.rn.f16x2.e2m1x2 h2, b2;\n\t"
      "cvt.rn.f16x2.e2m1x2 h3, b3;\n\t"
      "mul.rn.f16x2 %0, h0, %5;\n\t"
      "mul.rn.f16x2 %1, h1, %5;\n\t"
      "mul.rn.f16x2 %2, h2, %5;\n\t"
      "mul.rn.f16x2 %3, h3, %5;\n\t"
      "}"
      : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
      : "r"(packed4), "r"(scale_f16x2));
  return out;
}

// kind::f16 instruction descriptor supporting MN-major operands.
SGL_DEVICE constexpr uint32_t make_instr_desc_f16_mn(
    const uint32_t m, const uint32_t n, const bool bf16, const bool a_mn_major, const bool b_mn_major) {
  return (1u << 4) | (static_cast<uint32_t>(bf16) << 7) | (static_cast<uint32_t>(bf16) << 10) |
         (static_cast<uint32_t>(a_mn_major) << 15) | (static_cast<uint32_t>(b_mn_major) << 16) | ((n >> 3) << 17) |
         ((m >> 4) << 24);
}

// Convert 128 slots x 256 FP4 elements (from `s_stg_codes` in sw128 layout and `s_stg_scales` [128, 16])
// into 4 planes of f16 sw128 (`s_op`, 4 * kPlane). Requires 512 worker threads.
SGL_DEVICE void convert_fp4_tile_full(
    const uint8_t* const s_stg_codes, const uint8_t* const s_stg_scales, uint8_t* const s_op) {
  const int tid = threadIdx.x;
  const int slot = tid >> 2;   // 0..127
  const int plane = tid & 3;   // 0..3 (each plane = 64 elements = 32 bytes codes = 4 scale bytes)
  const uint32_t scale4 = *reinterpret_cast<const uint32_t*>(s_stg_scales + slot * kScales + plane * 4);
  uint32_t sf0, sf1, sf2, sf3;
  e4m3x2_to_broadcast_f16x2(static_cast<uint16_t>(scale4), sf0, sf1);
  e4m3x2_to_broadcast_f16x2(static_cast<uint16_t>(scale4 >> 16), sf2, sf3);

  const uint4 c0 = *reinterpret_cast<const uint4*>(s_stg_codes + tcgen05::sw128_off(slot, 2 * plane));
  const uint4 c1 = *reinterpret_cast<const uint4*>(s_stg_codes + tcgen05::sw128_off(slot, 2 * plane + 1));

  uint8_t* const dst = s_op + plane * kPlane;
  *reinterpret_cast<uint4*>(dst + tcgen05::sw128_off(slot, 0)) = e2m1x8_f16x8(c0.x, sf0);
  *reinterpret_cast<uint4*>(dst + tcgen05::sw128_off(slot, 1)) = e2m1x8_f16x8(c0.y, sf0);
  *reinterpret_cast<uint4*>(dst + tcgen05::sw128_off(slot, 2)) = e2m1x8_f16x8(c0.z, sf1);
  *reinterpret_cast<uint4*>(dst + tcgen05::sw128_off(slot, 3)) = e2m1x8_f16x8(c0.w, sf1);
  *reinterpret_cast<uint4*>(dst + tcgen05::sw128_off(slot, 4)) = e2m1x8_f16x8(c1.x, sf2);
  *reinterpret_cast<uint4*>(dst + tcgen05::sw128_off(slot, 5)) = e2m1x8_f16x8(c1.y, sf2);
  *reinterpret_cast<uint4*>(dst + tcgen05::sw128_off(slot, 6)) = e2m1x8_f16x8(c1.z, sf3);
  *reinterpret_cast<uint4*>(dst + tcgen05::sw128_off(slot, 7)) = e2m1x8_f16x8(c1.w, sf3);
}

// Convert half (`half` in {0, 1}: d [0..128) or d [128..256)) of 128 slots x 256 FP4 elements
// into 2 planes of f16 sw128 (`s_op`, 2 * kPlane). Requires 512 worker threads.
SGL_DEVICE void convert_fp4_tile_half(
    const uint8_t* const s_stg_codes, const uint8_t* const s_stg_scales, uint8_t* const s_op, const int half) {
  const int tid = threadIdx.x;
  const int slot = tid >> 2;   // 0..127
  const int sub = tid & 3;     // 0..3 -> 32 elements = 16 code bytes = 2 scale bytes in the chosen half
  const int plane = sub >> 1;  // 0..1 within the half
  const int chunk = (sub & 1) * 4;
  const uint16_t s16 = *reinterpret_cast<const uint16_t*>(s_stg_scales + slot * kScales + half * 8 + sub * 2);
  uint32_t sf0, sf1;
  e4m3x2_to_broadcast_f16x2(s16, sf0, sf1);

  const uint4 c = *reinterpret_cast<const uint4*>(s_stg_codes + tcgen05::sw128_off(slot, half * 4 + sub));
  uint8_t* const dst = s_op + plane * kPlane;
  *reinterpret_cast<uint4*>(dst + tcgen05::sw128_off(slot, chunk + 0)) = e2m1x8_f16x8(c.x, sf0);
  *reinterpret_cast<uint4*>(dst + tcgen05::sw128_off(slot, chunk + 1)) = e2m1x8_f16x8(c.y, sf0);
  *reinterpret_cast<uint4*>(dst + tcgen05::sw128_off(slot, chunk + 2)) = e2m1x8_f16x8(c.z, sf1);
  *reinterpret_cast<uint4*>(dst + tcgen05::sw128_off(slot, chunk + 3)) = e2m1x8_f16x8(c.w, sf1);
}

template <bool kRowReq64>
SGL_DEVICE int64_t load_row_req(const void* p, const int row) {
  if constexpr (kRowReq64) {
    return static_cast<const int64_t*>(p)[row];
  } else {
    return static_cast<const int32_t*>(p)[row];
  }
}

}  // namespace qsa_fp4

}  // namespace sglang
