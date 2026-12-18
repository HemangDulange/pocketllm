// Kernels for WebAssembly with 128-bit SIMD. Eight lanes are two registers of four.
#include "kernels_impl.h"

#ifdef __wasm_simd128__
#include <wasm_simd128.h>

#include "float16.h"

namespace pllm {
namespace {

struct WasmLanes {
  struct F {
    v128_t a, b;
  };

  static F zero() { return {wasm_f32x4_splat(0), wasm_f32x4_splat(0)}; }
  static F set1(float x) { return {wasm_f32x4_splat(x), wasm_f32x4_splat(x)}; }
  static F load(const float* p) { return {wasm_v128_load(p), wasm_v128_load(p + 4)}; }
  static void store(float* p, F x) {
    wasm_v128_store(p, x.a);
    wasm_v128_store(p + 4, x.b);
  }
  static F add(F x, F y) { return {wasm_f32x4_add(x.a, y.a), wasm_f32x4_add(x.b, y.b)}; }
  static F sub(F x, F y) { return {wasm_f32x4_sub(x.a, y.a), wasm_f32x4_sub(x.b, y.b)}; }
  static F mul(F x, F y) { return {wasm_f32x4_mul(x.a, y.a), wasm_f32x4_mul(x.b, y.b)}; }
  static F div(F x, F y) { return {wasm_f32x4_div(x.a, y.a), wasm_f32x4_div(x.b, y.b)}; }
  static F max(F x, F y) { return {wasm_f32x4_pmax(y.a, x.a), wasm_f32x4_pmax(y.b, x.b)}; }
  static F abs(F x) { return {wasm_f32x4_abs(x.a), wasm_f32x4_abs(x.b)}; }
  static F round(F x) { return {wasm_f32x4_nearest(x.a), wasm_f32x4_nearest(x.b)}; }
  static float sqrt1(float x) { return __builtin_sqrtf(x); }

  static float sum(F x) {
    const v128_t four = wasm_f32x4_add(x.a, x.b);
    const v128_t two = wasm_f32x4_add(four, wasm_i32x4_shuffle(four, four, 2, 3, 2, 3));
    return wasm_f32x4_extract_lane(two, 0) + wasm_f32x4_extract_lane(two, 1);
  }
  static float largest(F x) {
    const v128_t four = wasm_f32x4_pmax(x.b, x.a);
    const v128_t two = wasm_f32x4_pmax(four, wasm_i32x4_shuffle(four, four, 2, 3, 2, 3));
    const float p = wasm_f32x4_extract_lane(two, 0), q = wasm_f32x4_extract_lane(two, 1);
    return p > q ? p : q;
  }
  static F scale_by_power_of_two(F x, F n) {
    const auto power = [](v128_t v) { return wasm_i32x4_shl(wasm_i32x4_add(wasm_i32x4_trunc_sat_f32x4(v), wasm_i32x4_splat(127)), 23); };
    return {wasm_f32x4_mul(x.a, power(n.a)), wasm_f32x4_mul(x.b, power(n.b))};
  }

  static v128_t expand_half(v128_t h) {
    const v128_t magnitude = wasm_f32x4_mul(wasm_i32x4_shl(wasm_v128_and(h, wasm_i32x4_splat(0x7FFF)), 13), wasm_f32x4_splat(0x1.0p112f));
    return wasm_v128_or(magnitude, wasm_i32x4_shl(wasm_v128_and(h, wasm_i32x4_splat(0x8000)), 16));
  }
  static F load_f16(const void* p) {
    const v128_t h = wasm_v128_load(p);
    return {expand_half(wasm_u32x4_extend_low_u16x8(h)), expand_half(wasm_u32x4_extend_high_u16x8(h))};
  }
  static F load_bf16(const void* p) {
    const v128_t h = wasm_v128_load(p);
    return {wasm_i32x4_shl(wasm_u32x4_extend_low_u16x8(h), 16), wasm_i32x4_shl(wasm_u32x4_extend_high_u16x8(h), 16)};
  }
  static void store_f16(std::uint16_t* p, F x) {
    float v[8];
    store(v, x);
    for (int i = 0; i < 8; ++i) p[i] = to_f16(v[i]);
  }

  static std::int32_t quantize_block(const float* x, float inverse, std::int8_t* q) {
    const v128_t s = wasm_f32x4_splat(inverse);
    const auto part = [&](int i) { return wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(wasm_f32x4_mul(wasm_v128_load(x + i), s))); };
    v128_t sums = wasm_i32x4_splat(0);
    for (int i = 0; i < kTileCols; i += 16) {
      const v128_t bytes = wasm_i8x16_narrow_i16x8(wasm_i16x8_narrow_i32x4(part(i), part(i + 4)), wasm_i16x8_narrow_i32x4(part(i + 8), part(i + 12)));
      wasm_v128_store(q + i, bytes);
      sums = wasm_i32x4_add(sums, wasm_i32x4_extadd_pairwise_i16x8(wasm_i16x8_extadd_pairwise_i8x16(bytes)));
    }
    return wasm_i32x4_extract_lane(sums, 0) + wasm_i32x4_extract_lane(sums, 1) + wasm_i32x4_extract_lane(sums, 2) + wasm_i32x4_extract_lane(sums, 3);
  }

  // Four entries of x as 16-bit numbers, twice.
  static v128_t repeat4(const std::int8_t* x, int group) { return wasm_i16x8_extend_low_i8x16(wasm_v128_load32_splat(x + 4 * group)); }
  // Adds neighbours: {p0 + p1, p2 + p3, q0 + q1, q2 + q3}.
  static v128_t add_pairs(v128_t p, v128_t q) { return wasm_i32x4_add(wasm_i32x4_shuffle(p, q, 0, 2, 4, 6), wasm_i32x4_shuffle(p, q, 1, 3, 5, 7)); }

  template <int kCount>
  static void q8_products(const std::uint8_t* tile, const std::int8_t* const* x, F* out) {
    for (int t = 0; t < kCount; ++t) {
      v128_t acc[4] = {};  // rows 0-1, 2-3, 4-5, 6-7; two sums per row
      for (int g = 0; g < 8; ++g) {
        const v128_t v = repeat4(x[t], g);
        for (int h = 0; h < 2; ++h) {
          const v128_t w = wasm_v128_load(tile + 32 * g + 16 * h);
          acc[2 * h] = wasm_i32x4_add(acc[2 * h], wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(w), v));
          acc[2 * h + 1] = wasm_i32x4_add(acc[2 * h + 1], wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(w), v));
        }
      }
      out[t] = {wasm_f32x4_convert_i32x4(add_pairs(acc[0], acc[1])), wasm_f32x4_convert_i32x4(add_pairs(acc[2], acc[3]))};
    }
  }

  template <int kCount>
  static void q4_products(const std::uint8_t* tile, const std::int8_t* const* x, const std::int32_t* sums, F* out) {
    const v128_t low_half = wasm_i8x16_splat(15);
    for (int t = 0; t < kCount; ++t) {
      // 16-bit sums: 8 products of at most 15 * 127 each.
      v128_t acc[4] = {};
      for (int g = 0; g < 4; ++g) {
        const v128_t v = repeat4(x[t], g), v2 = repeat4(x[t], g + 4);
        for (int h = 0; h < 2; ++h) {
          const v128_t both = wasm_v128_load(tile + 32 * g + 16 * h);
          const v128_t low = wasm_v128_and(both, low_half), high = wasm_u8x16_shr(both, 4);
          acc[2 * h] = wasm_i16x8_add(acc[2 * h], wasm_i16x8_add(wasm_i16x8_mul(wasm_u16x8_extend_low_u8x16(low), v), wasm_i16x8_mul(wasm_u16x8_extend_low_u8x16(high), v2)));
          acc[2 * h + 1] = wasm_i16x8_add(acc[2 * h + 1], wasm_i16x8_add(wasm_i16x8_mul(wasm_u16x8_extend_high_u8x16(low), v), wasm_i16x8_mul(wasm_u16x8_extend_high_u8x16(high), v2)));
        }
      }
      const v128_t shift = wasm_i32x4_splat(8 * sums[t]);  // weights are stored as w + 8
      const auto rows = [&](int i) {
        return wasm_f32x4_convert_i32x4(wasm_i32x4_sub(add_pairs(wasm_i32x4_extadd_pairwise_i16x8(acc[i]), wasm_i32x4_extadd_pairwise_i16x8(acc[i + 1])), shift));
      };
      out[t] = {rows(0), rows(2)};
    }
  }
};

}  // namespace

const Kernels* wasm_kernels() {
  static constexpr Kernels kernels = KernelSet<WasmLanes>::table("wasm simd");
  return &kernels;
}

}  // namespace pllm

#else

namespace pllm {
const Kernels* wasm_kernels() { return nullptr; }
}  // namespace pllm

#endif
