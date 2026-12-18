// Kernels for CPUs with AVX2 and F16C (Intel since 2013, AMD since 2015).
//
// This file alone is compiled with AVX2 enabled. It must not use inline functions from shared
// headers: the linker could pick their AVX2 version for the whole program, which would then crash
// on older CPUs. Intrinsics and the templates of kernels_impl.h (in an unnamed namespace) are safe.
#include "kernels_impl.h"

#if defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>

namespace pllm {
namespace {

struct Avx2Lanes {
  using F = __m256;

  static F zero() { return _mm256_setzero_ps(); }
  static F set1(float x) { return _mm256_set1_ps(x); }
  static F load(const float* p) { return _mm256_loadu_ps(p); }
  static void store(float* p, F a) { _mm256_storeu_ps(p, a); }
  static F add(F a, F b) { return _mm256_add_ps(a, b); }
  static F sub(F a, F b) { return _mm256_sub_ps(a, b); }
  static F mul(F a, F b) { return _mm256_mul_ps(a, b); }
  static F div(F a, F b) { return _mm256_div_ps(a, b); }
  static F max(F a, F b) { return _mm256_max_ps(a, b); }
  static F abs(F a) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), a); }
  static F round(F a) { return _mm256_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
  static float sqrt1(float x) { return _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x))); }

  static float sum(F a) {
    const __m128 four = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    const __m128 two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_add_ss(two, _mm_movehdup_ps(two)));
  }
  static float largest(F a) {
    const __m128 four = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    const __m128 two = _mm_max_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_max_ss(two, _mm_movehdup_ps(two)));
  }
  static F scale_by_power_of_two(F a, F n) {
    const __m256i exponent = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(a, _mm256_castsi256_ps(exponent));
  }

  static F load_f16(const void* p) { return _mm256_cvtph_ps(_mm_loadu_si128(static_cast<const __m128i*>(p))); }
  static F load_bf16(const void* p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(static_cast<const __m128i*>(p))), 16));
  }
  static void store_f16(std::uint16_t* p, F a) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), _mm256_cvtps_ph(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  }

  static std::int32_t quantize_block(const float* x, float inverse, std::int8_t* q) {
    const __m256 s = _mm256_set1_ps(inverse);
    const auto part = [&](int i) { return _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i), s)); };
    const __m256i low = _mm256_packs_epi32(part(0), part(8)), high = _mm256_packs_epi32(part(16), part(24));
    // The pack instructions work per half register; this puts the groups of 4 back in order.
    const __m256i bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(low, high), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(q), bytes);
    const __m256i sums = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), bytes), _mm256_set1_epi16(1));
    __m128i four = _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
    four = _mm_add_epi32(four, _mm_shuffle_epi32(four, 0x4E));
    return _mm_cvtsi128_si32(_mm_add_epi32(four, _mm_shuffle_epi32(four, 0xB1)));
  }

  static __m256i load_tile(const std::uint8_t* tile, int i) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tile + 32 * i)); }
  static __m256i repeat4(const std::int8_t* x, int group) {
    int four;
    std::memcpy(&four, x + 4 * group, 4);
    return _mm256_set1_epi32(four);
  }

  template <int kCount>
  static void q8_products(const std::uint8_t* tile, const std::int8_t* const* x, F* out) {
    __m256i acc[kCount];
    for (int t = 0; t < kCount; ++t) acc[t] = _mm256_setzero_si256();
    for (int g = 0; g < 8; ++g) {
      const __m256i w = load_tile(tile, g);
      const __m256i size = _mm256_abs_epi8(w);
      for (int t = 0; t < kCount; ++t) {
        // maddubs wants one unsigned factor: use |w| and move the sign over to x. 2 * 127 * 127 fits 16 bits.
        const __m256i pairs = _mm256_maddubs_epi16(size, _mm256_sign_epi8(repeat4(x[t], g), w));
        acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
      }
    }
    for (int t = 0; t < kCount; ++t) out[t] = _mm256_cvtepi32_ps(acc[t]);
  }

  template <int kCount>
  static void q4_products(const std::uint8_t* tile, const std::int8_t* const* x, const std::int32_t* sums, F* out) {
    const __m256i low_half = _mm256_set1_epi8(15);
    // 8 products of at most 2 * 15 * 127 fit into 16 bits, so one widening step at the end is enough.
    __m256i acc[kCount];
    for (int t = 0; t < kCount; ++t) acc[t] = _mm256_setzero_si256();
    for (int g = 0; g < 4; ++g) {
      const __m256i both = load_tile(tile, g);
      const __m256i low = _mm256_and_si256(both, low_half);
      const __m256i high = _mm256_and_si256(_mm256_srli_epi16(both, 4), low_half);
      for (int t = 0; t < kCount; ++t) {
        acc[t] = _mm256_add_epi16(acc[t], _mm256_maddubs_epi16(low, repeat4(x[t], g)));
        acc[t] = _mm256_add_epi16(acc[t], _mm256_maddubs_epi16(high, repeat4(x[t], g + 4)));
      }
    }
    for (int t = 0; t < kCount; ++t) {
      const __m256i wide = _mm256_madd_epi16(acc[t], _mm256_set1_epi16(1));
      out[t] = _mm256_cvtepi32_ps(_mm256_sub_epi32(wide, _mm256_set1_epi32(8 * sums[t])));  // weights are stored as w + 8
    }
  }
};

bool supported() {
  unsigned a = 0, b = 0, c = 0, d = 0;
  if (!__get_cpuid(1, &a, &b, &c, &d) || !(c & bit_F16C) || !(c & bit_OSXSAVE)) return false;
  if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || !(b & bit_AVX2)) return false;
  // The operating system must also save the wide registers when it switches programs.
  unsigned low = 0, high = 0;
  __asm__ volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
  return (low & 6) == 6;
}

}  // namespace

const Kernels* avx2_kernels() {
  static constexpr Kernels kernels = KernelSet<Avx2Lanes>::table("avx2");
  return supported() ? &kernels : nullptr;
}

}  // namespace pllm

#else

namespace pllm {
const Kernels* avx2_kernels() { return nullptr; }
}  // namespace pllm

#endif
