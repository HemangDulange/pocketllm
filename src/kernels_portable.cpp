// Kernels in plain C++. They define the results that all other versions must reproduce.
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string_view>

#include "float16.h"
#include "kernels_impl.h"

namespace pllm {
namespace {

struct PortableLanes {
  struct F {
    float v[8];
  };
  template <class Op>
  static F make(Op op) {
    F r;
    for (int i = 0; i < 8; ++i) r.v[i] = op(i);
    return r;
  }

  static F zero() { return F{}; }
  static F set1(float x) { return make([&](int) { return x; }); }
  static F load(const float* p) { return make([&](int i) { return p[i]; }); }
  static void store(float* p, const F& a) { std::copy_n(a.v, 8, p); }
  static F add(const F& a, const F& b) { return make([&](int i) { return a.v[i] + b.v[i]; }); }
  static F sub(const F& a, const F& b) { return make([&](int i) { return a.v[i] - b.v[i]; }); }
  static F mul(const F& a, const F& b) { return make([&](int i) { return a.v[i] * b.v[i]; }); }
  static F div(const F& a, const F& b) { return make([&](int i) { return a.v[i] / b.v[i]; }); }
  static F max(const F& a, const F& b) { return make([&](int i) { return a.v[i] > b.v[i] ? a.v[i] : b.v[i]; }); }
  static F abs(const F& a) { return make([&](int i) { return std::abs(a.v[i]); }); }
  static F round(const F& a) { return make([&](int i) { return std::nearbyint(a.v[i]); }); }  // ties to even
  static float sqrt1(float x) { return std::sqrt(x); }

  // The order of these additions is part of the definition.
  static float sum(const F& a) {
    const float* v = a.v;
    return ((v[0] + v[4]) + (v[2] + v[6])) + ((v[1] + v[5]) + (v[3] + v[7]));
  }
  static float largest(const F& a) { return *std::max_element(a.v, a.v + 8); }

  // a * 2^n for whole numbers n between -126 and 127.
  static F scale_by_power_of_two(const F& a, const F& n) {
    return make([&](int i) { return a.v[i] * std::bit_cast<float>(static_cast<std::uint32_t>(static_cast<int>(n.v[i]) + 127) << 23); });
  }

  static std::uint16_t half(const void* p, int i) {
    std::uint16_t h;
    std::memcpy(&h, static_cast<const char*>(p) + 2 * i, 2);
    return h;
  }
  static F load_f16(const void* p) { return make([&](int i) { return from_f16(half(p, i)); }); }
  static F load_bf16(const void* p) { return make([&](int i) { return from_bf16(half(p, i)); }); }
  static void store_f16(std::uint16_t* p, const F& a) {
    for (int i = 0; i < 8; ++i) p[i] = to_f16(a.v[i]);
  }

  // Rounds 32 floats times `inverse` to integers and returns their sum.
  static std::int32_t quantize_block(const float* x, float inverse, std::int8_t* q) {
    std::int32_t sum = 0;
    for (int i = 0; i < kTileCols; ++i) {
      q[i] = static_cast<std::int8_t>(std::nearbyint(x[i] * inverse));
      sum += q[i];
    }
    return sum;
  }

  // Exact integer products of the 8 rows of a tile with 32 entries of each of kCount vectors.
  template <int kCount>
  static void q8_products(const std::uint8_t* tile, const std::int8_t* const* x, F* out) {
    for (int t = 0; t < kCount; ++t) {
      std::int32_t acc[8] = {};
      for (int g = 0; g < 8; ++g)
        for (int r = 0; r < 8; ++r)
          for (int k = 0; k < 4; ++k) acc[r] += static_cast<std::int8_t>(tile[32 * g + 4 * r + k]) * x[t][4 * g + k];
      out[t] = make([&](int i) { return static_cast<float>(acc[i]); });
    }
  }
  // `sums` holds the sum of the 32 entries of each vector, to make up for storing w + 8 instead of w.
  template <int kCount>
  static void q4_products(const std::uint8_t* tile, const std::int8_t* const* x, const std::int32_t* sums, F* out) {
    for (int t = 0; t < kCount; ++t) {
      std::int32_t acc[8] = {};
      for (int g = 0; g < 4; ++g)
        for (int r = 0; r < 8; ++r)
          for (int k = 0; k < 4; ++k) {
            const int both = tile[32 * g + 4 * r + k];
            acc[r] += (both & 15) * x[t][4 * g + k] + (both >> 4) * x[t][16 + 4 * g + k];
          }
      out[t] = make([&](int i) { return static_cast<float>(acc[i] - 8 * sums[t]); });
    }
  }
};

}  // namespace

const Kernels& portable_kernels() {
  static constexpr Kernels kernels = KernelSet<PortableLanes>::table("portable");
  return kernels;
}

const Kernels& best_kernels() {
  const char* wanted = std::getenv("POCKETLLM_KERNELS");
  if (wanted && std::string_view(wanted) == "portable") return portable_kernels();
  if (const Kernels* k = avx2_kernels()) return *k;
  if (const Kernels* k = wasm_kernels()) return *k;
  return portable_kernels();
}

}  // namespace pllm
