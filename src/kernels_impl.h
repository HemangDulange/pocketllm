#pragma once
// The kernels, written once for any type V that offers 8-lane operations. Included by one .cpp file
// per instruction set. See PortableLanes in kernels_portable.cpp for what V must provide.
//
// Vector lengths are multiples of 8 (the model loader checks this), except for bf16 matrices.
#include <cstring>

#include "kernels.h"

namespace pllm {
namespace {

template <class V>
struct KernelSet {
  using F = typename V::F;

  static float dot(const float* a, const float* b, int n) {
    F acc = V::zero();
    for (int i = 0; i < n; i += 8) acc = V::add(acc, V::mul(V::load(a + i), V::load(b + i)));
    return V::sum(acc);
  }

  // e^x for x <= 88, with a relative error below 2e-7: x = n ln2 + r, then 2^n times a polynomial in r.
  static F exp(F x) {
    x = V::max(x, V::set1(-87.0f));
    const F n = V::round(V::mul(x, V::set1(1.44269504088896341f)));
    F r = V::sub(x, V::mul(n, V::set1(0.693145751953125f)));
    r = V::sub(r, V::mul(n, V::set1(1.42860682030941723e-6f)));
    constexpr float c[7] = {1.3888889e-3f, 8.3333333e-3f, 4.1666667e-2f, 1.6666667e-1f, 0.5f, 1.0f, 1.0f};
    F p = V::set1(1.9841270e-4f);
    for (int i = 0; i < 7; ++i) p = V::add(V::mul(p, r), V::set1(c[i]));
    return V::scale_by_power_of_two(p, n);
  }

  static void quantize(const float* x, int cols, std::int8_t* q, float* scale, std::int32_t* sum) {
    for (int c = 0; c < cols; c += kTileCols) {
      F largest = V::zero();
      for (int i = 0; i < kTileCols; i += 8) largest = V::max(largest, V::abs(V::load(x + c + i)));
      const float m = V::largest(largest);
      scale[c / kTileCols] = m / 127.0f;
      sum[c / kTileCols] = V::quantize_block(x + c, m > 0 ? 127.0f / m : 0.0f, q + c);
    }
  }

  // Multiplies one row of tiles with kCount vectors at once, so that each tile is read and unpacked
  // only once for all of them.
  template <bool kQ4, int kCount>
  static void multiply_tile_row(const std::uint8_t* tile, int cols, const QuantizedVector* x, float* out, int stride) {
    F acc[kCount];
    for (int t = 0; t < kCount; ++t) acc[t] = V::zero();
    for (int b = 0; b < cols / kTileCols; ++b, tile += kQ4 ? kQ4Tile : kQ8Tile) {
      const F weight_scale = V::load_f16(tile);
      const std::int8_t* q[kCount];
      for (int t = 0; t < kCount; ++t) q[t] = x[t].q + b * kTileCols;
      F product[kCount];
      if constexpr (kQ4) {
        std::int32_t sums[kCount];
        for (int t = 0; t < kCount; ++t) sums[t] = x[t].sum[b];
        V::template q4_products<kCount>(tile + 16, q, sums, product);
      } else {
        V::template q8_products<kCount>(tile + 16, q, product);
      }
      for (int t = 0; t < kCount; ++t) acc[t] = V::add(acc[t], V::mul(V::mul(product[t], weight_scale), V::set1(x[t].scale[b])));
    }
    for (int t = 0; t < kCount; ++t) V::store(out + t * stride, acc[t]);
  }

  template <bool kQ4>
  static void multiply_tiles(const std::uint8_t* tiles, int tile_rows, int cols, const QuantizedVector* x, int count, float* out, int stride) {
    for (int r = 0; r < tile_rows; ++r, tiles += static_cast<std::size_t>(cols / kTileCols) * (kQ4 ? kQ4Tile : kQ8Tile), out += kTileRows) {
      int t = 0;
      for (; t + 4 <= count; t += 4) multiply_tile_row<kQ4, 4>(tiles, cols, x + t, out + t * stride, stride);
      for (; t < count; ++t) multiply_tile_row<kQ4, 1>(tiles, cols, x + t, out + t * stride, stride);
    }
  }

  static void multiply_bf16(const std::uint8_t* rows, int row_count, int cols, const float* x, float* out) {
    for (int r = 0; r < row_count; ++r, rows += 2 * cols) {
      F acc = V::zero();
      for (int i = 0; i < cols; i += 8) acc = V::add(acc, V::mul(V::load_bf16(rows + 2 * i), V::load(x + i)));
      out[r] = V::sum(acc);
    }
  }

  static void rms_norm(const float* x, const float* weight, float eps, int n, float* out) {
    const float mean = dot(x, x, n) / static_cast<float>(n);
    const F scale = V::set1(1.0f / V::sqrt1(mean + eps));
    for (int i = 0; i < n; i += 8) V::store(out + i, V::mul(V::mul(V::load(x + i), scale), V::load(weight + i)));
  }

  static void add_scaled(float* x, float a, const float* y, int n) {
    for (int i = 0; i < n; i += 8) V::store(x + i, V::add(V::load(x + i), V::mul(V::set1(a), V::load(y + i))));
  }

  static void add_gram(float* h, int h_stride, const float* x, int x_stride, int count, int begin, int end, float sign) {
    constexpr int kColumns = 256;  // a strip of x this wide stays in the second-level cache
    for (int j0 = 0; j0 < end; j0 += kColumns)
      for (int i = begin > j0 ? begin : j0; i < end; ++i) {
        float* row = h + static_cast<std::ptrdiff_t>(i) * h_stride;
        const int stop = i < j0 + kColumns ? i + 1 : j0 + kColumns;
        for (int t = 0; t < count; t += 8) {
          const float* rows[8];
          F factor[8];
          for (int k = 0; k < 8; ++k) {
            rows[k] = x + static_cast<std::ptrdiff_t>(t + k) * x_stride;
            factor[k] = V::set1(sign * rows[k][i]);
          }
          for (int j = j0; j < stop; j += 8) {
            F acc = V::load(row + j);
            for (int k = 0; k < 8; ++k) acc = V::add(acc, V::mul(factor[k], V::load(rows[k] + j)));
            V::store(row + j, acc);
          }
        }
      }
  }

  static void add(float* x, const float* y, int n) {
    for (int i = 0; i < n; i += 8) V::store(x + i, V::add(V::load(x + i), V::load(y + i)));
  }

  static void silu_multiply(const float* gate, float* up, int n) {
    const F one = V::set1(1.0f);
    for (int i = 0; i < n; i += 8) {
      const F g = V::load(gate + i);
      // Clamping keeps e^-g finite; beyond 80 the sigmoid is 0 or 1 to within float precision.
      const F e = exp(V::sub(V::zero(), V::max(g, V::set1(-80.0f))));
      V::store(up + i, V::mul(V::load(up + i), V::div(g, V::add(one, e))));
    }
  }

  static void rotate(float* x, const float* cos, const float* sin, int half) {
    for (int i = 0; i < half; i += 8) {
      const F a = V::load(x + i), b = V::load(x + half + i), c = V::load(cos + i), s = V::load(sin + i);
      V::store(x + i, V::sub(V::mul(a, c), V::mul(b, s)));
      V::store(x + half + i, V::add(V::mul(a, s), V::mul(b, c)));
    }
  }

  static void to_half(const float* x, std::uint16_t* out, int n) {
    for (int i = 0; i < n; i += 8) V::store_f16(out + i, V::load(x + i));
  }

  // Positions are handled in groups of 4: their half-precision numbers are expanded once into a small
  // buffer and then used by all queries.
  static constexpr int kGroup = 4;
  static int expand(const std::uint16_t* rows, int first, int n, int d, float* buffer) {
    const int count = n - first < kGroup ? n - first : kGroup;
    const std::uint16_t* from = rows + static_cast<std::ptrdiff_t>(first) * d;
    for (int i = 0; i < count * d; i += 8) V::store(buffer + i, V::load_f16(from + i));
    return count;
  }

  static void attend(const AttentionJob& job) {
    const int n = job.positions, d = job.dim;
    const int padded = (n + 7) / 8 * 8;
    const float scale = 1.0f / V::sqrt1(static_cast<float>(d));
    alignas(32) float buffer[kGroup * kMaxHeadDim];
    // 1. Score every position against every query. Two partial sums keep the CPU busy while it
    // waits for earlier additions.
    for (int p = 0; p < n; p += kGroup) {
      const int count = expand(job.keys, p, n, d, buffer);
      for (int s = 0; s < job.queries; ++s) {
        const float* q = job.q + s * d;
        for (int g = 0; g < count; ++g) {
          const float* key = buffer + g * d;
          F a = V::zero(), b = V::zero();
          for (int i = 0; i < d; i += 16) {
            a = V::add(a, V::mul(V::load(key + i), V::load(q + i)));
            b = V::add(b, V::mul(V::load(key + i + 8), V::load(q + i + 8)));
          }
          job.scores[s * padded + p + g] = V::sum(V::add(a, b)) * scale;
        }
      }
    }
    // 2. Softmax, so that the scores of each query add up to 1.
    for (int s = 0; s < job.queries; ++s) {
      float* w = job.scores + s * padded;
      for (int p = n; p < padded; ++p) w[p] = w[0];
      F largest = V::load(w);
      for (int p = 8; p < padded; p += 8) largest = V::max(largest, V::load(w + p));
      const F top = V::set1(V::largest(largest));
      for (int p = 0; p < padded; p += 8) V::store(w + p, exp(V::sub(V::load(w + p), top)));
      for (int p = n; p < padded; ++p) w[p] = 0.0f;
      F total = V::zero();
      for (int p = 0; p < padded; p += 8) total = V::add(total, V::load(w + p));
      const F inverse = V::set1(1.0f / V::sum(total));
      for (int p = 0; p < padded; p += 8) V::store(w + p, V::mul(V::load(w + p), inverse));
    }
    // 3. Mix the values in these proportions.
    std::memset(job.out, 0, sizeof(float) * static_cast<std::size_t>(job.queries) * static_cast<std::size_t>(d));
    for (int p = 0; p < n; p += kGroup) {
      const int count = expand(job.values, p, n, d, buffer);
      for (int s = 0; s < job.queries; ++s) {
        F w[kGroup];
        for (int g = 0; g < count; ++g) w[g] = V::set1(job.scores[s * padded + p + g]);
        float* out = job.out + s * d;
        for (int i = 0; i < d; i += 8) {
          F acc = V::load(out + i);
          for (int g = 0; g < count; ++g) acc = V::add(acc, V::mul(w[g], V::load(buffer + g * d + i)));
          V::store(out + i, acc);
        }
      }
    }
  }

  static constexpr Kernels table(const char* name) {
    return {name,     quantize, multiply_tiles<true>, multiply_tiles<false>, multiply_bf16,
            rms_norm, add,      silu_multiply, rotate, to_half, attend, dot, add_scaled, add_gram};
  }
};

}  // namespace
}  // namespace pllm
