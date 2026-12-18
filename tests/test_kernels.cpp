// Quantized formats, 16-bit floats, and the kernels: correct, and the same bits on every CPU.
#include <cmath>

#include "calibrate.h"
#include "float16.h"
#include "kernels.h"
#include "test.h"

using namespace pllm;

static std::mt19937 rng(11);
static float noise(float size) { return size * (static_cast<float>(rng() % 200001) / 100000.0f - 1.0f); }
static std::vector<float> random_vector(int n, float size = 1.0f) {
  std::vector<float> v(static_cast<std::size_t>(n));
  for (float& x : v) x = noise(size);
  return v;
}

static void half_precision() {
  for (std::uint32_t h = 0; h < 65536; ++h) {
    const auto half = static_cast<std::uint16_t>(h);
    if ((h & 0x7C00) == 0x7C00) continue;  // infinity and NaN
    const float f = from_f16(half);
    const int exponent = h >> 10 & 31;
    const double expected = (h & 0x8000 ? -1.0 : 1.0) * (exponent ? std::ldexp(1024 + (h & 1023), exponent - 25) : std::ldexp(h & 1023, -24));
    CHECK(f == static_cast<float>(expected));
    CHECK(to_f16(f) == half);
    // Halfway to the next value rounds to the even one, anything beyond rounds up.
    if ((h & 0x7FFF) < 0x7BFF) {
      const float next = from_f16(static_cast<std::uint16_t>(h + 1));
      const float middle = f + (next - f) / 2;
      CHECK(to_f16(middle) == (h % 2 ? h + 1 : h));
      CHECK(to_f16(std::nextafter(middle, next)) == h + 1);
      CHECK(to_f16(std::nextafter(middle, f)) == h);
    }
  }
  CHECK(to_f16(1e6f) == 0x7C00 && to_f16(-1e6f) == 0xFC00 && to_f16(65519.0f) == 0x7BFF && to_f16(65520.0f) == 0x7C00);
}

static std::vector<std::uint16_t> random_matrix(int rows, int cols) {
  std::vector<std::uint16_t> m(static_cast<std::size_t>(rows * cols));
  for (std::uint16_t& b : m) b = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(noise(0.1f) + noise(0.1f) + noise(0.1f)) >> 16);
  return m;
}

static std::vector<std::uint8_t> pack(WeightType type, const std::vector<std::uint16_t>& m, int rows, int cols) {
  std::vector<std::uint8_t> out(matrix_bytes(type, rows, cols));
  if (type == WeightType::BF16) {
    std::memcpy(out.data(), m.data(), out.size());
    return out;
  }
  for (int r = 0; r < rows; r += 8) quantize_rows(type, &m[static_cast<std::size_t>(r * cols)], cols, &out[matrix_bytes(type, r, cols)]);
  return out;
}

static std::vector<float> unpack(WeightType type, const std::vector<std::uint8_t>& packed, int rows, int cols) {
  std::vector<float> out(static_cast<std::size_t>(rows * cols));
  for (int r = 0; r < rows; ++r) read_row(type, packed.data(), cols, r, &out[static_cast<std::size_t>(r * cols)]);
  return out;
}

static void formats() {
  const int rows = 16, cols = 96;
  auto m = random_matrix(rows, cols);
  for (int i = 0; i < 32; ++i) m[static_cast<std::size_t>(i)] = 0;  // a block of zeros must survive
  // The largest of 32 normal values is about 2.2 sigma, so a step is 2.2 sigma / 127 at 8 bits and the
  // rounding error step / sqrt(12) = 0.5%. At 4 bits the same estimate gives 8%.
  for (const auto& [type, limit] : {std::pair{WeightType::BF16, 0.0}, {WeightType::Q8, 0.006}, {WeightType::Q4, 0.085}}) {
    const auto back = unpack(type, pack(type, m, rows, cols), rows, cols);
    double error = 0, size = 0;
    for (std::size_t i = 0; i < m.size(); ++i) {
      const double w = from_bf16(m[i]);
      error += (back[i] - w) * (back[i] - w);
      size += w * w;
      if (i < 32) CHECK(back[i] == 0);
    }
    CHECK_MSG(std::sqrt(error / size) <= limit, std::string(type_name(type)) + " relative error " + std::to_string(std::sqrt(error / size)));
  }
  CHECK(test::throws([] { matrix_bytes(WeightType::Q4, 7, 32); }));
  CHECK(test::throws([] { matrix_bytes(WeightType::Q8, 8, 33); }));
}

// Runs every kernel and returns all results, so that two versions can be compared.
static std::vector<float> run_all(const Kernels& k, unsigned seed) {
  rng.seed(seed);
  std::vector<float> all;
  auto keep = [&](const auto& v) {
    for (const auto x : v) all.push_back(static_cast<float>(x));
  };
  const int rows = 24, cols = 32 * static_cast<int>(1 + rng() % 5);
  const auto m = random_matrix(rows, cols);
  auto x = random_vector(cols, 3.0f);
  x[3] = 40.0f;                                             // one large value squeezes its block
  if (cols > 32) std::fill(x.end() - 32, x.end(), 0.0f);    // a block of zeros has no scale
  std::vector<std::int8_t> q(static_cast<std::size_t>(cols));
  std::vector<float> scale(static_cast<std::size_t>(cols / 32));
  std::vector<std::int32_t> sum(static_cast<std::size_t>(cols / 32));
  k.quantize(x.data(), cols, q.data(), scale.data(), sum.data());
  keep(q), keep(scale), keep(sum);
  for (const WeightType type : {WeightType::Q4, WeightType::Q8, WeightType::BF16}) {
    const auto packed = pack(type, m, rows, cols);
    std::vector<float> out(static_cast<std::size_t>(rows));
    if (type == WeightType::BF16) {
      k.multiply_bf16(packed.data(), rows, cols, x.data(), out.data());
    } else {
      // Five equal vectors go through the loop for four and the loop for one.
      const std::vector<QuantizedVector> vectors(5, {q.data(), scale.data(), sum.data()});
      std::vector<float> five(static_cast<std::size_t>(5 * rows));
      (type == WeightType::Q4 ? k.multiply_q4 : k.multiply_q8)(packed.data(), rows / 8, cols, vectors.data(), 5, five.data(), rows);
      for (std::ptrdiff_t t = 0; t < 5; ++t) CHECK(std::equal(five.begin(), five.begin() + rows, five.begin() + t * rows));
      std::copy_n(five.begin(), rows, out.begin());
    }
    keep(out);
    // Compare with the plain definition.
    const auto w = unpack(type, packed, rows, cols);
    for (int r = 0; r < rows; ++r) {
      double expected = 0, size = 0;
      for (int c = 0; c < cols; ++c) {
        const std::size_t i = static_cast<std::size_t>(r * cols + c);
        const double v = type == WeightType::BF16 ? x[static_cast<std::size_t>(c)] : static_cast<double>(scale[static_cast<std::size_t>(c / 32)]) * q[static_cast<std::size_t>(c)];
        expected += w[i] * v;
        size += std::abs(w[i] * v);
      }
      CHECK(std::abs(out[static_cast<std::size_t>(r)] - expected) <= 1e-5 * size + 1e-7);
    }
  }

  const auto weight = random_vector(64), y = random_vector(64, 5.0f);
  std::vector<float> out(64);
  k.rms_norm(y.data(), weight.data(), 1e-5f, 64, out.data());
  keep(out);
  double mean = 0;
  for (const float v : y) mean += static_cast<double>(v) * v / 64;
  for (std::size_t i = 0; i < 64; ++i) CHECK(std::abs(out[i] - y[i] * weight[i] / std::sqrt(mean + 1e-5)) < 1e-5);

  auto gate = random_vector(64, seed % 2 ? 4.0f : 150.0f), up = random_vector(64);
  const auto up_before = up;
  k.silu_multiply(gate.data(), up.data(), 64);
  keep(up);
  for (std::size_t i = 0; i < 64; ++i) {
    const double expected = up_before[i] * static_cast<double>(gate[i]) / (1 + std::exp(-static_cast<double>(gate[i])));
    CHECK(std::abs(up[i] - expected) <= 4e-7 * std::abs(expected) + 1e-30);
  }

  auto pair = random_vector(64);
  const auto cos = random_vector(32), sin = random_vector(32);
  const auto before = pair;
  k.rotate(pair.data(), cos.data(), sin.data(), 32);
  keep(pair);
  for (std::size_t i = 0; i < 32; ++i) CHECK(std::abs(pair[i] - (before[i] * cos[i] - before[i + 32] * sin[i])) < 1e-6f);
  k.add(pair.data(), y.data(), 64);
  k.add_scaled(pair.data(), 0.3f, y.data(), 64);
  keep(pair);
  all.push_back(k.dot(pair.data(), y.data(), 64));

  const int positions = static_cast<int>(1 + rng() % 40), queries = 3, d = 32;
  const auto history = random_vector(2 * positions * d, 2.0f);
  std::vector<std::uint16_t> half(history.size());
  k.to_half(history.data(), half.data(), static_cast<int>(history.size()));
  keep(half);
  for (std::size_t i = 0; i < half.size(); ++i) CHECK(half[i] == to_f16(history[i]));
  const auto query = random_vector(queries * d, 3.0f);
  const int padded = (positions + 7) / 8 * 8;
  std::vector<float> mixed(static_cast<std::size_t>(queries * d)), scores(static_cast<std::size_t>(queries * padded));
  const std::uint16_t* values = half.data() + positions * d;
  k.attend({half.data(), values, positions, d, queries, query.data(), mixed.data(), scores.data()});
  keep(mixed), keep(scores);
  for (int s = 0; s < queries; ++s) {
    std::vector<double> e(static_cast<std::size_t>(positions));
    double total = 0;
    for (int p = 0; p < positions; ++p) {
      double dot = 0;
      for (int i = 0; i < d; ++i) dot += static_cast<double>(from_f16(half[static_cast<std::size_t>(p * d + i)])) * query[static_cast<std::size_t>(s * d + i)];
      total += e[static_cast<std::size_t>(p)] = std::exp(dot / std::sqrt(d));
    }
    for (int i = 0; i < d; ++i) {
      double expected = 0;
      for (int p = 0; p < positions; ++p) expected += e[static_cast<std::size_t>(p)] / total * from_f16(values[p * d + i]);
      CHECK(std::abs(mixed[static_cast<std::size_t>(s * d + i)] - expected) < 2e-5);
    }
  }

  const int n = 40, count = 16;
  const auto samples = random_vector(n * count);
  std::vector<float> gram(static_cast<std::size_t>(n * n));
  k.add_gram(gram.data(), n, samples.data(), n, count, 0, n, 1.0f);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j <= i; ++j) {
      double expected = 0;
      for (int t = 0; t < count; ++t) expected += static_cast<double>(samples[static_cast<std::size_t>(t * n + i)]) * samples[static_cast<std::size_t>(t * n + j)];
      CHECK(std::abs(gram[static_cast<std::size_t>(i * n + j)] - expected) < 1e-5);
      all.push_back(gram[static_cast<std::size_t>(i * n + j)]);
    }
  return all;
}

static void calibration() {
  // Inputs whose entries are strongly correlated, as in a real model.
  const Kernels& k = best_kernels();
  const int n = 128, count = 512, rows = 16;
  const auto base = random_vector(count * 24), mix = random_vector(24 * n);
  std::vector<float> x(static_cast<std::size_t>(count * n));
  for (int t = 0; t < count; ++t)
    for (int i = 0; i < n; ++i) {
      float v = noise(0.2f);
      for (int h = 0; h < 24; ++h) v += base[static_cast<std::size_t>(t * 24 + h)] * mix[static_cast<std::size_t>(h * n + i)];
      x[static_cast<std::size_t>(t * n + i)] = v;
    }
  std::vector<float> h(static_cast<std::size_t>(n * n));
  k.add_gram(h.data(), n, x.data(), n, count, 0, n, 1.0f);
  const auto original = h;
  double trace = 0;
  for (int i = 0; i < n; ++i) trace += h[static_cast<std::size_t>(i * n + i)];
  ThreadPool pool(std::min(2, ThreadPool::default_size()));
  factorize(k, pool, h.data(), n);
  for (int i = 0; i < n; i += 7)
    for (int j = 0; j <= i; j += 3) {
      double sum = 0;
      for (int r = i; r < n; ++r) sum += static_cast<double>(h[static_cast<std::size_t>(r * n + i)]) * h[static_cast<std::size_t>(r * n + j)];
      const double expected = original[static_cast<std::size_t>(i * n + j)] + (i == j ? 0.02 * trace / n : 0.0);
      CHECK(std::abs(sum - expected) < 1e-4 * trace / n);
    }

  const auto m = random_matrix(rows, n);
  auto output_error = [&](const std::vector<std::uint8_t>& packed) {
    const auto w = unpack(WeightType::Q4, packed, rows, n);
    double total = 0;
    for (int t = 0; t < count; ++t)
      for (int r = 0; r < rows; ++r) {
        double e = 0;
        for (int i = 0; i < n; ++i) e += (w[static_cast<std::size_t>(r * n + i)] - from_bf16(m[static_cast<std::size_t>(r * n + i)])) * x[static_cast<std::size_t>(t * n + i)];
        total += e * e;
      }
    return total;
  };
  std::vector<std::uint8_t> careful(matrix_bytes(WeightType::Q4, rows, n));
  for (int r = 0; r < rows; r += 8) quantize_rows_calibrated(k, &m[static_cast<std::size_t>(r * n)], n, h.data(), &careful[matrix_bytes(WeightType::Q4, r, n)]);
  const double before = output_error(pack(WeightType::Q4, m, rows, n)), after = output_error(careful);
  std::printf("output error with calibration: %.1f%% of plain rounding\n", 100 * after / before);
  CHECK(after < 0.5 * before);

  std::vector<float> broken(64 * 64, NAN);
  CHECK(test::throws([&] { factorize(k, pool, broken.data(), 64); }, "calibration failed"));
}

static void body() {
  half_precision();
  formats();
  calibration();
  for (unsigned seed = 0; seed < 200; ++seed) {
    const auto portable = run_all(portable_kernels(), seed);
    for (const Kernels* k : {avx2_kernels(), wasm_kernels()}) {
      if (!k) continue;
      const auto fast = run_all(*k, seed);
      CHECK_MSG(portable.size() == fast.size() && std::memcmp(portable.data(), fast.data(), portable.size() * 4) == 0, "seed " + std::to_string(seed));
    }
  }
  std::printf("compared: portable and %s\n", best_kernels().name);
}
TEST_MAIN(body)
