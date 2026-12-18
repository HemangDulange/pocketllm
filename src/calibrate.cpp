#include "calibrate.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "error.h"
#include "float16.h"

namespace pllm {
namespace {

// add_gram for all rows, split up between the threads.
void add_gram(const Kernels& k, ThreadPool& pool, float* h, int n, const float* x, int count, int rows, float sign) {
  constexpr int kRows = 64;
  pool.run((rows + kRows - 1) / kRows, [&](int task, int) { k.add_gram(h, n, x, n, count, task * kRows, std::min(rows, (task + 1) * kRows), sign); });
}

std::size_t z(int v) { return static_cast<std::size_t>(v); }
int round_up_8(int n) { return (n + 7) / 8 * 8; }

// Rounds one block for a given scale. `left[j]` is what the columns before the block have left
// behind in r_j. Returns the sum of squares of r_j over the block.
float round_block(const float* w, const float* left, const float m[kTileCols][kTileCols], float scale, int* q, float* error) {
  float cost = 0;
  for (int j = 0; j < kTileCols; ++j) {
    float r = left[j];
    for (int i = 0; i < j; ++i) r += error[i] * m[j][i];
    const float wanted = w[j] + r / m[j][j];  // this value would bring r_j to zero
    q[j] = std::clamp(static_cast<int>(std::lrint(wanted / scale)), -8, 7);
    error[j] = w[j] - scale * static_cast<float>(q[j]);
    r += error[j] * m[j][j];
    cost += r * r;
  }
  return cost;
}

}  // namespace

Calibrator::Calibrator(const ModelFile& model, std::span<const std::int32_t> tokens)
    : model_(model), pool_(ThreadPool::default_size()), engine_(model, EngineOptions{kWindow, kBatch, 1, ThreadPool::default_size()}) {
  const int hidden = model.config().hidden;
  const std::size_t count = tokens.size() / z(kWindow) * z(kWindow);
  if (count == 0) throw Error("the calibration text is too short");
  states_.resize(count * z(hidden));
  const Matrix& e = model.embedding();
  for (std::size_t t = 0; t < count; ++t) read_row(e.type, e.data, e.cols, tokens[t], &states_[t * z(hidden)]);
  for (Gram* g : {&attention_, &output_, &ffn_}) g->size = hidden;
  down_.size = model.config().intermediate;
  for (Gram* g : {&attention_, &output_, &ffn_, &down_}) g->h.resize(z(g->size) * z(g->size));
}

void Calibrator::next_layer() {
  ++layer_;
  const Kernels& k = best_kernels();
  for (Gram* g : {&attention_, &output_, &ffn_, &down_}) std::fill(g->h.begin(), g->h.end(), 0.0f);
  const LayerWeights& w = model_.layers()[z(layer_)];
  const Engine::Capture capture = [&](const Matrix& m, const float* x, int count) {
    Gram& g = &m == &w.q ? attention_ : &m == &w.o ? output_ : &m == &w.gate ? ffn_ : down_;
    add_gram(k, pool_, g.h.data(), g.size, x, count, g.size, 1.0f);
  };
  const std::size_t step = z(kBatch) * z(model_.config().hidden);
  for (std::size_t i = 0, position = 0; i < states_.size(); i += step, position = (position + z(kBatch)) % z(kWindow))
    engine_.run_layer(layer_, std::span(states_).subspan(i, step), static_cast<int>(position), capture);
  for (Gram* g : {&attention_, &output_, &ffn_, &down_}) factorize(k, pool_, g->h.data(), g->size);
  model_.drop_pages();
}

const float* Calibrator::factor(std::string_view matrix) const {
  if (matrix == "q") return attention_.h.data();
  if (matrix == "o") return output_.h.data();
  if (matrix == "gate" || matrix == "up") return ffn_.h.data();
  if (matrix == "down") return down_.h.data();
  throw Error("no calibration data for matrix " + std::string(matrix));
}

void factorize(const Kernels& k, ThreadPool& pool, float* h, int n) {
  auto row = [&](int i) { return h + z(i) * z(n); };
  // Inputs that (almost) never occur would allow absurdly large errors; this keeps them in check.
  double trace = 0;
  for (int i = 0; i < n; ++i) trace += row(i)[i];
  const float damping = static_cast<float>(0.02 * trace / n);
  for (int i = 0; i < n; ++i) row(i)[i] += damping;

  // Cholesky factorization from the last row to the first, 64 rows at a time.
  for (int end = n; end > 0;) {
    const int begin = std::max(0, end - 64);
    for (int j = end - 1; j >= begin; --j) {
      const float d = row(j)[j];
      if (!(d > 0.0f) || !std::isfinite(d)) throw Error("calibration failed: the recorded inputs are not usable");
      const float inverse = 1.0f / std::sqrt(d);
      for (int i = 0; i <= j; ++i) row(j)[i] *= inverse;
      for (int i = begin; i < j; ++i) k.add_scaled(row(i), -row(j)[i], row(j), round_up_8(i + 1));
    }
    add_gram(k, pool, h, n, row(begin), end - begin, begin, -1.0f);
    end = begin;
  }
}

void quantize_rows_calibrated(const Kernels& k, const std::uint16_t* bf16, int cols, const float* m, std::uint8_t* out) {
  std::memset(out, 0, matrix_bytes(WeightType::Q4, kTileRows, cols));
  thread_local std::vector<float> errors;
  errors.assign(z(kTileRows) * z(cols), 0.0f);
  for (int c0 = 0; c0 < cols; c0 += kTileCols, out += kQ4Tile) {
    float corner[kTileCols][kTileCols] = {};
    for (int j = 0; j < kTileCols; ++j) std::copy_n(m + z(c0 + j) * z(cols) + c0, j + 1, corner[j]);
    for (int r = 0; r < kTileRows; ++r) {
      float* error = &errors[z(r) * z(cols)];
      float w[kTileCols], left[kTileCols], adjusted[kTileCols];
      for (int j = 0; j < kTileCols; ++j) {
        w[j] = from_bf16(bf16[r * cols + c0 + j]);
        left[j] = c0 ? k.dot(error, m + z(c0 + j) * z(cols), c0) : 0.0f;
      }
      // The weights that would cancel everything so far, if they did not have to be rounded. The
      // scale must fit these rather than the original weights.
      for (int j = 0; j < kTileCols; ++j) {
        float sum = left[j];
        for (int i = 0; i < j; ++i) sum += (w[i] - adjusted[i]) * corner[j][i];
        adjusted[j] = w[j] + sum / corner[j][j];
      }
      const float start = fit_block(WeightType::Q4, adjusted).scale;
      Block best;
      float best_cost = INFINITY, best_error[kTileCols];
      for (int step = 0; step < 9 && start != 0; ++step) {
        Block b;
        float e[kTileCols];
        b.scale = from_f16(to_f16(start * (0.80f + 0.04f * static_cast<float>(step))));
        if (b.scale == 0) continue;
        const float cost = round_block(w, left, corner, b.scale, b.q, e);
        if (cost < best_cost) {
          best_cost = cost;
          best = b;
          std::copy_n(e, kTileCols, best_error);
        }
      }
      if (best.scale == 0) std::copy_n(w, kTileCols, best_error);
      std::copy_n(best_error, kTileCols, error + c0);
      store_block(WeightType::Q4, out, r, best);
    }
  }
}

}  // namespace pllm
