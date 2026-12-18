#pragma once
// Better 4-bit weights by looking at real data (the idea behind GPTQ).
//
// Rounding every weight to the nearest step treats all errors as equally bad. But what counts is the
// error of the output, W x, and the entries of x are correlated: an error in one weight can be
// cancelled by rounding a later weight the other way. So we run a text through the model, record the
// products of the inputs, H = sum of x x^T, and choose the integers column by column such that
// (W - Q) H (W - Q)^T stays small.
//
// With H = M^T M (M lower triangular) that error is the sum of squares of r_j = sum_{i <= j} e_i M[j][i],
// where e = w - q is the error of one row. Going through j = 0, 1, 2, ... each weight can cancel what
// the earlier ones left behind in r_j.
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "engine.h"

namespace pllm {

class Calibrator {
 public:
  // `model` is an 8-bit version of the model, close enough to the original to produce the inputs.
  Calibrator(const ModelFile& model, std::span<const std::int32_t> tokens);

  // Moves the whole text through the next layer and prepares the factors of its matrices.
  void next_layer();
  // M for the inputs of matrix "q", "o", "gate", "up" or "down" of the current layer.
  const float* factor(std::string_view matrix) const;

 private:
  static constexpr int kWindow = 512, kBatch = 64;
  struct Gram {
    int size = 0;
    std::vector<float> h;
  };
  const ModelFile& model_;
  ThreadPool pool_;
  Engine engine_;
  std::vector<float> states_;  // [token][hidden]
  Gram attention_, output_, ffn_, down_;
  int layer_ = -1;
};

// Replaces the lower triangle of h (n x n, row by row) with M such that M^T M = h, after adding a
// little to the diagonal. Throws Error if h is not a valid matrix of products.
void factorize(const Kernels& k, ThreadPool& pool, float* h, int n);

// Converts 8 rows of bfloat16 weights to q4 tiles, using the factor M of their inputs.
void quantize_rows_calibrated(const Kernels& k, const std::uint16_t* bf16, int cols, const float* m, std::uint8_t* out);

}  // namespace pllm
