#pragma once
// The inner loops of the engine. Every instruction set has its own version of this table.
//
// All versions return exactly the same bits. They share one implementation (kernels_impl.h) that
// is written for 8 floats at a time, and use no fused multiply-add, so only speed differs.
#include <cstdint>

#include "quant.h"

namespace pllm {

// One vector, quantized for a product with a q8 or q4 matrix: for each 32 values the largest one
// is mapped to +-127.
struct QuantizedVector {
  const std::int8_t* q;      // [cols]
  const float* scale;        // [cols / 32]
  const std::int32_t* sum;   // [cols / 32] sum of the integers of each block
};

// The shared key/value history of one group of query heads.
inline constexpr int kMaxHeadDim = 256;

struct AttentionJob {
  const std::uint16_t* keys;    // half precision, [positions][dim]
  const std::uint16_t* values;  // half precision, [positions][dim]
  int positions;
  int dim;                      // multiple of 16, at most kMaxHeadDim
  int queries;                  // number of query heads that share this history
  const float* q;               // [queries][dim]
  float* out;                   // [queries][dim]
  float* scores;                // working memory and result, [queries][positions rounded up to 8]:
                                // how much each query attends to each position, adding up to 1
};

struct Kernels {
  const char* name;

  void (*quantize)(const float* x, int cols, std::int8_t* q, float* scale, std::int32_t* sum);
  // Multiplies some rows of tiles with `count` vectors. The result for vector t goes to
  // out[t * stride .. t * stride + 8 * tile_rows).
  void (*multiply_q4)(const std::uint8_t* tiles, int tile_rows, int cols, const QuantizedVector* x, int count, float* out, int stride);
  void (*multiply_q8)(const std::uint8_t* tiles, int tile_rows, int cols, const QuantizedVector* x, int count, float* out, int stride);
  void (*multiply_bf16)(const std::uint8_t* rows, int row_count, int cols, const float* x, float* out);

  void (*rms_norm)(const float* x, const float* weight, float eps, int n, float* out);
  void (*add)(float* x, const float* y, int n);                // x += y
  void (*silu_multiply)(const float* gate, float* up, int n);  // up *= gate * sigmoid(gate)
  void (*rotate)(float* x, const float* cos, const float* sin, int half);
  void (*to_half)(const float* x, std::uint16_t* out, int n);
  void (*attend)(const AttentionJob& job);

  // Used by the converter.
  float (*dot)(const float* a, const float* b, int n);
  void (*add_scaled)(float* x, float a, const float* y, int n);  // x += a * y
  // Adds sign * transpose(x) * x to the rows [begin, end) of h, where x has `count` rows (a multiple
  // of 8). Only the lower triangle of h is meaningful afterwards.
  void (*add_gram)(float* h, int h_stride, const float* x, int x_stride, int count, int begin, int end, float sign);
};

const Kernels& portable_kernels();
const Kernels* avx2_kernels();  // nullptr if this CPU does not support them
const Kernels* wasm_kernels();  // nullptr outside of WebAssembly
// The fastest version for this CPU. The environment variable POCKETLLM_KERNELS=portable overrides it.
const Kernels& best_kernels();

}  // namespace pllm
