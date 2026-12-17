#include "quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "error.h"
#include "float16.h"

namespace pllm {
namespace {

// Position of weight (row, col) inside the integers of a tile.
constexpr int q8_index(int row, int col) { return col / 4 * 32 + row * 4 + col % 4; }
constexpr int q4_index(int row, int col) { return q8_index(row, col % 16); }

Block fit_q8(const float* w) {
  float largest = 0;
  for (int i = 0; i < kTileCols; ++i) largest = std::max(largest, std::abs(w[i]));
  Block f;
  f.scale = from_f16(to_f16(largest / 127.0f));
  if (f.scale == 0) return f;
  for (int i = 0; i < kTileCols; ++i) f.q[i] = std::clamp(static_cast<int>(std::lrint(w[i] / f.scale)), -127, 127);
  return f;
}

// Finds integers q in [-8, 7] and a scale that keep the squared error of scale * q small. For fixed
// integers the best scale has a closed form, so it is enough to try several ways of rounding.
Block fit_q4(const float* w) {
  float peak = 0;
  for (int i = 0; i < kTileCols; ++i)
    if (std::abs(w[i]) > std::abs(peak)) peak = w[i];
  Block best;
  if (peak == 0) return best;
  double best_gain = -1;
  for (int step = -8; step <= 12; ++step) {
    // The value with the largest size is mapped near -8, the integer with the largest size.
    const float inverse = -(8.0f + 0.15f * static_cast<float>(-step)) / peak;
    Block f;
    double wq = 0, qq = 0;
    for (int i = 0; i < kTileCols; ++i) {
      f.q[i] = std::clamp(static_cast<int>(std::lrint(w[i] * inverse)), -8, 7);
      wq += static_cast<double>(w[i]) * f.q[i];
      qq += static_cast<double>(f.q[i]) * f.q[i];
    }
    if (qq > 0 && wq * wq / qq > best_gain) {
      best_gain = wq * wq / qq;
      f.scale = static_cast<float>(wq / qq);
      best = f;
    }
  }
  best.scale = from_f16(to_f16(best.scale));
  if (best.scale != 0)
    for (int i = 0; i < kTileCols; ++i) best.q[i] = std::clamp(static_cast<int>(std::lrint(w[i] / best.scale)), -8, 7);
  return best;
}

}  // namespace

const char* type_name(WeightType t) {
  switch (t) {
    case WeightType::F32: return "f32";
    case WeightType::BF16: return "bf16";
    case WeightType::Q8: return "q8";
    case WeightType::Q4: return "q4";
  }
  throw Error("unknown weight type " + std::to_string(static_cast<std::uint32_t>(t)));
}

std::size_t matrix_bytes(WeightType type, int rows, int cols) {
  const std::size_t count = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  if (type == WeightType::F32) return count * 4;
  if (type == WeightType::BF16) return count * 2;
  if (rows % kTileRows != 0 || cols % kTileCols != 0) throw Error("matrix size does not fit the quantization tiles");
  return count / (kTileRows * kTileCols) * (type == WeightType::Q8 ? kQ8Tile : kQ4Tile);
}

Block fit_block(WeightType type, const float* w) { return type == WeightType::Q8 ? fit_q8(w) : fit_q4(w); }

void store_block(WeightType type, std::uint8_t* tile, int row, const Block& b) {
  const std::uint16_t scale = to_f16(b.scale);
  std::memcpy(tile + 2 * row, &scale, 2);
  std::uint8_t* data = tile + 16;
  for (int i = 0; i < kTileCols; ++i) {
    if (type == WeightType::Q8) data[q8_index(row, i)] = static_cast<std::uint8_t>(static_cast<std::int8_t>(b.q[i]));
    else data[q4_index(row, i)] = static_cast<std::uint8_t>(data[q4_index(row, i)] | (b.q[i] + 8) << (i < 16 ? 0 : 4));
  }
}

void quantize_rows(WeightType type, const std::uint16_t* bf16, int cols, std::uint8_t* out) {
  const std::size_t tile_size = matrix_bytes(type, kTileRows, kTileCols);
  std::memset(out, 0, matrix_bytes(type, kTileRows, cols));
  for (int c0 = 0; c0 < cols; c0 += kTileCols, out += tile_size)
    for (int r = 0; r < kTileRows; ++r) {
      float w[kTileCols];
      for (int i = 0; i < kTileCols; ++i) w[i] = from_bf16(bf16[r * cols + c0 + i]);
      store_block(type, out, r, fit_block(type, w));
    }
}

void read_row(WeightType type, const std::uint8_t* matrix, int cols, int row, float* out) {
  if (type == WeightType::F32 || type == WeightType::BF16) {
    const std::size_t size = type == WeightType::F32 ? 4 : 2;
    const std::uint8_t* p = matrix + static_cast<std::size_t>(row) * static_cast<std::size_t>(cols) * size;
    for (int i = 0; i < cols; ++i, p += size) {
      if (size == 4) {
        std::memcpy(&out[i], p, 4);
      } else {
        std::uint16_t b = 0;
        std::memcpy(&b, p, 2);
        out[i] = from_bf16(b);
      }
    }
    return;
  }
  const bool q8 = type == WeightType::Q8;
  const std::size_t tile_size = q8 ? kQ8Tile : kQ4Tile;
  const int r = row % kTileRows;
  const std::uint8_t* tile = matrix + static_cast<std::size_t>(row / kTileRows) * static_cast<std::size_t>(cols / kTileCols) * tile_size;
  for (int c0 = 0; c0 < cols; c0 += kTileCols, tile += tile_size) {
    std::uint16_t h = 0;
    std::memcpy(&h, tile + 2 * r, 2);
    const float scale = from_f16(h);
    for (int i = 0; i < kTileCols; ++i) {
      const int q = q8 ? static_cast<std::int8_t>(tile[16 + q8_index(r, i)]) : (tile[16 + q4_index(r, i)] >> (i < 16 ? 0 : 4) & 15) - 8;
      out[c0 + i] = scale * static_cast<float>(q);
    }
  }
}

}  // namespace pllm
