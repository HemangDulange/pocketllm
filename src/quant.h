#pragma once
// Weight formats.
//
// A quantized matrix is cut into tiles of 8 rows x 32 columns. Each tile starts with one
// half-precision scale per row, followed by the 256 weights as small integers:
//
//   q8 tile, 272 bytes: 8 scales, then for each group of 4 columns: row 0 (4 bytes), row 1, ... row 7
//   q4 tile, 144 bytes: 8 scales, then 128 bytes in the same order, where the low half of a byte
//                       belongs to columns 0-15 and the high half to columns 16-31 (stored as w + 8)
//
// Handling 8 rows together lets one AVX2 register hold 4 columns of all 8 rows, so a product
// with a vector needs no sums across a register.
#include <cstddef>
#include <cstdint>
#include <span>

namespace pllm {

enum class WeightType : std::uint32_t { F32 = 0, BF16 = 1, Q8 = 2, Q4 = 3 };

inline constexpr int kTileRows = 8;
inline constexpr int kTileCols = 32;
inline constexpr std::size_t kQ8Tile = 16 + 256;
inline constexpr std::size_t kQ4Tile = 16 + 128;

const char* type_name(WeightType t);

// Size in bytes of a rows x cols matrix. Quantized types need rows % 8 == 0 and cols % 32 == 0.
std::size_t matrix_bytes(WeightType type, int rows, int cols);

// 32 neighbouring weights of one row.
struct Block {
  float scale = 0;  // exactly representable in half precision
  int q[kTileCols] = {};
};
// Finds a scale and integers with a small squared error.
Block fit_block(WeightType type, const float* w);
// Writes a block to a tile. The tile must start out as zeros.
void store_block(WeightType type, std::uint8_t* tile, int row, const Block& b);

// Converts 8 rows of bfloat16 weights (row by row) to one row of tiles.
void quantize_rows(WeightType type, const std::uint16_t* bf16, int cols, std::uint8_t* out);

// Expands one row of a matrix of any type to floats. Used for token embeddings.
void read_row(WeightType type, const std::uint8_t* matrix, int cols, int row, float* out);

}  // namespace pllm
