#pragma once
// Conversions between float32 and the two 16-bit float formats.
#include <bit>
#include <cstdint>

namespace pllm {

// bfloat16: the upper half of a float32.
inline float from_bf16(std::uint16_t b) { return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16); }

// IEEE half precision. Exact for every finite value; infinity and NaN never occur in our data.
inline float from_f16(std::uint16_t h) {
  // Moving the bits up leaves an exponent that is too small by 112, so multiply by 2^112.
  const float magnitude = std::bit_cast<float>(static_cast<std::uint32_t>(h & 0x7FFFu) << 13) * 0x1.0p112f;
  return std::bit_cast<float>(std::bit_cast<std::uint32_t>(magnitude) | static_cast<std::uint32_t>(h & 0x8000u) << 16);
}

// Rounds to nearest, ties to even, like the F16C instruction. Too large values become infinity.
inline std::uint16_t to_f16(float f) {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(f);
  const std::uint32_t sign = bits >> 16 & 0x8000u;
  const std::uint32_t abs = bits & 0x7FFFFFFFu;
  if (abs >= 0x477FF000u) return static_cast<std::uint16_t>(sign | (abs > 0x7F800000u ? 0x7E00u : 0x7C00u));
  if (abs < 0x38800000u) {
    // Below 2^-14 the result is subnormal: a plain multiple of 2^-24. Adding 0.5 makes the
    // floating-point unit do the rounding and leaves the result in the lowest bits.
    const float shifted = std::bit_cast<float>(abs) + 0.5f;
    return static_cast<std::uint16_t>(sign | (std::bit_cast<std::uint32_t>(shifted) - 0x3F000000u));
  }
  const std::uint32_t rebased = abs - 0x38000000u;
  const std::uint32_t odd = rebased >> 13 & 1u;
  return static_cast<std::uint16_t>(sign | (rebased + 0x0FFFu + odd) >> 13);
}

}  // namespace pllm
