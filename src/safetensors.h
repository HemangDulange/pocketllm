#pragma once
// Reader for the safetensors format: u64 header length, JSON header, raw little-endian tensors.
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "mapped_file.h"

namespace pllm {

struct TensorInfo {
  std::string name;
  std::string dtype;                 // "BF16", "F32", ...
  std::vector<std::uint64_t> shape;
  std::uint64_t offset = 0;          // from the start of the file
  std::uint64_t size = 0;            // bytes
};

class SafeTensors {
 public:
  // Checks every length, shape and offset before returning; throws Error if anything is wrong.
  explicit SafeTensors(const std::string& path);

  const std::vector<TensorInfo>& tensors() const { return tensors_; }
  const TensorInfo& info(std::string_view name) const;
  std::span<const std::uint8_t> bytes(const TensorInfo& t) const { return file_.bytes().subspan(t.offset, t.size); }
  const MappedFile& file() const { return file_; }

 private:
  MappedFile file_;
  std::vector<TensorInfo> tensors_;  // ordered by offset
};

}  // namespace pllm
