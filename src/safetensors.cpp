#include "safetensors.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>

#include "error.h"
#include "json.h"

static_assert(std::endian::native == std::endian::little, "PocketLLM supports little-endian machines only");

namespace pllm {
namespace {

constexpr std::uint64_t kMaxHeader = 100'000'000;  // the limit in the safetensors specification

std::uint64_t dtype_size(const std::string& d) {
  if (d == "BOOL" || d == "U8" || d == "I8") return 1;
  if (d == "BF16" || d == "F16" || d == "I16" || d == "U16") return 2;
  if (d == "F32" || d == "I32" || d == "U32") return 4;
  if (d == "F64" || d == "I64" || d == "U64") return 8;
  throw Error("unknown tensor type " + d);
}

std::uint64_t as_unsigned(const Json& j) {
  const std::int64_t v = j.as_int();
  if (v < 0) throw Error("negative size or offset");
  return static_cast<std::uint64_t>(v);
}

}  // namespace

SafeTensors::SafeTensors(const std::string& path) : file_(path) {
  try {
    const std::uint64_t file_size = file_.bytes().size();
    std::uint64_t header_size = 0;
    if (file_size < 8) throw Error("file is too short");
    std::memcpy(&header_size, file_.bytes().data(), 8);
    if (header_size > kMaxHeader) throw Error("header is larger than 100 MB");
    if (header_size > file_size - 8) throw Error("file is cut off inside the header");
    const std::uint64_t data_start = 8 + header_size;
    const std::uint64_t data_size = file_size - data_start;

    const Json header = Json::parse(file_.text().substr(8, header_size));
    for (const auto& [name, t] : header.as_object()) {
      if (name == "__metadata__") continue;
      try {
        TensorInfo info;
        info.name = name;
        info.dtype = t.at("dtype").as_string();
        std::uint64_t size = dtype_size(info.dtype);
        for (const Json& d : t.at("shape").as_array()) {
          const std::uint64_t n = as_unsigned(d);
          if (n != 0 && size > std::numeric_limits<std::uint64_t>::max() / n) throw Error("shape is too large");
          size *= n;
          info.shape.push_back(n);
        }
        const Json::Array& range = t.at("data_offsets").as_array();
        if (range.size() != 2) throw Error("data_offsets must hold two numbers");
        const std::uint64_t begin = as_unsigned(range[0]);
        const std::uint64_t end = as_unsigned(range[1]);
        if (begin > end || end > data_size) throw Error("data lies outside the file");
        if (end - begin != size) throw Error("data size does not match its shape");
        info.offset = data_start + begin;
        info.size = size;
        tensors_.push_back(std::move(info));
      } catch (const Error& e) {
        throw Error("tensor " + name + ": " + e.what());
      }
    }
    std::sort(tensors_.begin(), tensors_.end(), [](const TensorInfo& a, const TensorInfo& b) {
      return a.offset != b.offset ? a.offset < b.offset : a.size < b.size;
    });
    std::uint64_t next = data_start;
    for (const TensorInfo& t : tensors_) {
      if (t.offset != next) throw Error("tensor " + t.name + ": data overlaps or leaves a gap");
      next += t.size;
    }
    if (next != file_size) throw Error("file has unexpected data at the end");
  } catch (const Error& e) {
    throw Error("cannot load " + path + ": " + e.what());
  }
}

const TensorInfo& SafeTensors::info(std::string_view name) const {
  for (const TensorInfo& t : tensors_)
    if (t.name == name) return t;
  throw Error("model has no tensor named " + std::string(name));
}

}  // namespace pllm
