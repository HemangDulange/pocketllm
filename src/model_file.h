#pragma once
// PocketLLM's own model file (.pllm): everything needed to run a model, in one file that is
// mapped into memory and used in place.
//
//   header (256 bytes) | tokenizer | tensor table | tensors, each aligned to 64 bytes
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "mapped_file.h"
#include "model_config.h"
#include "quant.h"
#include "tokenizer.h"

namespace pllm {

struct Matrix {
  WeightType type = WeightType::F32;
  int rows = 0, cols = 0;
  const std::uint8_t* data = nullptr;
  std::size_t bytes() const { return matrix_bytes(type, rows, cols); }
};

struct LayerWeights {
  const float* attn_norm = nullptr;
  Matrix q, k, v, o;
  const float* ffn_norm = nullptr;
  Matrix gate, up, down;
};

// How a model is stored. "q4" keeps some sensitive tensors at 8 bits: the token table, which is
// also the output layer, and the key and value matrices, which are small.
enum class ModelFormat : std::uint32_t { Float = 1, Q8 = 2, Q4 = 3 };
const char* format_name(ModelFormat f);       // "float", "q8", "q4"
ModelFormat parse_format(std::string_view name);

struct TensorEntry {
  std::string name;
  WeightType type;
  int rows, cols;
  std::uint64_t offset, size, checksum;
};

class ModelFile {
 public:
  // Checks the header, tokenizer and tensor table (sizes, offsets, checksum). Throws Error if
  // anything is wrong. Tensor contents are not read here, which keeps loading instant.
  explicit ModelFile(const std::string& path);
  // The same for a file that is already in memory, which must outlive this object.
  ModelFile(std::span<const std::uint8_t> bytes, const std::string& name);

  const ModelConfig& config() const { return config_; }
  ModelFormat format() const { return format_; }
  std::size_t file_size() const { return file_.bytes().size(); }
  const std::vector<TensorEntry>& tensors() const { return tensors_; }
  Tokenizer tokenizer() const;

  const Matrix& embedding() const { return embedding_; }
  const float* final_norm() const { return final_norm_; }
  const std::vector<LayerWeights>& layers() const { return layers_; }

  // Reads every tensor and compares checksums. Returns the names of damaged tensors.
  std::vector<std::string> verify() const;
  // Lets the operating system take back the memory of all tensors read so far.
  void drop_pages() const { file_.drop_pages(0, file_size()); }

 private:
  void load();
  void check_and_read();
  std::string path_;
  MappedFile file_;
  ModelConfig config_;
  ModelFormat format_ = ModelFormat::Float;
  std::span<const std::uint8_t> tokenizer_bytes_;
  std::vector<TensorEntry> tensors_;
  Matrix embedding_;
  const float* final_norm_ = nullptr;
  std::vector<LayerWeights> layers_;
};

// Converts a Hugging Face model folder. Works on a few rows at a time, so memory stays low. The q4
// format first runs a calibration text through the model (see calibrate.h), which takes minutes.
// `progress` is called with (tensors done, tensors in total). Without `calibrate`, q4 weights are simply
// rounded to the nearest step, which is only useful to see what calibration is good for.
void convert_model(const std::string& hf_dir, const std::string& out_path, ModelFormat format, void (*progress)(int, int) = nullptr, bool calibrate = true);

}  // namespace pllm
