#include "model_file.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>

#include "calibrate.h"
#include "embedded.h"
#include "error.h"
#include "float16.h"
#include "safetensors.h"

namespace pllm {
namespace {

constexpr char kMagic[8] = {'P', 'L', 'L', 'M', '\r', '\n', 0x1A, '\n'};
constexpr std::uint32_t kVersion = 1;
constexpr std::uint64_t kAlign = 64;
constexpr std::uint64_t kMaxMeta = 64 << 20;  // tokenizer and tensor table together are far smaller

struct Header {
  char magic[8];
  std::uint32_t version;
  std::uint32_t format;
  std::int32_t vocab, hidden, intermediate, layers, heads, kv_heads, max_context;
  float rope_theta, norm_eps;
  std::uint32_t tensor_count;
  std::uint64_t tokenizer_offset, tokenizer_size;
  std::uint64_t table_offset;
  std::uint64_t file_size;
  std::uint64_t checksum;  // of everything before the first tensor, with this field set to 0
  std::uint8_t reserved[160];
};
static_assert(sizeof(Header) == 256);

struct TableRow {
  char name[40];
  std::uint32_t type;
  std::int32_t rows, cols;
  std::uint32_t reserved;
  std::uint64_t offset, size, checksum;
};
static_assert(sizeof(TableRow) == 80);

// A 64-bit FNV-1a hash taken over 8 bytes at a time. Detects damage, not attacks.
class Checksum {
 public:
  void add(std::span<const std::uint8_t> bytes) {
    std::size_t i = 0;
    for (; i + 8 <= bytes.size(); i += 8) {
      std::uint64_t w = 0;
      std::memcpy(&w, bytes.data() + i, 8);
      mix(w);
    }
    for (; i < bytes.size(); ++i) mix(bytes[i]);
  }
  std::uint64_t value() const { return h_ ^ h_ >> 32; }

 private:
  void mix(std::uint64_t w) {
    h_ = (h_ ^ w) * 0x100000001B3u;
    h_ ^= h_ >> 29;
  }
  std::uint64_t h_ = 0xCBF29CE484222325u;
};

struct Wanted {
  std::string name;     // in our file
  std::string hf_name;  // in the safetensors file
  int rows, cols;
  bool norm;
};

// All tensors of a model in file order, which is the order in which they are used.
std::vector<Wanted> wanted_tensors(const ModelConfig& c) {
  std::vector<Wanted> w;
  w.push_back({"embedding", "model.embed_tokens.weight", c.vocab, c.hidden, false});
  for (int i = 0; i < c.layers; ++i) {
    const std::string a = "layer" + std::to_string(i) + ".", b = "model.layers." + std::to_string(i) + ".";
    w.push_back({a + "attn_norm", b + "input_layernorm.weight", 1, c.hidden, true});
    w.push_back({a + "q", b + "self_attn.q_proj.weight", c.hidden, c.hidden, false});
    w.push_back({a + "k", b + "self_attn.k_proj.weight", c.kv_dim(), c.hidden, false});
    w.push_back({a + "v", b + "self_attn.v_proj.weight", c.kv_dim(), c.hidden, false});
    w.push_back({a + "o", b + "self_attn.o_proj.weight", c.hidden, c.hidden, false});
    w.push_back({a + "ffn_norm", b + "post_attention_layernorm.weight", 1, c.hidden, true});
    w.push_back({a + "gate", b + "mlp.gate_proj.weight", c.intermediate, c.hidden, false});
    w.push_back({a + "up", b + "mlp.up_proj.weight", c.intermediate, c.hidden, false});
    w.push_back({a + "down", b + "mlp.down_proj.weight", c.hidden, c.intermediate, false});
  }
  w.push_back({"final_norm", "model.norm.weight", 1, c.hidden, true});
  return w;
}

WeightType type_of(const Wanted& w, ModelFormat f) {
  if (w.norm) return WeightType::F32;
  if (f == ModelFormat::Float) return WeightType::BF16;
  const bool sensitive = w.name == "embedding" || w.name.ends_with(".k") || w.name.ends_with(".v");
  return f == ModelFormat::Q8 || sensitive ? WeightType::Q8 : WeightType::Q4;
}

void check_engine_sizes(const ModelConfig& c) {
  c.check();
  if (c.hidden % kTileCols || c.intermediate % kTileCols || c.kv_dim() % kTileRows || c.vocab % kTileRows || c.head_dim() % 16 || c.head_dim() > kMaxHeadDim)
    throw Error("model sizes do not fit this engine (hidden sizes must be multiples of 32, head size a multiple of 16 up to 256)");
}

std::size_t z(int v) { return static_cast<std::size_t>(v); }

std::uint64_t align_up(std::uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

template <class T>
std::span<const std::uint8_t> as_bytes(const T* p, std::size_t count) {
  return {reinterpret_cast<const std::uint8_t*>(p), count * sizeof(T)};
}

// Removes the file at the end of the scope.
struct TempFile {
  explicit TempFile(std::string n) : name(std::move(n)) {}
  ~TempFile() {
    std::error_code ignored;
    std::filesystem::remove(std::filesystem::path(std::u8string(name.begin(), name.end())), ignored);
  }
  TempFile(const TempFile&) = delete;
  TempFile& operator=(const TempFile&) = delete;
  const std::string name;
};

}  // namespace

const char* format_name(ModelFormat f) {
  switch (f) {
    case ModelFormat::Float: return "float";
    case ModelFormat::Q8: return "q8";
    case ModelFormat::Q4: return "q4";
  }
  throw Error("unknown model format");
}

ModelFormat parse_format(std::string_view name) {
  for (const ModelFormat f : {ModelFormat::Float, ModelFormat::Q8, ModelFormat::Q4})
    if (name == format_name(f)) return f;
  throw Error("unknown model format \"" + std::string(name) + "\" (use q4, q8 or float)");
}

ModelFile::ModelFile(const std::string& path) : path_(path), file_(path) { load(); }
ModelFile::ModelFile(std::span<const std::uint8_t> bytes, const std::string& name) : path_(name), file_(MappedFile::view(bytes)) { load(); }

void ModelFile::load() {
  try {
    check_and_read();
  } catch (const Error& e) {
    throw Error("cannot load " + path_ + ": " + e.what());
  }
}

void ModelFile::check_and_read() {
  const auto bytes = file_.bytes();
  Header h;
  if (bytes.size() < sizeof h) throw Error("file is too short");
  std::memcpy(&h, bytes.data(), sizeof h);
  if (std::memcmp(h.magic, kMagic, sizeof kMagic) != 0) throw Error("not a PocketLLM model file");
  if (h.version != kVersion) throw Error("file version " + std::to_string(h.version) + " is not supported; convert the model again");
  if (h.file_size != bytes.size()) throw Error("file is incomplete: " + std::to_string(bytes.size()) + " of " + std::to_string(h.file_size) + " bytes");

  config_ = {h.vocab, h.hidden, h.intermediate, h.layers, h.heads, h.kv_heads, h.max_context, h.rope_theta, h.norm_eps};
  check_engine_sizes(config_);
  format_ = static_cast<ModelFormat>(h.format);
  format_name(format_);  // throws if unknown

  const std::vector<Wanted> wanted = wanted_tensors(config_);
  if (h.tensor_count != wanted.size()) throw Error("wrong number of tensors");
  const std::uint64_t table_size = wanted.size() * sizeof(TableRow);
  if (h.tokenizer_offset != sizeof h || h.tokenizer_size > kMaxMeta || h.table_offset != align_up(sizeof h + h.tokenizer_size) ||
      h.table_offset + table_size > bytes.size())
    throw Error("damaged header");
  const std::uint64_t meta_end = h.table_offset + table_size;
  const std::uint64_t checksum = h.checksum;
  h.checksum = 0;
  Checksum sum;
  sum.add(as_bytes(&h, 1));
  sum.add(bytes.subspan(sizeof h, meta_end - sizeof h));
  if (sum.value() != checksum) throw Error("damaged header (checksum mismatch)");
  tokenizer_bytes_ = bytes.subspan(h.tokenizer_offset, h.tokenizer_size);

  std::uint64_t expected_offset = align_up(meta_end);
  std::vector<Matrix> found;
  for (std::size_t i = 0; i < wanted.size(); ++i) {
    TableRow row;
    std::memcpy(&row, bytes.data() + h.table_offset + i * sizeof row, sizeof row);
    const Wanted& w = wanted[i];
    const WeightType type = type_of(w, format_);
    const std::uint64_t size = matrix_bytes(type, w.rows, w.cols);
    row.name[sizeof row.name - 1] = '\0';
    if (w.name != row.name || row.type != static_cast<std::uint32_t>(type) || row.rows != w.rows || row.cols != w.cols || row.size != size ||
        row.offset != expected_offset || row.offset > bytes.size() || size > bytes.size() - row.offset)
      throw Error("tensor " + w.name + " is missing or has the wrong size");
    expected_offset = align_up(row.offset + size);
    tensors_.push_back({w.name, type, w.rows, w.cols, row.offset, size, row.checksum});
    found.push_back({type, w.rows, w.cols, bytes.data() + row.offset});
  }
  if (expected_offset != bytes.size()) throw Error("file has unexpected data at the end");

  auto floats = [](const Matrix& m) { return reinterpret_cast<const float*>(m.data); };
  embedding_ = found[0];
  for (std::size_t i = 0; i < static_cast<std::size_t>(config_.layers); ++i) {
    const Matrix* m = &found[1 + 9 * i];
    layers_.push_back({floats(m[0]), m[1], m[2], m[3], m[4], floats(m[5]), m[6], m[7], m[8]});
  }
  final_norm_ = floats(found.back());
}

Tokenizer ModelFile::tokenizer() const {
  try {
    Tokenizer t = Tokenizer::from_bytes(tokenizer_bytes_);
    if (t.vocab_size() != config_.vocab) throw Error("tokenizer and model have different vocabulary sizes");
    return t;
  } catch (const Error& e) {
    throw Error("cannot load " + path_ + ": " + e.what());
  }
}

std::vector<std::string> ModelFile::verify() const {
  std::vector<std::string> damaged;
  for (const TensorEntry& t : tensors_) {
    Checksum sum;
    constexpr std::uint64_t chunk = 1 << 20;
    for (std::uint64_t i = 0; i < t.size; i += chunk) {
      const std::uint64_t n = std::min(chunk, t.size - i);
      sum.add(file_.bytes().subspan(t.offset + i, n));
      file_.drop_pages(t.offset + i, n);
    }
    if (sum.value() != t.checksum) damaged.push_back(t.name);
  }
  return damaged;
}

void convert_model(const std::string& hf_dir, const std::string& out_path, ModelFormat format, void (*progress)(int, int), bool calibrate) {
  const ModelConfig config = ModelConfig::from_hf_json(hf_dir + "/config.json");
  check_engine_sizes(config);
  // For q4, an 8-bit copy of the model reads the calibration text, layer by layer.
  const TempFile rough_path(out_path + ".q8.part");
  std::optional<ModelFile> rough;
  std::optional<Calibrator> calibrator;
  if (format == ModelFormat::Q4 && calibrate) {
    convert_model(hf_dir, rough_path.name, ModelFormat::Q8);
    rough.emplace(rough_path.name);
    calibrator.emplace(*rough, rough->tokenizer().encode(calibration_text()));
  }
  std::vector<std::uint8_t> tokenizer;
  {
    const Tokenizer t = Tokenizer::from_hf_json(hf_dir + "/tokenizer.json");
    if (t.vocab_size() != config.vocab) throw Error("tokenizer and model have different vocabulary sizes");
    tokenizer = t.to_bytes();
  }
  const SafeTensors source(hf_dir + "/model.safetensors");
  const std::vector<Wanted> wanted = wanted_tensors(config);

  Header h{};
  std::memcpy(h.magic, kMagic, sizeof kMagic);
  h.version = kVersion;
  h.format = static_cast<std::uint32_t>(format);
  h.vocab = config.vocab;
  h.hidden = config.hidden;
  h.intermediate = config.intermediate;
  h.layers = config.layers;
  h.heads = config.heads;
  h.kv_heads = config.kv_heads;
  h.max_context = config.max_context;
  h.rope_theta = config.rope_theta;
  h.norm_eps = config.norm_eps;
  h.tensor_count = static_cast<std::uint32_t>(wanted.size());
  h.tokenizer_offset = sizeof h;
  h.tokenizer_size = tokenizer.size();
  h.table_offset = align_up(sizeof h + tokenizer.size());
  tokenizer.resize(h.table_offset - sizeof h);

  // Write to a temporary name first, so that an interrupted conversion never leaves a half file
  // under the final name.
  const std::filesystem::path target(std::u8string(out_path.begin(), out_path.end()));
  std::filesystem::path partial = target;
  partial += ".part";
  std::ofstream out(partial, std::ios::binary | std::ios::trunc);
  if (!out) throw Error("cannot write " + out_path);
  auto write = [&](std::span<const std::uint8_t> b) {
    out.write(reinterpret_cast<const char*>(b.data()), static_cast<std::streamsize>(b.size()));
    if (!out) throw Error("cannot write " + out_path + " (is the disk full?)");
  };
  try {
    std::vector<TableRow> table(wanted.size());
    std::uint64_t position = align_up(h.table_offset + table.size() * sizeof(TableRow));
    write(std::vector<std::uint8_t>(position));
    ThreadPool pool(format == ModelFormat::Q4 ? ThreadPool::default_size() : 1);
    std::vector<std::uint8_t> packed;
    std::vector<std::uint16_t> rows;
    for (std::size_t i = 0; i < wanted.size(); ++i) {
      const Wanted& w = wanted[i];
      const TensorInfo& t = source.info(w.hf_name);
      const std::vector<std::uint64_t> shape = w.norm ? std::vector<std::uint64_t>{static_cast<std::uint64_t>(w.cols)}
                                                      : std::vector<std::uint64_t>{static_cast<std::uint64_t>(w.rows), static_cast<std::uint64_t>(w.cols)};
      if (t.dtype != "BF16" || t.shape != shape) throw Error("tensor " + w.hf_name + " has an unexpected type or shape");
      const WeightType type = type_of(w, format);
      if (calibrator && w.name.ends_with(".attn_norm")) calibrator->next_layer();
      const float* factor = calibrator && type == WeightType::Q4 ? calibrator->factor(w.name.substr(w.name.rfind('.') + 1)) : nullptr;
      Checksum sum;
      const int step = w.norm ? 1 : kTileRows;
      const std::size_t source_step = static_cast<std::size_t>(step) * static_cast<std::size_t>(w.cols) * 2;
      const std::size_t packed_step = matrix_bytes(type, step, w.cols);
      // Calibrated rounding is slow, so there the threads work on many rows at a time.
      const int batch = factor ? 8 * pool.size() : 1;
      rows.resize(z(batch) * source_step / 2);
      packed.resize(z(batch) * packed_step);
      for (int r = 0; r < w.rows; r += step * batch) {
        const int steps = std::min(batch, (w.rows - r) / step);
        const std::size_t offset = z(r / step) * source_step;
        std::memcpy(rows.data(), source.bytes(t).data() + offset, z(steps) * source_step);
        if (type == WeightType::F32) {
          for (std::size_t k = 0; k < rows.size(); ++k) {
            const float v = from_bf16(rows[k]);
            std::memcpy(packed.data() + 4 * k, &v, 4);
          }
        } else if (type == WeightType::BF16) {
          std::memcpy(packed.data(), rows.data(), source_step);
        } else if (factor) {
          pool.run(steps, [&](int i, int) {
            quantize_rows_calibrated(best_kernels(), &rows[z(i) * source_step / 2], w.cols, factor, &packed[z(i) * packed_step]);
          });
        } else {
          quantize_rows(type, rows.data(), w.cols, packed.data());
        }
        const auto done = std::span(packed).first(z(steps) * packed_step);
        sum.add(done);
        write(done);
        if (r % 1024 == 0) source.file().drop_pages(t.offset, offset);
      }
      source.file().drop_pages(t.offset, t.size);
      TableRow& row = table[i];
      std::memcpy(row.name, w.name.c_str(), w.name.size() + 1);
      row.type = static_cast<std::uint32_t>(type);
      row.rows = w.rows;
      row.cols = w.cols;
      row.offset = position;
      row.size = matrix_bytes(type, w.rows, w.cols);
      row.checksum = sum.value();
      const std::uint64_t next = align_up(position + row.size);
      write(std::vector<std::uint8_t>(next - position - row.size));
      position = next;
      if (progress) progress(static_cast<int>(i + 1), static_cast<int>(wanted.size()));
    }
    h.file_size = position;
    Checksum sum;
    sum.add(as_bytes(&h, 1));
    tokenizer.insert(tokenizer.end(), as_bytes(table.data(), table.size()).begin(), as_bytes(table.data(), table.size()).end());
    sum.add(tokenizer);
    h.checksum = sum.value();
    out.seekp(0);
    write(as_bytes(&h, 1));
    write(tokenizer);
    out.close();
    if (!out) throw Error("cannot write " + out_path);
    std::filesystem::rename(partial, target);
  } catch (...) {
    out.close();
    std::error_code ignored;
    std::filesystem::remove(partial, ignored);
    throw;
  }
}

}  // namespace pllm
