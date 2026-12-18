#pragma once
// Runs a model: tokens in, logits out. All working memory is reserved once, in the constructor;
// forward() itself never allocates.
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "kernels.h"
#include "memory.h"
#include "model_file.h"
#include "thread_pool.h"

namespace pllm {

struct EngineOptions {
  int context = 2048;  // how many tokens the model can look back on
  int batch = 32;      // how many prompt tokens are processed together
  int logit_rows = 1;  // largest number of rows for Logits::All
  int threads = 1;     // has no influence on the results
};

enum class Logits { None, Last, All };

// A look inside the model while it computes the last token of a call to forward().
struct XRay {
  XRay(const ModelConfig& c, int max_context)
      : context(max_context), attention(static_cast<std::size_t>(c.layers) * static_cast<std::size_t>(max_context)),
        heads(static_cast<std::size_t>(c.kv_heads) * static_cast<std::size_t>(max_context)), guess(static_cast<std::size_t>(c.layers)), guess_p(guess.size()) {}

  // How much the token looked at each earlier token (and itself) in this layer, averaged over all
  // heads. Adds up to 1.
  std::span<const float> layer_attention(int layer) const { return std::span(attention).subspan(static_cast<std::size_t>(layer) * static_cast<std::size_t>(context), static_cast<std::size_t>(positions)); }

  int context;
  int positions = 0;             // tokens in the context, including the last one
  std::vector<float> attention;  // [layer][position]
  std::vector<float> heads;      // working memory, [kv head][position]
  // The token that the model would choose if it stopped after this layer, and its probability.
  std::vector<std::int32_t> guess;
  std::vector<float> guess_p;
  double seconds = 0;  // time spent on the guesses in the last call, which a normal run does not need
};

// Where the time goes, in seconds. Filled in when Engine::profile is set.
struct Profile {
  double embed = 0, norm = 0, attention_matrices = 0, cache = 0, attend = 0, ffn_matrices = 0, logits = 0;
};

struct MemoryPlan {
  std::size_t weights = 0;  // the mapped model file
  std::size_t cache = 0;    // keys and values of the whole context
  std::size_t work = 0;     // everything else the engine needs
  std::size_t total() const { return weights + cache + work; }
};

// Memory of the program itself: code, system libraries, tokenizer tables and small buffers.
// The memory tests check that real use stays below plan + this allowance. Linux needs about 7 MB;
// Windows programs need more for system libraries and thread stacks (23 MB measured under wine).
#ifdef _WIN32
inline constexpr std::size_t kProgramMemory = 28 * kMegabyte;
#else
inline constexpr std::size_t kProgramMemory = 12 * kMegabyte;
#endif
inline constexpr int kMinContext = 256;

class Engine {
 public:
  Engine(const ModelFile& model, const EngineOptions& options, const Kernels& kernels = best_kernels());

  static MemoryPlan plan(const ModelFile& model, const EngineOptions& options);

  // Appends tokens to the context. Returns no logits, those after the last token, or those after
  // every token (row after row). The result stays valid until the next call.
  std::span<const float> forward(std::span<const std::int32_t> tokens, Logits want);

  int position() const { return position_; }
  int context() const { return options_.context; }
  int logit_rows() const { return options_.logit_rows; }
  // Forgets everything after the first n tokens.
  void truncate(int n);
  const ModelFile& model() const { return model_; }
  Profile* profile = nullptr;
  // If set, forward() with Logits::Last also fills in the X-ray. This makes it several times slower.
  XRay* xray = nullptr;

  // Runs a single layer on the hidden states of up to `batch` tokens, in place, as if they started
  // at `position`. `capture` sees the input of every matrix product. Used by the converter.
  using Capture = std::function<void(const Matrix&, const float* x, int count)>;
  void run_layer(int layer, std::span<float> states, int position, const Capture& capture);

 private:
  // Views into the arena. Sizes are for a full batch.
  struct Buffers {
    std::span<std::uint16_t> keys, values;       // [layer][kv head][position][head dim]
    std::span<float> cos, sin;                   // [position][head dim / 2]
    std::span<float> x, normed, mixed;           // [token][hidden]
    std::span<float> q;                          // [token][hidden]
    std::span<float> k, v;                       // [token][kv dim]
    std::span<float> gate, up;                   // [token][intermediate]
    std::span<std::int8_t> quantized;            // [token][intermediate or hidden]
    std::span<float> scales;                     // [token][blocks]
    std::span<std::int32_t> sums;                // [token][blocks]
    std::span<QuantizedVector> vectors;          // [token]
    std::span<float> scores;                     // [thread][queries per kv head][context]
    std::span<float> logits;                     // [row][vocabulary]
  };
  static Buffers allocate(Arena& arena, const ModelConfig& c, const EngineOptions& o, std::size_t* cache_bytes = nullptr);

  // Multiplies `count` vectors with one or more matrices of the same width. If `activation` is set,
  // the second output is multiplied with the SiLU of the first one.
  struct Product {
    const Matrix* matrix;
    float* out;
  };
  void multiply(std::span<const Product> products, const float* x, int count, bool activation = false);
  // Normalizes the hidden states of n tokens into b_.normed.
  void normalize(const float* weight, int n);
  void add_to_states(const float* y, int n);

  void run_batch(std::span<const std::int32_t> tokens, bool look_inside);
  void attention(const LayerWeights& w, int layer, int n, bool look_inside);
  void guess_after_layer(int layer, int n);
  // Computes logits for the hidden states of the tokens [first, n) into the given rows.
  void output_layer(int first, int n, float* rows);
  void feed_forward(const LayerWeights& w, int n);

  const ModelFile& model_;
  const ModelConfig config_;
  const EngineOptions options_;
  const Kernels& kernels_;
  ThreadPool pool_;
  Arena arena_;
  Buffers b_;
  int position_ = 0;
  const Capture* capture_ = nullptr;
};

// Lowers options.context until `models` and the program fit into max_ram together. Throws Error if
// not even a context of kMinContext tokens fits.
EngineOptions fit_to_memory(std::span<const ModelFile* const> models, EngineOptions options, std::size_t max_ram);
// A short table for the user.
std::string describe_memory(std::span<const ModelFile* const> models, const EngineOptions& options, std::size_t max_ram);

}  // namespace pllm
