#include "engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#include "error.h"

namespace pllm {
namespace {

std::size_t z(int v) { return static_cast<std::size_t>(v); }

void check_options(const ModelConfig& c, const EngineOptions& o) {
  if (o.context < 1 || o.context > c.max_context) throw Error("context must be between 1 and " + std::to_string(c.max_context) + " tokens");
  if (o.batch < 1 || o.batch > 1024) throw Error("batch must be between 1 and 1024");
  if (o.logit_rows < 1 || o.logit_rows > 1024) throw Error("logit_rows must be between 1 and 1024");
}

// Adds the time until the end of the scope to one field of the profile, if there is one.
class Timer {
 public:
  Timer(Profile* p, double Profile::* field) : p_(p), field_(field) {
    if (p_) start_ = std::chrono::steady_clock::now();
  }
  ~Timer() {
    if (p_) p_->*field_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
  }
  Timer(const Timer&) = delete;
  Timer& operator=(const Timer&) = delete;

 private:
  Profile* p_;
  double Profile::* field_;
  std::chrono::steady_clock::time_point start_;
};

}  // namespace

Engine::Buffers Engine::allocate(Arena& a, const ModelConfig& c, const EngineOptions& o, std::size_t* cache_bytes) {
  Buffers b;
  const std::size_t n = z(o.batch), widest = z(std::max(c.hidden, c.intermediate));
  const std::size_t history = z(c.layers) * z(c.kv_dim()) * z(o.context);
  b.keys = a.take<std::uint16_t>(history);
  b.values = a.take<std::uint16_t>(history);
  if (cache_bytes) *cache_bytes = a.used();
  b.cos = a.take<float>(z(o.context) * z(c.head_dim() / 2));
  b.sin = a.take<float>(z(o.context) * z(c.head_dim() / 2));
  b.x = a.take<float>(n * z(c.hidden));
  b.normed = a.take<float>(n * z(c.hidden));
  b.mixed = a.take<float>(n * z(c.hidden));
  b.q = a.take<float>(n * z(c.hidden));
  b.k = a.take<float>(n * z(c.kv_dim()));
  b.v = a.take<float>(n * z(c.kv_dim()));
  b.gate = a.take<float>(n * z(c.intermediate));
  b.up = a.take<float>(n * z(c.intermediate));
  b.quantized = a.take<std::int8_t>(n * widest);
  b.scales = a.take<float>(n * widest / kTileCols);
  b.sums = a.take<std::int32_t>(n * widest / kTileCols);
  b.scores = a.take<float>(z(c.heads / c.kv_heads) * (z(o.context) + 7) / 8 * 8);
  b.logits = a.take<float>(z(o.logit_rows) * z(c.vocab));
  return b;
}

MemoryPlan Engine::plan(const ModelFile& model, const EngineOptions& options) {
  check_options(model.config(), options);
  Arena counting;
  MemoryPlan p;
  allocate(counting, model.config(), options, &p.cache);
  p.weights = model.file_size();
  p.work = counting.used() - p.cache;
  return p;
}

Engine::Engine(const ModelFile& model, const EngineOptions& options, const Kernels& kernels)
    : model_(model), config_(model.config()), options_(options), kernels_(kernels), arena_([&] {
        const MemoryPlan p = plan(model, options);
        return p.cache + p.work;
      }()) {
  b_ = allocate(arena_, config_, options_);
  // Rotary positions: pair i of a head turns by position * theta^(-i / pairs).
  const int half = config_.head_dim() / 2;
  for (int i = 0; i < half; ++i) {
    const double speed = std::pow(static_cast<double>(config_.rope_theta), -static_cast<double>(i) / half);
    for (int pos = 0; pos < options_.context; ++pos) {
      b_.cos[z(pos) * z(half) + z(i)] = static_cast<float>(std::cos(pos * speed));
      b_.sin[z(pos) * z(half) + z(i)] = static_cast<float>(std::sin(pos * speed));
    }
  }
}

void Engine::truncate(int n) {
  if (n < 0 || n > position_) throw Error("cannot go back to " + std::to_string(n) + " tokens");
  position_ = n;
}

void Engine::run_layer(int layer, std::span<float> states, int position, const Capture& capture) {
  const int n = static_cast<int>(states.size()) / config_.hidden;
  if (n < 1 || n > options_.batch || position < 0 || position + n > options_.context) throw Error("run_layer: too many tokens");
  position_ = position;
  capture_ = &capture;
  std::copy(states.begin(), states.end(), b_.x.begin());
  attention(model_.layers()[z(layer)], layer, n);
  feed_forward(model_.layers()[z(layer)], n);
  std::copy_n(b_.x.begin(), states.size(), states.begin());
  capture_ = nullptr;
  position_ = 0;
}

Engine::Input Engine::prepare(const Matrix& m, const float* x, int count) {
  if (capture_) (*capture_)(m, x, count);
  if (m.type == WeightType::Q8 || m.type == WeightType::Q4) {
    const std::size_t blocks = z(m.cols / kTileCols);
    for (std::size_t t = 0; t < z(count); ++t)
      kernels_.quantize(x + t * z(m.cols), m.cols, &b_.quantized[t * z(m.cols)], &b_.scales[t * blocks], &b_.sums[t * blocks]);
  }
  return {x, count, m.cols};
}

void Engine::multiply(const Matrix& m, const Input& in, float* out) {
  if (m.type == WeightType::BF16) {
    for (int t = 0; t < in.count; ++t) kernels_.multiply_bf16(m.data, m.rows, m.cols, in.x + t * m.cols, out + z(t) * z(m.rows));
    return;
  }
  const auto kernel = m.type == WeightType::Q4 ? kernels_.multiply_q4 : kernels_.multiply_q8;
  const std::size_t blocks = z(m.cols / kTileCols);
  for (std::size_t t = 0; t < z(in.count); ++t) {
    const QuantizedVector v{&b_.quantized[t * z(m.cols)], &b_.scales[t * blocks], &b_.sums[t * blocks]};
    kernel(m.data, m.rows / kTileRows, m.cols, v, out + t * z(m.rows));
  }
}

void Engine::attention(const LayerWeights& w, int layer, int n) {
  const std::size_t h = z(config_.hidden), kv = z(config_.kv_dim()), d = z(config_.head_dim()), context = z(options_.context);
  {
    const Timer timer(profile, &Profile::norm);
    for (std::size_t t = 0; t < z(n); ++t) kernels_.rms_norm(&b_.x[t * h], w.attn_norm, config_.norm_eps, config_.hidden, &b_.normed[t * h]);
  }
  {
    const Timer timer(profile, &Profile::attention_matrices);
    const Input in = prepare(w.q, b_.normed.data(), n);
    multiply(w.q, in, b_.q.data());
    multiply(w.k, in, b_.k.data());
    multiply(w.v, in, b_.v.data());
  }

  const std::size_t layer_start = z(layer) * kv * context;
  const int half = config_.head_dim() / 2;
  {
    const Timer timer(profile, &Profile::cache);
    for (std::size_t t = 0; t < z(n); ++t) {
      const std::size_t pos = z(position_) + t;
      const float* cos = &b_.cos[pos * z(half)];
      const float* sin = &b_.sin[pos * z(half)];
      for (std::size_t i = 0; i < z(config_.heads); ++i) kernels_.rotate(&b_.q[t * h + i * d], cos, sin, half);
      for (std::size_t i = 0; i < z(config_.kv_heads); ++i) {
        kernels_.rotate(&b_.k[t * kv + i * d], cos, sin, half);
        const std::size_t cell = layer_start + (i * context + pos) * d;
        kernels_.to_half(&b_.k[t * kv + i * d], &b_.keys[cell], config_.head_dim());
        kernels_.to_half(&b_.v[t * kv + i * d], &b_.values[cell], config_.head_dim());
      }
    }
  }

  const int share = config_.heads / config_.kv_heads;
  {
    const Timer timer(profile, &Profile::attend);
    // One head for all tokens, then the next head: the history of a head then stays in the cache.
    for (std::size_t i = 0; i < z(config_.kv_heads); ++i)
      for (std::size_t t = 0; t < z(n); ++t) {
        const std::size_t history = layer_start + i * context * d, group = t * h + i * z(share) * d;
        kernels_.attend({&b_.keys[history], &b_.values[history], position_ + static_cast<int>(t) + 1, config_.head_dim(), share, &b_.q[group], &b_.mixed[group], b_.scores.data()});
      }
  }

  const Timer timer(profile, &Profile::attention_matrices);
  const Input mixed = prepare(w.o, b_.mixed.data(), n);
  multiply(w.o, mixed, b_.normed.data());
  kernels_.add(b_.x.data(), b_.normed.data(), n * config_.hidden);
}

void Engine::feed_forward(const LayerWeights& w, int n) {
  const std::size_t h = z(config_.hidden);
  {
    const Timer timer(profile, &Profile::norm);
    for (std::size_t t = 0; t < z(n); ++t) kernels_.rms_norm(&b_.x[t * h], w.ffn_norm, config_.norm_eps, config_.hidden, &b_.normed[t * h]);
  }
  {
    const Timer timer(profile, &Profile::ffn_matrices);
    const Input in = prepare(w.gate, b_.normed.data(), n);
    multiply(w.gate, in, b_.gate.data());
    multiply(w.up, in, b_.up.data());
  }
  {
    const Timer timer(profile, &Profile::activation);
    kernels_.silu_multiply(b_.gate.data(), b_.up.data(), n * config_.intermediate);
  }
  const Timer timer(profile, &Profile::ffn_matrices);
  const Input up = prepare(w.down, b_.up.data(), n);
  multiply(w.down, up, b_.normed.data());
  kernels_.add(b_.x.data(), b_.normed.data(), n * config_.hidden);
}

void Engine::run_batch(std::span<const std::int32_t> tokens) {
  const int n = static_cast<int>(tokens.size());
  const Matrix& e = model_.embedding();
  {
    const Timer timer(profile, &Profile::embed);
    for (std::size_t t = 0; t < tokens.size(); ++t) read_row(e.type, e.data, e.cols, tokens[t], &b_.x[t * z(config_.hidden)]);
  }
  for (int i = 0; i < config_.layers; ++i) {
    const LayerWeights& w = model_.layers()[z(i)];
    attention(w, i, n);
    feed_forward(w, n);
  }
  position_ += n;
}

std::span<const float> Engine::forward(std::span<const std::int32_t> tokens, Logits want) {
  if (tokens.empty()) throw Error("forward needs at least one token");
  if (tokens.size() > z(options_.context - position_)) throw Error("the context is full");
  if (want == Logits::All && tokens.size() > z(options_.logit_rows)) throw Error("too many tokens for Logits::All");
  for (const std::int32_t id : tokens)
    if (id < 0 || id >= config_.vocab) throw Error("token id " + std::to_string(id) + " is outside the vocabulary");

  const std::size_t h = z(config_.hidden), vocab = z(config_.vocab);
  std::size_t rows = 0;
  for (std::size_t start = 0; start < tokens.size(); start += z(options_.batch)) {
    const std::size_t n = std::min(z(options_.batch), tokens.size() - start);
    run_batch(tokens.subspan(start, n));
    const bool last = start + n == tokens.size();
    if (want == Logits::None || (want == Logits::Last && !last)) continue;
    const Timer timer(profile, &Profile::logits);
    const std::size_t first = want == Logits::All ? 0 : n - 1;
    for (std::size_t t = first; t < n; ++t) kernels_.rms_norm(&b_.x[t * h], model_.final_norm(), config_.norm_eps, config_.hidden, &b_.normed[(t - first) * h]);
    const Input in = prepare(model_.embedding(), b_.normed.data(), static_cast<int>(n - first));
    multiply(model_.embedding(), in, &b_.logits[rows * vocab]);
    rows += n - first;
  }
  return b_.logits.first(rows * vocab);
}

EngineOptions fit_to_memory(std::span<const ModelFile* const> models, EngineOptions options, std::size_t max_ram) {
  for (const ModelFile* m : models) options.context = std::min(options.context, m->config().max_context);
  auto total = [&] {
    std::size_t sum = kProgramMemory;
    for (const ModelFile* m : models) sum += Engine::plan(*m, options).total();
    return sum;
  };
  const int smallest = std::min(kMinContext, options.context);
  while (total() > max_ram && options.context > smallest) options.context = std::max(smallest, (options.context - 1) / 32 * 32);
  if (total() > max_ram)
    throw Error("not enough memory: even with a context of only " + std::to_string(smallest) + " tokens this needs " + megabytes(total()) +
                ", but the limit is " + megabytes(max_ram) + ". Use a smaller model or a higher --max-ram.");
  return options;
}

std::string describe_memory(std::span<const ModelFile* const> models, const EngineOptions& options, std::size_t max_ram) {
  MemoryPlan sum;
  for (const ModelFile* m : models) {
    const MemoryPlan p = Engine::plan(*m, options);
    sum.weights += p.weights;
    sum.cache += p.cache;
    sum.work += p.work;
  }
  std::string s = "Memory plan for " + std::to_string(options.context) + " tokens of context:\n";
  auto line = [&](const char* name, std::size_t bytes) {
    char text[80];
    std::snprintf(text, sizeof text, "  %-28s %9s\n", name, megabytes(bytes).c_str());
    s += text;
  };
  line("model weights (mapped file)", sum.weights);
  line("conversation cache", sum.cache);
  line("working memory", sum.work);
  line("program", kProgramMemory);
  line("total", sum.total() + kProgramMemory);
  line("limit (--max-ram)", max_ram);
  return s;
}

}  // namespace pllm
