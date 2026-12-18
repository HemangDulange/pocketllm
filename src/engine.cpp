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
  if (o.threads < 1 || o.threads > 64) throw Error("the number of threads must be between 1 and 64");
  if (o.logit_rows < 1 || o.logit_rows > 1024) throw Error("logit_rows must be between 1 and 1024");
}

std::size_t scores_per_thread(const ModelConfig& c, const EngineOptions& o) { return z(c.heads / c.kv_heads) * ((z(o.context) + 7) / 8 * 8); }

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
  b.vectors = a.take<QuantizedVector>(n);
  b.scores = a.take<float>(z(o.threads) * scores_per_thread(c, o));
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
    : model_(model), config_(model.config()), options_(options), kernels_(kernels), pool_(options.threads), arena_([&] {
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
  attention(model_.layers()[z(layer)], layer, n, false);
  feed_forward(model_.layers()[z(layer)], n);
  std::copy_n(b_.x.begin(), states.size(), states.begin());
  capture_ = nullptr;
  position_ = 0;
}

void Engine::normalize(const float* weight, int n) {
  const Timer timer(profile, &Profile::norm);
  const int h = config_.hidden;
  pool_.run(n, [&](int t, int) { kernels_.rms_norm(&b_.x[z(t) * z(h)], weight, config_.norm_eps, h, &b_.normed[z(t) * z(h)]); });
}

void Engine::add_to_states(const float* y, int n) {
  const int h = config_.hidden;
  for (int t = 0; t < n; ++t) kernels_.add(&b_.x[z(t) * z(h)], y + z(t) * z(h), h);
}

void Engine::multiply(std::span<const Product> products, const float* x, int count, bool activation) {
  const Matrix& first = *products[0].matrix;
  const int cols = first.cols;
  if (capture_) (*capture_)(first, x, count);
  if (first.type != WeightType::BF16) {
    const std::size_t blocks = z(cols / kTileCols);
    pool_.run(count, [&](int t, int) {
      std::int8_t* q = &b_.quantized[z(t) * z(cols)];
      float* scale = &b_.scales[z(t) * blocks];
      std::int32_t* sum = &b_.sums[z(t) * blocks];
      kernels_.quantize(x + z(t) * z(cols), cols, q, scale, sum);
      b_.vectors[z(t)] = {q, scale, sum};
    });
  }

  // Split the rows of all matrices into parts. Several parts per thread even out differences, but
  // a part should not be so small that handing it out costs more than computing it.
  int total = 0;
  for (const Product& p : products) total += p.matrix->rows / kTileRows;
  if (activation) total = first.rows / kTileRows;
  const int part = std::max(4, (total + pool_.size() * 4 - 1) / (pool_.size() * 4));
  auto multiply_rows = [&](const Product& p, int begin, int end) {
    const Matrix& m = *p.matrix;
    const std::uint8_t* rows = m.data + matrix_bytes(m.type, begin * kTileRows, cols);
    float* out = p.out + begin * kTileRows;
    if (m.type == WeightType::BF16) {
      for (int t = 0; t < count; ++t) kernels_.multiply_bf16(rows, (end - begin) * kTileRows, cols, x + z(t) * z(cols), out + z(t) * z(m.rows));
      return;
    }
    (m.type == WeightType::Q4 ? kernels_.multiply_q4 : kernels_.multiply_q8)(rows, end - begin, cols, b_.vectors.data(), count, out, m.rows);
  };
  pool_.run((total + part - 1) / part, [&](int task, int) {
    int begin = task * part, end = std::min(total, begin + part);
    if (activation) {
      multiply_rows(products[0], begin, end);
      multiply_rows(products[1], begin, end);
      for (std::size_t t = 0; t < z(count); ++t) {
        const std::size_t at = t * z(first.rows) + z(begin * kTileRows);
        kernels_.silu_multiply(products[0].out + at, products[1].out + at, (end - begin) * kTileRows);
      }
      return;
    }
    for (const Product& p : products) {
      const int rows = p.matrix->rows / kTileRows;
      if (begin < rows && end > 0) multiply_rows(p, std::max(begin, 0), std::min(end, rows));
      begin -= rows;
      end -= rows;
    }
  });
}

void Engine::attention(const LayerWeights& w, int layer, int n, bool look_inside) {
  const std::size_t h = z(config_.hidden), kv = z(config_.kv_dim()), d = z(config_.head_dim()), context = z(options_.context);
  normalize(w.attn_norm, n);
  {
    const Timer timer(profile, &Profile::attention_matrices);
    const Product products[] = {{&w.q, b_.q.data()}, {&w.k, b_.k.data()}, {&w.v, b_.v.data()}};
    multiply(products, b_.normed.data(), n);
  }

  const std::size_t layer_start = z(layer) * kv * context;
  {
    const Timer timer(profile, &Profile::cache);
    const int half = config_.head_dim() / 2;
    pool_.run(n, [&](int token, int) {
      const std::size_t t = z(token), pos = z(position_) + t;
      const float* cos = &b_.cos[pos * z(half)];
      const float* sin = &b_.sin[pos * z(half)];
      for (std::size_t i = 0; i < z(config_.heads); ++i) kernels_.rotate(&b_.q[t * h + i * d], cos, sin, half);
      for (std::size_t i = 0; i < z(config_.kv_heads); ++i) {
        kernels_.rotate(&b_.k[t * kv + i * d], cos, sin, half);
        const std::size_t cell = layer_start + (i * context + pos) * d;
        kernels_.to_half(&b_.k[t * kv + i * d], &b_.keys[cell], config_.head_dim());
        kernels_.to_half(&b_.v[t * kv + i * d], &b_.values[cell], config_.head_dim());
      }
    });
  }

  {
    const Timer timer(profile, &Profile::attend);
    const int share = config_.heads / config_.kv_heads;
    // One head for up to 8 tokens, then the next: the history of a head then stays in the cache.
    constexpr int kTokens = 8;
    const int groups = (n + kTokens - 1) / kTokens;
    pool_.run(config_.kv_heads * groups, [&](int task, int thread) {
      const std::size_t i = z(task / groups), history = layer_start + i * context * d;
      const int begin = task % groups * kTokens;
      for (int t = begin; t < std::min(n, begin + kTokens); ++t) {
        const std::size_t group = z(t) * h + i * z(share) * d;
        kernels_.attend({&b_.keys[history], &b_.values[history], position_ + t + 1, config_.head_dim(), share, &b_.q[group], &b_.mixed[group],
                         &b_.scores[z(thread) * scores_per_thread(config_, options_)]});
        if (look_inside && t == n - 1) {
          // Add up the heads of this group. `scores` has one row per head, padded to 8 entries.
          const std::size_t positions = z(position_ + n), row = (positions + 7) / 8 * 8;
          const float* scores = &b_.scores[z(thread) * scores_per_thread(config_, options_)];
          float* sum = &xray->heads[i * z(xray->context)];
          std::fill_n(sum, positions, 0.0f);
          for (std::size_t s = 0; s < z(share); ++s)
            for (std::size_t p = 0; p < positions; ++p) sum[p] += scores[s * row + p];
        }
      }
    });
    if (look_inside) {
      xray->positions = position_ + n;
      float* mean = &xray->attention[z(layer) * z(xray->context)];
      for (std::size_t p = 0; p < z(xray->positions); ++p) {
        float sum = 0;
        for (std::size_t i = 0; i < z(config_.kv_heads); ++i) sum += xray->heads[i * z(xray->context) + p];
        mean[p] = sum / static_cast<float>(config_.heads);
      }
    }
  }

  const Timer timer(profile, &Profile::attention_matrices);
  const Product out[] = {{&w.o, b_.normed.data()}};
  multiply(out, b_.mixed.data(), n);
  add_to_states(b_.normed.data(), n);
}

void Engine::feed_forward(const LayerWeights& w, int n) {
  normalize(w.ffn_norm, n);
  const Timer timer(profile, &Profile::ffn_matrices);
  const Product in[] = {{&w.gate, b_.gate.data()}, {&w.up, b_.up.data()}};
  multiply(in, b_.normed.data(), n, true);
  const Product out[] = {{&w.down, b_.normed.data()}};
  multiply(out, b_.up.data(), n);
  add_to_states(b_.normed.data(), n);
}

void Engine::output_layer(int first, int n, float* rows) {
  const Timer timer(profile, &Profile::logits);
  const std::size_t h = z(config_.hidden);
  for (std::size_t t = z(first); t < z(n); ++t) kernels_.rms_norm(&b_.x[t * h], model_.final_norm(), config_.norm_eps, config_.hidden, &b_.normed[(t - z(first)) * h]);
  const Product out[] = {{&model_.embedding(), rows}};
  multiply(out, b_.normed.data(), n - first);
}

void Engine::guess_after_layer(int layer, int n) {
  const auto start = std::chrono::steady_clock::now();
  if (layer == 0) xray->seconds = 0;
  output_layer(n - 1, n, b_.logits.data());
  const auto logits = b_.logits.first(z(config_.vocab));
  const auto best = std::max_element(logits.begin(), logits.end());
  double sum = 0;
  for (const float v : logits) sum += std::exp(v - *best);
  xray->guess[z(layer)] = static_cast<std::int32_t>(best - logits.begin());
  xray->guess_p[z(layer)] = static_cast<float>(1.0 / sum);
  xray->seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void Engine::run_batch(std::span<const std::int32_t> tokens, bool look_inside) {
  const int n = static_cast<int>(tokens.size());
  const Matrix& e = model_.embedding();
  {
    const Timer timer(profile, &Profile::embed);
    for (std::size_t t = 0; t < tokens.size(); ++t) read_row(e.type, e.data, e.cols, tokens[t], &b_.x[t * z(config_.hidden)]);
  }
  for (int i = 0; i < config_.layers; ++i) {
    const LayerWeights& w = model_.layers()[z(i)];
    attention(w, i, n, look_inside);
    feed_forward(w, n);
    if (look_inside) guess_after_layer(i, n);
  }
  position_ += n;
}

std::span<const float> Engine::forward(std::span<const std::int32_t> tokens, Logits want) {
  if (tokens.empty()) throw Error("forward needs at least one token");
  if (tokens.size() > z(options_.context - position_)) throw Error("the context is full");
  if (want == Logits::All && tokens.size() > z(options_.logit_rows)) throw Error("too many tokens for Logits::All");
  for (const std::int32_t id : tokens)
    if (id < 0 || id >= config_.vocab) throw Error("token id " + std::to_string(id) + " is outside the vocabulary");

  if (xray && xray->context < options_.context) throw Error("the X-ray was made for a smaller context");

  const std::size_t vocab = z(config_.vocab);
  std::size_t rows = 0;
  for (std::size_t start = 0; start < tokens.size(); start += z(options_.batch)) {
    const std::size_t n = std::min(z(options_.batch), tokens.size() - start);
    const bool last = start + n == tokens.size();
    run_batch(tokens.subspan(start, n), xray && last && want == Logits::Last);
    if (want == Logits::None || (want == Logits::Last && !last)) continue;
    const std::size_t first = want == Logits::All ? 0 : n - 1;
    output_layer(static_cast<int>(first), static_cast<int>(n), &b_.logits[rows * vocab]);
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
