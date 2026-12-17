#include "float_model.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "error.h"
#include "safetensors.h"

namespace pllm {
namespace {

// bfloat16 is the upper half of a float32.
std::vector<float> load(const SafeTensors& st, const std::string& name, std::vector<std::uint64_t> shape) {
  const TensorInfo& t = st.info(name);
  if (t.dtype != "BF16") throw Error("tensor " + name + " has type " + t.dtype + ", expected BF16");
  if (t.shape != shape) throw Error("tensor " + name + " has the wrong shape");
  const auto raw = st.bytes(t);
  std::vector<float> out(raw.size() / 2);
  for (std::size_t i = 0; i < out.size(); ++i) {
    const std::uint32_t bits = static_cast<std::uint32_t>(raw[2 * i]) << 16 | static_cast<std::uint32_t>(raw[2 * i + 1]) << 24;
    std::memcpy(&out[i], &bits, 4);
  }
  return out;
}

// Eight partial sums: more accurate than one running sum, and the compiler can use SIMD for it.
float dot(const float* a, const float* b, int n) {
  float acc[8] = {};
  int i = 0;
  for (; i + 8 <= n; i += 8)
    for (int k = 0; k < 8; ++k) acc[k] += a[i + k] * b[i + k];
  for (; i < n; ++i) acc[i % 8] += a[i] * b[i];
  return ((acc[0] + acc[4]) + (acc[2] + acc[6])) + ((acc[1] + acc[5]) + (acc[3] + acc[7]));
}

// y = W x for a matrix stored row by row.
void multiply(const std::vector<float>& w, const float* x, int cols, float* y, int rows) {
  for (int r = 0; r < rows; ++r) y[r] = dot(w.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols), x, cols);
}

void rms_norm(const std::vector<float>& weight, float eps, const float* x, float* y) {
  const int n = static_cast<int>(weight.size());
  const float scale = 1.0f / std::sqrt(dot(x, x, n) / static_cast<float>(n) + eps);
  for (int i = 0; i < n; ++i) y[i] = x[i] * scale * weight[static_cast<std::size_t>(i)];
}

// Rotary position: turns each pair (x[i], x[i + half]) by an angle that depends on the position.
void rotate(float* x, const float* cos, const float* sin, int half) {
  for (int i = 0; i < half; ++i) {
    const float a = x[i], b = x[i + half];
    x[i] = a * cos[i] - b * sin[i];
    x[i + half] = a * sin[i] + b * cos[i];
  }
}

std::size_t z(int v) { return static_cast<std::size_t>(v); }

}  // namespace

FloatModel::FloatModel(const std::string& dir, int context) : cfg_(ModelConfig::from_hf_json(dir + "/config.json")), context_(context) {
  if (context < 1 || context > cfg_.max_context) throw Error("context must be between 1 and " + std::to_string(cfg_.max_context));
  const SafeTensors st(dir + "/model.safetensors");
  const auto h = static_cast<std::uint64_t>(cfg_.hidden), f = static_cast<std::uint64_t>(cfg_.intermediate), kv = static_cast<std::uint64_t>(cfg_.kv_dim());
  auto w = std::make_shared<Weights>();
  w->embedding = load(st, "model.embed_tokens.weight", {static_cast<std::uint64_t>(cfg_.vocab), h});
  w->final_norm = load(st, "model.norm.weight", {h});
  for (int i = 0; i < cfg_.layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    Layer l;
    l.attn_norm = load(st, p + "input_layernorm.weight", {h});
    l.q = load(st, p + "self_attn.q_proj.weight", {h, h});
    l.k = load(st, p + "self_attn.k_proj.weight", {kv, h});
    l.v = load(st, p + "self_attn.v_proj.weight", {kv, h});
    l.o = load(st, p + "self_attn.o_proj.weight", {h, h});
    l.ffn_norm = load(st, p + "post_attention_layernorm.weight", {h});
    l.gate = load(st, p + "mlp.gate_proj.weight", {f, h});
    l.up = load(st, p + "mlp.up_proj.weight", {f, h});
    l.down = load(st, p + "mlp.down_proj.weight", {h, f});
    w->layers.push_back(std::move(l));
  }
  weights_ = std::move(w);
  keys_.resize(z(cfg_.layers) * z(context_) * z(cfg_.kv_dim()));
  values_.resize(keys_.size());
  const int half = cfg_.head_dim() / 2;
  for (int pos = 0; pos < context_; ++pos)
    for (int i = 0; i < half; ++i) {
      const double angle = pos * std::pow(static_cast<double>(cfg_.rope_theta), -static_cast<double>(i) / half);
      cos_.push_back(static_cast<float>(std::cos(angle)));
      sin_.push_back(static_cast<float>(std::sin(angle)));
    }
}

void FloatModel::truncate(int n) {
  if (n < 0 || n > pos_) throw Error("cannot truncate to " + std::to_string(n) + " tokens");
  pos_ = n;
}

void FloatModel::attention(const Layer& layer, int index, std::vector<float>& x, int n) {
  const int h = cfg_.hidden, d = cfg_.head_dim(), kv = cfg_.kv_dim(), share = cfg_.heads / cfg_.kv_heads;
  float* keys = keys_.data() + z(index) * z(context_) * z(kv);
  float* values = values_.data() + z(index) * z(context_) * z(kv);
  std::vector<float> normed(z(h)), q(z(h)), out(z(h)), projected(z(h)), weights(z(context_));
  for (int t = 0; t < n; ++t) {
    const int pos = pos_ + t;
    float* xt = x.data() + z(t) * z(h);
    const float* cos = cos_.data() + z(pos) * z(d / 2);
    const float* sin = sin_.data() + z(pos) * z(d / 2);
    rms_norm(layer.attn_norm, cfg_.norm_eps, xt, normed.data());
    multiply(layer.q, normed.data(), h, q.data(), h);
    float* k = keys + z(pos) * z(kv);
    multiply(layer.k, normed.data(), h, k, kv);
    multiply(layer.v, normed.data(), h, values + z(pos) * z(kv), kv);
    for (int i = 0; i < cfg_.heads; ++i) rotate(q.data() + i * d, cos, sin, d / 2);
    for (int i = 0; i < cfg_.kv_heads; ++i) rotate(k + i * d, cos, sin, d / 2);

    std::fill(out.begin(), out.end(), 0.0f);
    for (int head = 0; head < cfg_.heads; ++head) {
      const int kv_offset = head / share * d;
      // How well does this token's query match the key of every token so far (itself included)?
      float largest = -INFINITY;
      for (int p = 0; p <= pos; ++p) {
        weights[z(p)] = dot(q.data() + head * d, keys + z(p) * z(kv) + kv_offset, d) / std::sqrt(static_cast<float>(d));
        largest = std::max(largest, weights[z(p)]);
      }
      float sum = 0;
      for (int p = 0; p <= pos; ++p) sum += weights[z(p)] = std::exp(weights[z(p)] - largest);
      // Collect their values in proportion.
      for (int p = 0; p <= pos; ++p) {
        const float w = weights[z(p)] / sum;
        const float* v = values + z(p) * z(kv) + kv_offset;
        for (int i = 0; i < d; ++i) out[z(head * d + i)] += w * v[i];
      }
    }
    multiply(layer.o, out.data(), h, projected.data(), h);
    for (int i = 0; i < h; ++i) xt[i] += projected[z(i)];
  }
}

void FloatModel::feed_forward(const Layer& layer, std::vector<float>& x, int n) const {
  const int h = cfg_.hidden, f = cfg_.intermediate;
  std::vector<float> normed(z(h)), gate(z(f)), up(z(f)), down(z(h));
  for (int t = 0; t < n; ++t) {
    float* xt = x.data() + z(t) * z(h);
    rms_norm(layer.ffn_norm, cfg_.norm_eps, xt, normed.data());
    multiply(layer.gate, normed.data(), h, gate.data(), f);
    multiply(layer.up, normed.data(), h, up.data(), f);
    for (int i = 0; i < f; ++i) up[z(i)] *= gate[z(i)] / (1.0f + std::exp(-gate[z(i)]));  // SiLU(gate) * up
    multiply(layer.down, up.data(), f, down.data(), h);
    for (int i = 0; i < h; ++i) xt[i] += down[z(i)];
  }
}

std::vector<float> FloatModel::forward(std::span<const std::int32_t> tokens, bool all) {
  const int n = static_cast<int>(tokens.size()), h = cfg_.hidden;
  if (n == 0) throw Error("forward needs at least one token");
  if (n > context_ - pos_) throw Error("the context is full");
  std::vector<float> x(z(n) * z(h));
  for (int t = 0; t < n; ++t) {
    const int id = tokens[z(t)];
    if (id < 0 || id >= cfg_.vocab) throw Error("token id is outside the vocabulary");
    std::copy_n(weights_->embedding.data() + z(id) * z(h), h, x.data() + z(t) * z(h));
  }
  for (int i = 0; i < cfg_.layers; ++i) {
    attention(weights_->layers[z(i)], i, x, n);
    feed_forward(weights_->layers[z(i)], x, n);
  }
  pos_ += n;
  const int first = all ? 0 : n - 1;
  std::vector<float> logits(z(n - first) * z(cfg_.vocab)), normed(z(h));
  for (int t = first; t < n; ++t) {
    rms_norm(weights_->final_norm, cfg_.norm_eps, x.data() + z(t) * z(h), normed.data());
    multiply(weights_->embedding, normed.data(), h, logits.data() + z(t - first) * z(cfg_.vocab), cfg_.vocab);
  }
  return logits;
}

}  // namespace pllm
