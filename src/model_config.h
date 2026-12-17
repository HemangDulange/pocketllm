#pragma once
#include <string>

namespace pllm {

// The shape of a Llama-style model, read from its config.json.
struct ModelConfig {
  int vocab = 0;
  int hidden = 0;        // size of the vector that represents one token
  int intermediate = 0;  // size of the feed-forward layer
  int layers = 0;
  int heads = 0;
  int kv_heads = 0;      // fewer than heads: several query heads share one key/value head
  int max_context = 0;
  float rope_theta = 0;
  float norm_eps = 0;

  int head_dim() const { return hidden / heads; }
  int kv_dim() const { return kv_heads * head_dim(); }

  // Throws Error if the numbers are not a model that this engine can run.
  void check() const;
  static ModelConfig from_hf_json(const std::string& path);
};

}  // namespace pllm
