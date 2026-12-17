#pragma once
// The plain float32 version of the model: one thread, no tricks, easy to read.
//
// It is the reference that the fast engine is checked against, and the speed baseline.
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "model_config.h"

namespace pllm {

class FloatModel {
 public:
  // Copies share the weights but have a conversation of their own.
  // Reads config.json and model.safetensors from a Hugging Face model folder.
  FloatModel(const std::string& dir, int context);

  const ModelConfig& config() const { return cfg_; }
  int position() const { return pos_; }
  // Forgets everything after the first n tokens.
  void truncate(int n);

  // Appends tokens to the conversation. Returns the logits (one per vocabulary entry) that follow
  // the last token, or, with all = true, those that follow each token, one row after the other.
  std::vector<float> forward(std::span<const std::int32_t> tokens, bool all = false);

 private:
  struct Layer {
    std::vector<float> attn_norm, q, k, v, o, ffn_norm, gate, up, down;
  };
  struct Weights {
    std::vector<float> embedding, final_norm;
    std::vector<Layer> layers;
  };
  void attention(const Layer& layer, int index, std::vector<float>& x, int n);
  void feed_forward(const Layer& layer, std::vector<float>& x, int n) const;

  ModelConfig cfg_;
  int context_;
  int pos_ = 0;
  std::shared_ptr<const Weights> weights_;
  std::vector<float> keys_, values_;  // [layer][position][kv_dim]
  std::vector<float> cos_, sin_;      // [position][head_dim / 2]
};

}  // namespace pllm
