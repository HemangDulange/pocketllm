#pragma once
#include <cstdint>
#include <span>

#include "model_file.h"

namespace pllm {

struct PerplexityResult {
  double perplexity = 0;  // lower is better: how many equally likely next words the model hesitates between
  int tokens = 0;         // number of predictions measured
  double tokens_per_second = 0;
};

// Reads `tokens` tokens of `ids` in separate windows and measures how well each next token was
// predicted. Predictions made from fewer than `score_from` + 1 tokens are not counted: llama.cpp
// leaves out the first half of each window that way.
PerplexityResult measure_perplexity(const ModelFile& model, std::span<const std::int32_t> ids, int tokens, int window, int threads, int score_from = 0);

// -log(probability) that these logits give to `target`.
double negative_log_likelihood(std::span<const float> logits, std::int32_t target);

}  // namespace pllm
