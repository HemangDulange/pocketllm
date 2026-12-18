#include "perplexity.h"

#include <algorithm>
#include <chrono>
#include <cmath>

#include "engine.h"
#include "error.h"

namespace pllm {

double negative_log_likelihood(std::span<const float> logits, std::int32_t target) {
  const float largest = *std::max_element(logits.begin(), logits.end());
  double sum = 0;
  for (const float v : logits) sum += std::exp(v - largest);
  return std::log(sum) + largest - logits[static_cast<std::size_t>(target)];
}

PerplexityResult measure_perplexity(const ModelFile& model, std::span<const std::int32_t> ids, int tokens, int window, int threads, int score_from) {
  if (tokens < 2 || window < 2 || score_from < 0 || score_from > window - 2 || static_cast<std::size_t>(tokens) > ids.size()) throw Error("the text is too short for this perplexity test");
  EngineOptions options;
  options.context = window;
  options.logit_rows = options.batch;
  options.threads = threads;
  Engine engine(model, options);
  const std::size_t vocab = static_cast<std::size_t>(model.config().vocab);
  double total = 0;
  PerplexityResult r;
  const auto start = std::chrono::steady_clock::now();
  for (int w = 0; w + window <= tokens; w += window) {
    const auto text = ids.subspan(static_cast<std::size_t>(w), static_cast<std::size_t>(window));
    engine.truncate(0);
    for (std::size_t i = 0; i < text.size(); i += static_cast<std::size_t>(options.batch)) {
      const auto chunk = text.subspan(i, std::min(static_cast<std::size_t>(options.batch), text.size() - i));
      const auto logits = engine.forward(chunk, Logits::All);
      for (std::size_t k = 0; k < chunk.size() && i + k + 1 < text.size(); ++k) {
        if (i + k < static_cast<std::size_t>(score_from)) continue;
        total += negative_log_likelihood(logits.subspan(k * vocab, vocab), text[i + k + 1]);
        ++r.tokens;
      }
    }
  }
  const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
  r.perplexity = std::exp(total / r.tokens);
  r.tokens_per_second = tokens / window * window / elapsed.count();
  return r;
}

}  // namespace pllm
