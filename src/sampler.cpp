#include "sampler.h"

#include <algorithm>
#include <cmath>

#include "error.h"

namespace pllm {
namespace {

// Ties are broken by id, so the result never depends on the sort algorithm.
bool more_likely(const Candidate& a, const Candidate& b) { return a.p != b.p ? a.p > b.p : a.id < b.id; }

}  // namespace

void SamplingOptions::check() const {
  if (!(temperature >= 0.0f && temperature <= 100.0f)) throw Error("temperature must be between 0 and 100");
  if (top_k < 0) throw Error("top-k must not be negative");
  if (!(top_p > 0.0f && top_p <= 1.0f)) throw Error("top-p must be above 0 and at most 1");
}

std::int32_t Sampler::argmax(std::span<const float> logits) {
  return static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

std::span<const Candidate> Sampler::distribution(std::span<const float> logits, const SamplingOptions& options) {
  if (logits.size() != work_.size()) throw Error("sampler was made for another vocabulary size");
  if (options.greedy()) {
    work_[0] = {argmax(logits), 1.0f};
    return {work_.data(), 1};
  }
  std::size_t n = logits.size();
  for (std::size_t i = 0; i < n; ++i) work_[i] = {static_cast<std::int32_t>(i), logits[i]};
  const auto begin = work_.begin();
  if (options.top_k > 0 && static_cast<std::size_t>(options.top_k) < n) {
    n = static_cast<std::size_t>(options.top_k);
    std::nth_element(begin, begin + options.top_k - 1, work_.end(), more_likely);
  }
  const auto kept = std::span(work_).first(n);

  // Softmax with temperature.
  float largest = -INFINITY;
  for (const Candidate& c : kept) largest = std::max(largest, c.p);
  double sum = 0;
  for (Candidate& c : kept) sum += c.p = std::exp((c.p - largest) / options.temperature);
  for (Candidate& c : kept) c.p = static_cast<float>(c.p / sum);

  if (options.top_p < 1.0f) {
    // Tokens below this bound add up to less than 1 - top_p, so none of them can be needed.
    // Dropping them first makes the sort much cheaper.
    const float bound = (1.0f - options.top_p) / static_cast<float>(n) * 0.99f;
    const auto end = std::partition(begin, begin + static_cast<std::ptrdiff_t>(n), [&](const Candidate& c) { return c.p >= bound; });
    std::sort(begin, end, more_likely);
    double total = 0;
    n = 0;
    for (auto it = begin; it != end && total < static_cast<double>(options.top_p); ++it, ++n) total += it->p;
    for (std::size_t i = 0; i < n; ++i) work_[i].p = static_cast<float>(work_[i].p / total);
  } else {
    std::sort(begin, begin + static_cast<std::ptrdiff_t>(n), more_likely);
  }
  return {work_.data(), n};
}

std::int32_t Sampler::pick(std::span<const Candidate> candidates, double uniform) {
  double total = 0;
  for (const Candidate& c : candidates) {
    total += c.p;
    if (uniform < total) return c.id;
  }
  return candidates.front().id;  // rounding left the total just below 1
}

std::int32_t Sampler::sample(std::span<const float> logits, const SamplingOptions& options) {
  const auto candidates = distribution(logits, options);
  return options.greedy() ? candidates[0].id : pick(candidates, random_.uniform());
}

}  // namespace pllm
