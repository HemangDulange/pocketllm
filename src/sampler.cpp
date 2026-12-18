#include "sampler.h"

#include <algorithm>
#include <cmath>

#include "error.h"

namespace pllm {
namespace {

// Ties are broken by id, so the result never depends on the sort algorithm.
bool more_likely(const Candidate& a, const Candidate& b) { return a.p != b.p ? a.p > b.p : a.id < b.id; }

// Scrambles a number so that neighbouring inputs give unrelated outputs (the finalizer of splitmix64).
std::uint64_t scramble(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15u;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9u;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBu;
  return x ^ (x >> 31);
}

}  // namespace

void SamplingOptions::check() const {
  if (!(temperature >= 0.0f && temperature <= 100.0f)) throw Error("temperature must be between 0 and 100");
  if (top_k < 0) throw Error("top-k must not be negative");
  if (!(top_p > 0.0f && top_p <= 1.0f)) throw Error("top-p must be above 0 and at most 1");
}

std::int32_t Sampler::argmax(std::span<const float> logits, const TokenMask* allowed) {
  if (!allowed) return static_cast<std::int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
  std::int32_t best = -1;
  for (std::int32_t i = 0; i < static_cast<std::int32_t>(logits.size()); ++i)
    if ((*allowed)[i] && (best < 0 || logits[static_cast<std::size_t>(i)] > logits[static_cast<std::size_t>(best)])) best = i;
  if (best < 0) throw Error("internal error: no token is allowed here");
  return best;
}

std::span<const Candidate> Sampler::distribution(std::span<const float> logits, const SamplingOptions& options, const TokenMask* allowed) {
  if (logits.size() != work_.size()) throw Error("sampler was made for another vocabulary size");
  if (options.greedy()) {
    work_[0] = {argmax(logits, allowed), 1.0f};
    return {work_.data(), 1};
  }
  std::size_t n = 0;
  for (std::size_t i = 0; i < logits.size(); ++i)
    if (!allowed || (*allowed)[static_cast<std::int32_t>(i)]) work_[n++] = {static_cast<std::int32_t>(i), logits[i]};
  if (n == 0) throw Error("internal error: no token is allowed here");
  const auto begin = work_.begin();
  if (options.top_k > 0 && static_cast<std::size_t>(options.top_k) < n) {
    std::nth_element(begin, begin + options.top_k - 1, begin + static_cast<std::ptrdiff_t>(n), more_likely);
    n = static_cast<std::size_t>(options.top_k);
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
  }
  return {work_.data(), n};
}

std::int32_t Sampler::sample(std::span<const float> logits, const SamplingOptions& options, std::uint64_t index, const TokenMask* allowed) {
  const auto candidates = distribution(logits, options, allowed);
  if (candidates.size() == 1) return candidates[0].id;
  // A race: token i arrives after an exponentially distributed time with rate p(i). The first one
  // to arrive is token i with probability exactly p(i).
  const std::uint64_t place = scramble(seed_ ^ scramble(index));
  std::int32_t winner = -1;
  double best = INFINITY;
  for (const Candidate& c : candidates) {
    if (c.p <= 0) continue;
    const double uniform = (static_cast<double>(scramble(place + static_cast<std::uint64_t>(c.id)) >> 11) + 0.5) * 0x1.0p-53;  // in (0, 1)
    const double arrival = -std::log(uniform) / static_cast<double>(c.p);
    if (arrival < best || (arrival == best && c.id < winner)) best = arrival, winner = c.id;
  }
  return winner;
}

}  // namespace pllm
