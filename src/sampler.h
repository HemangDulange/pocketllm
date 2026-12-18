#pragma once
// Turns logits into the next token: greedy, temperature, top-k and top-p.
#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace pllm {

struct SamplingOptions {
  float temperature = 0.0f;  // 0 = greedy: always take the most likely token
  int top_k = 0;             // keep only the k most likely tokens; 0 = off
  float top_p = 1.0f;        // keep the smallest set of tokens whose probability reaches p; 1 = off

  bool greedy() const { return temperature == 0.0f; }
  void check() const;  // throws Error on values that make no sense
};

struct Candidate {
  std::int32_t id;
  float p;
};

// One bit per token: may it come next?
class TokenMask {
 public:
  explicit TokenMask(int vocab) : bits_((static_cast<std::size_t>(vocab) + 63) / 64) {}
  bool operator[](std::int32_t id) const { return bits_[static_cast<std::size_t>(id) / 64] >> (id % 64) & 1; }
  void set(std::int32_t id) { bits_[static_cast<std::size_t>(id) / 64] |= std::uint64_t{1} << (id % 64); }
  void clear() { std::fill(bits_.begin(), bits_.end(), 0); }

 private:
  std::vector<std::uint64_t> bits_;
};

class Sampler {
 public:
  // All working memory is allocated here, once.
  Sampler(int vocab, std::uint64_t seed) : seed_(seed), work_(static_cast<std::size_t>(vocab)) {}

  // Chooses the token for place `index` of the output. The random numbers depend only on the seed,
  // the index and the token, not on earlier calls. So asking again gives the same answer, and two
  // similar distributions (a small and a large model) will usually give the same token. This is
  // what makes speculative decoding reproduce normal sampling exactly.
  std::int32_t sample(std::span<const float> logits, const SamplingOptions& options, std::uint64_t index, const TokenMask* allowed = nullptr);

  // The final distribution: the kept tokens with probabilities adding up to 1. With top-p, the most
  // likely token comes first; otherwise the order is not defined. Valid until the next call.
  std::span<const Candidate> distribution(std::span<const float> logits, const SamplingOptions& options, const TokenMask* allowed = nullptr);

  void reseed(std::uint64_t seed) { seed_ = seed; }

  static std::int32_t argmax(std::span<const float> logits, const TokenMask* allowed = nullptr);

 private:
  std::uint64_t seed_;
  std::vector<Candidate> work_;
};

}  // namespace pllm
