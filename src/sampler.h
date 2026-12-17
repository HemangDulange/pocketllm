#pragma once
// Turns logits into the next token: greedy, temperature, top-k and top-p.
#include <cstdint>
#include <span>
#include <vector>

namespace pllm {

// A small random generator (splitmix64) with the same output on every platform.
class Random {
 public:
  explicit Random(std::uint64_t seed) : state_(seed) {}
  std::uint64_t next() {
    std::uint64_t x = state_ += 0x9E3779B97F4A7C15u;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9u;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBu;
    return x ^ (x >> 31);
  }
  double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }  // in [0, 1)

 private:
  std::uint64_t state_;
};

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

class Sampler {
 public:
  // All working memory is allocated here, once.
  Sampler(int vocab, std::uint64_t seed) : random_(seed), work_(static_cast<std::size_t>(vocab)) {}

  std::int32_t sample(std::span<const float> logits, const SamplingOptions& options);

  // The final distribution: the kept tokens, most likely first, with probabilities adding up to 1.
  // The result stays valid until the next call.
  std::span<const Candidate> distribution(std::span<const float> logits, const SamplingOptions& options);
  static std::int32_t pick(std::span<const Candidate> candidates, double uniform);

  static std::int32_t argmax(std::span<const float> logits);
  Random& random() { return random_; }

 private:
  Random random_;
  std::vector<Candidate> work_;
};

}  // namespace pllm
