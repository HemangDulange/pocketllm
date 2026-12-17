#include <cmath>
#include <map>

#include "sampler.h"
#include "test.h"

using pllm::Sampler;
using pllm::SamplingOptions;

// The kept tokens and their probabilities must equal those of transformers' own classes.
static void matches_transformers() {
  test::Reader ref(test::data_dir + "/sampling.bin");
  const auto cases = ref.get<std::uint32_t>();
  CHECK(cases >= 36);
  for (std::uint32_t i = 0; i < cases; ++i) {
    SamplingOptions o;
    o.temperature = ref.get<float>();
    o.top_k = static_cast<int>(ref.get<std::uint32_t>());
    o.top_p = ref.get<float>();
    const auto logits = ref.array<float>(64), expected = ref.array<float>(64);
    Sampler sampler(64, 1);
    std::vector<float> got(64);
    float last = 2;
    for (const auto& c : sampler.distribution(logits, o)) {
      got[static_cast<std::size_t>(c.id)] = c.p;
      CHECK(c.p <= last);
      last = c.p;
    }
    for (std::size_t k = 0; k < 64; ++k) {
      CHECK((got[k] == 0) == (expected[k] == 0));
      CHECK(std::abs(got[k] - expected[k]) < 1e-5f);
    }
  }
}

static void frequencies() {
  std::vector<float> logits(100);
  std::mt19937 rng(5);
  for (float& l : logits) l = static_cast<float>(rng() % 1000) / 250.0f;
  const SamplingOptions o{0.8f, 30, 0.9f};
  Sampler sampler(100, 42), other(100, 0);
  const auto d = other.distribution(logits, o);
  std::map<int, int> seen;
  const int draws = 200000;
  for (int i = 0; i < draws; ++i) ++seen[sampler.sample(logits, o)];
  CHECK(seen.size() == d.size());
  double chi2 = 0;
  for (const auto& c : d) {
    const double expected = c.p * static_cast<double>(draws);
    chi2 += (seen[c.id] - expected) * (seen[c.id] - expected) / expected;
  }
  // Chi-square with k degrees of freedom has mean k and variance 2k.
  const double k = static_cast<double>(d.size()) - 1;
  CHECK_MSG(chi2 < k + 5 * std::sqrt(2 * k), std::to_string(chi2));
}

static void body() {
  matches_transformers();
  frequencies();
  const std::vector<float> logits{1, 5, 5, -2};
  Sampler a(4, 9), b(4, 9);
  CHECK(a.sample(logits, {}) == 1);  // ties go to the smaller id
  for (int i = 0; i < 100; ++i) CHECK(a.sample(logits, {1.0f, 0, 1.0f}) == b.sample(logits, {1.0f, 0, 1.0f}));
  CHECK(a.distribution(logits, {1.0f, 1, 1.0f}).size() == 1);
  CHECK(test::throws([&] { a.sample(std::vector<float>(3), {}); }));
  for (const SamplingOptions& bad : {SamplingOptions{-1.0f, 0, 1.0f}, {NAN, 0, 1.0f}, {1.0f, -1, 1.0f}, {1.0f, 0, 0.0f}, {1.0f, 0, 1.1f}, {1.0f, 0, NAN}})
    CHECK(test::throws([&] { bad.check(); }));
  SamplingOptions{0.7f, 40, 0.9f}.check();
  CHECK(pllm::Random(0).next() == 0xE220A8397B1DCDAFu);  // published first value of splitmix64
}
TEST_MAIN(body)
