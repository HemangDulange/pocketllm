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
    for (const auto& c : sampler.distribution(logits, o)) got[static_cast<std::size_t>(c.id)] = c.p;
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
  for (int i = 0; i < draws; ++i) ++seen[sampler.sample(logits, o, static_cast<std::uint64_t>(i))];
  CHECK(seen.size() == d.size());
  double chi2 = 0;
  for (const auto& c : d) {
    const double expected = c.p * static_cast<double>(draws);
    chi2 += (seen[c.id] - expected) * (seen[c.id] - expected) / expected;
  }
  // Neighbouring places must be independent: count how often the same token comes twice in a row.
  double same = 0, expected_same = 0;
  for (int i = 0; i + 1 < draws; ++i) same += sampler.sample(logits, o, static_cast<std::uint64_t>(i)) == sampler.sample(logits, o, static_cast<std::uint64_t>(i) + 1);
  for (const auto& c : d) expected_same += static_cast<double>(c.p) * c.p;
  CHECK(std::abs(same / draws - expected_same) < 5 * std::sqrt(expected_same / draws));
  // Chi-square with k degrees of freedom has mean k and variance 2k.
  const double k = static_cast<double>(d.size()) - 1;
  CHECK_MSG(chi2 < k + 5 * std::sqrt(2 * k), std::to_string(chi2));
}

static void body() {
  matches_transformers();
  frequencies();
  const std::vector<float> logits{1, 5, 5, -2};
  Sampler a(4, 9), b(4, 9), c(4, 10);
  CHECK(a.sample(logits, {}, 0) == 1);  // ties go to the smaller id
  int different = 0;
  for (std::uint64_t i = 100; i > 0; --i) {
    CHECK(a.sample(logits, {1.0f, 0, 1.0f}, i) == b.sample(logits, {1.0f, 0, 1.0f}, i));
    different += a.sample(logits, {1.0f, 0, 1.0f}, i) != c.sample(logits, {1.0f, 0, 1.0f}, i);
  }
  CHECK(different > 20);  // another seed gives another text

  // Tokens outside the mask never come, and the rest keep their proportions.
  pllm::TokenMask mask(4);
  mask.set(0), mask.set(2);
  CHECK(a.sample(logits, {}, 0, &mask) == 2);
  double p2 = 0;
  for (const auto& x : a.distribution(logits, {1.0f, 0, 1.0f}, &mask)) {
    CHECK(x.id == 0 || x.id == 2);
    if (x.id == 2) p2 = x.p;
  }
  CHECK(std::abs(p2 - 1 / (1 + std::exp(-4.0))) < 1e-6);
  mask.clear();
  CHECK(test::throws([&] { a.sample(logits, {}, 0, &mask); }, "no token is allowed"));
  CHECK(a.distribution(logits, {1.0f, 1, 1.0f}).size() == 1);
  CHECK(test::throws([&] { a.sample(std::vector<float>(3), {}, 0); }));
  for (const SamplingOptions& bad : {SamplingOptions{-1.0f, 0, 1.0f}, {NAN, 0, 1.0f}, {1.0f, -1, 1.0f}, {1.0f, 0, 0.0f}, {1.0f, 0, 1.1f}, {1.0f, 0, NAN}})
    CHECK(test::throws([&] { bad.check(); }));
  SamplingOptions{0.7f, 40, 0.9f}.check();
}
TEST_MAIN(body)
