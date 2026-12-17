#pragma once
// Reads tests/data/logits-*.bin, made by tools/make_model_reference.py.
#include <algorithm>
#include <cmath>
#include <span>

#include "test.h"

namespace test {

struct ReferenceLogits {
  std::uint32_t fed = 0;  // tokens given to the model before these logits
  std::vector<float> sampled, top_values;
  std::vector<std::uint32_t> top_ids;
  double log_sum_exp = 0, norm = 0;
};

struct ReferencePrompt {
  std::vector<std::int32_t> prompt, greedy;
  std::vector<ReferenceLogits> logits;
};

struct ModelReference {
  std::vector<std::uint32_t> sampled_ids;
  std::vector<ReferencePrompt> prompts;

  explicit ModelReference(const std::string& size) {
    Reader r(data_dir + "/logits-" + size + ".bin");
    const auto count = r.get<std::uint32_t>(), new_tokens = r.get<std::uint32_t>(), positions = r.get<std::uint32_t>();
    const auto sampled = r.get<std::uint32_t>();
    sampled_ids = r.array<std::uint32_t>(sampled);
    for (std::uint32_t i = 0; i < count; ++i) {
      ReferencePrompt p;
      p.prompt = r.ids();
      const auto greedy = r.array<std::uint16_t>(new_tokens);
      p.greedy.assign(greedy.begin(), greedy.end());
      for (std::uint32_t k = 0; k < positions; ++k) {
        ReferenceLogits l;
        l.fed = r.get<std::uint32_t>();
        l.sampled = r.array<float>(sampled);
        l.top_ids = r.array<std::uint32_t>(10);
        l.top_values = r.array<float>(10);
        l.log_sum_exp = r.get<double>();
        l.norm = r.get<double>();
        p.logits.push_back(std::move(l));
      }
      prompts.push_back(std::move(p));
    }
    CHECK(r.done());
  }

  // The largest difference between our logits and the stored ones. The two summaries cover the
  // logits that are not stored one by one.
  double difference(const ReferenceLogits& ref, std::span<const float> logits) const {
    double worst = 0;
    for (std::size_t i = 0; i < sampled_ids.size(); ++i) worst = std::max(worst, std::abs(static_cast<double>(logits[sampled_ids[i]]) - static_cast<double>(ref.sampled[i])));
    for (std::size_t i = 0; i < ref.top_ids.size(); ++i) worst = std::max(worst, std::abs(static_cast<double>(logits[ref.top_ids[i]]) - static_cast<double>(ref.top_values[i])));
    const double largest = *std::max_element(logits.begin(), logits.end());
    double exp_sum = 0, squares = 0;
    for (const float v : logits) {
      exp_sum += std::exp(static_cast<double>(v) - largest);
      squares += static_cast<double>(v) * static_cast<double>(v);
    }
    worst = std::max(worst, std::abs(largest + std::log(exp_sum) - ref.log_sum_exp));
    // |norm(a) - norm(b)| <= norm(a - b) <= sqrt(vocabulary) * largest single difference
    return std::max(worst, std::abs(std::sqrt(squares) - ref.norm) / std::sqrt(static_cast<double>(logits.size())));
  }
};

}  // namespace test
