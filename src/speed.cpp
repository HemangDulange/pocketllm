#include "speed.h"

#include <algorithm>
#include <chrono>

#include "error.h"
#include "sampler.h"

namespace pllm {

SpeedResult measure_speed(Engine& engine, int prompt_tokens, int new_tokens, int runs) {
  if (prompt_tokens < 1 || new_tokens < 1 || runs < 1) throw Error("the speed test needs at least one token and one run");
  if (prompt_tokens + new_tokens > engine.context()) throw Error("the speed test does not fit the context");
  using Clock = std::chrono::steady_clock;
  const auto seconds = [](auto d) { return std::chrono::duration<double>(d).count(); };
  // Speed does not depend on which tokens these are.
  std::vector<std::int32_t> prompt;
  for (int i = 0; i < prompt_tokens; ++i) prompt.push_back((i * 7919 + 100) % engine.model().config().vocab);
  engine.truncate(0);
  engine.forward(std::span(prompt).first(1), Logits::Last);  // brings the weights into memory

  std::vector<double> first, writing;
  for (int r = 0; r < runs; ++r) {
    engine.truncate(0);
    const auto a = Clock::now();
    std::int32_t id = Sampler::argmax(engine.forward(prompt, Logits::Last));
    const auto b = Clock::now();
    for (int i = 0; i < new_tokens; ++i) id = Sampler::argmax(engine.forward({&id, 1}, Logits::Last));
    const auto c = Clock::now();
    first.push_back(seconds(b - a));
    writing.push_back(seconds(c - b));
  }
  const auto median = [](std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  const double f = median(first);
  return {prompt_tokens / f, new_tokens / median(writing), f};
}

}  // namespace pllm
