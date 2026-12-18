#include "speed.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <optional>

#include "chat.h"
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

namespace {

struct Task {
  const char* name;
  std::string request;
};

std::vector<Task> tasks() {
  const std::string list = "apples 3, pears 5, plums 12, cherries 40, figs 2, grapes 60, lemons 4, limes 7, melons 1, kiwis 9";
  const std::string code = "def area(width, height):\n    result = width * height\n    return result\n\ndef volume(width, height, depth):\n    result = width * height * depth\n    return result\n";
  return {{"question", "Explain why the sea is salty."},
          {"story", "Write a short story about a fox who learns to sail."},
          {"code", "Write a Python class for a bank account with deposit and withdraw methods."},
          {"rewrite list", "Write this list again, one item per line: " + list},
          {"edit code", "Add a docstring to each function and print the full code again:\n" + code}};
}

}  // namespace

void print_speculation_speed(const ModelFile& model, const ModelFile* draft, EngineOptions options, int tokens) {
  options.logit_rows = kMaxGuesses + 1;
  const Tokenizer tokenizer = model.tokenizer();
  Engine target(model, options);
  std::optional<Engine> small;
  if (draft) small.emplace(*draft, options);
  const std::pair<const char*, Speculation> ways[] = {{"off", Speculation::Off}, {"lookup", Speculation::Lookup}, {"draft", Speculation::Draft}, {"auto", Speculation::Auto}};
  for (const float temperature : {0.0f, 0.7f}) {
    std::printf("%-14s", temperature == 0 ? "greedy" : "temperature 0.7");
    for (const auto& [name, way] : ways)
      if (draft || way != Speculation::Draft) std::printf("  %-22s", name);
    std::printf("\n");
    for (const Task& task : tasks()) {
      std::printf("%-14s", task.name);
      double normal = 0;
      for (const auto& [name, way] : ways) {
        if (way == Speculation::Draft && !draft) continue;
        target.truncate(0);
        if (small) small->truncate(0);
        Chat chat(target, small ? &*small : nullptr, tokenizer, 1, way);
        ReplyOptions reply;
        reply.sampling = {temperature, 40, 0.95f};
        reply.max_tokens = tokens;
        // Reading the prompt is not part of the comparison, so the clock starts at the first token.
        std::chrono::steady_clock::time_point start;
        long count = -1;
        chat.reply({{"user", task.request}}, reply, [&](std::int32_t) {
          if (++count == 0) start = std::chrono::steady_clock::now();
          return true;
        });
        const double speed = static_cast<double>(count) / std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (way == Speculation::Off) normal = speed;
        const GeneratorStats& s = chat.generator().stats();
        char cell[64];
        std::snprintf(cell, sizeof cell, "%5.1f/s %.2fx %3.0f%% right", speed, speed / normal, s.guessed ? 100.0 * static_cast<double>(s.accepted) / static_cast<double>(s.guessed) : 0.0);
        std::printf("  %-22s", cell);
        std::fflush(stdout);
      }
      std::printf("\n");
    }
  }
}

}  // namespace pllm
