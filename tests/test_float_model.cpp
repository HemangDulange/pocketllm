// The float model must reproduce transformers: same logits, same greedy text. Argument: 135M or 360M.
#include <atomic>
#include <mutex>
#include <thread>

#include "float_model.h"
#include "model_reference.h"
#include "sampler.h"

using pllm::FloatModel;

// See DECISIONS.md for why this tolerance is right.
static constexpr double kTolerance = 5e-4;

struct Result {
  double worst = 0;
  int compared = 0;
  bool greedy_equal = true, uncached_equal = true;
};

static Result compare(const test::ModelReference& ref, std::size_t index, FloatModel& model) {
  Result result;
  const auto& p = ref.prompts[index];
  const std::size_t new_tokens = test::kFewer ? 4 : 100;
  std::vector<std::int32_t> all = p.prompt;
  model.truncate(0);
  std::vector<float> logits = model.forward(all);
  std::vector<std::int32_t> greedy;
  while (true) {
    for (const auto& l : p.logits)
      if (l.fed == all.size()) {
        result.worst = std::max(result.worst, ref.difference(l, logits));
        ++result.compared;
      }
    greedy.push_back(pllm::Sampler::argmax(logits));
    if (greedy.size() == new_tokens) break;
    all.push_back(greedy.back());
    logits = model.forward({&all.back(), 1});
  }
  result.greedy_equal = std::equal(greedy.begin(), greedy.end(), p.greedy.begin());

  // Without the cache: the whole text again from scratch must give the very same bits.
  model.truncate(0);
  if (index % 10 == 0 && all.size() < 300) {
    const std::vector<float> every = model.forward(all, true);
    result.uncached_equal = std::equal(logits.begin(), logits.end(), every.end() - static_cast<std::ptrdiff_t>(logits.size()));
    for (std::size_t t = 0; t < new_tokens; ++t) {
      const std::span<const float> row(every.data() + (p.prompt.size() - 1 + t) * logits.size(), logits.size());
      result.uncached_equal &= pllm::Sampler::argmax(row) == greedy[t];
    }
  } else {
    result.uncached_equal = model.forward(all) == logits;
  }
  return result;
}

static void body() {
  const std::string dir = test::models_dir + "/SmolLM2-" + test::argument + "-Instruct";
  const test::ModelReference ref(test::argument);
  CHECK(ref.prompts.size() >= 50);
  FloatModel model(dir, 2048);
  CHECK(test::throws([&] { model.forward({}); }));
  CHECK(test::throws([&] { model.forward(std::vector<std::int32_t>{49152}); }, "vocabulary"));
  CHECK(test::throws([&] { model.forward(std::vector<std::int32_t>(2049, 5)); }, "context is full"));
  CHECK(test::throws([&] { model.truncate(1); }));

  // Two prompts at a time, to use both cores of a small machine.
  std::atomic<std::size_t> next = 0;
  Result total;
  std::mutex mutex;
  auto work = [&] {
    FloatModel own = model;
    const std::size_t step = test::kFewer ? 17 : 1;
    for (std::size_t i = next.fetch_add(step); i < ref.prompts.size(); i = next.fetch_add(step)) {
      if (test::kFewer && ref.prompts[i].prompt.size() > 60) continue;
      const Result r = compare(ref, i, own);
      const std::lock_guard lock(mutex);
      total.worst = std::max(total.worst, r.worst);
      total.compared += r.compared;
      CHECK_MSG(r.worst <= kTolerance, "prompt " + std::to_string(i) + " differs by " + std::to_string(r.worst));
      CHECK_MSG(r.greedy_equal, "greedy text of prompt " + std::to_string(i));
      CHECK_MSG(r.uncached_equal, "cached and uncached results of prompt " + std::to_string(i));
    }
  };
  std::thread helper(work);
  work();
  helper.join();
  std::printf("%s: %d logit vectors compared, largest difference %.2e\n", test::argument.c_str(), total.compared, total.worst);
}
TEST_MAIN(body)
