// Fills a whole context and checks the real peak memory of this process. Every mode runs in a
// process of its own, because a peak never goes down again.
#include "engine.h"
#include "sampler.h"
#include "test.h"

using namespace pllm;

struct Mode {
  const char* name;
  std::vector<const char*> models;
  std::size_t limit_mb;  // given to fit_to_memory and checked against the measured peak
  bool full_context;     // must the limit allow 2048 tokens?
};

static const Mode kModes[] = {
    {"135M-q4", {"135M-q4"}, 200, true},
    // Does not quite fit: the context has to shrink a little to stay below 200 MB.
    {"135M-q8", {"135M-q8"}, 200, false},
    {"360M-q4", {"360M-q4"}, 400, true},
    {"both-q4", {"360M-q4", "135M-q4"}, 650, true},
    // At 8 bits the 360M weights alone take 385 MB. This mode is for comparisons only and is checked
    // against the default limit; with 400 MB it must refuse to start.
    {"360M-q8", {"360M-q8"}, 700, true},
};

static void body() {
  const Mode* mode = nullptr;
  for (const Mode& m : kModes)
    if (test::argument == m.name) mode = &m;
  if (!mode) throw Error("unknown mode " + test::argument);

  std::vector<std::unique_ptr<ModelFile>> files;
  std::vector<const ModelFile*> pointers;
  for (const char* name : mode->models) pointers.push_back(files.emplace_back(std::make_unique<ModelFile>(test::models_dir + "/" + name + ".pllm")).get());
  EngineOptions options;
  options.threads = 6;  // as on the target laptop
  options.logit_rows = mode->models.size() > 1 ? 9 : 1;  // speculative decoding looks at several tokens at once
  options = fit_to_memory(pointers, options, mode->limit_mb * kMegabyte);
  std::printf("%s", describe_memory(pointers, options, mode->limit_mb * kMegabyte).c_str());
  CHECK((options.context == 2048) == mode->full_context);
  if (test::argument == "360M-q8") CHECK(test::throws([&] { fit_to_memory(pointers, options, 400 * kMegabyte); }, "not enough memory"));

  const Tokenizer tokenizer = pointers[0]->tokenizer();
  const std::string text = test::read_file(test::data_dir + "/wikitext2-test.txt").substr(0, 20000);
  const std::vector<std::int32_t> ids = tokenizer.encode(text);
  Sampler sampler(tokenizer.vocab_size(), 1);
  std::size_t planned = kProgramMemory;
  std::vector<std::unique_ptr<Engine>> engines;
  for (const ModelFile* f : pointers) {
    planned += Engine::plan(*f, options).total();
    Engine& engine = *engines.emplace_back(std::make_unique<Engine>(*f, options));
    const std::size_t prompt = static_cast<std::size_t>(options.context - 40);
    auto logits = engine.forward(std::span(ids).first(prompt), Logits::Last);
    while (engine.position() < engine.context()) {
      const std::int32_t id = sampler.sample(logits, {0.8f, 0, 0.95f}, static_cast<std::uint64_t>(engine.position()));
      logits = engine.forward({&id, 1}, Logits::Last);
    }
    CHECK(engine.position() == options.context);
    engine.truncate(engine.position() - options.logit_rows);
    engine.forward(std::span(ids).first(static_cast<std::size_t>(options.logit_rows)), Logits::All);
  }
  const std::size_t peak = peak_memory();
  std::printf("%s: context %d, measured peak %s, plan %s, limit %zu MB\n", mode->name, options.context, megabytes(peak).c_str(), megabytes(planned).c_str(), mode->limit_mb);
  CHECK_MSG(peak <= mode->limit_mb * kMegabyte, "over the limit");
  CHECK_MSG(peak <= planned, "over the plan");
}
TEST_MAIN(body)
