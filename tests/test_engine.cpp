// The engine on real models: close to transformers, independent of how tokens are fed, no
// allocation while running, and conversations that outgrow the context.
#include <atomic>
#include <cstdlib>
#include <new>

#include "chat.h"
#include "engine.h"
#include "model_reference.h"

static std::atomic<long> allocations = 0;
// Not inlined, because GCC would otherwise see malloc and delete side by side and warn.
#define NOINLINE __attribute__((noinline))
NOINLINE void* operator new(std::size_t n) {
  ++allocations;
  if (void* p = std::malloc(n)) return p;
  throw std::bad_alloc();
}
NOINLINE void operator delete(void* p) noexcept { std::free(p); }
NOINLINE void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using namespace pllm;
using Ids = std::vector<std::int32_t>;

static std::string model_path(const char* format) { return test::models_dir + "/135M-" + format + ".pllm"; }

// With the original weights, only the half-precision cache and the order of sums differ from transformers.
static void matches_transformers() {
  const ModelFile file(model_path("float"));
  Engine engine(file, {.context = 2048, .batch = 32, .logit_rows = 1, .threads = 2});
  const test::ModelReference ref("135M");
  double worst = 0;
  int steps = 0, agree = 0;
  for (std::size_t i = 0; i < ref.prompts.size(); i += test::kFewer ? 26 : 4) {
    const auto& p = ref.prompts[i];
    Ids all = p.prompt;
    all.insert(all.end(), p.greedy.begin(), p.greedy.end());
    for (const auto& l : p.logits) {
      engine.truncate(std::min(engine.position(), 0));
      const auto logits = engine.forward(std::span(all).first(l.fed), Logits::Last);
      worst = std::max(worst, ref.difference(l, logits));
      agree += Sampler::argmax(logits) == all[l.fed];
      ++steps;
    }
  }
  std::printf("float file against transformers: largest logit difference %.4f, %d of %d next tokens equal\n", worst, agree, steps);
  CHECK(worst < 0.05);
  CHECK(agree == steps);
}

static void feeding_does_not_matter(const ModelFile& file, const Ids& tokens) {
  const std::size_t vocab = static_cast<std::size_t>(file.config().vocab);
  const int n = static_cast<int>(tokens.size());
  Engine one(file, {.context = n, .batch = 1, .logit_rows = 1, .threads = 1});
  std::vector<float> expected;
  for (const std::int32_t id : tokens) {
    const auto l = one.forward({&id, 1}, Logits::Last);
    expected.insert(expected.end(), l.begin(), l.end());
  }
  for (const int batch : {2, 7, 32, 64}) {
    Engine engine(file, {.context = n + 100, .batch = batch, .logit_rows = n, .threads = 1});
    const auto all = engine.forward(tokens, Logits::All);
    CHECK_MSG(std::equal(all.begin(), all.end(), expected.begin(), expected.end()), "batch " + std::to_string(batch));
    engine.truncate(n / 2);
    const auto last = engine.forward(std::span(tokens).subspan(tokens.size() / 2), Logits::Last);
    CHECK(std::equal(last.begin(), last.end(), expected.end() - static_cast<std::ptrdiff_t>(vocab)));
  }
  for (const int threads : {2, 3, 8}) {
    Engine engine(file, {.context = n, .batch = 32, .logit_rows = n, .threads = threads});
    const auto all = engine.forward(tokens, Logits::All);
    CHECK_MSG(std::equal(all.begin(), all.end(), expected.begin(), expected.end()), std::to_string(threads) + " threads");
  }
}

static void no_allocations(const ModelFile& file, const Ids& tokens) {
  Engine engine(file, {.context = 512, .batch = 32, .logit_rows = 1, .threads = 3});
  Sampler sampler(file.config().vocab, 1);
  auto logits = engine.forward(tokens, Logits::Last);
  const long before = allocations;
  for (int i = 0; i < 20; ++i) {
    const std::int32_t id = sampler.sample(logits, {0.8f, 40, 0.95f}, static_cast<std::uint64_t>(i));
    logits = engine.forward({&id, 1}, Logits::Last);
  }
  engine.truncate(0);
  engine.forward(tokens, Logits::Last);
  CHECK_MSG(allocations == before, std::to_string(allocations - before) + " allocations");
}

static void errors(const ModelFile& file) {
  Engine engine(file, {.context = 8, .batch = 4, .logit_rows = 2, .threads = 1});
  CHECK(test::throws([&] { engine.forward({}, Logits::Last); }));
  CHECK(test::throws([&] { engine.forward(Ids(9, 5), Logits::Last); }, "context is full"));
  CHECK(test::throws([&] { engine.forward(Ids{-1}, Logits::Last); }, "vocabulary"));
  CHECK(test::throws([&] { engine.forward(Ids(3, 5), Logits::All); }, "too many tokens"));
  CHECK(test::throws([&] { engine.truncate(1); }));
  CHECK(engine.forward(Ids(8, 5), Logits::None).empty());
  CHECK(test::throws([&] { Engine(file, {.context = 1 << 20, .batch = 1, .logit_rows = 1}); }, "context"));
}

static void fits_memory(const ModelFile& file) {
  const ModelFile* const models[] = {&file};
  const EngineOptions full;
  CHECK(fit_to_memory(models, full, 700 * kMegabyte).context == 2048);
  const std::size_t needed = Engine::plan(file, full).total() + kProgramMemory;
  CHECK(fit_to_memory(models, full, needed).context == 2048);
  const EngineOptions less = fit_to_memory(models, full, needed - 1);
  CHECK(less.context < 2048 && less.context >= 1984);
  CHECK(Engine::plan(file, less).total() + kProgramMemory <= needed - 1);
  CHECK(test::throws([&] { fit_to_memory(models, full, 100 * kMegabyte); }, "not enough memory"));
  CHECK(describe_memory(models, full, 700 * kMegabyte).find("total") != std::string::npos);
}

static void long_conversation(const ModelFile& file, const Tokenizer& tokenizer) {
  Engine engine(file, {.context = 256, .batch = 32, .logit_rows = 1, .threads = 2});
  Chat chat(engine, nullptr, tokenizer, 1, Speculation::Off);
  std::vector<ChatMessage> messages{{"system", "You are Zork, the talking toaster."}};
  const std::string start = tokenizer.decode(tokenizer.encode_chat(messages, false));
  ReplyOptions options;
  options.max_tokens = 48;
  int dropped = 0;
  for (int turn = 0; turn < (test::kFewer ? 6 : 12); ++turn) {
    const std::string question = "Question number " + std::to_string(turn) + ": tell me something about the number " + std::to_string(turn * 37) + ".";
    messages.push_back({"user", question});
    const Reply r = chat.reply(messages, options, [](std::int32_t) { return true; });
    const std::string seen = tokenizer.decode(chat.generator().text());
    CHECK(seen.starts_with(start));
    CHECK(seen.find(question) != std::string::npos);
    CHECK(chat.generator().text().size() <= 257 && static_cast<int>(chat.generator().text().size()) == engine.position() + 1);
    // As long as nothing was dropped, everything up to the last answer is still in memory.
    if (turn > 0 && r.dropped_messages == 0) CHECK(r.reused_tokens > r.prompt_tokens / 2);
    CHECK((seen.find("Question number 0:") != std::string::npos) == (r.dropped_messages == 0));
    CHECK(r.dropped_messages % 2 == 0);
    dropped = r.dropped_messages;
    messages.push_back({"assistant", tokenizer.decode(r.tokens)});
  }
  CHECK(dropped > 0);

  // The context also fills up in the middle of a reply. The unfinished reply must be kept.
  options.max_tokens = 400;
  options.sampling = {1.5f, 0, 1.0f};
  std::vector<ChatMessage> story{messages[0], {"user", "Hi there, how are you today?"}, {"assistant", "Fine, thank you! I am toasting bread."}, {"user", "Write a very long story about a dragon."}};
  bool dropped_midway = false, filled = false;
  for (int attempt = 0; attempt < 20 && !(dropped_midway && filled); ++attempt) {
    const Reply r = chat.reply(story, options, [](std::int32_t) { return true; });
    const std::string seen = tokenizer.decode(chat.generator().text());
    CHECK(seen.starts_with(start));
    CHECK(seen.find("dragon.") != std::string::npos);
    if (r.dropped_messages > 0) {
      dropped_midway = true;
      CHECK(seen.find("Hi there") == std::string::npos);
      CHECK(seen.find(tokenizer.decode({r.tokens.begin(), r.tokens.begin() + 20})) != std::string::npos);
    }
    filled |= r.finish == Finish::ContextFull;
  }
  CHECK(dropped_midway && filled);

  std::string huge;
  for (int i = 0; i < 300; ++i) huge += "word ";
  CHECK(test::throws([&] { chat.reply({{"user", huge}}, {}, [](std::int32_t) { return true; }); }, "too long"));
  CHECK(test::throws([&] { chat.reply({{"system", "x"}}, {}, [](std::int32_t) { return true; }); }, "no message"));
}

static void body() {
  const ModelFile file(model_path("q4"));
  const Tokenizer tokenizer = file.tokenizer();
  const Ids tokens = tokenizer.encode("The little engine reads one word at a time, or many at once, and in 2024 it must never matter which way it was done.");
  matches_transformers();
  feeding_does_not_matter(file, tokens);
  feeding_does_not_matter(ModelFile(model_path("q8")), tokens);
  no_allocations(file, tokens);
  errors(file);
  fits_memory(file);
  long_conversation(file, tokenizer);
}
TEST_MAIN(body)
