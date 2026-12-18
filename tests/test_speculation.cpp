// Speculative decoding must not change the output, neither greedy nor sampled, and chats must reuse
// what is already in memory. Argument: greedy or sampled.
#include <chrono>
#include <cmath>
#include <map>

#include "chat.h"
#include "model_reference.h"

using namespace pllm;
using Ids = std::vector<std::int32_t>;

static std::vector<Ids> prompts(const Tokenizer& tokenizer, std::size_t count) {
  std::vector<Ids> all;
  for (const auto& p : test::ModelReference("360M").prompts)
    if (p.prompt.size() < 300) all.push_back(p.prompt);
  const char* tasks[] = {"Write one sentence about ", "List three facts about ", "Repeat this word five times: ", "Write a Python function called ", "What is the opposite of "};
  const char* things[] = {"rivers", "bread", "chess", "winter", "gold", "trains", "bees", "music", "salt", "ladders", "the moon", "paper", "fear", "sailing", "copper"};
  for (const char* thing : things)
    for (const char* task : tasks) all.push_back(tokenizer.encode_chat({{"user", std::string(task) + thing}}, true));
  const std::string wiki = test::read_file(test::data_dir + "/wikitext2-test.txt");
  for (std::size_t at = 5000; all.size() < count; at += 9000) {
    const std::size_t begin = wiki.find(' ', at);
    all.push_back(tokenizer.encode(wiki.substr(begin, wiki.find(' ', begin + 300) - begin)));
  }
  all.resize(count);
  return all;
}

static Ids generate(Generator& g, const Ids& prompt, const SamplingOptions& options, int count) {
  g.start(prompt);
  while (static_cast<int>(g.text().size() - prompt.size()) < count)
    g.step(options, count - static_cast<int>(g.text().size() - prompt.size()), [](std::int32_t) { return true; });
  return {g.text().begin() + static_cast<std::ptrdiff_t>(prompt.size()), g.text().end()};
}

struct Models {
  ModelFile large{test::models_dir + "/360M-q4.pllm"}, small{test::models_dir + "/135M-q4.pllm"};
  EngineOptions options{.context = 512, .batch = 32, .logit_rows = kMaxGuesses + 1, .threads = 2};
  Engine plain{large, options}, target{large, options}, draft{small, options};
};

static void greedy(Models& m, const Tokenizer& tokenizer) {
  const std::size_t count = test::kFewer ? 2 : 200;
  const int tokens = test::kFewer ? 12 : 32;
  Generator normal(m.plain, nullptr, 1, Speculation::Off);
  Generator with_draft(m.target, &m.draft, 1, Speculation::Draft);
  const auto all = prompts(tokenizer, count);
  CHECK(all.size() == count);
  std::vector<Ids> expected;
  double seconds[3] = {};
  auto timed = [&](int slot, Generator& g, const Ids& p) {
    const auto a = std::chrono::steady_clock::now();
    Ids out = generate(g, p, {}, tokens);
    seconds[slot] += std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
    return out;
  };
  for (std::size_t i = 0; i < count; ++i) {
    expected.push_back(timed(0, normal, all[i]));
    CHECK_MSG(timed(1, with_draft, all[i]) == expected[i], "draft, prompt " + std::to_string(i));
  }
  Generator with_lookup(m.target, nullptr, 1, Speculation::Lookup);
  for (std::size_t i = 0; i < count; ++i) CHECK_MSG(timed(2, with_lookup, all[i]) == expected[i], "lookup, prompt " + std::to_string(i));
  Generator automatic(m.target, &m.draft, 1, Speculation::Auto);
  for (std::size_t i = 0; i < count; i += 5) CHECK_MSG(generate(automatic, all[i], {}, tokens) == expected[i], "auto, prompt " + std::to_string(i));
  // With a handful of prompts, as under sanitizers, a right guess of each kind is not certain.
  if (!test::kFewer)
    for (const Generator* g : {&with_draft, &with_lookup}) CHECK(g->stats().accepted > 0 && g->stats().checks < g->stats().tokens);
  std::printf("%zu prompts: draft accepted %ld of %ld guesses, lookup %ld of %ld\n", count, with_draft.stats().accepted, with_draft.stats().guessed, with_lookup.stats().accepted,
              with_lookup.stats().guessed);
  std::printf("seconds: normal %.1f, draft %.1f, lookup %.1f\n", seconds[0], seconds[1], seconds[2]);
}

// With a seed, speculative sampling gives the same text as normal sampling. Over many seeds, the
// tokens must follow the distribution that the model defines, which is computed here directly.
static void sampled(Models& m, const Tokenizer& tokenizer) {
  const SamplingOptions options{1.2f, 20, 0.95f};
  const Ids prompt = tokenizer.encode("My favourite colour is");
  const int seeds = test::kFewer ? 6 : 1500, length = test::kFewer ? 8 : 24;

  std::map<std::int32_t, double> second;  // exact probability of each second token
  Sampler exact(tokenizer.vocab_size(), 0);
  m.plain.truncate(0);
  const auto first = exact.distribution(m.plain.forward(prompt, Logits::Last), options);
  const std::vector<Candidate> firsts(first.begin(), first.end());
  for (const Candidate& a : test::kFewer ? std::vector<Candidate>{} : firsts) {
    m.plain.truncate(static_cast<int>(prompt.size()));
    for (const Candidate& b : exact.distribution(m.plain.forward({&a.id, 1}, Logits::Last), options)) second[b.id] += static_cast<double>(a.p) * static_cast<double>(b.p);
  }

  std::map<std::int32_t, int> seen;
  long accepted = 0, guessed = 0;
  for (int seed = 0; seed < seeds; ++seed) {
    Generator speculative(m.target, &m.draft, static_cast<std::uint64_t>(seed), Speculation::Draft);
    speculative.draft_confidence = 0;  // always guess, so that the test is about guesses
    // The first generated token comes without guesses, the second one is guessed by the draft.
    const Ids out = generate(speculative, prompt, options, seed < 60 ? length : 3);
    ++seen[out[1]];
    accepted += speculative.stats().accepted;
    guessed += speculative.stats().guessed;
    if (seed < (test::kFewer ? 2 : 60)) {
      Generator normal(m.plain, nullptr, static_cast<std::uint64_t>(seed), Speculation::Off);
      CHECK_MSG(generate(normal, prompt, options, length) == out, "seed " + std::to_string(seed));
      Generator lookup(m.target, nullptr, static_cast<std::uint64_t>(seed), Speculation::Lookup);
      CHECK_MSG(generate(lookup, prompt, options, length) == out, "lookup, seed " + std::to_string(seed));
    }
  }
  std::printf("sampling: %ld of %ld guesses accepted\n", accepted, guessed);
  CHECK(accepted > 0 && accepted < guessed);
  if (test::kFewer) return;
  // Chi-square test; rare tokens are put together so that every group expects at least 5.
  double chi2 = 0, rest_expected = 0, rest_seen = 0;
  int groups = 0;
  for (const auto& [id, p] : second) {
    const double expected = p * seeds;
    if (expected >= 5) {
      chi2 += (seen[id] - expected) * (seen[id] - expected) / expected;
      ++groups;
    } else {
      rest_expected += expected;
      rest_seen += seen[id];
    }
  }
  if (rest_expected > 0) chi2 += (rest_seen - rest_expected) * (rest_seen - rest_expected) / rest_expected, ++groups;
  for (const auto& [id, n] : seen) CHECK(second.contains(id));
  // Mean and standard deviation of chi-square with k degrees of freedom are k and sqrt(2k). Five
  // standard deviations would be exceeded by chance less than once in 10,000 runs; the seeds are fixed.
  const double k = groups - 1;
  std::printf("chi-square %.1f for %d groups over %d seeds\n", chi2, groups, seeds);
  CHECK(k >= 8);
  CHECK(chi2 < k + 5 * std::sqrt(2 * k));
}

static void chats(Models& m, const Tokenizer& tokenizer) {
  // The same conversation with and without memory of earlier turns gives the same answers.
  Chat chat(m.target, &m.draft, tokenizer, 1, Speculation::Auto);
  std::vector<ChatMessage> messages;
  for (const char* question : {"Name a fruit.", "And a colour?", "Use both in one sentence."}) {
    messages.push_back({"user", question});
    ReplyOptions options;
    options.max_tokens = test::kFewer ? 6 : 30;
    const Reply r = chat.reply(messages, options, [](std::int32_t) { return true; });
    Chat fresh(m.plain, nullptr, tokenizer, 1, Speculation::Off);
    m.plain.truncate(0);
    CHECK(fresh.reply(messages, options, [](std::int32_t) { return true; }).tokens == r.tokens);
    if (messages.size() > 1) CHECK_MSG(r.reused_tokens > 30, std::to_string(r.reused_tokens));
    messages.push_back({"assistant", tokenizer.decode(r.tokens)});
  }
  // Stopping early must leave a state from which the next reply is still right.
  int n = 0;
  const Reply stopped = chat.reply(messages = {{"user", "Count to ten."}}, {}, [&](std::int32_t) { return ++n < 5; });
  CHECK(stopped.finish == Finish::Stopped && stopped.tokens.size() == 5);
  const Reply again = chat.reply(messages, {}, [&](std::int32_t) { return ++n < 25; });
  CHECK(std::equal(stopped.tokens.begin(), stopped.tokens.end(), again.tokens.begin()));
}

static void body() {
  Models m;
  const Tokenizer tokenizer = m.large.tokenizer();
  if (test::argument == "greedy") {
    greedy(m, tokenizer);
    chats(m, tokenizer);
    CHECK(test::throws([&] { Generator(m.target, nullptr, 1, Speculation::Draft); }, "needs a draft"));
    CHECK(test::throws([] { parse_speculation("x"); }));
  } else {
    sampled(m, tokenizer);
  }
}
TEST_MAIN(body)
