// Real generations with a schema: every single one must parse and validate.
#include "chat.h"
#include "schemas.h"
#include "test.h"
#include "validate.h"

using namespace pllm;

static void body() {
  const ModelFile file(test::models_dir + "/135M-q4.pllm");
  const Tokenizer tokenizer = file.tokenizer();
  Engine engine(file, {.context = 512, .batch = 32, .logit_rows = kMaxGuesses + 1, .threads = 2});
  Chat chat(engine, nullptr, tokenizer, 5, Speculation::Auto);
  const char* requests[] = {"Describe a person.", "Give me some example data.", "What is the weather like?", "Invent something surprising.", "Write a very long and detailed answer about cooking."};
  int total = 0, cut = 0;
  long tokens = 0;
  for (int round = 0; round < (test::kFewer ? 1 : 11); ++round)
    for (const char* text : test::kSchemas) {
      const Json json = Json::parse(text);
      const Schema schema(json);
      for (const char* request : requests) {
        if (test::kFewer && total % 2 == 0 && request != requests[0]) break;  // one or two per schema under sanitizers
        ReplyOptions options;
        options.schema = &schema;
        // From greedy to almost random, with short and long budgets.
        options.sampling = {static_cast<float>(round % 6) * 0.4f, 0, round % 2 ? 0.95f : 1.0f};
        options.max_tokens = round % 4 == 3 ? 160 : 45 + round * 4;
        const Reply r = chat.reply({{"system", "Answer with JSON that follows this schema: " + std::string(text)}, {"user", request}}, options, [](std::int32_t) { return true; });
        const std::string out = tokenizer.decode(r.tokens);
        bool ok = false;
        try {
          ok = test::valid(Json::parse(out), json, json);
        } catch (const Error& e) {
          std::fprintf(stderr, "%s\n", e.what());
        }
        CHECK_MSG(ok, std::string(text) + "\n  gave: " + out);
        CHECK(static_cast<int>(r.tokens.size()) <= options.max_tokens);
        ++total;
        cut += r.finish == Finish::MaxTokens;
        tokens += static_cast<long>(r.tokens.size());
      }
    }
  std::printf("%d generations, %ld tokens, all checked; %d were completed early because of the token limit\n", total, tokens, cut);
  if (!test::kFewer) CHECK(total >= 1000);

  const Schema person(Json::parse(test::kSchemas[0]));
  ReplyOptions tight;
  tight.schema = &person;
  tight.max_tokens = 5;
  CHECK(test::throws([&] { chat.reply({{"user", "x"}}, tight, [](std::int32_t) { return true; }); }, "not enough room"));
}
TEST_MAIN(body)
