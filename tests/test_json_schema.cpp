// The schema machine without a model: random allowed tokens must always lead to valid JSON.
#include "json_schema.h"
#include "schemas.h"
#include "test.h"
#include "validate.h"

using namespace pllm;

static void random_walks(const Tokenizer& tokenizer, const SortedTokens& sorted) {
  std::mt19937 rng(6);
  int finished_early = 0, total = 0;
  for (const char* text : test::kSchemas) {
    const Json json = Json::parse(text);
    const Schema schema(json);
    for (int round = 0; round < (test::kFewer ? 3 : 25); ++round, ++total) {
      JsonConstraint c(schema, tokenizer, sorted);
      std::string out;
      for (int budget = static_cast<int>(c.completion().size()) + static_cast<int>(rng() % 60); budget > 0 && !c.finished(); --budget) {
        const TokenMask& mask = c.allowed();
        std::vector<std::int32_t> ids;
        for (std::int32_t id = 0; id < tokenizer.vocab_size(); ++id)
          if (mask[id]) ids.push_back(id);
        CHECK(!ids.empty());
        // Prefer short tokens, otherwise the walk is all about strings.
        std::int32_t id = ids[rng() % ids.size()];
        for (int k = 0; k < 3; ++k) {
          const std::int32_t other = ids[rng() % ids.size()];
          if (tokenizer.token_bytes(other).size() < tokenizer.token_bytes(id).size()) id = other;
        }
        if (id == tokenizer.end_of_turn()) {
          CHECK_MSG(test::valid(Json::parse(out), json, json), out);
          ++finished_early;
          break;
        }
        if (c.completion(id).size() + 1 > static_cast<std::size_t>(budget)) break;
        c.accept(id);
        out += tokenizer.token_bytes(id);
        // The text must be completable at every moment.
        const std::string all = out + c.completion();
        bool ok = false;
        try {
          ok = test::valid(Json::parse(all), json, json);
        } catch (const Error& e) {
          std::fprintf(stderr, "%s\n", e.what());
        }
        CHECK_MSG(ok, std::string(text) + "\n  gave: " + all);
      }
      CHECK(c.finished() == c.completion().empty() || !c.completion().empty() || c.allowed()[tokenizer.end_of_turn()]);
    }
  }
  std::printf("%d random walks, %d ended by themselves\n", total, finished_early);
}

// Compares the mask with the plain definition: a token is allowed if its bytes can be read.
static void masks(const Tokenizer& tokenizer, const SortedTokens& sorted) {
  const Schema schema(Json::parse(test::kSchemas[1]));
  JsonConstraint c(schema, tokenizer, sorted);
  for (const std::string piece : {"", "{", "\"title\":", " \"", "Caf\xC3", "\xA9 \\", "n\\u00", "e9", "\", \"tags\":[\"x\"", ",", "\"", "y\"],", "\"done\":", "tr"}) {
    for (const std::int32_t id : tokenizer.encode(piece, false)) c.accept(id);
    const TokenMask& mask = c.allowed();
    for (std::int32_t id = 17; id < tokenizer.vocab_size(); id += 1 + id % 7) {
      bool readable = true;
      try {
        c.completion(id);
      } catch (const Error&) {
        readable = false;
      }
      CHECK_MSG(readable == mask[id], piece + " then " + std::string(tokenizer.token_bytes(id)));
    }
    CHECK(!mask[tokenizer.end_of_turn()] && !c.finished());
  }
  c.accept(tokenizer.encode("ue}", false)[0]);
  CHECK(c.completion() == "}");
}

static void refuses() {
  const std::pair<const char*, const char*> bad[] = {
      {R"(5)", "must be an object"},
      {R"({})", "needs a type"},
      {R"({"type":"str"})", "unknown type"},
      {R"({"type":"string","pattern":"a+"})", "\"pattern\" is not supported"},
      {R"({"type":"string","minLength":5,"maxLength":4})", "minimum is larger"},
      {R"({"type":"string","minLength":-1})", "out of range"},
      {R"({"type":"number","minimum":0})", "\"minimum\" is not supported"},
      {R"({"type":"array"})", "items"},
      {R"({"type":"object","properties":{},"required":["x"]})", "required property \"x\""},
      {R"({"type":"object","additionalProperties":{"type":"string"}})", "additionalProperties"},
      {R"({"enum":[]})", "enum"},
      {R"({"type":"string","enum":[1]})", "right type"},
      {R"({"type":"string","const":1})", "right type"},
      {R"({"anyOf":[]})", "anyOf"},
      {R"({"$ref":"#/$defs/x"})", "cannot find"},
      {R"({"$defs":{"a":{"$ref":"#/$defs/a"}},"$ref":"#/$defs/a"})", "refers directly to itself"},
      {R"({"$defs":{"a":{"anyOf":[{"$ref":"#/$defs/a"},{"type":"null"}]}},"$ref":"#/$defs/a"})", "refers directly to itself"},
      {R"({"$defs":{"a":{"type":"object","properties":{"a":{"$ref":"#/$defs/a"}},"required":["a"]}},"$ref":"#/$defs/a"})", "never ends"},
      {R"({"type":"array","minItems":10000,"items":{"type":"string","minLength":100}})", "too long"},
  };
  for (const auto& [schema, message] : bad) CHECK_MSG(test::throws([&] { Schema{Json::parse(schema)}; }, message), schema);
}

static void body() {
  const Tokenizer tokenizer = Tokenizer::from_hf_json(test::models_dir + "/SmolLM2-135M-Instruct/tokenizer.json");
  const SortedTokens sorted(tokenizer);
  refuses();
  masks(tokenizer, sorted);
  random_walks(tokenizer, sorted);
}
TEST_MAIN(body)
