#include "json.h"
#include "test.h"

using pllm::Json;

static void accepts() {
  const Json j = Json::parse(R"( {"a":[1,-2.5e3,true,false,null],"b":{"c":"x\n\u00e9\ud83d\ude00\\\/"},"":0} )");
  CHECK(j.at("a").as_array().size() == 5);
  CHECK(j.at("a").as_array()[0].as_int() == 1);
  CHECK(j.at("a").as_array()[1].as_double() == -2500.0);
  CHECK(j.at("a").as_array()[4].is_null());
  CHECK(j.at("b").at("c").as_string() == "x\n\xC3\xA9\xF0\x9F\x98\x80\\/");
  CHECK(j.at("").as_int() == 0);
  CHECK(j.find("zzz") == nullptr);
  CHECK(Json::parse("9223372036854775807").as_int() == INT64_MAX);
  CHECK(!Json::parse("9223372036854775808").is_int());
  CHECK(Json::parse("-0").as_double() == 0.0);
  CHECK(Json::parse("1E2").as_double() == 100.0);
  CHECK(Json::parse(j.dump()) == j);
  CHECK(Json("\x01\"\\\t").dump() == "\"\\u0001\\\"\\\\\\t\"");
  std::string nested(200, '[');
  nested += std::string(200, ']');
  CHECK(Json::parse(nested).is_array());
}

static void rejects() {
  for (const char* bad :
       {"", " ", "{", "[", "[1,]", "{\"a\":1,}", "{\"a\"}", "{a:1}", "{\"a\":1 \"b\":2}", "{\"a\":1,\"a\":2}", "01", "1.", ".5", "-", "+1", "1e", "1e999",
        "tru", "nul", "NaN", "\"", "\"\\x\"", "\"\\u12\"", "\"\\u12G4\"", "\"\\ud800\"", "\"\\ud800\\u0041\"", "\"\\udc00\"", "\"\n\"", "1 2", "[1}",
        "\"\xFF\"", "\"\xC0\x80\"", "\"\xED\xA0\x80\"", "\"\xF4\x90\x80\x80\"", "\"\xE2\x82\"", "'a'", "[1 2]", "//c\n1"})
    CHECK_MSG(test::throws([&] { Json::parse(bad); }, "JSON error"), bad);
  CHECK(test::throws([] { Json::parse(std::string(100000, '[')); }, "nested"));
  CHECK(test::throws([] { Json(1).as_string(); }));
  CHECK(test::throws([] { Json("x").as_int(); }));
  CHECK(test::throws([] { Json(1.5).as_int(); }));
  CHECK(test::throws([] { Json::parse("{}").at("k"); }, "\"k\""));
}

// Random edits of a valid document must either parse (and then survive a round trip) or throw Error.
static void fuzz() {
  const std::string base = R"({"a":[1,-2.5e3,true,false,null],"b":{"c":"x\n\u00e9\ud83d\ude00é"},"d":[[],{},""]})";
  std::mt19937 rng(1);
  int parsed = 0;
  for (int i = 0; i < 200000; ++i) {
    std::string s = base;
    for (unsigned k = rng() % 3 + 1; k; --k) {
      const std::size_t p = rng() % s.size();
      if (rng() % 3 == 0) s.erase(p, 1 + rng() % 4);
      else s[p] = static_cast<char>(rng() % 2 ? rng() : static_cast<unsigned>("{}[]\",:\\0e-.u"[rng() % 13]));
      if (s.empty()) s = "0";
    }
    try {
      const Json j = Json::parse(s);
      ++parsed;
      CHECK_MSG(Json::parse(j.dump()) == j, s);
    } catch (const pllm::Error&) {
    }
  }
  CHECK(parsed > 1000);
}

static void body() {
  accepts();
  rejects();
  fuzz();
}
TEST_MAIN(body)
