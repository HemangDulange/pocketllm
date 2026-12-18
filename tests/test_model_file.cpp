// Our own file format: conversion, loading, and refusal of damaged files.
#include "engine.h"
#include "float_model.h"
#include "model_file.h"
#include "tiny_model.h"

using namespace pllm;

static void body() {
  const test::TempDir temp;
  const test::TinyModel tiny(temp, "tiny");
  const Tokenizer original = Tokenizer::from_hf_json(tiny.dir + "/tokenizer.json");
  std::string bytes;
  const std::string path = temp.file("tiny ü.pllm");
  for (const ModelFormat format : {ModelFormat::Float, ModelFormat::Q8, ModelFormat::Q4}) {
    convert_model(tiny.dir, path, format);
    const ModelFile file(path);
    CHECK(file.format() == format && file.config().hidden == 64 && file.layers().size() == 2);
    CHECK(file.verify().empty());
    CHECK(file.tokenizer().to_bytes() == original.to_bytes());
    CHECK(file.file_size() == std::filesystem::file_size(std::filesystem::path(std::u8string(path.begin(), path.end()))));
    int files = 0;
    for ([[maybe_unused]] const auto& entry : std::filesystem::directory_iterator(temp.path)) ++files;
    CHECK(files == 2);  // no temporary files left behind

    // The converted model still computes nearly the same as the float reference.
    FloatModel reference(tiny.dir, 64);
    Engine engine(file, {.context = 64, .batch = 8, .logit_rows = 1, .threads = 1});
    std::vector<std::int32_t> tokens;
    for (int i = 0; i < 40; ++i) tokens.push_back(i * 997 % 49152);
    const auto expected = reference.forward(tokens);
    const auto got = engine.forward(tokens, Logits::Last);
    double error = 0, size = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      error += (got[i] - expected[i]) * static_cast<double>(got[i] - expected[i]);
      size += static_cast<double>(expected[i]) * expected[i];
    }
    const double relative = std::sqrt(error / size), limit = format == ModelFormat::Float ? 1e-3 : format == ModelFormat::Q8 ? 0.05 : 0.25;
    std::printf("%s: relative logit error %.5f\n", format_name(format), relative);
    CHECK(relative < limit);
    bytes = test::read_file(path);
  }

  // Damage: cut off, changed header, changed tokenizer, changed tensor.
  const std::string bad = temp.file("bad.pllm");
  auto load = [&](const std::string& b) {
    test::write_file(bad, b);
    const ModelFile f(bad);
    return f.verify().size();
  };
  for (const std::size_t n : {std::size_t{0}, std::size_t{7}, std::size_t{255}, std::size_t{256}, std::size_t{5000}, bytes.size() / 2, bytes.size() - 1})
    CHECK(test::throws([&] { load(bytes.substr(0, n)); }, "cannot load"));
  CHECK(test::throws([&] { load(bytes + "x"); }, "incomplete"));
  CHECK(test::throws([&] { load("GGUF" + bytes.substr(4)); }, "not a PocketLLM model file"));
  const std::size_t header_end = 256 + original.to_bytes().size();
  std::mt19937 rng(4);
  for (int i = 0; i < 300; ++i) {
    std::string b = bytes;
    const std::size_t p = i < 96 ? static_cast<std::size_t>(i) : rng() % header_end;
    b[p] = static_cast<char>(b[p] ^ (1 << rng() % 8));
    CHECK_MSG(test::throws([&] { load(b); }), "changed byte " + std::to_string(p));
  }
  std::string b = bytes;
  b[b.size() - 1000] = static_cast<char>(b[b.size() - 1000] + 1);
  CHECK(load(b) == 1);

  // Conversion errors leave no file behind.
  const std::string out = temp.file("never.pllm");
  CHECK(test::throws([&] { convert_model(temp.file("missing"), out, ModelFormat::Q8); }, "cannot open"));
  std::string config = test::read_file(tiny.dir + "/config.json");
  config.replace(config.find(":96"), 3, ":128");
  test::write_file(tiny.dir + "/config.json", config);
  CHECK(test::throws([&] { convert_model(tiny.dir, out, ModelFormat::Q4); }, "unexpected type or shape"));
  CHECK(!std::filesystem::exists(out) && !std::filesystem::exists(out + ".part") && !std::filesystem::exists(out + ".q8.part"));
  CHECK(test::throws([] { parse_format("q5"); }, "q4, q8 or float"));
}
TEST_MAIN(body)
