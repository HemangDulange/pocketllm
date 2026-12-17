// Loads the two downloaded models and checks that damaged copies are refused.
#include "json.h"
#include "safetensors.h"
#include "test.h"

static void body() {
  for (const std::string size : {"135M", "360M"}) {
    const std::string dir = test::models_dir + "/SmolLM2-" + size + "-Instruct/";
    const pllm::SafeTensors st(dir + "model.safetensors");
    const pllm::Json config = pllm::Json::parse(test::read_file(dir + "config.json"));
    const auto hidden = static_cast<std::uint64_t>(config.at("hidden_size").as_int());
    const auto vocab = static_cast<std::uint64_t>(config.at("vocab_size").as_int());
    const auto layers = static_cast<std::uint64_t>(config.at("num_hidden_layers").as_int());
    CHECK(st.tensors().size() == layers * 9 + 2);
    CHECK((st.info("model.embed_tokens.weight").shape == std::vector<std::uint64_t>{vocab, hidden}));
    std::uint64_t parameters = 0;
    for (const auto& t : st.tensors()) {
      CHECK(t.dtype == "BF16");
      parameters += t.size / 2;
    }
    CHECK(parameters == (size == "135M" ? 134515008u : 361821120u));
  }

  const std::string path = test::models_dir + "/SmolLM2-135M-Instruct/model.safetensors";
  std::string head(1 << 20, '\0');
  std::ifstream(path, std::ios::binary).read(head.data(), static_cast<std::streamsize>(head.size()));
  const test::TempDir dir;
  const std::string copy = dir.file("cut.safetensors");
  test::write_file(copy, head);
  CHECK(test::throws([&] { pllm::SafeTensors{copy}; }, "outside the file"));
  test::write_file(copy, std::string_view(head).substr(0, 10000));
  CHECK(test::throws([&] { pllm::SafeTensors{copy}; }, "cut off inside the header"));
  head[4000] = '\0';
  test::write_file(copy, head);
  CHECK(test::throws([&] { pllm::SafeTensors{copy}; }, "JSON error"));
}
TEST_MAIN(body)
