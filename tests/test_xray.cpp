// The X-ray view must show the model's real numbers: attention and the guess after each layer agree
// with transformers, and looking inside does not change the result.
#include <cmath>

#include "engine.h"
#include "sampler.h"
#include "test.h"

using namespace pllm;

static void body() {
  const ModelFile file(test::models_dir + "/135M-float.pllm");
  const EngineOptions options{.context = 256, .batch = 16, .logit_rows = 1, .threads = 2};
  Engine engine(file, options), plain(file, options);
  XRay xray(file.config(), 256);
  engine.xray = &xray;

  test::Reader ref(test::data_dir + "/xray-135M.bin");
  const auto texts = ref.get<std::uint32_t>(), layers = ref.get<std::uint32_t>();
  CHECK(texts >= 3 && static_cast<int>(layers) == file.config().layers);
  double worst_attention = 0, worst_p = 0;
  for (std::uint32_t t = 0; t < texts; ++t) {
    const auto ids = ref.ids();
    engine.truncate(0);
    plain.truncate(0);
    const auto logits = engine.forward(ids, Logits::Last);
    const auto expected = plain.forward(ids, Logits::Last);
    CHECK(std::equal(logits.begin(), logits.end(), expected.begin()));
    CHECK(xray.positions == static_cast<int>(ids.size()));
    for (int i = 0; i < static_cast<int>(layers); ++i) {
      const auto attention = ref.array<float>(ids.size());
      const auto guess = ref.get<std::uint32_t>();
      const auto p = ref.get<float>();
      const auto got = xray.layer_attention(i);
      double sum = 0;
      for (std::size_t k = 0; k < ids.size(); ++k) {
        worst_attention = std::max(worst_attention, static_cast<double>(std::abs(got[k] - attention[k])));
        sum += got[k];
      }
      CHECK(std::abs(sum - 1) < 1e-4);
      CHECK_MSG(xray.guess[static_cast<std::size_t>(i)] == static_cast<std::int32_t>(guess), "text " + std::to_string(t) + ", layer " + std::to_string(i));
      worst_p = std::max(worst_p, static_cast<double>(std::abs(xray.guess_p[static_cast<std::size_t>(i)] - p)));
    }
    CHECK(xray.guess.back() == Sampler::argmax(logits));
  }
  CHECK(ref.done());
  std::printf("largest differences from transformers: attention %.1e, probability %.1e\n", worst_attention, worst_p);
  CHECK(worst_attention < 1e-3);
  CHECK(worst_p < 3e-3);
  XRay small(file.config(), 100);
  engine.xray = &small;
  CHECK(test::throws([&] { engine.forward(std::vector<std::int32_t>{5}, Logits::Last); }, "smaller context"));
}
TEST_MAIN(body)
