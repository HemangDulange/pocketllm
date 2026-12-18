// The 4-bit model must predict text almost as well as the original weights.
#include <cmath>

#include "perplexity.h"
#include "test.h"
#include "tokenizer.h"

static void body() {
  auto perplexity = [](const char* format) {
    const pllm::ModelFile file(test::models_dir + "/135M-" + format + ".pllm");
    const auto ids = file.tokenizer().encode(test::read_file(test::data_dir + "/wikitext2-test.txt").substr(0, 40000));
    return pllm::measure_perplexity(file, ids, 4096, 1024, 2).perplexity;
  };
  const double original = perplexity("float"), q8 = perplexity("q8"), q4 = perplexity("q4");
  std::printf("perplexity: float %.3f, q8 %.3f, q4 %.3f (%+.1f%%)\n", original, q8, q4, 100 * (q4 / original - 1));
  CHECK(q8 < original * 1.02);
  CHECK(q4 < original * 1.10);

  const std::vector<float> logits{0.0f, std::log(3.0f), -1000.0f};
  CHECK(std::abs(pllm::negative_log_likelihood(logits, 1) - std::log(4.0 / 3.0)) < 1e-6);
}
TEST_MAIN(body)
