// Converts all models that the other tests need, unless they exist, and checks the converter's memory.
#include "memory.h"
#include "model_file.h"
#include "test.h"

using namespace pllm;

static void body() {
  for (const std::string size : {"135M", "360M"})
    for (const ModelFormat format : {ModelFormat::Float, ModelFormat::Q8, ModelFormat::Q4}) {
      const std::string out = test::models_dir + "/" + size + "-" + format_name(format) + ".pllm";
      bool usable = false;
      if (std::filesystem::exists(out)) {
        try {
          usable = ModelFile(out).verify().empty();
        } catch (const Error& e) {
          std::printf("%s\n", e.what());
        }
      }
      if (usable) continue;
      convert_model(test::models_dir + "/SmolLM2-" + size + "-Instruct", out, format);
      CHECK(ModelFile(out).verify().empty());
      std::printf("converted %s, peak memory so far %s\n", out.c_str(), megabytes(peak_memory()).c_str());
    }
  // Sanitizers keep several bytes of their own for each byte, so there the number means nothing.
  if (!test::kFewer) CHECK_MSG(peak_memory() < 300 * kMegabyte, megabytes(peak_memory()));
}
TEST_MAIN(body)
