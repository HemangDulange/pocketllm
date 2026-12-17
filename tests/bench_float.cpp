// Speed of the plain float model, the baseline for all later speed-ups.
// Usage: bench_float MODEL_FOLDER
#include <chrono>
#include <cstdio>

#include "float_model.h"
#include "sampler.h"

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  pllm::FloatModel model(argv[1], 512);
  using Clock = std::chrono::steady_clock;
  const std::vector<std::int32_t> prompt(64, 253);
  const auto a = Clock::now();
  auto logits = model.forward(prompt);
  const auto b = Clock::now();
  const int n = 32;
  for (int i = 0; i < n; ++i) {
    const std::int32_t id = pllm::Sampler::argmax(logits);
    logits = model.forward({&id, 1});
  }
  const auto c = Clock::now();
  const auto seconds = [](auto d) { return std::chrono::duration<double>(d).count(); };
  std::printf("float32 baseline, 1 thread: prompt %.2f tokens/s, generation %.2f tokens/s\n", static_cast<double>(prompt.size()) / seconds(b - a), n / seconds(c - b));
}
