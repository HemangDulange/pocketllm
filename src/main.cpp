// The pocketllm command line program.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#include "args.h"
#include "engine.h"
#include "error.h"
#include "mapped_file.h"
#include "model_file.h"
#include "perplexity.h"

using namespace pllm;

namespace {

int convert_command(Args& args) {
  const ModelFormat format = parse_format(args.option("--format", "q4"));
  const std::string from = args.positional("folder with config.json, tokenizer.json and model.safetensors");
  const std::string to = args.positional("output file");
  args.done();
  convert_model(from, to, format, [](int done, int total) {
    std::fprintf(stderr, "\rconverting: %d%%", done * 100 / total);
    if (done == total) std::fprintf(stderr, "\n");
  });
  const ModelFile file(to);
  std::printf("%s: %s, %s\n", to.c_str(), format_name(file.format()), megabytes(file.file_size()).c_str());
  std::printf("peak memory: %s\n", megabytes(peak_memory()).c_str());
  return 0;
}

int bench_command(Args& args) {
  const std::string text = args.option("--perplexity", "");
  const int tokens = args.integer("--tokens", 16384);
  const int window = args.integer("--window", 1024);
  const std::string path = args.positional("model file");
  args.done();
  if (text.empty()) throw Error("bench needs --perplexity FILE");
  const ModelFile model(path);
  const Tokenizer tokenizer = model.tokenizer();
  const std::vector<std::int32_t> ids = tokenizer.encode(MappedFile(text).text());
  const PerplexityResult r = measure_perplexity(model, ids, tokens, window);
  std::printf("%s perplexity %.4f over %d tokens, %.1f tokens/s, peak memory %s\n", format_name(model.format()), r.perplexity, r.tokens, r.tokens_per_second,
              megabytes(peak_memory()).c_str());
  return 0;
}

constexpr const char* kUsage =
    "usage:\n"
    "  pocketllm convert [--format q4|q8|float] MODEL_FOLDER OUTPUT.pllm\n"
    "  pocketllm bench --perplexity TEXT_FILE [--tokens N] [--window N] MODEL.pllm\n";

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      std::fputs(kUsage, stderr);
      return 2;
    }
    const std::string command = argv[1];
    Args args(argc - 2, argv + 2);
    if (command == "convert") return convert_command(args);
    if (command == "bench") return bench_command(args);
    throw Error("unknown command \"" + command + "\"");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
