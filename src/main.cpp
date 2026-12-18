// The pocketllm command line program.
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "args.h"
#include "chat.h"
#include "engine.h"
#include "error.h"
#include "mapped_file.h"
#include "model_file.h"
#include "perplexity.h"
#include "speed.h"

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

struct MemoryOptions {
  EngineOptions wanted;
  std::size_t limit;

  explicit MemoryOptions(Args& args) {
    wanted.context = args.integer("--context", wanted.context);
    const int max_ram = args.integer("--max-ram", 700);
    if (max_ram < 1) throw Error("--max-ram needs a positive number of megabytes");
    limit = static_cast<std::size_t>(max_ram) * kMegabyte;
    wanted.threads = args.integer("--threads", ThreadPool::default_size());
    wanted.batch = args.integer("--batch", wanted.batch);
  }
};

// Prints the memory plan and shrinks the context if needed.
EngineOptions plan_memory(const MemoryOptions& memory, std::span<const ModelFile* const> models) {
  const auto& [wanted, limit] = memory;
  const EngineOptions options = fit_to_memory(models, wanted, limit);
  std::fputs(describe_memory(models, options, limit).c_str(), stderr);
  if (options.context < wanted.context)
    std::fprintf(stderr, "The context was reduced from %d to %d tokens.\n", wanted.context, options.context);
  return options;
}

int perplexity_command(const std::string& text, Args& args) {
  const int tokens = args.integer("--tokens", 16384);
  const int window = args.integer("--window", 1024);
  const int threads = args.integer("--threads", ThreadPool::default_size());
  const std::string path = args.positional("model file");
  args.done();
  const ModelFile model(path);
  const Tokenizer tokenizer = model.tokenizer();
  const std::vector<std::int32_t> ids = tokenizer.encode(MappedFile(text).text());
  const PerplexityResult r = measure_perplexity(model, ids, tokens, window, threads);
  std::printf("%s perplexity %.4f over %d tokens, %.1f tokens/s, peak memory %s\n", format_name(model.format()), r.perplexity, r.tokens, r.tokens_per_second,
              megabytes(peak_memory()).c_str());
  return 0;
}

int bench_command(Args& args) {
  const std::string text = args.option("--perplexity", "");
  if (!text.empty()) return perplexity_command(text, args);
  const int prompt = args.integer("--prompt", 128);
  const int generate = args.integer("--generate", 64);
  const int runs = args.integer("--runs", 3);
  const bool profile = args.flag("--profile");
  const bool speculation = args.flag("--speculation");
  const std::string draft_path = args.option("--draft", "");
  const MemoryOptions memory(args);
  const std::string path = args.positional("model file");
  args.done();
  const ModelFile model(path);
  if (speculation) {
    const std::optional<ModelFile> draft = draft_path.empty() ? std::nullopt : std::optional<ModelFile>(std::in_place, draft_path);
    std::vector<const ModelFile*> both{&model};
    if (draft) both.push_back(&*draft);
    print_speculation_speed(model, draft ? &*draft : nullptr, plan_memory(memory, both), generate);
    std::printf("peak memory %s\n", megabytes(peak_memory()).c_str());
    return 0;
  }
  const ModelFile* const models[] = {&model};
  Engine engine(model, plan_memory(memory, models));
  Profile times;
  if (profile) engine.profile = &times;
  const SpeedResult r = measure_speed(engine, prompt, generate, runs);
  std::printf("prompt %.1f tokens/s, generation %.1f tokens/s, first token after %.3f s (%d prompt + %d new tokens, median of %d, %s kernels, %d threads), peak memory %s\n", r.prompt,
              r.generation, r.first_token, prompt, generate, runs, best_kernels().name, memory.wanted.threads, megabytes(peak_memory()).c_str());
  if (profile) {
    const std::pair<const char*, double> parts[] = {
        {"token lookup", times.embed},     {"normalization", times.norm},        {"attention matrices", times.attention_matrices}, {"cache and rotation", times.cache},
        {"attention scores", times.attend}, {"feed-forward matrices", times.ffn_matrices}, {"output layer", times.logits}};
    double total = 0;
    for (const auto& [name, s] : parts) total += s;
    for (const auto& [name, s] : parts) std::printf("  %-24s %5.1f%%\n", name, 100 * s / total);
  }
  return 0;
}

int chat_command(Args& args) {
  ReplyOptions reply;
  reply.sampling.temperature = static_cast<float>(args.number("--temperature", 0.7));
  reply.sampling.top_k = args.integer("--top-k", 40);
  reply.sampling.top_p = static_cast<float>(args.number("--top-p", 0.95));
  reply.max_tokens = args.integer("--max-tokens", reply.max_tokens);
  reply.sampling.check();
  const int seed = args.integer("--seed", 1);
  const std::string system = args.option("--system", std::string(Tokenizer::kDefaultSystem));
  const std::string draft_path = args.option("--draft", "");
  const Speculation speculation = parse_speculation(args.option("--speculation", "auto"));
  const std::string schema_path = args.option("--schema", "");
  MemoryOptions memory(args);
  if (speculation != Speculation::Off) memory.wanted.logit_rows = kMaxGuesses + 1;
  const std::string path = args.positional("model file");
  args.done();
  std::optional<Schema> schema;
  if (!schema_path.empty()) reply.schema = &schema.emplace(Json::parse(MappedFile(schema_path).text()));
  const ModelFile model(path);
  const std::optional<ModelFile> draft = draft_path.empty() ? std::nullopt : std::optional<ModelFile>(std::in_place, draft_path);
  std::vector<const ModelFile*> models{&model};
  if (draft) models.push_back(&*draft);
  const EngineOptions options = plan_memory(memory, models);
  const Tokenizer tokenizer = model.tokenizer();
  Engine engine(model, options);
  std::optional<Engine> draft_engine;
  if (draft) draft_engine.emplace(*draft, options);
  Chat chat(engine, draft ? &*draft_engine : nullptr, tokenizer, static_cast<std::uint64_t>(seed), speculation);
  std::vector<ChatMessage> messages{{"system", system}};
  std::fputs("Type a message and press Enter. An empty line ends the chat.\n", stderr);
  for (std::string line; std::fputs("> ", stderr), std::getline(std::cin, line) && !line.empty();) {
    messages.push_back({"user", line});
    std::string text;
    const Reply r = chat.reply(messages, reply, [&](std::int32_t id) {
      const std::string_view piece = tokenizer.token_bytes(id);
      text += piece;
      std::fwrite(piece.data(), 1, piece.size(), stdout);
      std::fflush(stdout);
      return true;
    });
    std::puts("");
    if (r.dropped_messages > 0) std::fprintf(stderr, "(context full: the oldest %d messages were left out)\n", r.dropped_messages);
    messages.push_back({"assistant", text});
  }
  std::fprintf(stderr, "peak memory: %s\n", megabytes(peak_memory()).c_str());
  return 0;
}

constexpr const char* kUsage =
    "usage:\n"
    "  pocketllm chat [--max-ram MB] [--context TOKENS] [--system TEXT] [--temperature T] [--top-k K] [--top-p P]\n"
    "                 [--max-tokens N] [--seed N] [--threads N] [--draft SMALL_MODEL.pllm] [--schema SCHEMA.json]\n"
    "                 [--speculation auto|draft|lookup|off] MODEL.pllm\n"
    "  pocketllm convert [--format q4|q8|float] MODEL_FOLDER OUTPUT.pllm\n"
    "  pocketllm bench [--prompt N] [--generate N] [--runs N] [--profile] [--threads N] [--batch N] [--max-ram MB]\n"
    "                  [--context TOKENS] MODEL.pllm\n"
    "  pocketllm bench --speculation [--draft SMALL_MODEL.pllm] [--generate N] MODEL.pllm\n"
    "  pocketllm bench --perplexity TEXT_FILE [--tokens N] [--window N] [--threads N] MODEL.pllm\n";

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      std::fputs(kUsage, stderr);
      return 2;
    }
    Args args(argc, argv);
    const std::string command = args.positional("command");
    if (command == "chat") return chat_command(args);
    if (command == "convert") return convert_command(args);
    if (command == "bench") return bench_command(args);
    throw Error("unknown command \"" + command + "\"");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
