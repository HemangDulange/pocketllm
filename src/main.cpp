// The pocketllm command line program: chat, serve, convert, bench and inspect.
#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "args.h"
#include "assistant.h"
#include "embedded.h"
#include "error.h"
#include "mapped_file.h"
#include "perplexity.h"
#include "server.h"
#include "speed.h"

using namespace pllm;

namespace {

constexpr const char* kUsage =
    "PocketLLM runs small language models on an ordinary computer.\n"
    "\n"
    "  pocketllm chat [options] MODEL.pllm      talk to a model in this window\n"
    "  pocketllm serve [options] MODEL.pllm     start a web page and an OpenAI-style server on this computer\n"
    "  pocketllm convert [--format q4|q8|float] MODEL_FOLDER OUTPUT.pllm\n"
    "                                           convert a downloaded SmolLM2 model\n"
    "  pocketllm bench [options] MODEL.pllm     measure speed and memory\n"
    "  pocketllm inspect [--verify] [--text TEXT] MODEL.pllm\n"
    "                                           show what is inside a model file\n"
    "\n"
    "options for convert:\n"
    "  --no-calibration      round q4 weights without looking at their effect (faster, but worse)\n"
    "options for chat, serve and bench:\n"
    "  --max-ram MB          never use more memory than this (default 700)\n"
    "  --context TOKENS      how much text the model can look back on (default 2048)\n"
    "  --threads N           processor threads (default: all, at most 8)\n"
    "  --draft MODEL.pllm    a smaller model that guesses ahead\n"
    "options for chat and serve:\n"
    "  --speculation KIND    auto, lookup, draft or off (default auto)\n"
    "options for chat:\n"
    "  --system TEXT --temperature T --top-k K --top-p P --max-tokens N --seed N\n"
    "  --schema FILE.json    answer only with JSON that follows this schema\n"
    "options for serve:\n"
    "  --port N              (default 8080)\n"
    "  --open                open the page in the browser\n"
    "options for bench:\n"
    "  --prompt N --generate N --runs N --batch N --profile\n"
    "  --speculation         compare the kinds of speculation\n"
    "  --perplexity FILE [--tokens N] [--window N] [--score-from N]   measure quality on a text\n";

void print_to_stderr(const std::string& s) { std::fputs(s.c_str(), stderr); }

AssistantOptions read_memory_options(Args& args) {
  AssistantOptions o;
  o.engine.context = args.integer("--context", o.engine.context);
  o.engine.threads = args.integer("--threads", ThreadPool::default_size());
  o.engine.batch = args.integer("--batch", o.engine.batch);
  o.draft_path = args.option("--draft", "");
  const int max_ram = args.integer("--max-ram", 700);
  if (max_ram < 1) throw Error("--max-ram needs a positive number of megabytes");
  o.max_ram = static_cast<std::size_t>(max_ram) * kMegabyte;
  return o;
}

int chat_command(Args& args) {
  AssistantOptions o = read_memory_options(args);
  o.speculation = parse_speculation(args.option("--speculation", "auto"));
  const int seed = args.integer("--seed", 1);
  o.seed = static_cast<std::uint64_t>(seed);
  ReplyOptions reply;
  reply.sampling.temperature = static_cast<float>(args.number("--temperature", 0.7));
  reply.sampling.top_k = args.integer("--top-k", 40);
  reply.sampling.top_p = static_cast<float>(args.number("--top-p", 0.95));
  reply.max_tokens = args.integer("--max-tokens", reply.max_tokens);
  reply.sampling.check();
  const std::string system = args.option("--system", std::string(Tokenizer::kDefaultSystem));
  const std::string schema_path = args.option("--schema", "");
  o.model_path = args.positional("model file");
  args.done();
  std::optional<Schema> schema;
  if (!schema_path.empty()) reply.schema = &schema.emplace(Json::parse(MappedFile(schema_path).text()));

  Assistant assistant(o, print_to_stderr);
  const std::vector<ChatMessage> start{{"system", system}};
  std::vector<ChatMessage> messages = start;
  print_to_stderr("\nType a message and press Enter. /new starts a new chat, /exit ends the program.\n");
  for (std::string line; print_to_stderr("\n> "), std::getline(std::cin, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    if (line == "/exit") break;
    if (line == "/new") {
      messages = start;
      continue;
    }
    messages.push_back({"user", line});
    std::string text;
    try {
      const Reply r = assistant.chat().reply(messages, reply, [&](std::int32_t id) {
        const std::string_view piece = assistant.tokenizer().token_bytes(id);
        text += piece;
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        return true;
      });
      std::puts("");
      if (r.dropped_messages > 0) std::fprintf(stderr, "(the context was full, so the oldest %d messages were left out)\n", r.dropped_messages);
      messages.push_back({"assistant", text});
    } catch (const Error& e) {
      std::fprintf(stderr, "error: %s\n", e.what());
      messages.pop_back();  // the chat goes on without this message
    }
  }
  std::fprintf(stderr, "\npeak memory: %s\n", megabytes(peak_memory()).c_str());
  return 0;
}

std::atomic<Server*> running_server = nullptr;

int serve_command(Args& args) {
  AssistantOptions o = read_memory_options(args);
  o.speculation = parse_speculation(args.option("--speculation", "auto"));
  const int port = args.integer("--port", 8080);
  if (port < 0 || port > 65535) throw Error("--port must be between 0 and 65535");
  const bool open = args.flag("--open");
  o.model_path = args.positional("model file");
  args.done();
  Assistant assistant(o, print_to_stderr);
  Server server(assistant, web_page(), port);
  const std::string address = "http://127.0.0.1:" + std::to_string(server.port());
  std::printf("PocketLLM is ready at %s\nPress Ctrl+C to stop.\n", address.c_str());
  std::fflush(stdout);
  running_server = &server;
  const auto stop = [](int) {
    if (Server* s = running_server) s->stop();
  };
  std::signal(SIGINT, stop);
  std::signal(SIGTERM, stop);
  if (open) {
#ifdef _WIN32
    const std::string command = "start \"\" " + address;
#else
    const std::string command = "xdg-open " + address + " >/dev/null 2>&1";
#endif
    if (std::system(command.c_str()) != 0) std::fprintf(stderr, "Please open %s in a browser.\n", address.c_str());
  }
  server.run();
  running_server = nullptr;
  std::fprintf(stderr, "peak memory: %s\n", megabytes(peak_memory()).c_str());
  return 0;
}

int convert_command(Args& args) {
  const ModelFormat format = parse_format(args.option("--format", "q4"));
  const bool calibrate = !args.flag("--no-calibration");
  const std::string from = args.positional("folder with config.json, tokenizer.json and model.safetensors");
  const std::string to = args.positional("output file");
  args.done();
  static int shown = -1;
  convert_model(from, to, format, [](int done, int total) {
    const int percent = done * 100 / total;
    if (percent == shown) return;
    shown = percent;
    std::fprintf(stderr, "\rconverting: %d%%%s", percent, percent == 100 ? "\n" : "");
  }, calibrate);
  const ModelFile file(to);
  std::printf("%s: %s, %s\n", to.c_str(), format_name(file.format()), megabytes(file.file_size()).c_str());
  std::printf("peak memory: %s\n", megabytes(peak_memory()).c_str());
  return 0;
}

int perplexity_command(const std::string& text, Args& args) {
  const int tokens = args.integer("--tokens", 16384);
  const int window = args.integer("--window", 1024);
  const int score_from = args.integer("--score-from", 0);
  const int threads = args.integer("--threads", ThreadPool::default_size());
  const std::string path = args.positional("model file");
  args.done();
  const ModelFile model(path);
  const Tokenizer tokenizer = model.tokenizer();
  const std::vector<std::int32_t> ids = tokenizer.encode(MappedFile(text).text());
  const PerplexityResult r = measure_perplexity(model, ids, tokens, window, threads, score_from);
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
  const AssistantOptions o = read_memory_options(args);
  const std::string path = args.positional("model file");
  args.done();
  if (!o.draft_path.empty() && !speculation) throw Error("bench uses --draft only together with --speculation");
  const ModelFile model(path);
  const std::optional<ModelFile> draft = o.draft_path.empty() ? std::nullopt : std::optional<ModelFile>(std::in_place, o.draft_path);
  std::vector<const ModelFile*> models{&model};
  if (draft) models.push_back(&*draft);
  const EngineOptions options = fit_to_memory(models, o.engine, o.max_ram);
  print_to_stderr(describe_memory(models, options, o.max_ram));
  if (speculation) {
    print_speculation_speed(model, draft ? &*draft : nullptr, options, generate);
    std::printf("peak memory %s\n", megabytes(peak_memory()).c_str());
    return 0;
  }
  Engine engine(model, options);
  Profile times;
  if (profile) engine.profile = &times;
  const SpeedResult r = measure_speed(engine, prompt, generate, runs);
  std::printf("prompt %.1f tokens/s, generation %.1f tokens/s, first token after %.3f s (%d prompt + %d new tokens, median of %d, %s kernels, %d threads), peak memory %s\n", r.prompt,
              r.generation, r.first_token, prompt, generate, runs, best_kernels().name, options.threads, megabytes(peak_memory()).c_str());
  if (profile) {
    const std::pair<const char*, double> parts[] = {{"token lookup", times.embed},
                                                    {"normalization", times.norm},
                                                    {"attention matrices", times.attention_matrices},
                                                    {"cache and rotation", times.cache},
                                                    {"attention scores", times.attend},
                                                    {"feed-forward matrices", times.ffn_matrices},
                                                    {"output layer", times.logits}};
    double total = 0;
    for (const auto& [name, s] : parts) total += s;
    for (const auto& [name, s] : parts) std::printf("  %-24s %5.1f%%\n", name, 100 * s / total);
  }
  return 0;
}

int inspect_command(Args& args) {
  const bool verify = args.flag("--verify");
  const std::string text = args.option("--text", "");
  const std::string path = args.positional("model file");
  args.done();
  const ModelFile file(path);
  const ModelConfig& c = file.config();
  long long parameters = 0;
  std::size_t bytes[4] = {};
  for (const TensorEntry& t : file.tensors()) {
    parameters += static_cast<long long>(t.rows) * t.cols;
    bytes[static_cast<std::size_t>(t.type)] += t.size;
  }
  std::printf("file          %s, format %s\n", megabytes(file.file_size()).c_str(), format_name(file.format()));
  std::printf("parameters    %.1f million in %zu tensors\n", static_cast<double>(parameters) / 1e6, file.tensors().size());
  for (const WeightType t : {WeightType::F32, WeightType::BF16, WeightType::Q8, WeightType::Q4})
    if (bytes[static_cast<std::size_t>(t)]) std::printf("  as %-8s %s\n", type_name(t), megabytes(bytes[static_cast<std::size_t>(t)]).c_str());
  std::printf("layers        %d, hidden size %d, feed-forward size %d\n", c.layers, c.hidden, c.intermediate);
  std::printf("attention     %d heads of size %d, sharing %d key/value heads\n", c.heads, c.head_dim(), c.kv_heads);
  std::printf("vocabulary    %d tokens\n", c.vocab);
  std::printf("context       up to %d tokens\n", c.max_context);
  const ModelFile* const models[] = {&file};
  EngineOptions options;
  options.context = std::min(options.context, c.max_context);
  std::printf("%s", describe_memory(models, options, 700 * kMegabyte).c_str());
  if (!text.empty()) {
    const Tokenizer tokenizer = file.tokenizer();
    const std::vector<std::int32_t> ids = tokenizer.encode(text);
    std::printf("%zu tokens:\n", ids.size());
    for (const std::int32_t id : ids) std::printf("  %6d  %s\n", id, Json(std::string(tokenizer.token_bytes(id))).dump().c_str());
  }
  if (verify) {
    const std::vector<std::string> damaged = file.verify();
    for (const std::string& name : damaged) std::printf("DAMAGED: %s\n", name.c_str());
    std::printf("%s\n", damaged.empty() ? "all tensors are intact" : "convert or download this model again");
    return damaged.empty() ? 0 : 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Args args(argc, argv);
    if (args.empty() || args.flag("--help")) {
      std::fputs(kUsage, stdout);
      return argc < 2 ? 2 : 0;
    }
    const std::string command = args.positional("command");
    if (command == "chat") return chat_command(args);
    if (command == "serve") return serve_command(args);
    if (command == "convert") return convert_command(args);
    if (command == "bench") return bench_command(args);
    if (command == "inspect") return inspect_command(args);
    throw Error("unknown command \"" + command + "\". Run pocketllm --help to see all commands.");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
