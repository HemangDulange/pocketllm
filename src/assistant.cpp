#include "assistant.h"

#include <filesystem>

namespace pllm {

Assistant::Assistant(const AssistantOptions& options, const std::function<void(const std::string&)>& show_plan) : max_ram_(options.max_ram) {
  model_ = options.model_bytes.empty() ? std::make_unique<ModelFile>(options.model_path) : std::make_unique<ModelFile>(options.model_bytes, options.model_path);
  std::vector<const ModelFile*> models{model_.get()};
  if (!options.draft_path.empty()) models.push_back((draft_ = std::make_unique<ModelFile>(options.draft_path)).get());

  EngineOptions wanted = options.engine;
  if (options.speculation != Speculation::Off) wanted.logit_rows = kMaxGuesses + 1;
  engine_options_ = fit_to_memory(models, wanted, max_ram_);
  planned_ = kProgramMemory;
  for (const ModelFile* m : models) planned_ += Engine::plan(*m, engine_options_).total();
  std::string plan = describe_memory(models, engine_options_, max_ram_);
  if (engine_options_.context < wanted.context)
    plan += "The context was reduced from " + std::to_string(wanted.context) + " to " + std::to_string(engine_options_.context) + " tokens to stay below the limit.\n";
  show_plan(plan);

  tokenizer_ = std::make_unique<Tokenizer>(model_->tokenizer());
  engine_ = std::make_unique<Engine>(*model_, engine_options_);
  if (draft_) draft_engine_ = std::make_unique<Engine>(*draft_, engine_options_);
  xray_ = std::make_unique<XRay>(model_->config(), engine_options_.context);
  chat_ = std::make_unique<Chat>(*engine_, draft_engine_.get(), *tokenizer_, options.seed, options.speculation);
  const std::u8string stem = std::filesystem::path(std::u8string(options.model_path.begin(), options.model_path.end())).stem().u8string();
  name_.assign(stem.begin(), stem.end());
}

}  // namespace pllm
