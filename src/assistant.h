#pragma once
// A model that is ready to talk: everything that the chat and serve commands have in common.
#include <memory>
#include <optional>
#include <string>

#include "chat.h"

namespace pllm {

struct AssistantOptions {
  std::string model_path;
  std::span<const std::uint8_t> model_bytes;  // if set, the model is already in memory and model_path is only its name
  std::string draft_path;  // empty = no draft model
  Speculation speculation = Speculation::Auto;
  EngineOptions engine;
  std::size_t max_ram = 700 * kMegabyte;
  std::uint64_t seed = 1;
};

class Assistant {
 public:
  // Plans the memory first and calls `show_plan` with the result before anything big is loaded.
  // Shrinks the context if needed, or throws Error if the model does not fit at all.
  Assistant(const AssistantOptions& options, const std::function<void(const std::string&)>& show_plan);

  const ModelFile& model() const { return *model_; }
  const Tokenizer& tokenizer() const { return *tokenizer_; }
  Chat& chat() { return *chat_; }
  Engine& engine() { return *engine_; }
  XRay& xray() { return *xray_; }
  const EngineOptions& engine_options() const { return engine_options_; }
  bool has_draft() const { return draft_engine_ != nullptr; }
  std::size_t planned_memory() const { return planned_; }
  std::size_t max_ram() const { return max_ram_; }
  // The file name without folder and ending, for example "360M-q4".
  const std::string& name() const { return name_; }

 private:
  std::size_t max_ram_, planned_ = 0;
  std::string name_;
  EngineOptions engine_options_;
  std::unique_ptr<ModelFile> model_, draft_;
  std::unique_ptr<Tokenizer> tokenizer_;
  std::unique_ptr<Engine> engine_, draft_engine_;
  std::unique_ptr<XRay> xray_;
  std::unique_ptr<Chat> chat_;
};

}  // namespace pllm
