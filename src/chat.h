#pragma once
// Conversations: builds the prompt, keeps it inside the context, and generates replies.
#include <functional>
#include <string_view>
#include <vector>

#include "engine.h"
#include "sampler.h"
#include "tokenizer.h"

namespace pllm {

struct ReplyOptions {
  SamplingOptions sampling;
  int max_tokens = 512;
};

enum class Finish { EndOfTurn, MaxTokens, ContextFull, Stopped };

struct Reply {
  std::vector<std::int32_t> tokens;
  Finish finish = Finish::EndOfTurn;
  int prompt_tokens = 0;
  int dropped_messages = 0;  // old messages left out because the context was full
};

class Chat {
 public:
  Chat(Engine& engine, const Tokenizer& tokenizer, std::uint64_t seed) : engine_(engine), tokenizer_(tokenizer), sampler_(tokenizer.vocab_size(), seed) {}

  // Answers the last message. on_token sees every token as it is made; returning false stops.
  //
  // When the context is full, the oldest turns are left out, but never the system message or the
  // last user message. This can happen before or in the middle of a reply.
  Reply reply(const std::vector<ChatMessage>& messages, const ReplyOptions& options, const std::function<bool(std::int32_t)>& on_token);

  // The tokens that the model has in its context right now.
  const std::vector<std::int32_t>& context_tokens() const { return in_context_; }

 private:
  std::span<const float> feed(std::span<const std::int32_t> tokens);
  std::vector<std::int32_t> prompt(const std::vector<ChatMessage>& messages, std::size_t first_kept) const;

  Engine& engine_;
  const Tokenizer& tokenizer_;
  Sampler sampler_;
  std::vector<std::int32_t> in_context_;
};

}  // namespace pllm
