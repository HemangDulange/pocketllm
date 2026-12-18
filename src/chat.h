#pragma once
// Conversations: builds the prompt, keeps it inside the context, and generates replies.
#include <functional>
#include <optional>
#include <string_view>
#include <vector>

#include "generator.h"
#include "json_schema.h"
#include "tokenizer.h"

namespace pllm {

struct ReplyOptions {
  SamplingOptions sampling;
  int max_tokens = 512;
  const Schema* schema = nullptr;  // if set, the reply is JSON that follows this schema
  std::optional<std::uint64_t> seed;  // if set, the same request gives the same reply
  XRay* xray = nullptr;  // if set, it is filled in before each call of on_token; turns speculation off
};

enum class Finish { EndOfTurn, MaxTokens, ContextFull, Stopped };

struct Reply {
  std::vector<std::int32_t> tokens;
  Finish finish = Finish::EndOfTurn;
  int prompt_tokens = 0;
  int reused_tokens = 0;     // how many of them were still in memory from the last turn
  int dropped_messages = 0;  // old messages left out because the context was full
};

class Chat {
 public:
  // `draft` may be null.
  Chat(Engine& engine, Engine* draft, const Tokenizer& tokenizer, std::uint64_t seed, Speculation speculation)
      : engine_(engine), tokenizer_(tokenizer), sorted_(tokenizer), generator_(engine, draft, seed, speculation) {}

  // Answers the last message. on_token sees every token as it is made; returning false stops.
  //
  // When the context is full, the oldest turns are left out, but never the system message or the
  // last user message. This can happen before or in the middle of a reply.
  //
  // With a schema, the reply is always complete and valid, even when max_tokens is small: the
  // remaining tokens are then used for the shortest valid ending. Throws Error if max_tokens is too
  // small for any valid reply.
  // on_start, if set, receives the prompt tokens before the first call of on_token.
  Reply reply(const std::vector<ChatMessage>& messages, const ReplyOptions& options, const std::function<bool(std::int32_t)>& on_token,
              const std::function<void(std::span<const std::int32_t>)>& on_start = nullptr);

  const Generator& generator() const { return generator_; }

 private:
  std::vector<std::int32_t> prompt(const std::vector<ChatMessage>& messages, std::size_t first_kept) const;

  Engine& engine_;
  const Tokenizer& tokenizer_;
  const SortedTokens sorted_;
  Generator generator_;
};

}  // namespace pllm
