#include "chat.h"

#include "error.h"

namespace pllm {

std::vector<std::int32_t> Chat::prompt(const std::vector<ChatMessage>& messages, std::size_t first_kept) const {
  std::vector<ChatMessage> kept;
  if (messages[0].role == "system") kept.push_back(messages[0]);
  kept.insert(kept.end(), messages.begin() + static_cast<std::ptrdiff_t>(first_kept), messages.end());
  return tokenizer_.encode_chat(kept, true);
}

std::span<const float> Chat::feed(std::span<const std::int32_t> tokens) {
  in_context_.insert(in_context_.end(), tokens.begin(), tokens.end());
  return engine_.forward(tokens, Logits::Last);
}

Reply Chat::reply(const std::vector<ChatMessage>& messages, const ReplyOptions& options, const std::function<bool(std::int32_t)>& on_token) {
  options.sampling.check();
  if (options.max_tokens < 1) throw Error("max tokens must be at least 1");
  const std::size_t system = !messages.empty() && messages[0].role == "system" ? 1 : 0;
  if (messages.size() == system) throw Error("there is no message to answer");
  std::size_t last_user = messages.size() - 1;
  while (last_user > system && messages[last_user].role != "user") --last_user;

  const std::size_t context = static_cast<std::size_t>(engine_.context());
  std::size_t first = system;
  std::vector<std::int32_t> ids = prompt(messages, first);
  Reply r;
  // Leaves out the oldest turns until at most `target` tokens are in use. False if nothing is left to drop.
  auto drop_turns = [&](std::size_t target) {
    bool dropped = false;
    while (first < last_user && ids.size() + r.tokens.size() > target) {
      do ++first;
      while (first < last_user && messages[first].role != "user");
      ids = prompt(messages, first);
      dropped = true;
    }
    return dropped;
  };
  // Make room for an answer. Going down to half the context means that this slow step, which has
  // to read the rest of the conversation again, is rarely needed.
  const std::size_t room = std::min(static_cast<std::size_t>(options.max_tokens), context / 4);
  if (ids.size() + room > context) drop_turns(context / 2);
  if (ids.size() >= context)
    throw Error("the message is too long: the prompt has " + std::to_string(ids.size()) + " tokens, but the context holds only " + std::to_string(context));
  r.prompt_tokens = static_cast<int>(ids.size());
  r.tokens.reserve(static_cast<std::size_t>(options.max_tokens));

  auto restart = [&] {
    engine_.truncate(0);
    in_context_.clear();
    in_context_.reserve(context);
    return feed(ids);
  };
  auto logits = restart();
  while (true) {
    const std::int32_t id = sampler_.sample(logits, options.sampling);
    if (id == tokenizer_.end_of_turn() || id == tokenizer_.end_of_text()) {
      r.finish = Finish::EndOfTurn;
      break;
    }
    r.tokens.push_back(id);
    if (!on_token(id)) {
      r.finish = Finish::Stopped;
      break;
    }
    if (r.tokens.size() == static_cast<std::size_t>(options.max_tokens)) {
      r.finish = Finish::MaxTokens;
      break;
    }
    if (static_cast<std::size_t>(engine_.position()) < context) {
      logits = feed({&id, 1});
      continue;
    }
    if (!drop_turns(context / 2)) {
      r.finish = Finish::ContextFull;
      break;
    }
    restart();
    logits = feed(r.tokens);
  }
  r.dropped_messages = static_cast<int>(first - system);
  return r;
}

}  // namespace pllm
