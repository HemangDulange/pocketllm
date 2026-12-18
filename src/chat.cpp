#include "chat.h"

#include <algorithm>
#include <optional>

#include "error.h"

namespace pllm {

std::vector<std::int32_t> Chat::prompt(const std::vector<ChatMessage>& messages, std::size_t first_kept) const {
  std::vector<ChatMessage> kept;
  if (messages[0].role == "system") kept.push_back(messages[0]);
  kept.insert(kept.end(), messages.begin() + static_cast<std::ptrdiff_t>(first_kept), messages.end());
  return tokenizer_.encode_chat(kept, true);
}

Reply Chat::reply(const std::vector<ChatMessage>& messages, const ReplyOptions& options, const std::function<bool(std::int32_t)>& on_token,
                  const std::function<void(std::span<const std::int32_t>)>& on_start) {
  options.sampling.check();
  if (options.max_tokens < 1) throw Error("max tokens must be at least 1");
  const std::size_t system = !messages.empty() && messages[0].role == "system" ? 1 : 0;
  if (messages.size() == system) throw Error("there is no message to answer");
  std::size_t last_user = messages.size() - 1;
  while (last_user > system && messages[last_user].role != "user") --last_user;

  const std::size_t context = static_cast<std::size_t>(generator_.engine().context());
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

  // Can this text be written with so many tokens? A token has at least one byte, so short texts
  // need no closer look.
  auto fits = [&](const std::string& text, std::size_t tokens) { return text.size() <= tokens || tokenizer_.encode(text, false).size() <= tokens; };

  // JSON has to be finished within this call, so there the context counts as part of the budget.
  std::size_t budget = static_cast<std::size_t>(options.max_tokens);
  std::optional<JsonConstraint> constraint;
  if (options.schema) {
    constraint.emplace(*options.schema, tokenizer_, sorted_);
    budget = std::min(budget, context - ids.size());
    if (!fits(constraint->completion(), budget)) throw Error("there is not enough room for any answer that follows the JSON schema; allow more tokens");
  }

  r.prompt_tokens = static_cast<int>(ids.size());
  r.tokens.reserve(budget);
  if (options.seed) generator_.reseed(*options.seed);
  // The X-ray belongs to this reply only, also if something goes wrong on the way.
  struct Restore {
    Chat& chat;
    Speculation speculation;
    ~Restore() {
      chat.engine_.xray = nullptr;
      chat.generator_.set_speculation(speculation);
    }
  } const restore{*this, generator_.speculation()};
  if (options.xray) {
    engine_.xray = options.xray;
    generator_.set_speculation(Speculation::Off);
  }
  if (on_start) on_start(ids);
  r.reused_tokens = generator_.start(ids);
  bool done = false;
  auto finish = [&](Finish f) {
    r.finish = f;
    done = true;
    return false;
  };
  auto receive = [&](std::int32_t id) {
    if (id == tokenizer_.end_of_turn() || id == tokenizer_.end_of_text()) return finish(Finish::EndOfTurn);
    if (constraint && !fits(constraint->completion(id), budget - r.tokens.size() - 1)) {
      // After this token there would be no room for the rest, so write the shortest ending instead.
      generator_.take_back();
      for (const std::int32_t t : tokenizer_.encode(constraint->completion(), false)) {
        generator_.append(t);
        r.tokens.push_back(t);
        if (!on_token(t)) return finish(Finish::Stopped);
      }
      return finish(Finish::MaxTokens);
    }
    r.tokens.push_back(id);
    if (!on_token(id)) return finish(Finish::Stopped);
    if (constraint) {
      constraint->accept(id);
      if (constraint->finished()) return finish(Finish::EndOfTurn);
    }
    return r.tokens.size() < budget || finish(Finish::MaxTokens);
  };
  while (!done) {
    if (generator_.text().size() > context) {
      if (!drop_turns(context / 2)) {
        r.finish = Finish::ContextFull;
        break;
      }
      std::vector<std::int32_t> text = ids;
      text.insert(text.end(), r.tokens.begin(), r.tokens.end());
      generator_.start(text);
    }
    generator_.step(options.sampling, static_cast<int>(budget - r.tokens.size()), receive, constraint ? &*constraint : nullptr);
  }
  r.dropped_messages = static_cast<int>(first - system);
  return r;
}

}  // namespace pllm
