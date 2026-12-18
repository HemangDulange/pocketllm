#include "chat.h"

#include <algorithm>

#include "error.h"

namespace pllm {

std::vector<std::int32_t> Chat::prompt() const {
  std::vector<ChatMessage> kept(messages_.begin(), messages_.begin() + static_cast<std::ptrdiff_t>(first_system_));
  kept.insert(kept.end(), messages_.begin() + static_cast<std::ptrdiff_t>(first_kept_), messages_.end());
  return tokenizer_.encode_chat(kept, true);
}

// Leaves out the oldest turns until at most `target` tokens are in use. False if nothing is left to drop.
bool Chat::drop_turns(std::size_t target) {
  bool dropped = false;
  while (first_kept_ < last_user_ && ids_.size() + reply_.tokens.size() > target) {
    do ++first_kept_;
    while (first_kept_ < last_user_ && messages_[first_kept_].role != "user");
    ids_ = prompt();
    dropped = true;
  }
  reply_.dropped_messages = static_cast<int>(first_kept_ - first_system_);
  return dropped;
}

// Can this text be written with so many tokens? A token has at least one byte, so short texts need
// no closer look.
bool Chat::fits(const std::string& text, std::size_t tokens) const { return text.size() <= tokens || tokenizer_.encode(text, false).size() <= tokens; }

void Chat::reset() {
  engine_.xray = nullptr;
  generator_.set_speculation(usual_speculation_);
  constraint_.reset();
  running_ = false;
}

void Chat::begin(std::vector<ChatMessage> messages, const ReplyOptions& options, std::function<bool(std::int32_t)> on_token,
                 const std::function<void(std::span<const std::int32_t>)>& on_start) {
  reset();
  options.sampling.check();
  if (options.max_tokens < 1) throw Error("max tokens must be at least 1");
  messages_ = std::move(messages);
  options_ = options;
  on_token_ = std::move(on_token);
  reply_ = Reply{};
  first_system_ = !messages_.empty() && messages_[0].role == "system" ? 1 : 0;
  if (messages_.size() == first_system_) throw Error("there is no message to answer");
  last_user_ = messages_.size() - 1;
  while (last_user_ > first_system_ && messages_[last_user_].role != "user") --last_user_;
  first_kept_ = first_system_;
  ids_ = prompt();

  // Make room for an answer. Going down to half the context means that this slow step, which has
  // to read the rest of the conversation again, is rarely needed.
  const std::size_t context = static_cast<std::size_t>(engine_.context());
  const std::size_t room = std::min(static_cast<std::size_t>(options_.max_tokens), context / 4);
  if (ids_.size() + room > context) drop_turns(context / 2);
  if (ids_.size() >= context)
    throw Error("the message is too long: the prompt has " + std::to_string(ids_.size()) + " tokens, but the context holds only " + std::to_string(context));

  budget_ = static_cast<std::size_t>(options_.max_tokens);
  if (options_.schema) {
    // JSON has to be finished within this call, so here the context counts as part of the budget.
    constraint_.emplace(*options_.schema, tokenizer_, sorted_);
    budget_ = std::min(budget_, context - ids_.size());
    if (!fits(constraint_->completion(), budget_)) throw Error("there is not enough room for any answer that follows the JSON schema; allow more tokens");
  }
  if (options_.seed) generator_.reseed(*options_.seed);
  if (options_.xray) {
    engine_.xray = options_.xray;
    generator_.set_speculation(Speculation::Off);
  }
  reply_.prompt_tokens = static_cast<int>(ids_.size());
  reply_.tokens.reserve(budget_);
  if (on_start) on_start(ids_);
  reply_.reused_tokens = generator_.start(ids_);
  running_ = true;
}

bool Chat::finish(Finish f) {
  reply_.finish = f;
  running_ = false;
  return false;
}

// Handles one token from the generator. Returns false at the end of the reply.
bool Chat::receive(std::int32_t id) {
  if (id == tokenizer_.end_of_turn() || id == tokenizer_.end_of_text()) return finish(Finish::EndOfTurn);
  if (constraint_ && !fits(constraint_->completion(id), budget_ - reply_.tokens.size() - 1)) {
    // After this token there would be no room for the rest, so write the shortest ending instead.
    generator_.take_back();
    for (const std::int32_t t : tokenizer_.encode(constraint_->completion(), false)) {
      generator_.append(t);
      reply_.tokens.push_back(t);
      if (!on_token_(t)) return finish(Finish::Stopped);
    }
    return finish(Finish::MaxTokens);
  }
  reply_.tokens.push_back(id);
  if (!on_token_(id)) return finish(Finish::Stopped);
  if (constraint_) {
    constraint_->accept(id);
    if (constraint_->finished()) return finish(Finish::EndOfTurn);
  }
  return reply_.tokens.size() < budget_ || finish(Finish::MaxTokens);
}

bool Chat::advance() {
  if (!running_) return false;
  try {
    const std::size_t context = static_cast<std::size_t>(engine_.context());
    if (generator_.text().size() > context) {
      if (drop_turns(context / 2)) {
        std::vector<std::int32_t> text = ids_;
        text.insert(text.end(), reply_.tokens.begin(), reply_.tokens.end());
        generator_.start(text);
      } else {
        finish(Finish::ContextFull);
      }
    }
    if (running_)
      generator_.step(options_.sampling, static_cast<int>(budget_ - reply_.tokens.size()), [this](std::int32_t id) { return receive(id); }, constraint_ ? &*constraint_ : nullptr);
  } catch (...) {
    reset();
    throw;
  }
  if (!running_) reset();
  return running_;
}

Reply Chat::reply(const std::vector<ChatMessage>& messages, const ReplyOptions& options, const std::function<bool(std::int32_t)>& on_token,
                  const std::function<void(std::span<const std::int32_t>)>& on_start) {
  begin(messages, options, on_token, on_start);
  while (advance()) {
  }
  return reply_;
}

}  // namespace pllm
