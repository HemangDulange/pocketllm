#include "generator.h"

#include <algorithm>
#include <chrono>
#include <cmath>

#include "error.h"

namespace pllm {

Speculation parse_speculation(std::string_view name) {
  if (name == "off") return Speculation::Off;
  if (name == "lookup") return Speculation::Lookup;
  if (name == "draft") return Speculation::Draft;
  if (name == "auto") return Speculation::Auto;
  throw Error("unknown kind of speculation \"" + std::string(name) + "\" (use auto, draft, lookup or off)");
}

namespace {

// The probability of the most likely token, at temperature 1.
float confidence(std::span<const float> logits) {
  const float largest = *std::max_element(logits.begin(), logits.end());
  double sum = 0;
  for (const float v : logits)
    if (v > largest - 12.0f) sum += std::exp(v - largest);
  return static_cast<float>(1.0 / sum);
}

}  // namespace

Generator::Generator(Engine& target, Engine* draft, std::uint64_t seed, Speculation speculation)
    : target_(target), draft_(draft), sampler_(target.model().config().vocab, seed), speculation_(speculation) {
  if (speculation == Speculation::Draft && !draft) throw Error("speculation with a draft model needs a draft model");
  if (draft && draft->model().config().vocab != target.model().config().vocab) throw Error("the draft model has another vocabulary");
  if (draft && draft->context() < target.context()) throw Error("the draft model needs the same context size");
  if (speculation != Speculation::Off && target.logit_rows() < kMaxGuesses + 1) throw Error("speculation needs more logit rows");
  text_.reserve(static_cast<std::size_t>(target.context()) + kMaxGuesses + 2);
  guesses_.reserve(kMaxGuesses);
}

int Generator::start(std::span<const std::int32_t> tokens) {
  if (tokens.empty()) throw Error("there is no text to continue");
  if (tokens.size() > static_cast<std::size_t>(target_.context())) throw Error("the text is longer than the context");
  // Keep the common beginning, but leave at least one token to compute, because only that gives
  // the logits for the next one.
  auto common = [&](const Engine& e) {
    std::size_t n = 0;
    const std::size_t end = std::min(static_cast<std::size_t>(e.position()), tokens.size() - 1);
    while (n < end && text_[n] == tokens[n]) ++n;
    return static_cast<int>(n);
  };
  const int kept = common(target_);
  target_.truncate(kept);
  if (draft_) draft_->truncate(common(*draft_));
  text_.assign(tokens.begin(), tokens.end());
  return kept;
}

// Looks for the latest earlier place where the last tokens of the text occurred, preferring long
// matches. Returns the index after it, or 0 if there is none.
std::size_t Generator::find_repetition(int guesses) {
  constexpr std::size_t kLongest = 6, kShortest = 3;
  const std::size_t n = text_.size();
  std::size_t best = 0, best_length = kShortest - 1;
  for (std::size_t end = n - 1; end >= kShortest && best_length < kLongest; --end) {
    std::size_t length = 0;
    while (length < kLongest && length < end && text_[end - 1 - length] == text_[n - 1 - length]) ++length;
    if (length > best_length) best = end, best_length = length;
  }
  if (best == 0) return 0;
  for (std::size_t i = best; i < n && guesses_.size() < static_cast<std::size_t>(guesses); ++i) guesses_.push_back(text_[i]);
  return best;
}

void Generator::guess_with_draft(const SamplingOptions& options, int guesses) {
  // The draft first reads everything it has missed, then runs ahead by itself.
  auto logits = draft_->forward(std::span(text_).subspan(static_cast<std::size_t>(draft_->position())), Logits::Last);
  while (true) {
    // Checking a guess costs about a fifth of a token, making one a quarter. If the small model is
    // not sure itself, the guess is probably not worth that.
    if (confidence(logits) < draft_confidence) return;
    guesses_.push_back(sampler_.sample(logits, options, written_ + guesses_.size()));
    if (guesses_.size() == static_cast<std::size_t>(guesses)) return;
    logits = draft_->forward({&guesses_.back(), 1}, Logits::Last);
  }
}

Generator::Way Generator::choose(bool repeated) {
  if (speculation_ == Speculation::Off) return kPlain;
  if (speculation_ == Speculation::Draft) return kDraft;
  if (speculation_ == Speculation::Lookup) return repeated ? kLookup : kPlain;
  Choice& c = choices_[repeated];
  // The draft costs time even when it is wrong, so it only gets a chance while the text is
  // predictable, as in code or lists.
  const bool possible[kWays] = {true, repeated, draft_ != nullptr && certainty_ > 0.8f};
  // Look at each way twice, then use the best one. From time to time, try the others again.
  ++c.turns;
  Way best = kPlain;
  for (const Way w : {kPlain, kLookup, kDraft}) {
    if (!possible[w]) continue;
    if (c.tries[w] < 2) return w;
    if (c.seconds[w] < c.seconds[best]) best = w;
  }
  if (c.turns >= c.retry) {
    // Look at another way again, but less and less often.
    const Way other = static_cast<Way>((best + 1 + (c.retry >> 5) % 2) % kWays);
    c.turns = 0;
    c.retry = std::min(1024, c.retry * 2);
    if (possible[other]) return other;
  }
  return best;
}

bool Generator::step(const SamplingOptions& options, int limit, const std::function<bool(std::int32_t)>& on_token, JsonConstraint* constraint) {
  const int room = target_.context() - static_cast<int>(text_.size());
  if (room < 0 || limit < 1) throw Error("no room to continue the text");
  const auto begin = std::chrono::steady_clock::now();
  const std::size_t missing = text_.size() - static_cast<std::size_t>(target_.position());
  guesses_.clear();
  Way way = kPlain;
  bool repeated = false;
  // Guess only while writing, not while the prompt is still being read.
  const int most = std::min({kMaxGuesses, room, limit - 1});
  if (missing == 1 && most > 0 && speculation_ != Speculation::Off) {
    if (speculation_ != Speculation::Draft) repeated = find_repetition(std::min(lookup_length_, most)) > 0;
    way = choose(repeated);
    if (way != kLookup) guesses_.clear();
    if (way == kDraft) guess_with_draft(options, most);
  }

  std::span<const float> logits;
  if (guesses_.empty()) {
    logits = target_.forward(std::span(text_).last(missing), Logits::Last);
  } else {
    text_.insert(text_.end(), guesses_.begin(), guesses_.end());
    logits = target_.forward(std::span(text_).last(guesses_.size() + 1), Logits::All);
    text_.resize(text_.size() - guesses_.size());
  }

  const std::size_t vocab = static_cast<std::size_t>(target_.model().config().vocab);
  bool go_on = true;
  std::size_t right = 0;
  long written = 0;
  int read = 0;  // how much of the text is right and known to the model
  while (true) {
    if (speculation_ == Speculation::Auto && draft_) certainty_ += 0.1f * (confidence(logits.subspan(right * vocab, vocab)) - certainty_);
    current_logits_ = logits.subspan(right * vocab, vocab);
    const std::int32_t id = sampler_.sample(current_logits_, options, written_, constraint ? &constraint->allowed() : nullptr);
    ++written_;
    ++written;
    read = static_cast<int>(text_.size());
    text_.push_back(id);
    go_on = on_token(id);  // may change the end of the text
    if (right == guesses_.size() || guesses_[right] != id) break;
    ++right;  // the model has already read this token
    if (!go_on || written == limit) break;
  }
  // Forget the wrong guesses. The last token always counts as unread, so that the next step can
  // start from it.
  target_.truncate(read);
  if (draft_) draft_->truncate(std::min(draft_->position(), target_.position()));

  if (way == kLookup) lookup_length_ = right == guesses_.size() ? std::min(kMaxGuesses, lookup_length_ * 2) : std::max(2, static_cast<int>(right) + 1);

  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() / static_cast<double>(written);
  if (missing == 1) {
    Choice& c = choices_[repeated];
    // The first try does not count: the draft then also has to read the whole text so far.
    c.seconds[way] = c.tries[way] <= 1 ? seconds : 0.8 * c.seconds[way] + 0.2 * seconds;
    ++c.tries[way];
  }
  stats_.tokens += written;
  ++stats_.checks;
  stats_.guessed += static_cast<long>(guesses_.size());
  stats_.accepted += static_cast<long>(right);
  stats_.drafted_checks += way == kDraft;
  stats_.lookup_checks += way == kLookup;
  return go_on;
}

}  // namespace pllm
