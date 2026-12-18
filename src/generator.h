#pragma once
// Writes text token by token, or several at a time with speculative decoding.
//
// Speculation: guess the next few tokens cheaply, then let the model check all guesses in one batch,
// which costs little more than one token. Guesses are kept up to the first one that differs from what
// the model itself chooses, so the output is exactly the same as without guessing.
//
// Guesses come from a second, smaller model ("draft") or from the context itself ("lookup"): if the
// last few tokens occurred before, the text may well go on as it did then.
#include <functional>
#include <span>
#include <string_view>
#include <vector>

#include "engine.h"
#include "json_schema.h"
#include "sampler.h"

namespace pllm {

// Auto measures how fast each way runs and uses the fastest.
enum class Speculation { Off, Lookup, Draft, Auto };
Speculation parse_speculation(std::string_view name);

inline constexpr int kMaxGuesses = 8;

struct GeneratorStats {
  long tokens = 0;    // tokens written
  long checks = 0;    // runs of the main model
  long guessed = 0;   // tokens guessed
  long accepted = 0;  // guesses that were right
  long drafted_checks = 0, lookup_checks = 0;  // how often each kind of guess was used
};

class Generator {
 public:
  // `draft` may be null. If it is not, target needs logit_rows >= kMaxGuesses + 1; so does lookup.
  Generator(Engine& target, Engine* draft, std::uint64_t seed, Speculation speculation);

  // Sets the text to continue. Tokens that the model already has in its context are not computed
  // again. Returns how many that were.
  int start(std::span<const std::int32_t> tokens);

  // Writes at least one and at most `limit` tokens and passes each to on_token, which can stop by
  // returning false. Returns false if it was stopped. The text must not be longer than the context.
  bool step(const SamplingOptions& options, int limit, const std::function<bool(std::int32_t)>& on_token, JsonConstraint* constraint = nullptr);

  // The whole text, including what was written. The last token is usually not in the model's
  // context yet, because nothing had to be computed from it so far.
  const std::vector<std::int32_t>& text() const { return text_; }
  // Changes the end of the text by hand.
  void append(std::int32_t token) { text_.push_back(token); }
  void take_back() { text_.pop_back(); }
  // The draft stops guessing when its own best token is less likely than this.
  float draft_confidence = 0.6f;
  const GeneratorStats& stats() const { return stats_; }
  // While on_token runs: the logits that the token was chosen from.
  std::span<const float> current_logits() const { return current_logits_; }
  // Starts the random sequence anew.
  void reseed(std::uint64_t seed) {
    sampler_.reseed(seed);
    written_ = 0;
  }
  void set_speculation(Speculation s) { speculation_ = s; }
  Speculation speculation() const { return speculation_; }
  const Engine& engine() const { return target_; }

 private:
  enum Way { kPlain, kLookup, kDraft, kWays };
  // Average time per token of each way, kept apart for situations with and without a repetition.
  struct Choice {
    double seconds[kWays] = {};
    int tries[kWays] = {};
    int turns = 0, retry = 32;
  };
  Way choose(bool repeated);
  std::size_t find_repetition(int guesses);
  void guess_with_draft(const SamplingOptions& options, int guesses);

  Engine& target_;
  Engine* draft_;
  Sampler sampler_;
  Speculation speculation_;
  std::vector<std::int32_t> text_;
  std::vector<std::int32_t> guesses_;
  std::uint64_t written_ = 0;  // tokens written since the start of the program; the place in the random sequence
  Choice choices_[2];
  float certainty_ = 0.5f;  // how sure the main model was about its recent tokens, on average
  int lookup_length_ = 4;  // guesses per repetition: more after success, fewer after failure
  GeneratorStats stats_;
  std::span<const float> current_logits_;
};

}  // namespace pllm
