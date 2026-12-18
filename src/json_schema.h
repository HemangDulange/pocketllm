#pragma once
// Output that always follows a JSON schema.
//
// The schema becomes a small machine that reads the output byte by byte. Before each token, the
// machine tells which tokens keep the output on a path that can still end as valid JSON, and all
// other tokens are forbidden. If the token budget runs low, the machine writes the shortest valid
// ending itself, so the output is complete whatever the model does.
//
// Supported: object (properties, required), array (items, minItems, maxItems), string (minLength,
// maxLength), integer (minimum, maximum), number, boolean, null, enum, const, anyOf, oneOf, lists of
// types, and $ref to $defs or definitions, also recursive. Other rules, such as pattern, are refused
// with a clear error, because ignoring them could give output that breaks them.
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "json.h"
#include "sampler.h"
#include "tokenizer.h"

namespace pllm {

class Schema {
 public:
  explicit Schema(const Json& json);

 private:
  friend class JsonConstraint;
  enum class Kind { Object, Array, String, Integer, Number, Literals, AnyOf };
  struct Property {
    std::string key;  // with quotes and colon
    int node;
    bool required;
  };
  struct Node {
    Kind kind = Kind::Literals;
    std::vector<Property> properties;   // Object
    int item = -1;                      // Array
    std::int64_t min = 0, max = 0;      // limits of Array, String and Integer
    std::vector<std::string> literals;  // Literals: complete JSON texts
    std::vector<int> options;           // AnyOf
    std::string shortest;               // the shortest valid text; empty while unknown
  };
  int compile(const Json& schema, const Json& root);
  void find_shortest();

  std::vector<Node> nodes_;
  std::vector<std::pair<std::string, int>> references_;
  int root_ = 0;
};

// All tokens in alphabetical order, so that tokens with a common beginning are checked together.
class SortedTokens {
 public:
  explicit SortedTokens(const Tokenizer& tokenizer);

 private:
  friend class JsonConstraint;
  std::vector<std::uint16_t> ids_;
  std::vector<std::uint8_t> shared_;  // how many first bytes a token shares with the one before it
};

class JsonConstraint {
 public:
  JsonConstraint(const Schema& schema, const Tokenizer& tokenizer, const SortedTokens& sorted);

  // Tokens that may come next. The end-of-turn token is included if the text may end here.
  const TokenMask& allowed();
  // Moves on by one allowed token.
  void accept(std::int32_t token);
  // True if the text is complete and nothing can be added.
  bool finished() const;
  // The shortest text that completes the output, after `token` if one is given (-1 for none).
  std::string completion(std::int32_t token = -1) const;

 private:
  enum class Step : std::uint8_t { Value, Object, Array, Literal, Space, String, Integer, Number };
  // What is still to be done, as a linked stack: first this, then `next`.
  struct Frame {
    const Frame* next = nullptr;
    Step step = Step::Value;
    std::uint8_t phase = 0;
    int node = -1;
    std::int32_t count = 0;
    std::int64_t value = 0;
    const std::string* text = nullptr;
  };
  // There can be several possibilities at once, such as two keys that begin alike. A null pointer
  // stands for "complete".
  using States = std::vector<const Frame*>;
  class Pool {
   public:
    const Frame* add(const Frame& f) { return &frames_.emplace_back(f); }
    void clear() { frames_.clear(); }

   private:
    std::deque<Frame> frames_;
  };

  void settle(const Frame* f, States& out, Pool& pool) const;
  void read(const Frame* f, std::uint8_t byte, States& out, Pool& pool) const;
  void read_string(const Frame* f, std::uint8_t byte, States& out, Pool& pool) const;
  void read_integer(const Frame* f, std::uint8_t byte, States& out, Pool& pool) const;
  void read_number(const Frame* f, std::uint8_t byte, States& out, Pool& pool) const;
  bool may_end(const Frame* f, Pool& pool) const;
  bool integer_possible(const Schema::Node& n, bool negative, std::int64_t value, int digits, std::int64_t* smallest = nullptr) const;
  std::string finish(const Frame* f) const;
  States after(const States& from, std::string_view bytes, Pool& pool) const;
  void keep(const States& states);
  std::string key() const;

  const Schema& schema_;
  const Tokenizer& tokenizer_;
  const SortedTokens& sorted_;
  std::unique_ptr<Pool> pool_;  // owns the frames of states_
  States states_;

  struct Cached {
    std::string key;
    std::uint64_t used = 0;
    TokenMask mask;
  };
  std::vector<Cached> cache_;  // inside a long string the same state comes again and again
  std::uint64_t clock_ = 0;
};

}  // namespace pllm
