#include "tokenizer.h"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <queue>
#include <unordered_map>

#include "error.h"
#include "json.h"
#include "mapped_file.h"
#include "unicode_tables.h"

namespace pllm {
namespace {

CharClass char_class(char32_t cp) {
  const auto* next = std::upper_bound(std::begin(kCharRanges), std::end(kCharRanges), cp,
                                      [](char32_t c, const CharRange& r) { return c < r.first; });
  return std::prev(next)->cls;
}

// Byte-level BPE files store each byte as a printable character. Returns the 256 characters.
std::array<char32_t, 256> byte_characters() {
  std::array<char32_t, 256> table{};
  char32_t extra = 256;
  for (char32_t b = 0; b < 256; ++b) {
    const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    table[b] = printable ? b : extra++;
  }
  return table;
}

void require(bool ok, const char* what) {
  if (!ok) throw Error(what);
}

bool is_null_or_false(const Json& j, std::string_view key) {
  const Json* v = j.find(key);
  return !v || v->is_null() || (v->is_bool() && !v->as_bool());
}

// Refuses tokenizer files whose rules differ from the ones implemented here.
void check_supported(const Json& root) {
  require(is_null_or_false(root, "normalizer"), "unsupported normalizer");
  require(is_null_or_false(root, "post_processor"), "unsupported post-processor");
  const Json& pre = root.at("pre_tokenizer");
  require(pre.at("type").as_string() == "Sequence", "unsupported pre-tokenizer");
  const Json::Array& steps = pre.at("pretokenizers").as_array();
  require(steps.size() == 2 && steps[0].at("type").as_string() == "Digits" && steps[0].at("individual_digits").as_bool() &&
              steps[1].at("type").as_string() == "ByteLevel" && !steps[1].at("add_prefix_space").as_bool() &&
              steps[1].at("use_regex").as_bool(),
          "unsupported pre-tokenizer");
  const Json& model = root.at("model");
  require(model.at("type").as_string() == "BPE", "tokenizer model is not BPE");
  for (const char* key : {"dropout", "unk_token", "continuing_subword_prefix", "end_of_word_suffix", "byte_fallback", "ignore_merges"})
    require(is_null_or_false(model, key), "unsupported BPE option");
}

}  // namespace

Tokenizer Tokenizer::from_hf_json(const std::string& path) {
  const MappedFile file(path);
  try {
    const Json root = Json::parse(file.text());
    check_supported(root);
    const Json& model = root.at("model");
    const Json::Object& vocab = model.at("vocab").as_object();
    const std::size_t size = vocab.size();
    require(size > 0 && size <= 65536, "vocabulary size is not between 1 and 65536");

    std::vector<std::string_view> text_of(size);
    std::unordered_map<std::string_view, std::uint16_t> id_of;
    id_of.reserve(size);
    std::vector<bool> used(size);
    for (const auto& [text, id] : vocab) {
      const std::int64_t i = id.as_int();
      require(i >= 0 && i < static_cast<std::int64_t>(size) && !used[static_cast<std::size_t>(i)], "token ids are not 0, 1, 2, ...");
      require(!text.empty(), "empty token");
      used[static_cast<std::size_t>(i)] = true;
      text_of[static_cast<std::size_t>(i)] = text;
      id_of.emplace(text, static_cast<std::uint16_t>(i));
    }

    Tokenizer t;
    for (const Json& a : root.at("added_tokens").as_array()) {
      const std::int64_t id = a.at("id").as_int();
      require(id >= 0 && id < static_cast<std::int64_t>(size) && text_of[static_cast<std::size_t>(id)] == a.at("content").as_string(),
              "added token does not match the vocabulary");
      for (const char* key : {"lstrip", "rstrip", "single_word"}) require(!a.at(key).as_bool(), "unsupported added-token option");
      t.specials_.push_back(static_cast<Id>(id));
    }

    std::unordered_map<char32_t, char> byte_of;
    const auto chars = byte_characters();
    for (std::size_t b = 0; b < 256; ++b) byte_of[chars[b]] = static_cast<char>(b);
    for (std::size_t i = 0; i < size; ++i) {
      t.token_start_.push_back(static_cast<std::uint32_t>(t.pool_.size()));
      const std::string_view s = text_of[i];
      if (std::find(t.specials_.begin(), t.specials_.end(), static_cast<Id>(i)) != t.specials_.end()) {
        t.pool_ += s;
        continue;
      }
      for (std::size_t p = 0; p < s.size();) {
        char32_t cp = 0;
        p += static_cast<std::size_t>(decode_utf8(s, p, cp));  // the JSON parser guarantees valid UTF-8
        const auto it = byte_of.find(cp);
        require(it != byte_of.end(), "token contains a character outside the byte alphabet");
        t.pool_ += it->second;
      }
    }
    t.token_start_.push_back(static_cast<std::uint32_t>(t.pool_.size()));

    const Json::Array& merges = model.at("merges").as_array();
    require(merges.size() <= 65536, "too many merges");
    for (const Json& m : merges) {
      const std::string_view s = m.as_string();
      const std::size_t space = s.find(' ');
      require(space != std::string_view::npos, "bad merge rule");
      const std::string joined = std::string(s.substr(0, space)) + std::string(s.substr(space + 1));
      const auto left = id_of.find(s.substr(0, space));
      const auto right = id_of.find(s.substr(space + 1));
      const auto result = id_of.find(joined);
      require(left != id_of.end() && right != id_of.end() && result != id_of.end(), "merge rule uses an unknown token");
      t.merges_.push_back({left->second, right->second, result->second});
    }
    t.build();
    return t;
  } catch (const Error& e) {
    throw Error("cannot load " + path + ": " + e.what());
  }
}

// Layout: u32 counts (tokens, pool bytes, merges, specials), then the four arrays.
std::vector<std::uint8_t> Tokenizer::to_bytes() const {
  std::vector<std::uint8_t> out;
  auto put = [&](const void* p, std::size_t n) {
    const auto* b = static_cast<const std::uint8_t*>(p);
    out.insert(out.end(), b, b + n);
  };
  const std::uint32_t counts[4] = {static_cast<std::uint32_t>(vocab_size()), static_cast<std::uint32_t>(pool_.size()),
                                   static_cast<std::uint32_t>(merges_.size()), static_cast<std::uint32_t>(specials_.size())};
  put(counts, sizeof counts);
  put(token_start_.data(), token_start_.size() * sizeof token_start_[0]);
  put(pool_.data(), pool_.size());
  put(merges_.data(), merges_.size() * sizeof merges_[0]);
  put(specials_.data(), specials_.size() * sizeof specials_[0]);
  return out;
}

Tokenizer Tokenizer::from_bytes(std::span<const std::uint8_t> bytes) {
  std::size_t pos = 0;
  auto get = [&](void* p, std::size_t n) {
    require(n <= bytes.size() - pos, "tokenizer data is cut off");
    if (n) std::memcpy(p, bytes.data() + pos, n);
    pos += n;
  };
  std::uint32_t counts[4];
  get(counts, sizeof counts);
  require(counts[0] > 0 && counts[0] <= 65536 && counts[1] <= bytes.size() && counts[2] <= 65536 && counts[3] <= 65536, "tokenizer data is damaged");
  Tokenizer t;
  t.token_start_.resize(counts[0] + 1);
  get(t.token_start_.data(), t.token_start_.size() * sizeof(std::uint32_t));
  t.pool_.resize(counts[1]);
  get(t.pool_.data(), t.pool_.size());
  t.merges_.resize(counts[2]);
  get(t.merges_.data(), t.merges_.size() * sizeof(Merge));
  t.specials_.resize(counts[3]);
  get(t.specials_.data(), t.specials_.size() * sizeof(Id));
  require(t.token_start_.front() == 0 && t.token_start_.back() == counts[1] && std::is_sorted(t.token_start_.begin(), t.token_start_.end()),
          "tokenizer data is damaged");
  for (const Merge& m : t.merges_) require(m.left < counts[0] && m.right < counts[0] && m.result < counts[0], "tokenizer data is damaged");
  for (const Id id : t.specials_) require(id >= 0 && id < t.vocab_size(), "tokenizer data is damaged");
  t.build();
  return t;
}

void Tokenizer::build() {
  is_special_.assign(static_cast<std::size_t>(vocab_size()), false);
  for (const Id id : specials_) is_special_[static_cast<std::size_t>(id)] = true;
  byte_ids_.fill(-1);
  for (Id id = 0; id < vocab_size(); ++id) {
    const std::string_view b = token_bytes(id);
    if (b.size() == 1 && !is_special(id)) byte_ids_[static_cast<std::uint8_t>(b[0])] = id;
  }
  std::size_t capacity = 16;
  while (capacity * 3 / 4 < merges_.size()) capacity *= 2;
  slots_.assign(capacity, Slot{});
  for (std::size_t rank = 0; rank < merges_.size(); ++rank) {
    const Merge& m = merges_[rank];
    require(m.result != 0, "merge rule produces token 0");
    const std::uint32_t pair = static_cast<std::uint32_t>(m.left) << 16 | m.right;
    std::size_t i = (pair * 0x9E3779B1u >> 7) & (capacity - 1);
    while (slots_[i].result != 0 && slots_[i].pair != pair) i = (i + 1) & (capacity - 1);
    slots_[i] = {pair, static_cast<std::uint16_t>(rank), m.result};
  }
  im_start_ = special_id("<|im_start|>");
  im_end_ = special_id("<|im_end|>");
  end_of_text_ = special_id("<|endoftext|>");
}

Tokenizer::Id Tokenizer::special_id(std::string_view text) const {
  for (const Id id : specials_)
    if (token_bytes(id) == text) return id;
  throw Error("tokenizer has no token " + std::string(text));
}

std::string_view Tokenizer::token_bytes(Id id) const {
  if (id < 0 || id >= vocab_size()) throw Error("token id " + std::to_string(id) + " is outside the vocabulary");
  const std::size_t i = static_cast<std::size_t>(id);
  return std::string_view(pool_).substr(token_start_[i], token_start_[i + 1] - token_start_[i]);
}

std::string Tokenizer::decode(const std::vector<Id>& ids) const {
  std::string out;
  for (const Id id : ids) out += token_bytes(id);
  return out;
}

const Tokenizer::Slot* Tokenizer::find_merge(Id left, Id right) const {
  const std::uint32_t pair = static_cast<std::uint32_t>(left) << 16 | static_cast<std::uint32_t>(right);
  for (std::size_t i = (pair * 0x9E3779B1u >> 7) & (slots_.size() - 1); slots_[i].result != 0; i = (i + 1) & (slots_.size() - 1))
    if (slots_[i].pair == pair) return &slots_[i];
  return nullptr;
}

void Tokenizer::encode_piece(std::string_view piece, std::vector<Id>& out) const {
  // Symbols form a linked list so that a merge is O(1); the queue holds candidate pairs.
  struct Symbol {
    Id id;
    int prev, next;
  };
  struct Candidate {
    std::uint16_t rank;
    int pos;
    Id left, right, result;
    bool operator<(const Candidate& o) const { return rank != o.rank ? rank > o.rank : pos > o.pos; }  // best on top
  };
  std::vector<Symbol> symbols;
  symbols.reserve(piece.size());
  for (const char c : piece) {
    const Id id = byte_ids_[static_cast<std::uint8_t>(c)];
    if (id < 0) continue;
    const int i = static_cast<int>(symbols.size());
    symbols.push_back({id, i - 1, i + 1});
  }
  if (symbols.empty()) return;
  symbols.back().next = -1;

  std::priority_queue<Candidate> queue;
  auto push_pair = [&](int pos) {
    if (pos < 0) return;
    const Symbol& a = symbols[static_cast<std::size_t>(pos)];
    if (a.next < 0) return;
    const Id right = symbols[static_cast<std::size_t>(a.next)].id;
    if (const Slot* s = find_merge(a.id, right)) queue.push({s->rank, pos, a.id, right, s->result});
  };
  for (int i = 0; i + 1 < static_cast<int>(symbols.size()); ++i) push_pair(i);
  while (!queue.empty()) {
    const Candidate c = queue.top();
    queue.pop();
    Symbol& a = symbols[static_cast<std::size_t>(c.pos)];
    // A symbol that was merged into its left neighbour has id -1, so old candidates fail here.
    if (a.id != c.left || a.next < 0 || symbols[static_cast<std::size_t>(a.next)].id != c.right) continue;
    Symbol& b = symbols[static_cast<std::size_t>(a.next)];
    a.id = c.result;
    b.id = -1;
    a.next = b.next;
    if (a.next >= 0) symbols[static_cast<std::size_t>(a.next)].prev = c.pos;
    push_pair(a.prev);
    push_pair(c.pos);
  }
  for (int i = 0; i >= 0; i = symbols[static_cast<std::size_t>(i)].next) out.push_back(symbols[static_cast<std::size_t>(i)].id);
}

// Splits text the way the Hugging Face "Digits" + "ByteLevel" steps do. Every digit is its own
// piece; between digits the GPT-2 pattern applies:
//   's|'t|'re|'ve|'m|'ll|'d | ?letters+ | ?others+ | spaces (leaving one for the next word)
void Tokenizer::encode_plain(std::string_view text, std::vector<Id>& out) const {
  struct Char {
    CharClass cls;
    std::size_t end;
  };
  auto at = [&](std::size_t i) -> Char {
    char32_t cp = 0;
    const int n = decode_utf8(text, i, cp);
    // Invalid UTF-8 cannot reach Hugging Face; we pass such bytes through as punctuation.
    return n == 0 ? Char{CharClass::Other, i + 1} : Char{char_class(cp), i + static_cast<std::size_t>(n)};
  };
  auto run_end = [&](std::size_t i, CharClass cls) {
    while (i < text.size()) {
      const Char c = at(i);
      if (c.cls != cls) break;
      i = c.end;
    }
    return i;
  };
  for (std::size_t i = 0; i < text.size();) {
    std::size_t end = 0;
    if (text[i] == '\'') {
      for (const std::string_view suffix : {"s", "t", "re", "ve", "m", "ll", "d"})
        if (text.substr(i + 1, suffix.size()) == suffix) {
          end = i + 1 + suffix.size();
          break;
        }
    }
    if (end == 0) {
      const Char first = at(i);
      const std::size_t word = text[i] == ' ' ? i + 1 : i;  // a word may start with one plain space
      const CharClass cls = word < text.size() ? at(word).cls : CharClass::Space;
      if (first.cls == CharClass::Digit) {
        end = first.end;
      } else if (cls == CharClass::Letter || cls == CharClass::Other) {
        end = run_end(word, cls);
      } else {
        // A run of spaces. If a word follows, its last space is left for that word. Digits are
        // split off before this rule, so a run in front of a digit counts as being at the end.
        std::size_t last = i;
        end = i;
        while (end < text.size()) {
          const Char c = at(end);
          if (c.cls != CharClass::Space) break;
          last = end;
          end = c.end;
        }
        if (end < text.size() && at(end).cls != CharClass::Digit && last > i) end = last;
      }
    }
    encode_piece(text.substr(i, end - i), out);
    i = end;
  }
}

void Tokenizer::encode_append(std::string_view text, bool parse_special, std::vector<Id>& out) const {
  std::size_t start = 0;
  if (parse_special) {
    for (std::size_t i = text.find('<'); i != std::string_view::npos;) {
      Id best = -1;
      std::size_t best_size = 0;
      for (const Id id : specials_) {
        const std::string_view s = token_bytes(id);
        if (s.size() > best_size && text.substr(i, s.size()) == s) best = id, best_size = s.size();
      }
      if (best >= 0) {
        encode_plain(text.substr(start, i - start), out);
        out.push_back(best);
        start = i + best_size;
        i = text.find('<', start);
      } else {
        i = text.find('<', i + 1);
      }
    }
  }
  encode_plain(text.substr(start), out);
}

std::vector<Tokenizer::Id> Tokenizer::encode(std::string_view text, bool parse_special) const {
  std::vector<Id> out;
  encode_append(text, parse_special, out);
  return out;
}

std::vector<Tokenizer::Id> Tokenizer::encode_chat(const std::vector<ChatMessage>& messages, bool add_generation_prompt) const {
  std::vector<Id> out;
  auto turn = [&](std::string_view role, std::string_view content) {
    out.push_back(im_start_);
    std::string body(role);
    body += '\n';
    body += content;
    encode_append(body, false, out);
    out.push_back(im_end_);
    encode_append("\n", false, out);
  };
  if (!messages.empty() && messages[0].role != "system") turn("system", kDefaultSystem);
  for (const ChatMessage& m : messages) turn(m.role, m.content);
  if (add_generation_prompt) {
    out.push_back(im_start_);
    encode_append("assistant\n", false, out);
  }
  return out;
}

}  // namespace pllm
