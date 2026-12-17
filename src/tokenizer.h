#pragma once
// Byte-level BPE tokenizer, identical to the Hugging Face tokenizer shipped with SmolLM2.
//
// Text -> pieces (split on digits, words, punctuation, spaces) -> bytes -> repeated merging of
// the best-ranked neighbouring pair until no known pair is left -> token ids.
#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace pllm {

struct ChatMessage {
  std::string role;  // "system", "user" or "assistant"
  std::string content;
};

class Tokenizer {
 public:
  using Id = std::int32_t;

  // Reads a Hugging Face tokenizer.json. Throws Error if the file is damaged or if it uses a
  // feature (normalizer, other pre-tokenizer, ...) that this class would not reproduce exactly.
  static Tokenizer from_hf_json(const std::string& path);

  // The compact form stored inside our model files. from_bytes checks everything it reads.
  std::vector<std::uint8_t> to_bytes() const;
  static Tokenizer from_bytes(std::span<const std::uint8_t> bytes);

  // With parse_special, text such as "<|im_end|>" becomes its control token, as in Hugging Face.
  // Without it, such text is encoded as ordinary characters.
  std::vector<Id> encode(std::string_view text, bool parse_special = true) const;
  void encode_append(std::string_view text, bool parse_special, std::vector<Id>& out) const;

  // The exact bytes of a token. A single token may hold only part of a UTF-8 character.
  std::string_view token_bytes(Id id) const;
  std::string decode(const std::vector<Id>& ids) const;

  // SmolLM2 has no token for 21 byte values, 8 of which occur in valid UTF-8 (for example 0x04).
  // Hugging Face silently drops them, and so do we.
  bool has_byte(std::uint8_t b) const { return byte_ids_[b] >= 0; }

  // The SmolLM2 chat format. A default system message is added when none is given. Control tokens
  // written inside a message are treated as plain text, so a message cannot fake a new turn.
  std::vector<Id> encode_chat(const std::vector<ChatMessage>& messages, bool add_generation_prompt) const;
  static constexpr std::string_view kDefaultSystem =
      "You are a helpful AI assistant named SmolLM, trained by Hugging Face";

  Id vocab_size() const { return static_cast<Id>(token_start_.size()) - 1; }
  bool is_special(Id id) const { return id >= 0 && id < static_cast<Id>(is_special_.size()) && is_special_[static_cast<std::size_t>(id)]; }
  Id end_of_turn() const { return im_end_; }
  Id end_of_text() const { return end_of_text_; }

 private:
  struct Merge {
    std::uint16_t left, right, result;
  };
  struct Slot {
    std::uint32_t pair = 0;
    std::uint16_t rank = 0;
    std::uint16_t result = 0;  // 0 marks an empty slot: token 0 is special, never a merge result
  };

  void build();  // derives the lookup tables from the fields marked (stored)
  const Slot* find_merge(Id left, Id right) const;
  void encode_plain(std::string_view text, std::vector<Id>& out) const;
  void encode_piece(std::string_view piece, std::vector<Id>& out) const;
  Id special_id(std::string_view text) const;

  std::string pool_;                        // (stored) bytes of all tokens, back to back
  std::vector<std::uint32_t> token_start_;  // (stored) vocab_size + 1 offsets into pool_
  std::vector<Merge> merges_;               // (stored) best rank first
  std::vector<Id> specials_;                // (stored)

  std::vector<bool> is_special_;
  std::vector<Slot> slots_;
  std::array<Id, 256> byte_ids_{};
  Id im_start_ = -1, im_end_ = -1, end_of_text_ = -1;
};

}  // namespace pllm
