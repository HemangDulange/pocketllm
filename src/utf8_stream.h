#pragma once
#include <string>
#include <string_view>

#include "json.h"

namespace pllm {

// Turns token bytes into valid UTF-8 text. A character can be spread over several tokens, so its
// first bytes are held back until the rest arrives. Bytes that can never become a character are
// replaced by U+FFFD.
class Utf8Stream {
 public:
  std::string push(std::string_view bytes) {
    pending_ += bytes;
    return take(false);
  }
  // What is left at the end of the text.
  std::string finish() { return take(true); }
  // A complete text at once.
  static std::string all(std::string_view bytes) {
    Utf8Stream s;
    s.pending_ = bytes;
    return s.take(true);
  }

 private:
  std::string take(bool end) {
    std::string out;
    std::size_t i = 0;
    while (i < pending_.size()) {
      char32_t cp = 0;
      const int n = decode_utf8(pending_, i, cp);
      if (n > 0) {
        out.append(pending_, i, static_cast<std::size_t>(n));
        i += static_cast<std::size_t>(n);
      } else if (!end && may_continue(std::string_view(pending_).substr(i))) {
        break;
      } else {
        out += "\xEF\xBF\xBD";
        ++i;
      }
    }
    pending_.erase(0, i);
    return out;
  }
  static bool may_continue(std::string_view s) {
    const auto first = static_cast<unsigned char>(s[0]);
    const std::size_t need = first >= 0xC2 && first <= 0xDF ? 2 : first >= 0xE0 && first <= 0xEF ? 3 : first >= 0xF0 && first <= 0xF4 ? 4 : 0;
    if (s.size() >= need) return false;
    for (std::size_t i = 1; i < s.size(); ++i)
      if ((static_cast<unsigned char>(s[i]) & 0xC0) != 0x80) return false;
    return true;
  }
  std::string pending_;
};

}  // namespace pllm
