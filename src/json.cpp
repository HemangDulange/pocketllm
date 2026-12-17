#include "json.h"

#include <charconv>
#include <cmath>
#include <unordered_set>

#include "error.h"

namespace pllm {

int decode_utf8(std::string_view s, std::size_t i, char32_t& cp) {
  auto byte = [&](std::size_t k) { return static_cast<unsigned char>(s[k]); };
  const unsigned b0 = byte(i);
  if (b0 < 0x80) {
    cp = b0;
    return 1;
  }
  const int len = b0 >= 0xC2 && b0 <= 0xDF ? 2 : b0 >= 0xE0 && b0 <= 0xEF ? 3 : b0 >= 0xF0 && b0 <= 0xF4 ? 4 : 0;
  if (len == 0 || i + static_cast<std::size_t>(len) > s.size()) return 0;
  char32_t c = b0 & (0x7Fu >> len);
  for (int k = 1; k < len; ++k) {
    const unsigned b = byte(i + static_cast<std::size_t>(k));
    if ((b & 0xC0) != 0x80) return 0;
    c = (c << 6) | (b & 0x3F);
  }
  if ((len == 3 && c < 0x800) || (len == 4 && c < 0x10000) || c > 0x10FFFF || (c >= 0xD800 && c <= 0xDFFF)) return 0;
  cp = c;
  return len;
}

void append_utf8(std::string& out, char32_t cp) {
  auto put = [&](char32_t b) { out.push_back(static_cast<char>(static_cast<unsigned char>(b))); };
  if (cp < 0x80) {
    put(cp);
  } else if (cp < 0x800) {
    put(0xC0 | (cp >> 6));
    put(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    put(0xE0 | (cp >> 12));
    put(0x80 | ((cp >> 6) & 0x3F));
    put(0x80 | (cp & 0x3F));
  } else {
    put(0xF0 | (cp >> 18));
    put(0x80 | ((cp >> 12) & 0x3F));
    put(0x80 | ((cp >> 6) & 0x3F));
    put(0x80 | (cp & 0x3F));
  }
}

namespace {

class Parser {
 public:
  explicit Parser(std::string_view t) : t_(t) {}

  Json run() {
    Json v = value(0);
    skip_space();
    if (p_ != t_.size()) fail("unexpected text after the JSON value");
    return v;
  }

 private:
  static constexpr int kMaxDepth = 200;
  std::string_view t_;
  std::size_t p_ = 0;

  [[noreturn]] void fail(const char* what) const {
    throw Error("JSON error at byte " + std::to_string(p_) + ": " + what);
  }
  void skip_space() {
    while (p_ < t_.size() && (t_[p_] == ' ' || t_[p_] == '\n' || t_[p_] == '\r' || t_[p_] == '\t')) ++p_;
  }
  char peek() const {
    if (p_ >= t_.size()) fail("unexpected end of input");
    return t_[p_];
  }
  void expect(char c) {
    if (p_ >= t_.size() || t_[p_] != c) fail((std::string("expected '") + c + "'").c_str());
    ++p_;
  }
  bool take(std::string_view word) {
    if (t_.substr(p_, word.size()) != word) return false;
    p_ += word.size();
    return true;
  }

  Json value(int depth) {
    if (depth > kMaxDepth) fail("nested too deeply");
    skip_space();
    switch (peek()) {
      case '{': return object(depth);
      case '[': return array(depth);
      case '"': return Json(string());
      case 't': if (take("true")) return Json(true); break;
      case 'f': if (take("false")) return Json(false); break;
      case 'n': if (take("null")) return Json(); break;
      default: return number();
    }
    fail("unknown word");
  }

  Json object(int depth) {
    Json::Object members;
    std::unordered_set<std::string> seen;
    expect('{');
    skip_space();
    if (peek() == '}') return ++p_, Json(std::move(members));
    while (true) {
      skip_space();
      std::string key = string();
      if (!seen.insert(key).second) fail("duplicate key");
      skip_space();
      expect(':');
      members.emplace_back(std::move(key), value(depth + 1));
      skip_space();
      if (peek() == ',') {
        ++p_;
        continue;
      }
      expect('}');
      members.shrink_to_fit();
      return Json(std::move(members));
    }
  }

  Json array(int depth) {
    Json::Array items;
    expect('[');
    skip_space();
    if (peek() == ']') return ++p_, Json(std::move(items));
    while (true) {
      items.push_back(value(depth + 1));
      skip_space();
      if (peek() == ',') {
        ++p_;
        continue;
      }
      expect(']');
      return Json(std::move(items));
    }
  }

  unsigned hex4() {
    unsigned v = 0;
    if (p_ + 4 > t_.size()) fail("short \\u escape");
    const auto r = std::from_chars(t_.data() + p_, t_.data() + p_ + 4, v, 16);
    if (r.ec != std::errc() || r.ptr != t_.data() + p_ + 4) fail("bad \\u escape");
    p_ += 4;
    return v;
  }

  std::string string() {
    std::string out;
    expect('"');
    while (true) {
      const char c = peek();
      if (c == '"') return ++p_, out;
      if (static_cast<unsigned char>(c) < 0x20) fail("raw control character in string");
      if (c != '\\') {
        char32_t cp = 0;
        const int n = decode_utf8(t_, p_, cp);
        if (n == 0) fail("invalid UTF-8");
        out.append(t_, p_, static_cast<std::size_t>(n));
        p_ += static_cast<std::size_t>(n);
        continue;
      }
      ++p_;
      const char e = peek();
      ++p_;
      switch (e) {
        case '"': case '\\': case '/': out.push_back(e); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          char32_t cp = hex4();
          if (cp >= 0xDC00 && cp <= 0xDFFF) fail("unpaired surrogate");
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (!take("\\u")) fail("unpaired surrogate");
            const char32_t low = hex4();
            if (low < 0xDC00 || low > 0xDFFF) fail("unpaired surrogate");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
          }
          append_utf8(out, cp);
          break;
        }
        default: fail("bad escape");
      }
    }
  }

  Json number() {
    const std::size_t start = p_;
    auto digits = [&] {
      const std::size_t first = p_;
      while (p_ < t_.size() && t_[p_] >= '0' && t_[p_] <= '9') ++p_;
      if (p_ == first) fail("expected a value");
    };
    bool integral = true;
    if (peek() == '-') ++p_;
    if (p_ < t_.size() && t_[p_] == '0') ++p_; else digits();
    if (p_ < t_.size() && t_[p_] == '.') {
      integral = false;
      ++p_;
      digits();
    }
    if (p_ < t_.size() && (t_[p_] == 'e' || t_[p_] == 'E')) {
      integral = false;
      ++p_;
      if (p_ < t_.size() && (t_[p_] == '+' || t_[p_] == '-')) ++p_;
      digits();
    }
    const char* first = t_.data() + start;
    const char* last = t_.data() + p_;
    if (integral) {
      std::int64_t i = 0;
      if (std::from_chars(first, last, i).ec == std::errc()) return Json(i);
    }
    double d = 0;
    const auto r = std::from_chars(first, last, d);
    if (r.ec == std::errc::result_out_of_range) fail("number out of range");
    return Json(d);
  }
};

[[noreturn]] void wrong_type(const char* wanted) { throw Error(std::string("JSON value is not ") + wanted); }

void write(std::string& out, const Json& v) {
  if (v.is_null()) {
    out += "null";
  } else if (v.is_bool()) {
    out += v.as_bool() ? "true" : "false";
  } else if (v.is_int()) {
    out += std::to_string(v.as_int());
  } else if (v.is_number()) {
    const double d = v.as_double();
    if (!std::isfinite(d)) throw Error("JSON cannot hold an infinite or NaN number");
    char buf[32];
    const auto r = std::to_chars(buf, buf + sizeof buf, d);
    const std::string_view digits(buf, static_cast<std::size_t>(r.ptr - buf));
    out += digits;
    if (digits.find_first_of(".e") == std::string_view::npos) out += ".0";  // so it reads back as a double
  } else if (v.is_string()) {
    append_json_string(out, v.as_string());
  } else if (v.is_array()) {
    out += '[';
    bool first = true;
    for (const Json& x : v.as_array()) {
      if (!std::exchange(first, false)) out += ',';
      write(out, x);
    }
    out += ']';
  } else {
    out += '{';
    bool first = true;
    for (const auto& [key, x] : v.as_object()) {
      if (!std::exchange(first, false)) out += ',';
      append_json_string(out, key);
      out += ':';
      write(out, x);
    }
    out += '}';
  }
}

}  // namespace

void append_json_string(std::string& out, std::string_view s) {
  static constexpr char hex[] = "0123456789abcdef";
  out += '"';
  for (const char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          out += "\\u00";
          out += hex[c >> 4];
          out += hex[c & 15];
        } else {
          out += c;
        }
    }
  }
  out += '"';
}

Json Json::parse(std::string_view text) { return Parser(text).run(); }

std::string Json::dump() const {
  std::string out;
  write(out, *this);
  return out;
}

bool Json::as_bool() const {
  if (const bool* p = std::get_if<bool>(&v_)) return *p;
  wrong_type("a boolean");
}
std::int64_t Json::as_int() const {
  if (const std::int64_t* p = std::get_if<std::int64_t>(&v_)) return *p;
  wrong_type("an integer");
}
double Json::as_double() const {
  if (const std::int64_t* p = std::get_if<std::int64_t>(&v_)) return static_cast<double>(*p);
  if (const double* p = std::get_if<double>(&v_)) return *p;
  wrong_type("a number");
}
const std::string& Json::as_string() const {
  if (const std::string* p = std::get_if<std::string>(&v_)) return *p;
  wrong_type("a string");
}
const Json::Array& Json::as_array() const {
  if (const Array* p = std::get_if<Array>(&v_)) return *p;
  wrong_type("an array");
}
const Json::Object& Json::as_object() const {
  if (const Object* p = std::get_if<Object>(&v_)) return *p;
  wrong_type("an object");
}

const Json* Json::find(std::string_view key) const {
  for (const Member& m : as_object())
    if (m.first == key) return &m.second;
  return nullptr;
}
const Json& Json::at(std::string_view key) const {
  if (const Json* p = find(key)) return *p;
  throw Error("JSON object has no \"" + std::string(key) + "\"");
}

}  // namespace pllm
