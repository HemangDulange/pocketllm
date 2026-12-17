#pragma once
// A small strict JSON (RFC 8259) parser and writer.
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace pllm {

class Json {
 public:
  using Array = std::vector<Json>;
  using Member = std::pair<std::string, Json>;
  using Object = std::vector<Member>;  // keeps file order; keys are unique

  Json() = default;
  Json(std::nullptr_t) {}
  Json(bool b) : v_(b) {}
  Json(int i) : v_(static_cast<std::int64_t>(i)) {}
  Json(std::int64_t i) : v_(i) {}
  Json(double d) : v_(d) {}
  Json(const char* s) : v_(std::string(s)) {}
  Json(std::string s) : v_(std::move(s)) {}
  Json(Array a) : v_(std::move(a)) {}
  Json(Object o) : v_(std::move(o)) {}

  // Throws Error with the byte offset on any syntax error, duplicate key, invalid UTF-8,
  // or nesting deeper than 200 levels.
  static Json parse(std::string_view text);

  bool is_null() const { return std::holds_alternative<std::monostate>(v_); }
  bool is_bool() const { return std::holds_alternative<bool>(v_); }
  bool is_int() const { return std::holds_alternative<std::int64_t>(v_); }
  bool is_number() const { return is_int() || std::holds_alternative<double>(v_); }
  bool is_string() const { return std::holds_alternative<std::string>(v_); }
  bool is_array() const { return std::holds_alternative<Array>(v_); }
  bool is_object() const { return std::holds_alternative<Object>(v_); }

  // Typed access; throws Error when the value has another type.
  bool as_bool() const;
  std::int64_t as_int() const;
  double as_double() const;
  const std::string& as_string() const;
  const Array& as_array() const;
  const Object& as_object() const;

  // Object lookup: find returns nullptr when absent, at throws.
  const Json* find(std::string_view key) const;
  const Json& at(std::string_view key) const;

  std::string dump() const;
  bool operator==(const Json& other) const { return v_ == other.v_; }

 private:
  std::variant<std::monostate, bool, std::int64_t, double, std::string, Array, Object> v_;
};

// Appends s to out as a quoted JSON string.
void append_json_string(std::string& out, std::string_view s);

// Length of the valid UTF-8 sequence at s[i] (1 to 4), or 0 when it is malformed.
// On success cp receives the code point.
int decode_utf8(std::string_view s, std::size_t i, char32_t& cp);
void append_utf8(std::string& out, char32_t cp);

}  // namespace pllm
