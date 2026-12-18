#pragma once
// An independent check that a JSON value follows a schema. It shares no code with src/json_schema.cpp.
#include "json.h"

namespace test {

inline std::size_t characters(const std::string& s) {
  std::size_t n = 0;
  for (const char c : s) n += (c & 0xC0) != 0x80;
  return n;
}

inline bool valid(const pllm::Json& v, const pllm::Json& schema, const pllm::Json& root) {
  if (const auto* ref = schema.find("$ref")) {
    const std::string& path = ref->as_string();
    if (path == "#") return valid(v, root, root);
    const std::size_t slash = path.rfind('/');
    return valid(v, root.at(path.substr(2, slash - 2)).at(path.substr(slash + 1)), root);
  }
  for (const char* key : {"anyOf", "oneOf"})
    if (const auto* options = schema.find(key)) {
      for (const auto& o : options->as_array())
        if (valid(v, o, root)) return true;
      return false;
    }
  if (const auto* type = schema.find("type")) {
    auto matches = [&](const std::string& t) {
      if (t == "object") return v.is_object();
      if (t == "array") return v.is_array();
      if (t == "string") return v.is_string();
      if (t == "integer") return v.is_int();
      if (t == "number") return v.is_number();
      if (t == "boolean") return v.is_bool();
      return t == "null" && v.is_null();
    };
    bool any = false;
    if (type->is_array())
      for (const auto& t : type->as_array()) any |= matches(t.as_string());
    else
      any = matches(type->as_string());
    if (!any) return false;
  }
  if (const auto* values = schema.find("enum")) {
    bool any = false;
    for (const auto& x : values->as_array()) any |= x == v;
    if (!any) return false;
  }
  if (const auto* value = schema.find("const"); value && !(*value == v)) return false;
  auto limit = [&](const char* key, std::int64_t fallback) {
    const auto* x = schema.find(key);
    return x ? x->as_int() : fallback;
  };
  if (v.is_int() && (v.as_int() < limit("minimum", INT64_MIN) || v.as_int() > limit("maximum", INT64_MAX))) return false;
  if (v.is_string()) {
    const auto n = static_cast<std::int64_t>(characters(v.as_string()));
    if (n < limit("minLength", 0) || n > limit("maxLength", INT64_MAX)) return false;
  }
  if (v.is_array()) {
    const auto n = static_cast<std::int64_t>(v.as_array().size());
    if (n < limit("minItems", 0) || n > limit("maxItems", INT64_MAX)) return false;
    for (const auto& x : v.as_array())
      if (!valid(x, schema.at("items"), root)) return false;
  }
  if (v.is_object() && schema.find("type")) {
    if (const auto* required = schema.find("required"))
      for (const auto& name : required->as_array())
        if (!v.find(name.as_string())) return false;
    const auto* properties = schema.find("properties");
    for (const auto& [name, x] : v.as_object()) {
      const auto* rule = properties ? properties->find(name) : nullptr;
      if (!rule || !valid(x, *rule, root)) return false;  // we never write undeclared properties
    }
  }
  return true;
}

}  // namespace test
