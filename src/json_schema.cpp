#include "json_schema.h"

#include <algorithm>
#include <limits>

#include "error.h"

namespace pllm {
namespace {

constexpr std::int64_t kUnlimited = std::numeric_limits<std::int32_t>::max();
constexpr std::int64_t kLargestInteger = 999'999'999'999'999;  // 15 digits, exact in every JSON reader
constexpr int kMaxDigits = 15;
constexpr std::size_t kMaxShortest = 20000;

const std::string kQuote = "\"", kOpenObject = "{", kCloseObject = "}", kOpenArray = "[", kCloseArray = "]", kComma = ",";

[[noreturn]] void refuse(const std::string& what) { throw Error("JSON schema: " + what); }

std::int64_t limit(const Json& schema, const char* name, std::int64_t fallback, std::int64_t smallest, std::int64_t largest) {
  const Json* v = schema.find(name);
  if (!v) return fallback;
  if (!v->is_int()) refuse(std::string(name) + " must be a whole number");
  if (v->as_int() < smallest || v->as_int() > largest) refuse(std::string(name) + " is out of range");
  return v->as_int();
}

void check_keywords(const Json& schema, std::initializer_list<std::string_view> known) {
  static constexpr std::string_view kNotes[] = {"title", "description", "default", "examples", "$schema", "$id", "$comment", "$defs", "definitions"};
  for (const auto& [key, value] : schema.as_object()) {
    const std::string_view k = key;
    if (std::find(known.begin(), known.end(), k) == known.end() && std::find(std::begin(kNotes), std::end(kNotes), k) == std::end(kNotes))
      refuse("\"" + key + "\" is not supported here");
  }
}

bool has_type(const Json& v, const std::string& type) {
  if (type == "integer") return v.is_int();
  return (type == "object" && v.is_object()) || (type == "array" && v.is_array()) || (type == "string" && v.is_string()) ||
         (type == "number" && v.is_number()) || (type == "boolean" && v.is_bool()) || (type == "null" && v.is_null());
}

// Does v agree with the "type" rule of the schema, if there is one?
bool type_allows(const Json& schema, const Json& v) {
  const Json* type = schema.find("type");
  if (!type) return true;
  if (!type->is_array()) return has_type(v, type->as_string());
  return std::any_of(type->as_array().begin(), type->as_array().end(), [&](const Json& t) { return has_type(v, t.as_string()); });
}

bool is_hex(std::uint8_t b) { return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F'); }
bool is_digit(std::uint8_t b) { return b >= '0' && b <= '9'; }

}  // namespace

Schema::Schema(const Json& json) {
  root_ = compile(json, json);
  find_shortest();
}

int Schema::compile(const Json& schema, const Json& root) {
  if (nodes_.size() > 2000) refuse("too large");
  if (!schema.is_object()) refuse("every schema must be an object");
  const int index = static_cast<int>(nodes_.size());

  if (const Json* ref = schema.find("$ref")) {
    check_keywords(schema, {"$ref"});
    const std::string& path = ref->as_string();
    for (const auto& [known, node] : references_)
      if (known == path) return node;
    const Json* target = nullptr;
    if (path == "#") target = &root;
    for (const char* group : {"$defs", "definitions"}) {
      const std::string prefix = "#/" + std::string(group) + "/";
      if (path.starts_with(prefix) && root.find(group)) target = root.at(group).find(path.substr(prefix.size()));
    }
    if (!target) refuse("cannot find " + path);
    // A node that stands for the target is registered first, so that the target may refer to itself.
    nodes_.emplace_back();
    nodes_.back().kind = Kind::AnyOf;
    references_.emplace_back(path, index);
    const int node = compile(*target, root);
    nodes_[static_cast<std::size_t>(index)].options = {node};
    return index;
  }

  nodes_.emplace_back();
  Node n;
  if (const Json* values = schema.find("enum")) {
    check_keywords(schema, {"enum", "type"});
    for (const Json& v : values->as_array())
      if (type_allows(schema, v)) n.literals.push_back(v.dump());
    if (n.literals.empty()) refuse("enum has no value of the right type");
  } else if (const Json* value = schema.find("const")) {
    check_keywords(schema, {"const", "type"});
    if (!type_allows(schema, *value)) refuse("const is not of the right type");
    n.literals.push_back(value->dump());
  } else if (schema.find("anyOf") || schema.find("oneOf")) {
    const char* name = schema.find("anyOf") ? "anyOf" : "oneOf";
    check_keywords(schema, {name});
    n.kind = Kind::AnyOf;
    for (const Json& option : schema.at(name).as_array()) n.options.push_back(compile(option, root));
    if (n.options.empty()) refuse(std::string(name) + " must not be empty");
  } else {
    const Json* type = schema.find("type");
    if (!type) refuse("every schema needs a type, enum, const, anyOf, oneOf or $ref");
    if (type->is_array()) {
      n.kind = Kind::AnyOf;
      for (const Json& t : type->as_array()) {
        // The same schema with a single type. Rules that belong to other types do not matter for it.
        Json::Object one;
        for (const auto& [key, v] : schema.as_object()) {
          const bool array_rule = key == "items" || key == "minItems" || key == "maxItems";
          const bool object_rule = key == "properties" || key == "required" || key == "additionalProperties";
          const bool string_rule = key == "minLength" || key == "maxLength";
          const bool number_rule = key == "minimum" || key == "maximum";
          const std::string& name = t.as_string();
          if ((array_rule && name != "array") || (object_rule && name != "object") || (string_rule && name != "string") ||
              (number_rule && name != "integer" && name != "number"))
            continue;
          one.emplace_back(key, key == "type" ? t : v);
        }
        n.options.push_back(compile(Json(std::move(one)), root));
      }
      if (n.options.empty()) refuse("type must not be empty");
    } else if (type->as_string() == "object") {
      check_keywords(schema, {"type", "properties", "required", "additionalProperties"});
      if (const Json* extra = schema.find("additionalProperties"); extra && !extra->is_bool()) refuse("additionalProperties must be true or false");
      n.kind = Kind::Object;
      std::vector<std::string> required;
      if (const Json* r = schema.find("required"))
        for (const Json& name : r->as_array()) required.push_back(name.as_string());
      if (const Json* properties = schema.find("properties"))
        for (const auto& [name, value] : properties->as_object()) {
          const auto it = std::find(required.begin(), required.end(), name);
          const bool needed = it != required.end();
          while (std::find(required.begin(), required.end(), name) != required.end()) required.erase(std::find(required.begin(), required.end(), name));
          const int node = compile(value, root);
          n.properties.push_back({Json(name).dump() + ":", node, needed});
        }
      if (!required.empty()) refuse("required property \"" + required[0] + "\" is not described in properties");
    } else if (type->as_string() == "array") {
      check_keywords(schema, {"type", "items", "minItems", "maxItems"});
      n.kind = Kind::Array;
      n.min = limit(schema, "minItems", 0, 0, 10000);
      n.max = limit(schema, "maxItems", kUnlimited, 0, kUnlimited);
      n.item = compile(schema.at("items"), root);
    } else if (type->as_string() == "string") {
      check_keywords(schema, {"type", "minLength", "maxLength"});
      n.kind = Kind::String;
      n.min = limit(schema, "minLength", 0, 0, 10000);
      n.max = limit(schema, "maxLength", kUnlimited, 0, kUnlimited);
    } else if (type->as_string() == "integer") {
      check_keywords(schema, {"type", "minimum", "maximum"});
      n.kind = Kind::Integer;
      n.min = limit(schema, "minimum", -kLargestInteger, -kLargestInteger, kLargestInteger);
      n.max = limit(schema, "maximum", kLargestInteger, -kLargestInteger, kLargestInteger);
    } else if (type->as_string() == "number") {
      check_keywords(schema, {"type"});
      n.kind = Kind::Number;
    } else if (type->as_string() == "boolean") {
      check_keywords(schema, {"type"});
      n.literals = {"true", "false"};
    } else if (type->as_string() == "null") {
      check_keywords(schema, {"type"});
      n.literals = {"null"};
    } else {
      refuse("unknown type " + type->dump());
    }
    if (n.min > n.max) refuse("a minimum is larger than its maximum");
  }
  nodes_[static_cast<std::size_t>(index)] = std::move(n);
  return index;
}

void Schema::find_shortest() {
  auto node = [&](int i) -> const Node& { return nodes_[static_cast<std::size_t>(i)]; };
  // Repeated until nothing changes, because schemas can contain themselves.
  for (bool changed = true; changed;) {
    changed = false;
    for (Node& n : nodes_) {
      std::string s;
      auto consider = [&](const std::string& candidate) {
        if (!candidate.empty() && (s.empty() || candidate.size() < s.size())) s = candidate;
      };
      switch (n.kind) {
        case Kind::Literals:
          for (const std::string& l : n.literals) consider(l);
          break;
        case Kind::AnyOf:
          for (const int o : n.options) consider(node(o).shortest);
          break;
        case Kind::String: s = "\"" + std::string(static_cast<std::size_t>(n.min), 'a') + "\""; break;
        case Kind::Number: s = "0"; break;
        case Kind::Integer:
          // The number closest to zero is also the shortest.
          s = std::to_string(std::clamp<std::int64_t>(0, n.min, n.max));
          break;
        case Kind::Array: {
          const std::string& item = node(n.item).shortest;
          if (n.min > 0 && item.empty()) break;
          if (item.size() * static_cast<std::size_t>(n.min) > kMaxShortest) refuse("even the shortest possible output is too long");
          s = "[";
          for (std::int64_t i = 0; i < n.min; ++i) s += (i ? "," : "") + item;
          s += "]";
          break;
        }
        case Kind::Object: {
          std::string text = "{";
          bool known = true;
          for (const Property& p : n.properties) {
            if (!p.required) continue;
            known &= !node(p.node).shortest.empty();
            text += (text.size() > 1 ? "," : "") + p.key + node(p.node).shortest;
          }
          if (known) s = text + "}";
          break;
        }
      }
      if (s.size() > kMaxShortest) refuse("even the shortest possible output is too long");
      if (!s.empty() && (n.shortest.empty() || s.size() < n.shortest.size())) n.shortest = s, changed = true;
    }
  }
  // A choice that leads back to itself without writing anything would never get anywhere.
  for (std::size_t start = 0; start < nodes_.size(); ++start) {
    std::vector<int> open = nodes_[start].options;
    std::vector<bool> seen(nodes_.size());
    while (!open.empty()) {
      const int i = open.back();
      open.pop_back();
      if (static_cast<std::size_t>(i) == start) refuse("a definition refers directly to itself");
      if (seen[static_cast<std::size_t>(i)]) continue;
      seen[static_cast<std::size_t>(i)] = true;
      open.insert(open.end(), node(i).options.begin(), node(i).options.end());
    }
  }
  if (node(root_).shortest.empty()) refuse("it describes a value that never ends");
}

SortedTokens::SortedTokens(const Tokenizer& tokenizer) {
  for (std::int32_t id = 0; id < tokenizer.vocab_size(); ++id)
    if (!tokenizer.is_special(id) && !tokenizer.token_bytes(id).empty()) ids_.push_back(static_cast<std::uint16_t>(id));
  std::sort(ids_.begin(), ids_.end(), [&](std::uint16_t a, std::uint16_t b) { return tokenizer.token_bytes(a) < tokenizer.token_bytes(b); });
  shared_.resize(ids_.size());
  for (std::size_t i = 1; i < ids_.size(); ++i) {
    const std::string_view a = tokenizer.token_bytes(ids_[i - 1]), b = tokenizer.token_bytes(ids_[i]);
    std::size_t n = 0;
    while (n < a.size() && n < b.size() && n < 255 && a[n] == b[n]) ++n;
    shared_[i] = static_cast<std::uint8_t>(n);
  }
}

JsonConstraint::JsonConstraint(const Schema& schema, const Tokenizer& tokenizer, const SortedTokens& sorted)
    : schema_(schema), tokenizer_(tokenizer), sorted_(sorted), pool_(std::make_unique<Pool>()) {
  Frame start;
  start.node = schema_.root_;
  settle(pool_->add(start), states_, *pool_);
}

// Replaces a frame that stands for a choice by all possible first steps.
void JsonConstraint::settle(const Frame* f, States& out, Pool& pool) const {
  if (!f || (f->step != Step::Value && f->step != Step::Object && f->step != Step::Array)) {
    out.push_back(f);
    return;
  }
  const Schema::Node& n = schema_.nodes_[static_cast<std::size_t>(f->node)];
  auto then = [&](const Frame* next, Step step, int node = -1, std::int32_t count = 0) {
    Frame g;
    g.next = next;
    g.step = step;
    g.node = node;
    g.count = count;
    return pool.add(g);
  };
  auto literal = [&](const Frame* next, const std::string& text) {
    Frame g;
    g.next = next;
    g.step = Step::Literal;
    g.text = &text;
    return pool.add(g);
  };
  if (f->step == Step::Object) {
    // count = number of properties already passed, phase = 1 if at least one was written.
    for (std::size_t i = static_cast<std::size_t>(f->count); i < n.properties.size(); ++i) {
      const Schema::Property& p = n.properties[i];
      Frame rest = *f;
      rest.count = static_cast<std::int32_t>(i + 1);
      rest.phase = 1;
      const Frame* s = literal(then(then(pool.add(rest), Step::Value, p.node), Step::Space), p.key);
      if (f->phase) s = literal(then(s, Step::Space), kComma);
      out.push_back(s);
      if (p.required) return;  // neither later properties nor the end may come before this one
    }
    out.push_back(literal(f->next, kCloseObject));
    return;
  }
  if (f->step == Step::Array) {
    if (f->count < n.max) {
      Frame rest = *f;
      rest.count = n.max == kUnlimited && f->count > n.min ? f->count : f->count + 1;  // stop counting when it no longer matters
      const Frame* item = then(pool.add(rest), Step::Value, n.item);
      if (f->count > 0) out.push_back(literal(then(item, Step::Space), kComma));
      else settle(item, out, pool);
    }
    if (f->count >= n.min) out.push_back(literal(f->next, kCloseArray));
    return;
  }
  switch (n.kind) {
    case Schema::Kind::Literals:
      for (const std::string& l : n.literals) out.push_back(literal(f->next, l));
      break;
    case Schema::Kind::AnyOf:
      for (const int o : n.options) settle(then(f->next, Step::Value, o), out, pool);
      break;
    case Schema::Kind::String: out.push_back(literal(then(f->next, Step::String, f->node), kQuote)); break;
    case Schema::Kind::Integer: out.push_back(then(f->next, Step::Integer, f->node)); break;
    case Schema::Kind::Number: out.push_back(then(f->next, Step::Number, f->node)); break;
    case Schema::Kind::Object: out.push_back(literal(then(f->next, Step::Object, f->node), kOpenObject)); break;
    case Schema::Kind::Array: out.push_back(literal(then(f->next, Step::Array, f->node), kOpenArray)); break;
  }
}

// Adds to `out` every state that is possible after reading one byte.
void JsonConstraint::read(const Frame* f, std::uint8_t byte, States& out, Pool& pool) const {
  if (!f) return;  // complete: nothing may follow
  switch (f->step) {
    case Step::Literal: {
      if (static_cast<std::uint8_t>((*f->text)[static_cast<std::size_t>(f->count)]) != byte) return;
      if (static_cast<std::size_t>(f->count) + 1 == f->text->size()) return settle(f->next, out, pool);
      Frame g = *f;
      ++g.count;
      out.push_back(pool.add(g));
      return;
    }
    case Step::Space: {
      if (byte == ' ') return settle(f->next, out, pool);
      States next;
      settle(f->next, next, pool);
      for (const Frame* g : next) read(g, byte, out, pool);
      return;
    }
    case Step::String: return read_string(f, byte, out, pool);
    case Step::Integer: return read_integer(f, byte, out, pool);
    case Step::Number: return read_number(f, byte, out, pool);
    case Step::Value:
    case Step::Object:
    case Step::Array: throw Error("internal error: unsettled schema state");
  }
}

// phase 0: between characters, 1: after a backslash, 2 to 5: the four digits of \u,
// 6: inside a UTF-8 character, where value = bytes to come << 16 | lowest next byte << 8 | highest next byte.
void JsonConstraint::read_string(const Frame* f, std::uint8_t byte, States& out, Pool& pool) const {
  const Schema::Node& n = schema_.nodes_[static_cast<std::size_t>(f->node)];
  Frame g = *f;
  auto character_done = [&] {
    g.phase = 0;
    g.value = 0;
    if (n.max != kUnlimited || g.count < n.min) ++g.count;  // only count as long as it matters
  };
  switch (f->phase) {
    case 0:
      if (byte == '"') {
        if (f->count >= n.min) settle(f->next, out, pool);
        return;
      }
      if (byte < 0x20 || f->count >= n.max) return;
      if (byte == '\\') {
        g.phase = 1;
      } else if (byte < 0x80) {
        character_done();
        if (g.count == f->count) return out.push_back(f);
      } else {
        const int more = byte >= 0xC2 && byte <= 0xDF ? 1 : byte >= 0xE0 && byte <= 0xEF ? 2 : byte >= 0xF0 && byte <= 0xF4 ? 3 : 0;
        if (more == 0) return;
        const int lowest = byte == 0xE0 ? 0xA0 : byte == 0xF0 ? 0x90 : 0x80;
        const int highest = byte == 0xED ? 0x9F : byte == 0xF4 ? 0x8F : 0xBF;
        g.phase = 6;
        g.value = more << 16 | lowest << 8 | highest;
      }
      break;
    case 1:
      if (byte == 'u') g.phase = 2;
      else if (std::string_view("\"\\/bfnrt").find(static_cast<char>(byte)) != std::string_view::npos) character_done();
      else return;
      break;
    case 2: case 3: case 4: case 5:
      if (!is_hex(byte)) return;
      // \ud800 to \udfff are halves of a pair and not valid alone.
      if (f->phase == 3 && f->value == 1 && !(byte >= '0' && byte <= '7')) return;
      g.value = f->phase == 2 && (byte == 'd' || byte == 'D');
      if (f->phase == 5) character_done();
      else ++g.phase;
      break;
    default: {
      const std::int64_t more = f->value >> 16;
      if (byte < (f->value >> 8 & 0xFF) || byte > (f->value & 0xFF)) return;
      if (more == 1) character_done();
      else g.value = (more - 1) << 16 | 0x80BF;
    }
  }
  out.push_back(pool.add(g));
}

// Can digits be added (possibly none) so that the number lies inside the limits? If so, `smallest`
// receives the first such number with the fewest digits, without its sign.
bool JsonConstraint::integer_possible(const Schema::Node& n, bool negative, std::int64_t value, int digits, std::int64_t* smallest) const {
  // The allowed range for the number without its sign.
  const std::int64_t low = negative ? std::max<std::int64_t>(1, -n.max) : std::max<std::int64_t>(0, n.min), high = negative ? -n.min : n.max;
  std::int64_t factor = 1;
  for (int more = 0; digits + more <= kMaxDigits; ++more, factor *= 10) {
    if (more > 0 && digits > 0 && value == 0) return false;  // no digits after a leading zero
    if (digits + more == 0) continue;
    std::int64_t from = value * factor, to = from + factor - 1;
    if (digits == 0 && more > 1) from = factor / 10;  // the first digit must not be zero
    from = std::max(from, low);
    to = std::min(to, high);
    if (from > to) continue;
    if (smallest) *smallest = from;
    return true;
  }
  return false;
}

// phase 1: after a minus sign; count = digits so far, value = number so far without its sign.
void JsonConstraint::read_integer(const Frame* f, std::uint8_t byte, States& out, Pool& pool) const {
  const Schema::Node& n = schema_.nodes_[static_cast<std::size_t>(f->node)];
  const bool negative = f->phase == 1;
  Frame g = *f;
  if (byte == '-' && f->count == 0 && !negative) {
    g.phase = 1;
    if (integer_possible(n, true, 0, 0)) out.push_back(pool.add(g));
    return;
  }
  if (is_digit(byte)) {
    if (f->count == kMaxDigits || (f->count > 0 && f->value == 0)) return;
    g.value = f->value * 10 + (byte - '0');
    ++g.count;
    if (integer_possible(n, negative, g.value, g.count)) out.push_back(pool.add(g));
    return;
  }
  const std::int64_t number = negative ? -f->value : f->value;
  if (f->count == 0 || number < n.min || number > n.max) return;
  States next;
  settle(f->next, next, pool);
  for (const Frame* s : next) read(s, byte, out, pool);
}

// phase 0: start, 1: after minus, 2: after a leading zero, 3: whole digits, 4: after the point,
// 5: decimals, 6: after e, 7: after the sign of the exponent, 8: exponent. count = digits of this part.
void JsonConstraint::read_number(const Frame* f, std::uint8_t byte, States& out, Pool& pool) const {
  constexpr int kMaxDecimals = 10, kMaxExponent = 2;
  Frame g = *f;
  auto go = [&](std::uint8_t phase, std::int32_t count) {
    g.phase = phase;
    g.count = count;
    out.push_back(pool.add(g));
  };
  const int p = f->phase;
  if (is_digit(byte)) {
    if (p <= 1) go(byte == '0' ? 2 : 3, 1);
    else if (p == 3 && f->count < kMaxDigits) go(3, f->count + 1);
    else if (p == 4 || (p == 5 && f->count < kMaxDecimals)) go(5, p == 4 ? 1 : f->count + 1);
    else if (p == 6 || p == 7 || (p == 8 && f->count < kMaxExponent)) go(8, p == 8 ? f->count + 1 : 1);
    return;
  }
  if (byte == '-' && p == 0) return go(1, 0);
  const bool complete = p == 2 || p == 3 || p == 5 || p == 8;
  if (byte == '.' && (p == 2 || p == 3)) return go(4, 0);
  if ((byte == 'e' || byte == 'E') && complete && p != 8) return go(6, 0);
  if ((byte == '+' || byte == '-') && p == 6) return go(7, 0);
  if (!complete) return;
  States next;
  settle(f->next, next, pool);
  for (const Frame* s : next) read(s, byte, out, pool);
}

bool JsonConstraint::may_end(const Frame* f, Pool& pool) const {
  if (!f) return true;
  const Schema::Node* n = f->node >= 0 ? &schema_.nodes_[static_cast<std::size_t>(f->node)] : nullptr;
  bool complete = f->step == Step::Space;
  if (f->step == Step::Integer) {
    const std::int64_t number = f->phase == 1 ? -f->value : f->value;
    complete = f->count > 0 && number >= n->min && number <= n->max;
  }
  if (f->step == Step::Number) complete = f->phase == 2 || f->phase == 3 || f->phase == 5 || f->phase == 8;
  if (!complete) return false;
  States next;
  settle(f->next, next, pool);
  return std::any_of(next.begin(), next.end(), [&](const Frame* g) { return may_end(g, pool); });
}

// The shortest text that brings this stack to its end.
std::string JsonConstraint::finish(const Frame* f) const {
  std::string s;
  for (; f; f = f->next) {
    const Schema::Node* n = f->node >= 0 ? &schema_.nodes_[static_cast<std::size_t>(f->node)] : nullptr;
    switch (f->step) {
      case Step::Literal: s.append(*f->text, static_cast<std::size_t>(f->count)); break;
      case Step::Space: break;
      case Step::Value: s += n->shortest; break;
      case Step::String: {
        std::int64_t count = f->count;
        if (f->phase == 1) s += 'n';
        if (f->phase >= 2 && f->phase <= 5) s.append(static_cast<std::size_t>(6 - f->phase), '0');
        if (f->phase == 6) {
          s += static_cast<char>(f->value >> 8 & 0xFF);
          s.append(static_cast<std::size_t>((f->value >> 16) - 1), '\x80');
        }
        if (f->phase != 0) ++count;
        if (count < n->min) s.append(static_cast<std::size_t>(n->min - count), 'a');
        s += '"';
        break;
      }
      case Step::Integer: {
        std::int64_t number = 0;
        const bool negative = f->phase == 1 || (f->count == 0 && n->max < 0);
        if (!integer_possible(*n, negative, f->value, f->count, &number)) throw Error("internal error: dead end in JSON schema");
        if (negative && f->phase == 0) s += '-';
        s += std::to_string(number).substr(static_cast<std::size_t>(f->count));
        break;
      }
      case Step::Number:
        if (f->phase <= 1 || f->phase == 4 || f->phase == 6 || f->phase == 7) s += '0';
        break;
      case Step::Object: {
        bool first = f->phase == 0;
        for (std::size_t i = static_cast<std::size_t>(f->count); i < n->properties.size(); ++i) {
          const Schema::Property& p = n->properties[i];
          if (!p.required) continue;
          if (!first) s += ',';
          first = false;
          s += p.key + schema_.nodes_[static_cast<std::size_t>(p.node)].shortest;
        }
        s += '}';
        break;
      }
      case Step::Array:
        for (std::int64_t i = f->count; i < n->min; ++i) s += (i ? "," : "") + schema_.nodes_[static_cast<std::size_t>(n->item)].shortest;
        s += ']';
        break;
    }
  }
  return s;
}

JsonConstraint::States JsonConstraint::after(const States& from, std::string_view bytes, Pool& pool) const {
  States now = from, next;
  for (const char c : bytes) {
    next.clear();
    for (const Frame* f : now) read(f, static_cast<std::uint8_t>(c), next, pool);
    now.swap(next);
  }
  return now;
}

std::string JsonConstraint::completion(std::int32_t token) const {
  Pool pool;
  const States states = token < 0 ? states_ : after(states_, tokenizer_.token_bytes(token), pool);
  if (states.empty()) throw Error("internal error: token is not allowed by the JSON schema");
  std::string best;
  for (std::size_t i = 0; i < states.size(); ++i) {
    std::string s = finish(states[i]);
    if (i == 0 || s.size() < best.size()) best = std::move(s);
  }
  return best;
}

bool JsonConstraint::finished() const {
  return std::all_of(states_.begin(), states_.end(), [](const Frame* f) { return f == nullptr; });
}

// Copies the states into a new pool, leaving out duplicates, so that old frames can be freed.
void JsonConstraint::keep(const States& states) {
  auto pool = std::make_unique<Pool>();
  States kept;
  for (const Frame* f : states) {
    const auto same = [&](const Frame* g) {
      const Frame* a = f;
      for (; a && g; a = a->next, g = g->next)
        if (a->step != g->step || a->phase != g->phase || a->node != g->node || a->count != g->count || a->value != g->value || a->text != g->text) return false;
      return a == g;
    };
    if (std::any_of(kept.begin(), kept.end(), same)) continue;
    std::vector<const Frame*> chain;
    for (const Frame* g = f; g; g = g->next) chain.push_back(g);
    const Frame* copy = nullptr;
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
      Frame g = **it;
      g.next = copy;
      copy = pool->add(g);
    }
    kept.push_back(copy);
  }
  states_ = std::move(kept);
  pool_ = std::move(pool);
}

void JsonConstraint::accept(std::int32_t token) {
  Pool pool;
  const States next = after(states_, tokenizer_.token_bytes(token), pool);
  if (next.empty()) throw Error("internal error: token is not allowed by the JSON schema");
  keep(next);
}

std::string JsonConstraint::key() const {
  std::string k;
  for (const Frame* f : states_) {
    for (; f; f = f->next) {
      const std::int64_t values[] = {static_cast<std::int64_t>(f->step) << 8 | f->phase, f->node, f->count, f->value, static_cast<std::int64_t>(reinterpret_cast<std::intptr_t>(f->text))};
      k.append(reinterpret_cast<const char*>(values), sizeof values);
    }
    k += '|';
  }
  return k;
}

const TokenMask& JsonConstraint::allowed() {
  constexpr std::size_t kCacheSize = 16;
  std::string k = key();
  for (Cached& c : cache_)
    if (c.key == k) {
      c.used = ++clock_;
      return c.mask;
    }
  if (cache_.size() < kCacheSize) cache_.push_back({"", 0, TokenMask(tokenizer_.vocab_size())});
  Cached& entry = *std::min_element(cache_.begin(), cache_.end(), [](const Cached& a, const Cached& b) { return a.used < b.used; });
  entry.key = std::move(k);
  entry.used = ++clock_;
  entry.mask.clear();

  Pool pool;
  // steps[d] = states after the first d bytes of the current token. Tokens are sorted, so most of
  // these can be taken over from the token before.
  std::vector<States> steps{states_};
  std::size_t valid = 0;  // steps[0 .. valid] belong to the current beginning
  for (std::size_t i = 0; i < sorted_.ids_.size(); ++i) {
    const std::string_view bytes = tokenizer_.token_bytes(sorted_.ids_[i]);
    valid = std::min<std::size_t>(valid, sorted_.shared_[i]);
    if (steps[valid].empty()) continue;  // a shared beginning is already impossible
    while (valid < bytes.size() && !steps[valid].empty()) {
      if (steps.size() == valid + 1) steps.emplace_back();
      States& next = steps[valid + 1];
      next.clear();
      for (const Frame* f : steps[valid]) read(f, static_cast<std::uint8_t>(bytes[valid]), next, pool);
      ++valid;
    }
    if (!steps[valid].empty()) entry.mask.set(sorted_.ids_[i]);
  }
  if (std::any_of(states_.begin(), states_.end(), [&](const Frame* f) { return may_end(f, pool); })) entry.mask.set(tokenizer_.end_of_turn());
  return entry.mask;
}

}  // namespace pllm
