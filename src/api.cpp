#include "api.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <ctime>

#include "error.h"

namespace pllm {
namespace {

double rounded(double v) { return std::round(v * 10000) / 10000; }
double milliseconds(std::chrono::steady_clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }

std::string new_id() {
  static std::atomic<long> replies = 0;
  return "chatcmpl-" + std::to_string(++replies);
}

std::string message_text(const Json& content) {
  if (content.is_string()) return content.as_string();
  std::string text;
  for (const Json& part : content.as_array()) {
    if (part.at("type").as_string() != "text") throw Error("only text content is supported");
    text += part.at("text").as_string();
  }
  return text;
}

}  // namespace

ChatRequest::ChatRequest(const Json& j) {
  ChatRequest& r = *this;
  auto given = [&](const char* name) -> const Json* {
    const Json* v = j.find(name);
    return v && !v->is_null() ? v : nullptr;
  };
  for (const Json& m : j.at("messages").as_array()) {
    std::string role = m.at("role").as_string();
    if (role == "developer") role = "system";
    if (role != "system" && role != "user" && role != "assistant") throw Error("unknown role \"" + role + "\"");
    if (role == "system" && !r.messages.empty()) throw Error("a system message must be the first message");
    r.messages.push_back({role, message_text(m.at("content"))});
  }
  if (r.messages.empty()) throw Error("messages must not be empty");
  r.options.sampling = {0.7f, 40, 0.95f};
  auto number = [&](const char* name, double low, double high) -> std::optional<double> {
    const Json* v = given(name);
    if (!v) return std::nullopt;
    const double d = v->as_double();
    if (!(d >= low && d <= high)) throw Error(std::string(name) + " is out of range");
    return d;
  };
  if (const auto v = number("temperature", 0, 100)) r.options.sampling.temperature = static_cast<float>(*v);
  if (const auto v = number("top_p", 0, 1)) r.options.sampling.top_p = static_cast<float>(*v);
  if (const auto v = number("top_k", 0, 1e6)) r.options.sampling.top_k = static_cast<int>(*v);
  for (const char* name : {"max_tokens", "max_completion_tokens"})
    if (const auto v = number(name, 1, 1e6)) r.options.max_tokens = static_cast<int>(*v);
  if (const Json* v = given("seed")) r.options.seed = static_cast<std::uint64_t>(v->as_int());
  if (const Json* v = given("n"); v && v->as_int() != 1) throw Error("only n = 1 is supported");
  if (given("tools")) throw Error("tools are not supported");
  if (given("stop")) throw Error("stop is not supported");
  if (const Json* v = given("stream")) r.stream = v->as_bool();
  if (const Json* v = given("stream_options"))
    if (const Json* u = v->find("include_usage")) r.usage = u->as_bool();
  if (const Json* v = given("xray")) r.xray = v->as_bool();
  if (const Json* v = given("response_format")) {
    const std::string& type = v->at("type").as_string();
    if (type == "json_schema") r.schema.emplace(v->at("json_schema").at("schema"));
    else if (type != "text") throw Error("response_format must be text or json_schema");
  }
  r.options.sampling.check();
}

ReplyStream::ReplyStream(Assistant& assistant, const ChatRequest& request)
    : assistant_(assistant), request_(request), id_(new_id()), created_(static_cast<std::int64_t>(std::time(nullptr))) {
  ReplyOptions options = request.options;
  if (request.schema) options.schema = &*request.schema;
  if (request.xray) options.xray = &assistant.xray();
  assistant_.chat().begin(
      request.messages, options, [this](std::int32_t token) { return receive(token); },
      [this](std::span<const std::int32_t> tokens) {
        if (request_.xray)
          for (const std::int32_t t : tokens) prompt_tokens_.push_back(show(t));
      });
}

// One token as text. Parts of a character are shown as a replacement sign.
std::string ReplyStream::show(std::int32_t token) const {
  return Utf8Stream::all(assistant_.tokenizer().token_bytes(token));
}

void ReplyStream::add_chunk(Json::Array choices, Json::Object extra) {
  Json::Object chunk{{"id", id_}, {"object", "chat.completion.chunk"}, {"created", created_}, {"model", assistant_.name()}, {"choices", std::move(choices)}};
  for (auto& member : extra) chunk.push_back(std::move(member));
  ready_.push_back(Json(std::move(chunk)).dump());
}

bool ReplyStream::receive(std::int32_t token) {
  const double ms = milliseconds(Clock::now() - last_);
  if (first_token_ms_ == 0) first_token_ms_ = milliseconds(Clock::now() - begin_);
  const std::string piece = text_.push(assistant_.tokenizer().token_bytes(token));
  whole_ += piece;
  if (request_.stream) {
    Json::Object extra, delta;
    if (request_.xray) extra.emplace_back("xray", describe_xray(token, ms));
    if (first_) {
      delta.emplace_back("role", "assistant");
      if (request_.xray) extra.emplace_back("xray_prompt", std::move(prompt_tokens_));
      first_ = false;
    }
    delta.emplace_back("content", piece);
    add_chunk({Json::Object{{"index", 0}, {"delta", std::move(delta)}, {"finish_reason", nullptr}}}, std::move(extra));
  }
  return !stopped_;
}

std::optional<std::string> ReplyStream::next() {
  while (ready_.empty() && !finished_) {
    if (stopped_ || !assistant_.chat().advance()) finish();
    // Describing and sending a token does not count as time for the next one.
    if (request_.stream) last_ = Clock::now();
    else if (ready_.empty() && !finished_) return "";  // gives the caller a chance to stop
  }
  if (ready_.empty()) return std::nullopt;
  std::string s = std::move(ready_.front());
  ready_.pop_front();
  return s;
}

void ReplyStream::finish() {
  finished_ = true;
  total_ms_ = milliseconds(Clock::now() - begin_);
  const std::string rest = text_.finish();
  whole_ += rest;
  if (!request_.stream) return;
  if (!rest.empty()) add_chunk({Json::Object{{"index", 0}, {"delta", Json::Object{{"content", rest}}}, {"finish_reason", nullptr}}}, {});
  const char* reason = assistant_.chat().result().finish == Finish::EndOfTurn ? "stop" : "length";
  add_chunk({Json::Object{{"index", 0}, {"delta", Json::Object{}}, {"finish_reason", reason}}}, {{"pocketllm", timing()}});
  if (request_.usage) add_chunk({}, {{"usage", usage()}});
}

Json ReplyStream::usage() const {
  const Reply& r = assistant_.chat().result();
  const std::int64_t written = static_cast<std::int64_t>(r.tokens.size());
  return Json::Object{{"prompt_tokens", r.prompt_tokens}, {"completion_tokens", written}, {"total_tokens", r.prompt_tokens + written}};
}

Json ReplyStream::timing() const {
  const Reply& r = assistant_.chat().result();
  const double written = static_cast<double>(r.tokens.size());
  return Json::Object{{"first_token_ms", rounded(first_token_ms_)},
                      {"total_ms", rounded(total_ms_)},
                      {"reused_tokens", r.reused_tokens},
                      {"dropped_messages", r.dropped_messages},
                      {"tokens_per_second", written > 1 ? rounded(1000.0 * (written - 1) / std::max(0.001, total_ms_ - first_token_ms_)) : 0.0}};
}

Json ReplyStream::whole() const {
  const Json message = Json::Object{{"role", "assistant"}, {"content", whole_}};
  const char* reason = assistant_.chat().result().finish == Finish::EndOfTurn ? "stop" : "length";
  return Json::Object{{"id", id_},
                      {"object", "chat.completion"},
                      {"created", created_},
                      {"model", assistant_.name()},
                      {"choices", Json::Array{Json::Object{{"index", 0}, {"message", message}, {"finish_reason", reason}}}},
                      {"usage", usage()},
                      {"pocketllm", timing()}};
}

Json::Object ReplyStream::describe_xray(std::int32_t token, double ms) const {
  const XRay& x = assistant_.xray();
  const auto logits = assistant_.chat().generator().current_logits();
  // The most likely tokens, with probabilities straight from the model (temperature 1).
  constexpr std::size_t kCandidates = 8;
  std::vector<Candidate> best;
  const float largest = *std::max_element(logits.begin(), logits.end());
  double sum = 0;
  for (std::size_t i = 0; i < logits.size(); ++i) {
    sum += std::exp(logits[i] - largest);
    if (best.size() == kCandidates && logits[i] <= best.back().p) continue;
    const Candidate c{static_cast<std::int32_t>(i), logits[i]};
    best.insert(std::upper_bound(best.begin(), best.end(), c, [](const Candidate& a, const Candidate& b) { return a.p > b.p; }), c);
    if (best.size() > kCandidates) best.pop_back();
  }
  auto probability = [&](float logit) { return rounded(std::exp(logit - largest) / sum); };
  Json::Array candidates, attention, layers;
  for (const Candidate& c : best) candidates.push_back(Json::Object{{"id", c.id}, {"text", show(c.id)}, {"p", probability(c.p)}});
  for (int i = 0; i < assistant_.model().config().layers; ++i) {
    const auto w = x.layer_attention(i);
    std::vector<int> order(w.size());
    for (std::size_t k = 0; k < order.size(); ++k) order[k] = static_cast<int>(k);
    const std::size_t keep = std::min<std::size_t>(16, order.size());
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep), order.end(),
                      [&](int a, int b) { return w[static_cast<std::size_t>(a)] > w[static_cast<std::size_t>(b)]; });
    Json::Array pairs;
    for (std::size_t k = 0; k < keep; ++k) pairs.push_back(Json::Array{order[k], rounded(w[static_cast<std::size_t>(order[k])])});
    attention.push_back(std::move(pairs));
    layers.push_back(Json::Object{{"text", show(x.guess[static_cast<std::size_t>(i)])}, {"p", rounded(x.guess_p[static_cast<std::size_t>(i)])}});
  }
  // The average over all layers, for every position that matters.
  Json::Array mean;
  for (int p = 0; p < x.positions; ++p) {
    double total = 0;
    for (int i = 0; i < assistant_.model().config().layers; ++i) total += x.layer_attention(i)[static_cast<std::size_t>(p)];
    const double w = rounded(total / assistant_.model().config().layers);
    if (w >= 0.001) mean.push_back(Json::Array{p, w});
  }
  return Json::Object{{"id", token},
                      {"text", show(token)},
                      {"p", probability(logits[static_cast<std::size_t>(token)])},
                      {"position", x.positions},
                      {"ms", std::round(std::max(0.0, ms - 1000 * x.seconds) * 10) / 10},
                      {"candidates", std::move(candidates)},
                      {"attention", std::move(mean)},
                      {"layer_attention", std::move(attention)},
                      {"layers", std::move(layers)}};
}

Json describe_status(const Assistant& assistant, bool busy) {
  const ModelConfig& c = assistant.model().config();
  auto size = [](std::size_t bytes) { return Json(static_cast<std::int64_t>(bytes)); };
  return Json(Json::Object{
                  {"model", assistant.name()},
                  {"format", format_name(assistant.model().format())},
                  {"layers", c.layers},
                  {"context", assistant.engine_options().context},
                  {"threads", assistant.engine_options().threads},
                  {"kernels", best_kernels().name},
                  {"draft", assistant.has_draft()},
                  {"busy", busy},
                  {"memory", Json::Object{{"current", size(current_memory())}, {"peak", size(peak_memory())}, {"planned", size(assistant.planned_memory())}, {"limit", size(assistant.max_ram())}}},
              });
}

}  // namespace pllm
