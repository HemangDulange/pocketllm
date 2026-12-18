#include "server.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <ctime>
#include <optional>

#include "error.h"
#include "json.h"
#include "utf8_stream.h"

namespace pllm {
namespace {

const char* reason(int status) {
  switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 411: return "Length Required";
    case 413: return "Content Too Large";
    case 415: return "Unsupported Media Type";
    case 431: return "Request Header Fields Too Large";
    case 503: return "Service Unavailable";
    default: return "Internal Server Error";
  }
}

std::string head(int status, const char* type) {
  return "HTTP/1.1 " + std::to_string(status) + " " + reason(status) + "\r\nContent-Type: " + type +
         "\r\nConnection: close\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n";
}

void respond(const Socket& client, int status, const char* type, std::string_view body) {
  if (client.write(head(status, type) + "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n")) client.write(body);
}

std::string lower(std::string_view s) {
  std::string out(s);
  for (char& c : out)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  return out;
}

std::string_view trim(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
  return s;
}

// What the client asked for, checked.
struct ChatRequest {
  std::vector<ChatMessage> messages;
  ReplyOptions options;
  std::optional<Schema> schema;
  bool stream = false, usage = false, xray = false;
};

std::string message_text(const Json& content) {
  if (content.is_string()) return content.as_string();
  std::string text;
  for (const Json& part : content.as_array()) {
    if (part.at("type").as_string() != "text") throw Error("only text content is supported");
    text += part.at("text").as_string();
  }
  return text;
}

ChatRequest parse_chat_request(const Json& j) {
  ChatRequest r;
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
  return r;
}

double rounded(double v) { return std::round(v * 10000) / 10000; }

}  // namespace

HttpRequest parse_http_head(std::string_view text) {
  HttpRequest r;
  auto next_line = [&]() -> std::string_view {
    const std::size_t end = text.find("\r\n");
    const std::string_view line = text.substr(0, end);
    text.remove_prefix(end == std::string_view::npos ? text.size() : end + 2);
    return line;
  };
  const std::string_view first = next_line();
  const std::size_t a = first.find(' '), b = first.rfind(' ');
  if (a == std::string_view::npos || a == b || first.substr(b + 1, 7) != "HTTP/1.") throw HttpError{400, "not an HTTP/1.1 request"};
  r.method = first.substr(0, a);
  r.path = first.substr(a + 1, b - a - 1);
  if (r.path.empty() || r.path[0] != '/' || r.path.find(' ') != std::string::npos) throw HttpError{400, "bad request path"};
  if (const std::size_t query = r.path.find('?'); query != std::string::npos) r.path.resize(query);
  while (!text.empty()) {
    const std::string_view line = next_line();
    if (line.empty()) break;
    const std::size_t colon = line.find(':');
    if (colon == std::string_view::npos || colon == 0 || line[0] == ' ' || line[colon - 1] == ' ') throw HttpError{400, "bad header line"};
    if (!r.headers.emplace(lower(line.substr(0, colon)), trim(line.substr(colon + 1))).second) {
      const std::string name = lower(line.substr(0, colon));
      if (name == "content-length" || name == "host" || name == "origin") throw HttpError{400, "repeated header"};
    }
  }
  return r;
}

Server::Server(Assistant& assistant, std::string_view page, int port)
    : assistant_(assistant), page_(page), listener_(Socket::listen(port)), port_(listener_.port()) {}

Server::~Server() {
  stop();
  queue_filled_.notify_all();
  for (std::thread& t : handlers_) t.join();
}

void Server::run() {
  for (int i = 0; i < kHandlers; ++i) handlers_.emplace_back([this] { handle_connections(); });
  while (!stop_) {
    Socket client = listener_.accept(100);
    if (!client.valid()) continue;
    {
      const std::lock_guard lock(queue_mutex_);
      if (queue_.size() < 32) queue_.push_back(std::move(client));  // otherwise it is closed right here
    }
    queue_filled_.notify_one();
  }
  queue_filled_.notify_all();
  for (std::thread& t : handlers_) t.join();
  handlers_.clear();
}

void Server::handle_connections() {
  while (true) {
    Socket client;
    {
      std::unique_lock lock(queue_mutex_);
      queue_filled_.wait_for(lock, std::chrono::milliseconds(200), [&] { return stop_ || !queue_.empty(); });
      if (stop_) return;
      if (queue_.empty()) continue;
      client = std::move(queue_.front());
      queue_.pop_front();
    }
    handle(client);
  }
}

HttpRequest Server::receive(const Socket& client) const {
  std::string data;
  char buffer[4096];
  std::size_t end = std::string::npos;
  while ((end = data.find("\r\n\r\n")) == std::string::npos) {
    if (data.size() > kMaxHead) throw HttpError{431, "request headers are too long"};
    const int n = client.read(buffer, sizeof buffer);
    if (n <= 0) throw HttpError{0, ""};  // gone before the request was complete: nobody to answer
    data.append(buffer, static_cast<std::size_t>(n));
  }
  HttpRequest r = parse_http_head(std::string_view(data).substr(0, end + 2));
  if (r.headers.contains("transfer-encoding")) throw HttpError{411, "send a Content-Length"};
  std::size_t length = 0;
  if (const auto it = r.headers.find("content-length"); it != r.headers.end()) {
    const std::string& s = it->second;
    const auto parsed = std::from_chars(s.data(), s.data() + s.size(), length);
    if (s.empty() || parsed.ec != std::errc() || parsed.ptr != s.data() + s.size()) throw HttpError{400, "bad Content-Length"};
  } else if (r.method == "POST") {
    throw HttpError{411, "send a Content-Length"};
  }
  if (length > kMaxBody) throw HttpError{413, "the request is larger than 256 KB"};
  r.body = data.substr(end + 4);
  while (r.body.size() < length) {
    const int n = client.read(buffer, static_cast<int>(std::min(sizeof buffer, length - r.body.size())));
    if (n <= 0) throw HttpError{0, ""};
    r.body.append(buffer, static_cast<std::size_t>(n));
  }
  r.body.resize(length);
  return r;
}

// Any web page in the user's browser can send requests to this computer. Refuse them unless they
// come from our own page, so that other sites can neither read chats nor use up the processor.
void Server::check_origin(const HttpRequest& request) const {
  const std::string port = ":" + std::to_string(port_);
  const auto host = request.headers.find("host");
  if (host == request.headers.end() || (host->second != "127.0.0.1" + port && host->second != "localhost" + port)) throw HttpError{403, "this server only answers to 127.0.0.1 and localhost"};
  const auto origin = request.headers.find("origin");
  if (origin != request.headers.end() && origin->second != "http://127.0.0.1" + port && origin->second != "http://localhost" + port)
    throw HttpError{403, "requests from other web sites are not allowed"};
}

void Server::handle(const Socket& client) {
  auto error = [&](int status, const std::string& message) {
    const Json body = Json::Object{{"error", Json::Object{{"message", message}, {"type", status < 500 ? "invalid_request_error" : "server_error"}}}};
    respond(client, status, "application/json", body.dump());
  };
  try {
    const HttpRequest r = receive(client);
    check_origin(r);
    const bool get = r.method == "GET";
    const bool known = r.path == "/" || r.path == "/api/status" || r.path == "/v1/models" || r.path == "/v1/chat/completions";
    if (!known) throw HttpError{404, "there is nothing at " + r.path};
    if (get != (r.path != "/v1/chat/completions") || (!get && r.method != "POST")) throw HttpError{405, r.method + " does not work for " + r.path};
    if (r.path == "/") {
      respond(client, 200, "text/html; charset=utf-8", page_);
    } else if (r.path == "/api/status") {
      respond(client, 200, "application/json", status());
    } else if (r.path == "/v1/models") {
      const Json model = Json::Object{{"id", assistant_.name()}, {"object", "model"}, {"created", 0}, {"owned_by", "pocketllm"}};
      respond(client, 200, "application/json", Json(Json::Object{{"object", "list"}, {"data", Json::Array{model}}}).dump());
    } else {
      chat_completion(r, client);
    }
  } catch (const HttpError& e) {
    if (e.status) error(e.status, e.message);
  } catch (const Error& e) {
    error(400, e.what());
  } catch (const std::exception& e) {
    error(500, e.what());
  }
}

std::string Server::status() const {
  const ModelConfig& c = assistant_.model().config();
  auto size = [](std::size_t bytes) { return Json(static_cast<std::int64_t>(bytes)); };
  return Json(Json::Object{
                  {"model", assistant_.name()},
                  {"format", format_name(assistant_.model().format())},
                  {"layers", c.layers},
                  {"context", assistant_.engine_options().context},
                  {"threads", assistant_.engine_options().threads},
                  {"kernels", best_kernels().name},
                  {"draft", assistant_.has_draft()},
                  {"busy", waiting_.load() > 0},
                  {"memory", Json::Object{{"current", size(current_memory())}, {"peak", size(peak_memory())}, {"planned", size(assistant_.planned_memory())}, {"limit", size(assistant_.max_ram())}}},
              })
      .dump();
}

void Server::chat_completion(const HttpRequest& request, const Socket& client) {
  const auto type = request.headers.find("content-type");
  if (type == request.headers.end() || lower(type->second).substr(0, 16) != "application/json") throw HttpError{415, "send Content-Type: application/json"};
  ChatRequest r = parse_chat_request(Json::parse(request.body));
  if (r.schema) r.options.schema = &*r.schema;

  struct Waiting {
    std::atomic<int>& n;
    ~Waiting() { --n; }
  };
  if (waiting_.fetch_add(1) > kMaxWaiting) {
    --waiting_;
    throw HttpError{503, "the model is busy with other requests"};
  }
  const Waiting waiting{waiting_};
  const std::lock_guard lock(model_mutex_);

  using Clock = std::chrono::steady_clock;
  const auto milliseconds = [](auto d) { return std::chrono::duration<double, std::milli>(d).count(); };
  const Tokenizer& tokenizer = assistant_.tokenizer();
  const std::string id = "chatcmpl-" + std::to_string(++replies_);
  const std::int64_t created = static_cast<std::int64_t>(std::time(nullptr));
  // One token as text. Parts of a character are shown as a replacement sign.
  auto show = [&](std::int32_t token) {
    Utf8Stream s;
    return s.push(tokenizer.token_bytes(token)) + s.finish();
  };

  bool started = false, connected = true;
  auto send_event = [&](Json::Object choice, Json::Object extra) {
    Json::Object chunk{{"id", id}, {"object", "chat.completion.chunk"}, {"created", created}, {"model", assistant_.name()}};
    chunk.emplace_back("choices", choice.empty() ? Json::Array{} : Json::Array{Json(std::move(choice))});
    for (auto& member : extra) chunk.push_back(std::move(member));
    if (!started) {
      // Only now, because until the first token an error can still be reported properly.
      started = true;
      connected = client.write(head(200, "text/event-stream") + "\r\n");
    }
    connected = connected && client.write("data: " + Json(std::move(chunk)).dump() + "\n\n");
    return connected;
  };
  auto choice = [](Json::Object delta, Json finish) { return Json::Object{{"index", 0}, {"delta", std::move(delta)}, {"finish_reason", std::move(finish)}}; };

  const auto begin = Clock::now();
  auto last = begin;
  double first_token = 0;
  Utf8Stream text;
  std::string whole;
  Json::Array prompt_tokens;
  if (r.xray) r.options.xray = &assistant_.xray();

  auto describe_xray = [&](std::int32_t token, double ms) {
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
  };

  const Reply reply = assistant_.chat().reply(
      r.messages, r.options,
      [&](std::int32_t token) {
        const auto now = Clock::now();
        const double ms = milliseconds(now - last);
        if (first_token == 0) first_token = milliseconds(now - begin);
        const std::string piece = text.push(tokenizer.token_bytes(token));
        whole += piece;
        if (!r.stream) return true;
        Json::Object extra;
        if (r.xray) extra.emplace_back("xray", describe_xray(token, ms));
        Json::Object delta;
        if (!started) {
          delta.emplace_back("role", "assistant");
          if (r.xray) extra.emplace_back("xray_prompt", std::move(prompt_tokens));
        }
        delta.emplace_back("content", piece);
        send_event(choice(std::move(delta), nullptr), std::move(extra));
        last = Clock::now();  // sending does not count as time for the next token
        return connected && !stop_;
      },
      [&](std::span<const std::int32_t> tokens) {
        if (r.xray)
          for (const std::int32_t t : tokens) prompt_tokens.push_back(show(t));
      });
  const double total = milliseconds(Clock::now() - begin);
  const std::string rest = text.finish();
  whole += rest;

  const char* finish = reply.finish == Finish::EndOfTurn ? "stop" : "length";
  const std::int64_t written = static_cast<std::int64_t>(reply.tokens.size());
  Json usage = Json::Object{{"prompt_tokens", reply.prompt_tokens}, {"completion_tokens", written}, {"total_tokens", reply.prompt_tokens + written}};
  Json timing = Json::Object{{"first_token_ms", rounded(first_token)},
                             {"total_ms", rounded(total)},
                             {"reused_tokens", reply.reused_tokens},
                             {"dropped_messages", reply.dropped_messages},
                             {"tokens_per_second", written > 1 ? rounded(1000.0 * static_cast<double>(written - 1) / std::max(0.001, total - first_token)) : 0.0}};
  if (!r.stream) {
    const Json message = Json::Object{{"role", "assistant"}, {"content", whole}};
    const Json body = Json::Object{{"id", id},
                                   {"object", "chat.completion"},
                                   {"created", created},
                                   {"model", assistant_.name()},
                                   {"choices", Json::Array{Json::Object{{"index", 0}, {"message", message}, {"finish_reason", finish}}}},
                                   {"usage", usage},
                                   {"pocketllm", timing}};
    respond(client, 200, "application/json", body.dump());
    return;
  }
  if (!rest.empty()) send_event(choice({{"content", rest}}, nullptr), {});
  send_event(choice({}, finish), {{"pocketllm", timing}});
  if (r.usage) send_event({}, {{"usage", usage}});
  if (connected) client.write("data: [DONE]\n\n");
}

}  // namespace pllm
