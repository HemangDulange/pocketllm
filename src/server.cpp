#include "server.h"

#include <algorithm>
#include <charconv>
#include <chrono>

#include "api.h"
#include "error.h"
#include "json.h"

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
      respond(client, 200, "application/json", describe_status(assistant_, waiting_ > 0).dump());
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

void Server::chat_completion(const HttpRequest& request, const Socket& client) {
  const auto type = request.headers.find("content-type");
  if (type == request.headers.end() || lower(type->second).substr(0, 16) != "application/json") throw HttpError{415, "send Content-Type: application/json"};
  const ChatRequest r(Json::parse(request.body));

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

  ReplyStream reply(assistant_, r);
  if (!r.stream) {
    while (!stop_ && reply.next()) {
    }
    respond(client, 200, "application/json", reply.whole().dump());
    return;
  }
  // The answer starts only now, because until the first token an error can still be reported properly.
  auto event = reply.next();
  bool connected = client.write(head(200, "text/event-stream") + "\r\n");
  for (; event && connected && !stop_; event = reply.next()) connected = client.write("data: " + *event + "\n\n");
  if (connected) client.write("data: [DONE]\n\n");
}

}  // namespace pllm
