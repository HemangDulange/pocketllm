#pragma once
// A small web server for one user on this computer.
//
//   GET  /                     the web page
//   GET  /api/status           model and memory
//   GET  /v1/models            OpenAI style
//   POST /v1/chat/completions  OpenAI style, also streaming; "xray": true adds a look inside the model
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "assistant.h"
#include "socket.h"

namespace pllm {

struct HttpRequest {
  std::string method, path;
  std::map<std::string, std::string> headers;  // names in lower case
  std::string body;
};

// An answer other than 200, with the message that the client will see.
struct HttpError {
  int status;
  std::string message;
};

// Reads the part before the body. Throws HttpError if it is malformed.
HttpRequest parse_http_head(std::string_view head);

class Server {
 public:
  Server(Assistant& assistant, std::string_view page, int port);
  ~Server();
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  int port() const { return port_; }
  // Handles requests until stop() is called.
  void run();
  void stop() { stop_ = true; }

 private:
  static constexpr int kHandlers = 6;       // one can generate while the others answer small requests
  static constexpr int kMaxWaiting = 3;     // generations in line; more are refused
  static constexpr std::size_t kMaxHead = 16 * 1024, kMaxBody = 256 * 1024;

  void handle_connections();
  void handle(const Socket& client);
  HttpRequest receive(const Socket& client) const;
  void check_origin(const HttpRequest& request) const;
  void chat_completion(const HttpRequest& request, const Socket& client);
  std::string status() const;

  Assistant& assistant_;
  std::string_view page_;
  Socket listener_;
  int port_;
  std::atomic<bool> stop_ = false;
  std::vector<std::thread> handlers_;
  std::mutex queue_mutex_;
  std::condition_variable queue_filled_;
  std::deque<Socket> queue_;
  std::mutex model_mutex_;  // the model answers one request at a time
  std::atomic<int> waiting_ = 0;
  std::atomic<long> replies_ = 0;
};

}  // namespace pllm
