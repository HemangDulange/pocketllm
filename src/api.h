#pragma once
// The OpenAI-style chat interface as plain JSON, shared by the web server and the browser version.
#include <chrono>
#include <deque>
#include <optional>
#include <string>
#include <vector>

#include "assistant.h"
#include "json.h"
#include "utf8_stream.h"

namespace pllm {

// A chat completion request. The constructor throws Error if anything in it is wrong.
struct ChatRequest {
  explicit ChatRequest(const Json& j);
  std::vector<ChatMessage> messages;
  ReplyOptions options;  // without the schema and X-ray pointers
  std::optional<Schema> schema;
  bool stream = false, usage = false, xray = false;
};

// Answers a request piece by piece. `request` and `assistant` must outlive it.
class ReplyStream {
 public:
  ReplyStream(Assistant& assistant, const ChatRequest& request);
  ~ReplyStream() { stop(); }
  ReplyStream(const ReplyStream&) = delete;
  ReplyStream& operator=(const ReplyStream&) = delete;

  // The next "chat.completion.chunk" as JSON text, or nothing when the reply is complete.
  std::optional<std::string> next();
  // Ends the reply after the last token; next() then still gives the closing chunks.
  void stop() { stopped_ = true; }
  // The complete "chat.completion" once next() has returned nothing.
  Json whole() const;

 private:
  using Clock = std::chrono::steady_clock;
  bool receive(std::int32_t token);
  void finish();
  void add_chunk(Json::Array choices, Json::Object extra);
  Json::Object describe_xray(std::int32_t token, double ms) const;
  std::string show(std::int32_t token) const;
  Json usage() const;
  Json timing() const;

  Assistant& assistant_;
  const ChatRequest& request_;
  const std::string id_;
  const std::int64_t created_;
  const Clock::time_point begin_ = Clock::now();
  Clock::time_point last_ = begin_;
  double first_token_ms_ = 0, total_ms_ = 0;
  std::deque<std::string> ready_;
  Json::Array prompt_tokens_;
  Utf8Stream text_;
  std::string whole_;
  bool first_ = true, stopped_ = false, finished_ = false;
};

// Model and memory, for the page.
Json describe_status(const Assistant& assistant, bool busy);

}  // namespace pllm
