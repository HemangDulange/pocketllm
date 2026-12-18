// The functions that the web page calls in the browser version.
//
// Usage: buffer = pllm_reserve(size); copy the model file there; pllm_load(); then for each
// message pllm_start(request JSON) and pllm_next() until it returns an empty string. Functions that
// return text return "error: ..." if something went wrong. Text stays valid until the next call.
#include <emscripten/emscripten.h>

#include <optional>

#include "api.h"
#include "error.h"

using namespace pllm;

namespace {

std::span<std::uint8_t> model_bytes;
std::optional<Assistant> assistant;
std::optional<ChatRequest> request;
std::optional<ReplyStream> reply;
std::string text;

template <class Body>
const char* guarded(const Body& body) {
  try {
    text = body();
  } catch (const std::exception& e) {
    text = std::string("error: ") + e.what();
  }
  return text.c_str();
}

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE std::uint8_t* pllm_reserve(std::size_t size) {
  model_bytes = {static_cast<std::uint8_t*>(aligned_alloc(64, (size + 63) / 64 * 64)), size};
  return model_bytes.data();
}

EMSCRIPTEN_KEEPALIVE const char* pllm_load(const char* name, int context, int max_megabytes) {
  return guarded([&]() -> std::string {
    AssistantOptions o;
    o.model_path = name;
    o.model_bytes = model_bytes;
    o.speculation = Speculation::Lookup;
    o.engine.context = context;
    o.max_ram = static_cast<std::size_t>(max_megabytes) * kMegabyte;
    std::string plan;
    assistant.emplace(o, [&](const std::string& s) { plan = s; });
    return plan;
  });
}

EMSCRIPTEN_KEEPALIVE const char* pllm_status() {
  return guarded([] { return describe_status(*assistant, reply.has_value()).dump(); });
}

EMSCRIPTEN_KEEPALIVE const char* pllm_start(const char* json) {
  return guarded([&]() -> std::string {
    reply.reset();
    request.emplace(Json::parse(json));
    reply.emplace(*assistant, *request);
    return "";
  });
}

EMSCRIPTEN_KEEPALIVE const char* pllm_next() {
  return guarded([]() -> std::string {
    if (!reply) return "";
    if (auto chunk = reply->next()) return *chunk;
    reply.reset();
    return "";
  });
}

EMSCRIPTEN_KEEPALIVE void pllm_stop() {
  if (reply) reply->stop();
}

}  // extern "C"
