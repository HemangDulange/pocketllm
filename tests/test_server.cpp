// The web server from the outside: every address, errors, streaming, and an X-ray that shows the
// engine's real numbers.
#include <cmath>
#include <thread>

#include "json.h"
#include "server.h"
#include "socket.h"
#include "test.h"
#include "utf8_stream.h"

using namespace pllm;

struct Response {
  int status = 0;
  std::string head, body;
};

static Response send(int port, const std::string& request) {
  const Socket s = Socket::connect(port);
  CHECK(s.write(request));
  std::string all;
  char buffer[65536];
  for (int n = s.read(buffer, sizeof buffer); n > 0; n = s.read(buffer, sizeof buffer)) all.append(buffer, static_cast<std::size_t>(n));
  Response r;
  const std::size_t split = all.find("\r\n\r\n");
  if (all.size() < 12 || split == std::string::npos) return r;
  r.status = std::atoi(all.c_str() + 9);
  r.head = all.substr(0, split);
  r.body = all.substr(split + 4);
  return r;
}

static std::string host(int port) { return "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"; }
static Response get(int port, const std::string& path, const std::string& headers = "") { return send(port, "GET " + path + " HTTP/1.1\r\n" + host(port) + headers + "\r\n"); }
static Response post(int port, const std::string& body, const std::string& headers = "Content-Type: application/json\r\n") {
  return send(port, "POST /v1/chat/completions HTTP/1.1\r\n" + host(port) + headers + "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
}

static std::vector<Json> events(const std::string& body) {
  std::vector<Json> out;
  std::size_t at = 0;
  bool done = false;
  while (at < body.size()) {
    const std::size_t end = body.find("\n\n", at);
    if (end == std::string::npos) break;
    const std::string line = body.substr(at, end - at);
    CHECK(line.starts_with("data: ") && !done);
    if (line == "data: [DONE]") done = true;
    else out.push_back(Json::parse(line.substr(6)));
    at = end + 2;
  }
  CHECK(done);
  return out;
}

static void utf8() {
  Utf8Stream s;
  CHECK(s.push("a\xF0\x9F") == "a" && s.push("\x98") == "" && s.push("\x80!") == "\xF0\x9F\x98\x80!" && s.finish().empty());
  CHECK(s.push("\xFFx") == "\xEF\xBF\xBDx");
  CHECK(s.push("\xE2\x82") == "" && s.finish() == "\xEF\xBF\xBD\xEF\xBF\xBD");
  CHECK(s.push("\xE2x") == "\xEF\xBF\xBDx");
}

static void requests() {
  auto status = [](const char* head) {
    try {
      parse_http_head(head);
    } catch (const HttpError& e) {
      return e.status;
    }
    return 200;
  };
  CHECK(status("GET / HTTP/1.1\r\nHost: x\r\n") == 200);
  for (const char* bad : {"", "GET\r\n", "GET /\r\n", "GET / HTTP/2\r\n", "GET x HTTP/1.1\r\n", "GET / a HTTP/1.1\r\n", "GET / HTTP/1.1\r\nNoColon\r\n", "GET / HTTP/1.1\r\n: x\r\n",
                          "GET / HTTP/1.1\r\nHost : x\r\n", "GET / HTTP/1.1\r\nHost: a\r\nhost: b\r\n"})
    CHECK_MSG(status(bad) == 400, bad);
  const HttpRequest r = parse_http_head("POST /a?b=c HTTP/1.1\r\nCONTENT-type:  text/x \r\n");
  CHECK(r.method == "POST" && r.path == "/a" && r.headers.at("content-type") == "text/x");
}

static void errors(int port) {
  const std::string hi = R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":2})";
  CHECK(get(port, "/nothing").status == 404);
  CHECK(get(port, "/v1/chat/completions").status == 405);
  CHECK(send(port, "DELETE / HTTP/1.1\r\n" + host(port) + "\r\n").status == 405);
  CHECK(send(port, "nonsense\r\n\r\n").status == 400);
  CHECK(send(port, "GET / HTTP/1.1\r\n\r\n").status == 403);
  CHECK(send(port, "GET / HTTP/1.1\r\nHost: evil.example\r\n\r\n").status == 403);
  CHECK(post(port, hi, "Content-Type: application/json\r\nOrigin: https://evil.example\r\n").status == 403);
  CHECK(post(port, hi, "Content-Type: text/plain\r\n").status == 415);
  CHECK(send(port, "POST /v1/chat/completions HTTP/1.1\r\n" + host(port) + "\r\n").status == 411);
  CHECK(send(port, "POST /v1/chat/completions HTTP/1.1\r\n" + host(port) + "Content-Length: 9999999\r\n\r\n").status == 413);
  CHECK(send(port, "GET / HTTP/1.1\r\nX: " + std::string(40000, 'a') + "\r\n\r\n").status != 200);
  for (const char* bad : {"", "{", "[]", "{}", R"({"messages":[]})", R"({"messages":[{"role":"robot","content":"x"}]})", R"({"messages":[{"role":"user"}]})",
                          R"({"messages":[{"role":"user","content":"x"},{"role":"system","content":"x"}]})", R"({"messages":[{"role":"user","content":"x"}],"temperature":-1})",
                          R"({"messages":[{"role":"user","content":"x"}],"top_p":0})", R"({"messages":[{"role":"user","content":"x"}],"max_tokens":0})",
                          R"({"messages":[{"role":"user","content":"x"}],"n":2})", R"({"messages":[{"role":"user","content":"x"}],"tools":[]})",
                          R"({"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"string","pattern":"x"}}}})"}) {
    const Response r = post(port, bad);
    CHECK_MSG(r.status == 400, std::string(bad) + " gave " + std::to_string(r.status));
    CHECK(!Json::parse(r.body).at("error").at("message").as_string().empty());
  }
  // An error that shows up only when the prompt is built must still arrive as a proper status.
  std::string longer;
  for (int i = 0; i < 2000; ++i) longer += "word ";
  const Response r = post(port, Json(Json::Object{{"messages", Json::Array{Json::Object{{"role", "user"}, {"content", longer}}}}, {"stream", true}}).dump());
  CHECK(r.status == 400 && r.body.find("too long") != std::string::npos);
}

static void answers(int port, const Tokenizer& tokenizer) {
  const Response page = get(port, "/");
  CHECK(page.status == 200 && page.body.starts_with("<!doctype html>") && page.body.find("PocketLLM") != std::string::npos && page.head.find("text/html") != std::string::npos);
  CHECK(Json::parse(get(port, "/v1/models").body).at("data").as_array()[0].at("id").as_string() == "135M-q4");
  const Json status = Json::parse(get(port, "/api/status").body);
  CHECK(status.at("layers").as_int() == 30 && status.at("context").as_int() == 1024);
  CHECK(status.at("memory").at("current").as_int() > 1'000'000);

  const std::string messages = R"("messages":[{"role":"system","content":"Be brief."},{"role":"user","content":[{"type":"text","text":"What is the capital of France? Answer with an emoji \ud83d\ude00."}]}],"temperature":0,"max_tokens":24)";
  const Response plain = post(port, "{" + messages + "}");
  CHECK(plain.status == 200);
  const Json j = Json::parse(plain.body);
  const std::string text = j.at("choices").as_array()[0].at("message").at("content").as_string();
  CHECK(!text.empty());
  const Json& usage = j.at("usage");
  CHECK(usage.at("total_tokens").as_int() == usage.at("prompt_tokens").as_int() + usage.at("completion_tokens").as_int());

  // Streaming gives the same text in pieces.
  const Response streamed = post(port, "{" + messages + R"(,"stream":true,"stream_options":{"include_usage":true}})");
  CHECK(streamed.head.find("text/event-stream") != std::string::npos);
  std::string joined, finish;
  bool usage_seen = false;
  for (const Json& e : events(streamed.body)) {
    CHECK(e.at("object").as_string() == "chat.completion.chunk");
    usage_seen |= e.find("usage") != nullptr;
    for (const Json& c : e.at("choices").as_array()) {
      if (const Json* piece = c.at("delta").find("content")) joined += piece->as_string();
      if (!c.at("finish_reason").is_null()) finish = c.at("finish_reason").as_string();
    }
  }
  CHECK_MSG(joined == text, joined + " != " + text);
  CHECK(usage_seen && (finish == "stop" || finish == "length"));

  const Response json = post(port, R"({"messages":[{"role":"user","content":"Paris"}],"max_tokens":40,"seed":7,"response_format":{"type":"json_schema","json_schema":{"name":"city","schema":{"type":"object","properties":{"city":{"type":"string"},"big":{"type":"boolean"}},"required":["city","big"]}}}})");
  const Json city = Json::parse(Json::parse(json.body).at("choices").as_array()[0].at("message").at("content").as_string());
  CHECK(city.at("city").is_string() && city.at("big").is_bool());

  // With a seed, the same request gives the same text.
  const std::string seeded = R"({"messages":[{"role":"user","content":"Tell me a story."}],"temperature":1,"max_tokens":16,"seed":5})";
  auto content = [](const Response& r) { return Json::parse(r.body).at("choices").as_array()[0].at("message").at("content").as_string(); };
  CHECK(content(post(port, seeded)) == content(post(port, seeded)));
  (void)tokenizer;
}

// Computes every token again with a separate engine and compares all numbers of the X-ray.
static void xray(int port, const ModelFile& file, const Tokenizer& tokenizer) {
  const Response r = post(port, R"({"messages":[{"role":"user","content":"What colour is the sky?"}],"temperature":0,"max_tokens":12,"stream":true,"xray":true})");
  Engine engine(file, {.context = 1024, .batch = 8, .logit_rows = 1, .threads = 1});
  XRay x(file.config(), 1024);
  engine.xray = &x;
  std::vector<std::int32_t> tokens = tokenizer.encode_chat({{"user", "What colour is the sky?"}}, true);
  int seen = 0;
  for (const Json& e : events(r.body)) {
    if (const Json* prompt = e.find("xray_prompt")) {
      CHECK(prompt->as_array().size() == tokens.size());
      std::string text;
      for (const Json& t : prompt->as_array()) text += t.as_string();
      CHECK(text == tokenizer.decode(tokens));
    }
    const Json* shown = e.find("xray");
    if (!shown) continue;
    ++seen;
    const auto logits = engine.forward(std::span(tokens).subspan(static_cast<std::size_t>(engine.position())), Logits::Last);
    const float largest = *std::max_element(logits.begin(), logits.end());
    double sum = 0;
    for (const float v : logits) sum += std::exp(static_cast<double>(v) - largest);
    auto close = [](double a, double b) { return std::abs(a - b) <= 1.01e-4; };  // the server rounds to 4 digits
    double last = 2;
    for (const Json& c : shown->at("candidates").as_array()) {
      const double p = std::exp(static_cast<double>(logits[static_cast<std::size_t>(c.at("id").as_int())]) - largest) / sum;
      CHECK(close(c.at("p").as_double(), p) && c.at("p").as_double() <= last);
      last = c.at("p").as_double();
    }
    CHECK(shown->at("candidates").as_array()[0].at("id").as_int() == shown->at("id").as_int());  // greedy
    CHECK(shown->at("position").as_int() == static_cast<std::int64_t>(tokens.size()));
    const auto& layers = shown->at("layers").as_array();
    const auto& attention = shown->at("layer_attention").as_array();
    CHECK(static_cast<int>(layers.size()) == file.config().layers && attention.size() == layers.size());
    for (int i = 0; i < file.config().layers; ++i) {
      const std::size_t k = static_cast<std::size_t>(i);
      CHECK(close(layers[k].at("p").as_double(), static_cast<double>(x.guess_p[k])));
      if (tokenizer.token_bytes(x.guess[k]).size() < 4) continue;
      Utf8Stream s;
      CHECK(layers[k].at("text").as_string() == s.push(tokenizer.token_bytes(x.guess[k])) + s.finish());
      for (const Json& pair : attention[k].as_array())
        CHECK(close(pair.as_array()[1].as_double(), static_cast<double>(x.layer_attention(i)[static_cast<std::size_t>(pair.as_array()[0].as_int())])));
    }
    for (const Json& pair : shown->at("attention").as_array()) {
      double mean = 0;
      for (int i = 0; i < file.config().layers; ++i) mean += static_cast<double>(x.layer_attention(i)[static_cast<std::size_t>(pair.as_array()[0].as_int())]) / file.config().layers;
      CHECK(close(pair.as_array()[1].as_double(), mean));
    }
    CHECK(shown->at("ms").as_double() >= 0);
    tokens.push_back(static_cast<std::int32_t>(shown->at("id").as_int()));
  }
  CHECK(seen >= 3);
}

static void at_the_same_time(int port) {
  // A slow reply must not block the status, and a client that leaves must not block the next one.
  const Socket slow = Socket::connect(port);
  const std::string body = R"({"messages":[{"role":"user","content":"Write a very long story."}],"stream":true,"max_tokens":600,"xray":true})";
  slow.write("POST /v1/chat/completions HTTP/1.1\r\n" + host(port) + "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
  char buffer[200];
  CHECK(slow.read(buffer, sizeof buffer) > 0);
  const Json status = Json::parse(get(port, "/api/status").body);
  CHECK(status.at("busy").as_bool());
  {
    const Socket gone = Socket::connect(port);
    gone.write("POST /v1/chat/completions HTTP/1.1\r\n" + host(port) + "Content-Length: 50\r\n\r\nhalf");
  }
  const_cast<Socket&>(slow).close();
  const auto start = std::chrono::steady_clock::now();
  CHECK(post(port, R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":3})").status == 200);
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(test::kFewer ? 60 : 5));
  std::vector<std::thread> clients;
  std::atomic<int> good = 0, refused = 0;
  for (int i = 0; i < 6; ++i)
    clients.emplace_back([&] {
      const int s = post(port, R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":3})").status;
      good += s == 200;
      refused += s == 503;
    });
  for (std::thread& t : clients) t.join();
  CHECK(good >= 1 && good + refused == 6);
}

static void body() {
  utf8();
  requests();
  AssistantOptions o;
  o.model_path = test::models_dir + "/135M-q4.pllm";
  o.engine.context = 1024;
  o.engine.threads = 2;
  std::string plan;
  Assistant assistant(o, [&](const std::string& s) { plan = s; });
  CHECK(plan.find("Memory plan for 1024 tokens") != std::string::npos);
  Server server(assistant, "<!doctype html><title>PocketLLM</title>", 0);
  const int port = server.port();
  CHECK(test::throws([&] { Server(assistant, "", port); }, "Is another program using it"));
  std::thread running([&] { server.run(); });
  try {
    errors(port);
    answers(port, assistant.tokenizer());
    xray(port, assistant.model(), assistant.tokenizer());
    at_the_same_time(port);
  } catch (const std::exception& e) {
    test::fail(__FILE__, __LINE__, e.what());
  }
  server.stop();
  running.join();
}
TEST_MAIN(body)
