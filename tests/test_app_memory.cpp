// Peak memory of the whole app: web server with the X-ray view on and a completely full context.
// Argument: 135M or 360M.
#include <thread>

#include "server.h"
#include "test.h"

using namespace pllm;

static void body() {
  const bool small = test::argument == "135M";
  const std::size_t limit = (small ? 200 : 400) * kMegabyte;
  AssistantOptions o;
  o.model_path = test::models_dir + "/" + test::argument + "-q4.pllm";
  o.engine.threads = 6;  // as on the target laptop
  o.max_ram = limit;
  Assistant assistant(o, [](const std::string& s) { std::printf("%s", s.c_str()); });
  CHECK(assistant.engine_options().context == 2048);
  Server server(assistant, "page", 0);
  std::thread running([&] { server.run(); });

  // A conversation that nearly fills the context, then a reply that runs into its end.
  std::string text = test::read_file(test::data_dir + "/wikitext2-test.txt").substr(3000, 7400);
  std::string body = R"({"stream":true,"xray":true,"temperature":1.2,"max_tokens":2000,"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"array","items":{"type":"string"},"minItems":60}}},"messages":[{"role":"user","content":)";
  append_json_string(body, text);
  body += "}]}";
  const Socket s = Socket::connect(server.port());
  s.write("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost:" + std::to_string(server.port()) + "\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
          "\r\n\r\n" + body);
  std::vector<char> buffer(65536);
  std::size_t received = 0;
  std::string start;
  for (int n = s.read(buffer.data(), 65536); n > 0; n = s.read(buffer.data(), 65536)) {
    if (start.size() < 200) start.append(buffer.data(), static_cast<std::size_t>(std::min(n, 200)));
    received += static_cast<std::size_t>(n);
  }
  server.stop();
  running.join();
  CHECK_MSG(start.find("200 OK") != std::string::npos, start);
  CHECK(received > 1'000'000);
  const std::size_t used = assistant.chat().generator().text().size();
  CHECK_MSG(used >= 2000, std::to_string(used));
  std::printf("%s with X-ray: %zu of 2048 tokens, measured peak %s, plan %s, limit %s\n", test::argument.c_str(), used, megabytes(peak_memory()).c_str(), megabytes(assistant.planned_memory()).c_str(),
              megabytes(limit).c_str());
  CHECK(peak_memory() <= limit);
  CHECK(peak_memory() <= assistant.planned_memory());
}
TEST_MAIN(body)
