// Runs the real program with every command. The argument is the path of the program.
#include <chrono>
#include <cstdlib>
#include <thread>

#include "json.h"
#include "socket.h"
#include "test.h"

using test::models_dir;

static std::string program;
static const test::TempDir* temp;

struct Result {
  int status;
  std::string out, err;
};

static Result run(const std::string& arguments, const std::string& input = "") {
  const std::string in = temp->file("in"), out = temp->file("out"), err = temp->file("err");
  test::write_file(in, input);
  std::string command = "\"" + program + "\" " + arguments + " < \"" + in + "\" > \"" + out + "\" 2> \"" + err + "\"";
#ifdef _WIN32
  command = "\"" + command + "\"";  // cmd.exe removes the outer quotes
#endif
  const int status = std::system(command.c_str());
  return {status, test::read_file(out), test::read_file(err)};
}

static bool has(const std::string& text, std::string_view part) {
  const bool found = text.find(part) != std::string::npos;
  if (!found) std::fprintf(stderr, "--- does not contain \"%s\":\n%s\n", std::string(part).c_str(), text.c_str());
  return found;
}

static void body() {
  const test::TempDir dir;
  temp = &dir;
  program = test::argument;
  const std::string q4 = "\"" + models_dir + "/135M-q4.pllm\"", large = "\"" + models_dir + "/360M-q4.pllm\"";

  // Help and mistakes.
  Result r = run("--help");
  CHECK(r.status == 0 && has(r.out, "pocketllm chat") && has(r.out, "--max-ram"));
  CHECK(run("").status != 0);
  CHECK(has(run("dance").err, "unknown command \"dance\""));
  CHECK(has(run("chat").err, "missing argument: model file"));
  CHECK(has(run("chat --temprature 1 " + q4).err, "unexpected argument"));
  CHECK(has(run("chat --temperature hot " + q4).err, "needs a number"));
  CHECK(has(run("chat no-such-file.pllm").err, "cannot open no-such-file.pllm"));
  CHECK(has(run("chat --max-ram 90 " + q4).err, "not enough memory"));
  for (const char* command : {"dance", "chat", "chat no-such-file.pllm"}) CHECK(run(command).status != 0);

  // chat
  r = run("chat --temperature 0 --max-tokens 30 " + large, "What is the capital of France?\n/new\nWhat is the capital of Italy?\n/exit\n");
  CHECK(r.status == 0 && has(r.out, "Paris") && has(r.out, "Rome") && has(r.err, "Memory plan for 2048 tokens") && has(r.err, "peak memory"));
  r = run("chat --max-ram 145 --temperature 0 --max-tokens 5 --system \"You are a poet.\" " + q4, "Hi\n");
  CHECK(r.status == 0 && has(r.err, "The context was reduced from 2048 to"));
  test::write_file(dir.file("schema.json"), R"({"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"]})");
  r = run("chat --max-tokens 20 --draft " + q4 + " --schema \"" + dir.file("schema.json") + "\" " + large, "How many legs has a dog?\n");
  CHECK(r.status == 0 && pllm::Json::parse(r.out).at("answer").is_int());

  // convert and inspect
  const std::string made = "\"" + dir.file("made.pllm") + "\"";
  r = run("convert --format q8 \"" + models_dir + "/SmolLM2-135M-Instruct\" " + made);
  CHECK(r.status == 0 && has(r.out, "q8, 143.9 MB"));
  r = run("inspect --verify --text \"Hello 42\" " + made);
  CHECK(r.status == 0 && has(r.out, "all tensors are intact") && has(r.out, "134.5 million") && has(r.out, "30, hidden size 576") && has(r.out, "\"Hello\"") && has(r.out, "\"4\""));
  r = run("convert --no-calibration \"" + models_dir + "/SmolLM2-135M-Instruct\" " + made);
  CHECK(r.status == 0 && has(r.out, "q4, 94.1 MB"));
  std::string bytes = test::read_file(dir.file("made.pllm"));
  bytes[bytes.size() - 5000000] ^= 1;
  test::write_file(dir.file("made.pllm"), bytes);
  r = run("inspect --verify " + made);
  CHECK(r.status != 0 && has(r.out, "DAMAGED: layer"));
  CHECK(has(run("convert \"" + dir.file("nowhere") + "\" " + made).err, "cannot open"));

  // bench
  r = run("bench --prompt 16 --generate 4 --runs 1 --profile " + q4);
  CHECK(r.status == 0 && has(r.out, "tokens/s") && has(r.out, "attention scores"));
  r = run("bench --perplexity \"" + test::data_dir + "/wikitext2-test.txt\" --tokens 256 --window 128 " + q4);
  CHECK(r.status == 0 && has(r.out, "q4 perplexity"));
  r = run("bench --speculation --generate 8 " + q4);
  CHECK(r.status == 0 && has(r.out, "edit code"));

#ifndef _WIN32
  // serve, stopped with Ctrl+C
  const int port = 20000 + static_cast<int>(std::random_device{}() % 20000);
  std::thread server([&] { r = run("serve --port " + std::to_string(port) + " " + q4 + " & echo $! > \"" + dir.file("pid") + "\"; wait $!; true"); });
  std::string page;
  for (int i = 0; i < 100 && page.empty(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    try {
      const pllm::Socket s = pllm::Socket::connect(port);
      s.write("GET / HTTP/1.1\r\nHost: localhost:" + std::to_string(port) + "\r\n\r\n");
      char buffer[4096];
      for (int n = s.read(buffer, sizeof buffer); n > 0; n = s.read(buffer, sizeof buffer)) page.append(buffer, static_cast<std::size_t>(n));
    } catch (const pllm::Error&) {
    }
  }
  CHECK(page.find("<title>PocketLLM</title>") != std::string::npos && page.size() > 100000);
  CHECK(std::system(("kill -INT $(cat \"" + dir.file("pid") + "\")").c_str()) == 0);
  server.join();
#endif
}
TEST_MAIN(body)
