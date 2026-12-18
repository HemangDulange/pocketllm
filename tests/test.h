#pragma once
// A tiny test helper: CHECK records failures and the process exits with 1 if there were any.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include "error.h"

namespace test {

inline std::atomic<int> failures = 0;  // atomic, because some tests check from several threads
inline std::atomic<long> checks = 0;
inline std::string data_dir, models_dir, argument;

#ifdef PLLM_FEWER_PROMPTS
inline constexpr bool kFewer = true;
#else
inline constexpr bool kFewer = false;
#endif

inline void fail(const char* file, int line, const std::string& what) {
  if (++failures <= 20) std::cerr << file << ":" << line << ": " << what << "\n";
}

#define CHECK(cond)                                                \
  do {                                                             \
    ++test::checks;                                                \
    if (!(cond)) test::fail(__FILE__, __LINE__, "failed: " #cond); \
  } while (0)
#define CHECK_MSG(cond, msg)                                                           \
  do {                                                                                 \
    ++test::checks;                                                                    \
    if (!(cond)) test::fail(__FILE__, __LINE__, std::string("failed: " #cond " ") + (msg)); \
  } while (0)

// True if f throws pllm::Error and its message contains `text`.
inline bool throws(const std::function<void()>& f, std::string_view text = "") {
  try {
    f();
  } catch (const pllm::Error& e) {
    const bool ok = std::string_view(e.what()).find(text) != std::string_view::npos;
    if (!ok) std::cerr << "unexpected message: " << e.what() << "\n";
    return ok;
  }
  return false;
}

inline std::filesystem::path utf8_path(const std::string& s) { return std::u8string(s.begin(), s.end()); }

inline std::string read_file(const std::string& path) {
  std::ifstream in(utf8_path(path), std::ios::binary);
  if (!in) throw pllm::Error("cannot open " + path + " (run tools/download_models.sh for model files)");
  return {std::istreambuf_iterator<char>(in), {}};
}

inline void write_file(const std::string& path, std::string_view bytes) {
  std::ofstream out(utf8_path(path), std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (!out) throw pllm::Error("cannot write " + path);
}

// A temporary directory that is removed at the end of the scope.
struct TempDir {
  std::filesystem::path path;
  TempDir() {
    path = std::filesystem::temp_directory_path() / ("pllm-test-" + std::to_string(std::random_device{}()) + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(path);
  }
  ~TempDir() {
    std::error_code ignored;
    std::filesystem::remove_all(path, ignored);
  }
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  // The full path as UTF-8, which is what the library expects on every system.
  std::string file(const std::string& name) const {
    const std::u8string s = (path / utf8_path(name)).u8string();
    return {s.begin(), s.end()};
  }
};

// Reads the little binary files written by the Python reference scripts.
class Reader {
 public:
  explicit Reader(const std::string& path) : data_(read_file(path)) {}
  template <class T>
  T get() {
    T v{};
    take(&v, sizeof v);
    return v;
  }
  template <class T>
  std::vector<T> array(std::size_t n) {
    std::vector<T> v(n);
    take(v.data(), n * sizeof(T));
    return v;
  }
  std::string blob() {
    std::string s(get<std::uint32_t>(), '\0');
    take(s.data(), s.size());
    return s;
  }
  std::vector<std::int32_t> ids() {
    const auto raw = array<std::uint16_t>(get<std::uint32_t>());
    return {raw.begin(), raw.end()};
  }
  bool done() const { return pos_ == data_.size(); }
  std::size_t size() const { return data_.size(); }

 private:
  void take(void* to, std::size_t n) {
    if (data_.size() - pos_ < n) throw pllm::Error("reference file is too short");
    if (n) std::memcpy(to, data_.data() + pos_, n);
    pos_ += n;
  }
  std::string data_;
  std::size_t pos_ = 0;
};

inline int run(int argc, char** argv, void (*body)()) {
  data_dir = argc > 1 ? argv[1] : "tests/data";
  models_dir = argc > 2 ? argv[2] : "models";
  argument = argc > 3 ? argv[3] : "";
  try {
    body();
  } catch (const std::exception& e) {
    fail("test", 0, std::string("unexpected exception: ") + e.what());
  }
  std::printf("%ld checks, %d failures\n", checks.load(), failures.load());
  return failures ? 1 : 0;
}

}  // namespace test

#define TEST_MAIN(body) \
  int main(int argc, char** argv) { return test::run(argc, argv, body); }
