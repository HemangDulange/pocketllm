#include "args.h"

#include <algorithm>
#include <charconv>

#include "error.h"

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <shellapi.h>
#endif

namespace pllm {
namespace {

template <class T>
T parse(std::string_view name, const std::string& text) {
  T value{};
  const auto r = std::from_chars(text.data(), text.data() + text.size(), value);
  if (text.empty() || r.ec != std::errc() || r.ptr != text.data() + text.size()) throw Error(std::string(name) + " needs a number, not \"" + text + "\"");
  return value;
}

}  // namespace

#ifdef _WIN32
// Windows passes main() arguments in an old local encoding, so ask for the real ones.
Args::Args(int, const char* const*) {
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
  int count = 0;
  LPWSTR* wide = CommandLineToArgvW(GetCommandLineW(), &count);
  if (!wide) throw Error("cannot read the command line");
  for (int i = 1; i < count; ++i) {
    std::string s(static_cast<std::size_t>(WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, nullptr, 0, nullptr, nullptr)), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide[i], -1, s.data(), static_cast<int>(s.size()), nullptr, nullptr);
    s.pop_back();
    items_.push_back(std::move(s));
  }
  LocalFree(wide);
}
#else
Args::Args(int argc, const char* const* argv) : items_(argv + 1, argv + argc) {}
#endif

std::string Args::option(std::string_view name, std::string fallback) {
  const auto it = std::find(items_.begin(), items_.end(), name);
  if (it == items_.end()) return fallback;
  if (it + 1 == items_.end()) throw Error(std::string(name) + " needs a value");
  std::string value = it[1];
  items_.erase(it, it + 2);
  return value;
}

int Args::integer(std::string_view name, int fallback) {
  const std::string s = option(name, "");
  return s.empty() ? fallback : parse<int>(name, s);
}

double Args::number(std::string_view name, double fallback) {
  const std::string s = option(name, "");
  return s.empty() ? fallback : parse<double>(name, s);
}

bool Args::flag(std::string_view name) {
  const auto it = std::find(items_.begin(), items_.end(), name);
  if (it == items_.end()) return false;
  items_.erase(it);
  return true;
}

std::string Args::positional(const char* description) {
  const auto it = std::find_if(items_.begin(), items_.end(), [](const std::string& s) { return s.substr(0, 2) != "--"; });
  if (it == items_.end()) throw Error(std::string("missing argument: ") + description);
  std::string value = *it;
  items_.erase(it);
  return value;
}

void Args::done() const {
  if (!items_.empty()) throw Error("unexpected argument \"" + items_[0] + "\"");
}

}  // namespace pllm
