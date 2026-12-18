#pragma once
// Minimal command line parsing: --name value, --flag, and positional arguments.
#include <string>
#include <string_view>
#include <vector>

namespace pllm {

class Args {
 public:
  // Takes the arguments of main(), without the program name, as UTF-8.
  Args(int argc, const char* const* argv);
  explicit Args(std::vector<std::string> items) : items_(std::move(items)) {}

  // Each call removes what it finds. Throws Error on a missing or malformed value.
  std::string option(std::string_view name, std::string fallback);
  int integer(std::string_view name, int fallback);
  double number(std::string_view name, double fallback);
  bool flag(std::string_view name);
  std::string positional(const char* description);
  // Throws Error if anything is left, so that a misspelled option is never ignored.
  void done() const;
  bool empty() const { return items_.empty(); }

 private:
  std::vector<std::string> items_;
};

}  // namespace pllm
