#pragma once
#include <stdexcept>
#include <string>

namespace pllm {

// Every expected failure (bad file, bad option, not enough memory) is reported with this type,
// carrying a message that can be shown to the user as it is.
struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

}  // namespace pllm
