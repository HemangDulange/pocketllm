#pragma once
// Files that are compiled into the program by cmake/embed.cmake.
#include <string_view>

namespace pllm {

std::string_view calibration_text();  // data/calibration.txt
std::string_view web_page();          // web/embedded/index.html, built from web/

}  // namespace pllm
