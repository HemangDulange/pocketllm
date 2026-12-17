# Turns a file into a C++ source with its bytes. Run as a script:
#   cmake -DINPUT=file -DOUTPUT=file.cpp -DNAME=symbol -P embed.cmake
file(READ "${INPUT}" hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
string(REGEX REPLACE "(................................................................................)" "\\1\n" bytes "${bytes}")
file(WRITE "${OUTPUT}" "// Generated from ${NAME}. Do not edit.
#include \"embedded.h\"
namespace pllm {
static const unsigned char data[] = {
${bytes}0};
std::string_view ${NAME}() { return {reinterpret_cast<const char*>(data), sizeof data - 1}; }
}  // namespace pllm
")
