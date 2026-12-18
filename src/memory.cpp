#include "memory.h"

#include <cstdio>

#include "error.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#define PSAPI_VERSION 2
#include <psapi.h>
#else
#include <sys/mman.h>
#endif
#ifdef __EMSCRIPTEN__
#include <emscripten/heap.h>
#endif

namespace pllm {

#ifdef _WIN32
namespace {
PROCESS_MEMORY_COUNTERS counters() {
  PROCESS_MEMORY_COUNTERS c{};
  if (!K32GetProcessMemoryInfo(GetCurrentProcess(), &c, sizeof c)) throw Error("cannot read the memory use of this process");
  return c;
}
}  // namespace
std::size_t peak_memory() { return counters().PeakWorkingSetSize; }
std::size_t current_memory() { return counters().WorkingSetSize; }
#elif defined(__EMSCRIPTEN__)
// A browser only tells the size of the whole WebAssembly memory. It never shrinks, so this is the peak.
std::size_t peak_memory() { return emscripten_get_heap_size(); }
std::size_t current_memory() { return emscripten_get_heap_size(); }
#else
namespace {
std::size_t status_value(const char* format) {
  std::FILE* f = std::fopen("/proc/self/status", "r");
  if (!f) throw Error("cannot read /proc/self/status");
  char line[256];
  unsigned long long kib = 0;
  while (std::fgets(line, sizeof line, f) && std::sscanf(line, format, &kib) != 1) {
  }
  std::fclose(f);
  return static_cast<std::size_t>(kib) * 1024;
}
}  // namespace
std::size_t peak_memory() { return status_value("VmHWM: %llu kB"); }
std::size_t current_memory() { return status_value("VmRSS: %llu kB"); }
#endif

std::string megabytes(std::size_t bytes) {
  char s[40];
  std::snprintf(s, sizeof s, "%.1f MB", static_cast<double>(bytes) / static_cast<double>(kMegabyte));
  return s;
}

Arena::Arena(std::size_t bytes) : size_(rounded(bytes)) {
#ifdef _WIN32
  void* p = VirtualAlloc(nullptr, size_, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
  if (!p) throw Error("the system has no room for " + megabytes(size_) + " of working memory");
#else
  void* p = ::mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) throw Error("the system has no room for " + megabytes(size_) + " of working memory");
#endif
  data_ = static_cast<std::uint8_t*>(p);
}

Arena::~Arena() {
#ifdef _WIN32
  if (data_) VirtualFree(data_, 0, MEM_RELEASE);
#else
  if (data_) ::munmap(data_, size_);
#endif
}

std::uint8_t* Arena::take_bytes(std::size_t bytes) {
  const std::size_t need = rounded(bytes);
  const std::size_t start = used_;
  used_ += need;
  if (!data_) return nullptr;
  if (used_ > size_) throw Error("internal error: the memory plan is too small");
  return data_ + start;
}

}  // namespace pllm
