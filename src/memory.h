#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace pllm {

// Highest physical memory use of this process so far, in bytes, including mapped file pages.
std::size_t peak_memory();
// Physical memory in use now.
std::size_t current_memory();

inline constexpr std::size_t kMegabyte = 1'000'000;
std::string megabytes(std::size_t bytes);  // "123.4 MB"

// One block of memory, reserved once and handed out front to back. The operating system only
// backs the pages that are really used, starting out as zeros.
class Arena {
 public:
  // Without a size, nothing is reserved and take() only counts. Running the same code on such an
  // arena first tells exactly how large the real one must be.
  Arena() = default;
  explicit Arena(std::size_t bytes);
  ~Arena();
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;

  template <class T>
  std::span<T> take(std::size_t count) {
    std::uint8_t* p = take_bytes(count * sizeof(T));
    return {reinterpret_cast<T*>(p), p ? count : 0};
  }
  // What take() uses up, including alignment.
  static constexpr std::size_t rounded(std::size_t bytes) { return (bytes + 63) / 64 * 64; }
  std::size_t used() const { return used_; }
  std::size_t size() const { return size_; }

 private:
  std::uint8_t* take_bytes(std::size_t bytes);
  std::uint8_t* data_ = nullptr;
  std::size_t size_ = 0, used_ = 0;
};

}  // namespace pllm
