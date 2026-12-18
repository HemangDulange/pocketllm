#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace pllm {

// A whole file mapped read-only. Pages are read from disk on first touch and can be dropped
// by the operating system at any time, because they are never modified.
class MappedFile {
 public:
  MappedFile() = default;
  explicit MappedFile(const std::string& utf8_path);
  // Uses memory that already holds the file and that the caller keeps alive.
  static MappedFile view(std::span<const std::uint8_t> bytes) {
    MappedFile f;
    f.data_ = bytes.data();
    f.size_ = bytes.size();
    f.borrowed_ = true;
    return f;
  }
  ~MappedFile();
  MappedFile(MappedFile&& other) noexcept { swap(other); }
  MappedFile& operator=(MappedFile&& other) noexcept {
    swap(other);
    return *this;
  }
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;

  std::span<const std::uint8_t> bytes() const { return {data_, size_}; }
  std::string_view text() const { return {reinterpret_cast<const char*>(data_), size_}; }

  // Tells the OS that this range is no longer needed, so it stops counting towards our memory.
  void drop_pages(std::size_t offset, std::size_t length) const;

 private:
  void swap(MappedFile& o) noexcept;
  const std::uint8_t* data_ = nullptr;
  std::size_t size_ = 0;
  bool borrowed_ = false;
};

}  // namespace pllm
