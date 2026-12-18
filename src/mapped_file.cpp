#include "mapped_file.h"

#include <filesystem>
#include <utility>

#include "error.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace pllm {

void MappedFile::swap(MappedFile& o) noexcept {
  std::swap(data_, o.data_);
  std::swap(size_, o.size_);
  std::swap(borrowed_, o.borrowed_);
}

#ifdef _WIN32

MappedFile::MappedFile(const std::string& path) {
  const std::filesystem::path wide(std::u8string(path.begin(), path.end()));
  HANDLE file = CreateFileW(wide.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE) throw Error("cannot open " + path);
  LARGE_INTEGER size{};
  if (!GetFileSizeEx(file, &size)) {
    CloseHandle(file);
    throw Error("cannot read the size of " + path);
  }
  if (size.QuadPart == 0) {
    CloseHandle(file);
    return;
  }
  HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  CloseHandle(file);
  if (!mapping) throw Error("cannot map " + path);
  data_ = static_cast<const std::uint8_t*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
  CloseHandle(mapping);
  if (!data_) throw Error("cannot map " + path);
  size_ = static_cast<std::size_t>(size.QuadPart);
}

MappedFile::~MappedFile() {
  if (data_ && !borrowed_) UnmapViewOfFile(data_);
}

void MappedFile::drop_pages(std::size_t offset, std::size_t length) const {
  // Unlocking pages that are not locked removes them from the working set (documented behaviour).
  if (data_ && length && !borrowed_) VirtualUnlock(const_cast<std::uint8_t*>(data_ + offset), length);
}

#else

MappedFile::MappedFile(const std::string& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw Error("cannot open " + path);
  struct stat st {};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    ::close(fd);
    throw Error(path + " is not a regular file");
  }
  if (st.st_size == 0) {
    ::close(fd);
    return;
  }
  void* p = ::mmap(nullptr, static_cast<std::size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (p == MAP_FAILED) throw Error("cannot map " + path);
  data_ = static_cast<const std::uint8_t*>(p);
  size_ = static_cast<std::size_t>(st.st_size);
}

MappedFile::~MappedFile() {
  if (data_ && !borrowed_) ::munmap(const_cast<std::uint8_t*>(data_), size_);
}

void MappedFile::drop_pages(std::size_t offset, std::size_t length) const {
  // Only whole pages inside the range, so a neighbour's data is never dropped.
  const std::size_t page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
  const std::size_t first = (offset + page - 1) / page * page;
  const std::size_t last = (offset + length) / page * page;
  if (data_ && last > first && !borrowed_) ::madvise(const_cast<std::uint8_t*>(data_ + first), last - first, MADV_DONTNEED);
}

#endif

}  // namespace pllm
