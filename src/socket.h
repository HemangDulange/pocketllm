#pragma once
// The few network calls that the web server needs, for Linux and Windows.
#include <cstdint>
#include <string_view>

namespace pllm {

class Socket {
 public:
  Socket() = default;
  explicit Socket(std::intptr_t handle) : handle_(handle) {}
  ~Socket() { close(); }
  Socket(Socket&& o) noexcept : handle_(o.handle_) { o.handle_ = kNone; }
  Socket& operator=(Socket&& o) noexcept {
    if (this != &o) {
      close();
      handle_ = o.handle_;
      o.handle_ = kNone;
    }
    return *this;
  }
  Socket(const Socket&) = delete;
  Socket& operator=(const Socket&) = delete;

  // Listens on 127.0.0.1 only, so other computers cannot connect. Port 0 picks a free port.
  static Socket listen(int port);
  static Socket connect(int port);
  int port() const;

  bool valid() const { return handle_ != kNone; }
  // Waits up to `milliseconds` for a connection. Returns an invalid socket if none came.
  Socket accept(int milliseconds) const;
  // Returns the number of bytes read, 0 at the end, negative on an error or timeout.
  int read(char* buffer, int size) const;
  // False if the other side is gone.
  bool write(std::string_view data) const;
  void close();

 private:
  static constexpr std::intptr_t kNone = -1;
  std::intptr_t handle_ = kNone;
};

}  // namespace pllm
