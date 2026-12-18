#include "socket.h"

#include <algorithm>
#include <string>

#include "error.h"

#ifdef _WIN32
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

namespace pllm {
namespace {

#ifdef _WIN32
using Handle = SOCKET;
void start_network() {
  static const int result = [] {
    WSADATA data;
    return WSAStartup(MAKEWORD(2, 2), &data);
  }();
  if (result != 0) throw Error("cannot start Windows networking");
}
void close_handle(Handle h) { closesocket(h); }
int poll_one(WSAPOLLFD* p, int ms) { return WSAPoll(p, 1, ms); }
using Poll = WSAPOLLFD;
constexpr int kSendFlags = 0;
#else
using Handle = int;
void start_network() {}
void close_handle(Handle h) { ::close(h); }
int poll_one(pollfd* p, int ms) { return ::poll(p, 1, ms); }
using Poll = pollfd;
constexpr int kSendFlags = MSG_NOSIGNAL;  // report a lost connection instead of ending the program
#endif

Handle native(std::intptr_t h) { return static_cast<Handle>(h); }

sockaddr_in local_address(int port) {
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(static_cast<std::uint16_t>(port));
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  return a;
}

void set_option(Handle h, int level, int name, int value) { setsockopt(h, level, name, reinterpret_cast<const char*>(&value), sizeof value); }

void set_timeouts(Handle h, int seconds) {
#ifdef _WIN32
  const int value = seconds * 1000;
  set_option(h, SOL_SOCKET, SO_RCVTIMEO, value);
  set_option(h, SOL_SOCKET, SO_SNDTIMEO, value);
#else
  const timeval value{seconds, 0};
  setsockopt(h, SOL_SOCKET, SO_RCVTIMEO, &value, sizeof value);
  setsockopt(h, SOL_SOCKET, SO_SNDTIMEO, &value, sizeof value);
#endif
}

}  // namespace

Socket Socket::listen(int port) {
  start_network();
  Socket s(static_cast<std::intptr_t>(::socket(AF_INET, SOCK_STREAM, 0)));
  if (!s.valid()) throw Error("cannot create a network socket");
#ifdef _WIN32
  set_option(native(s.handle_), SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1);
#else
  set_option(native(s.handle_), SOL_SOCKET, SO_REUSEADDR, 1);
#endif
  const sockaddr_in a = local_address(port);
  if (::bind(native(s.handle_), reinterpret_cast<const sockaddr*>(&a), sizeof a) != 0 || ::listen(native(s.handle_), 16) != 0)
    throw Error("cannot listen on port " + std::to_string(port) + ". Is another program using it? Try --port with another number.");
  return s;
}

Socket Socket::connect(int port) {
  start_network();
  Socket s(static_cast<std::intptr_t>(::socket(AF_INET, SOCK_STREAM, 0)));
  const sockaddr_in a = local_address(port);
  if (!s.valid() || ::connect(native(s.handle_), reinterpret_cast<const sockaddr*>(&a), sizeof a) != 0) throw Error("cannot connect to port " + std::to_string(port));
  return s;
}

int Socket::port() const {
  sockaddr_in a{};
  socklen_t size = sizeof a;
  if (getsockname(native(handle_), reinterpret_cast<sockaddr*>(&a), &size) != 0) throw Error("cannot read the port number");
  return ntohs(a.sin_port);
}

Socket Socket::accept(int milliseconds) const {
  Poll p{};
  p.fd = native(handle_);
  p.events = POLLIN;
  if (poll_one(&p, milliseconds) <= 0) return {};
  Socket s(static_cast<std::intptr_t>(::accept(native(handle_), nullptr, nullptr)));
  if (s.valid()) {
    set_timeouts(native(s.handle_), 15);
    set_option(native(s.handle_), IPPROTO_TCP, TCP_NODELAY, 1);  // send each token at once
  }
  return s;
}

int Socket::read(char* buffer, int size) const { return static_cast<int>(::recv(native(handle_), buffer, static_cast<std::size_t>(size), 0)); }

bool Socket::write(std::string_view data) const {
  while (!data.empty()) {
    const auto n = ::send(native(handle_), data.data(), std::min<std::size_t>(data.size(), 1 << 20), kSendFlags);
    if (n <= 0) return false;
    data.remove_prefix(static_cast<std::size_t>(n));
  }
  return true;
}

void Socket::close() {
  if (valid()) close_handle(native(handle_));
  handle_ = kNone;
}

}  // namespace pllm
