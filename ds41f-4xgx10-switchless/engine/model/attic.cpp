#include "model/attic.h"

#include <errno.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#include "model/vmm.h"

namespace model::attic {
namespace {

constexpr const char* kDefaultSock = "/run/spark-attic/attic.sock";
constexpr const char* kDefaultKeyFile = "/etc/spark-attic/key";
constexpr size_t kKeyMax = 127;
constexpr size_t kReplyMax = 4096;

bool key_ok(const std::string& k) {
  if (k.empty() || k.size() > kKeyMax) return false;
  for (unsigned char c : k)
    if (c < 0x21 || c > 0x7E || c == '"' || c == '\\') return false;
  return true;
}

struct Settings {
  std::string sock;
  std::string key;
  int timeout_ms = 5000;
};

bool load_settings(Settings& out, std::string* why) {
  const char* en = std::getenv("SPARK_ATTIC");
  if (en && (std::strcmp(en, "0") == 0 || std::strcmp(en, "off") == 0 || std::strcmp(en, "false") == 0)) {
    if (why) *why = "disabled (SPARK_ATTIC=0)";
    return false;
  }
  const char* sock = std::getenv("SPARK_ATTIC_SOCK");
  out.sock = (sock && *sock) ? sock : kDefaultSock;
  if (const char* k = std::getenv("SPARK_ATTIC_KEY"); k && *k) {
    out.key = k;
  } else {
    const char* kf = std::getenv("SPARK_ATTIC_KEY_FILE");
    std::string path = (kf && *kf) ? kf : kDefaultKeyFile;
    std::ifstream f(path);
    if (!f) {
      if (why) *why = "key file unreadable (" + path + ")";
      return false;
    }
    std::string line;
    std::getline(f, line);
    while (!line.empty() && std::isspace((unsigned char)line.back())) line.pop_back();
    size_t i = 0;
    while (i < line.size() && std::isspace((unsigned char)line[i])) ++i;
    out.key = line.substr(i);
  }
  if (!key_ok(out.key)) {
    if (why) *why = "invalid attic key";
    return false;
  }
  if (const char* t = std::getenv("SPARK_ATTIC_TIMEOUT_MS"); t && *t) {
    int v = std::atoi(t);
    if (v > 0) out.timeout_ms = v;
  }
  return true;
}

int connect_attic(const Settings& s, std::string* why) {
  int fd = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
  if (fd < 0) {
    if (why) *why = std::string("socket: ") + std::strerror(errno);
    return -1;
  }
  struct timeval tv{};
  tv.tv_sec = s.timeout_ms / 1000;
  tv.tv_usec = (s.timeout_ms % 1000) * 1000;
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);

  struct sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (s.sock.size() >= sizeof(addr.sun_path)) {
    ::close(fd);
    if (why) *why = "socket path too long";
    return -1;
  }
  std::memcpy(addr.sun_path, s.sock.c_str(), s.sock.size() + 1);
  if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof addr) < 0) {
    int e = errno;
    ::close(fd);
    if (why) *why = "connect " + s.sock + ": " + std::strerror(e);
    return -1;
  }
  return fd;
}

bool ask(int sock, const std::string& req, std::string& reply, int* out_fd, std::string* why) {
  if (out_fd) *out_fd = -1;
  ssize_t wn = ::send(sock, req.data(), req.size(), MSG_NOSIGNAL);
  if (wn != (ssize_t)req.size()) {
    if (why) *why = std::string("send: ") + std::strerror(errno);
    return false;
  }
  char buf[kReplyMax];
  struct iovec iov{buf, sizeof buf};
  union {
    struct cmsghdr hdr;
    char bytes[CMSG_SPACE(sizeof(int))];
  } ctrl{};
  struct msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  msg.msg_control = ctrl.bytes;
  msg.msg_controllen = sizeof ctrl.bytes;
  ssize_t rn = ::recvmsg(sock, &msg, MSG_CMSG_CLOEXEC);
  if (rn <= 0) {
    if (why) *why = rn == 0 ? "atticd closed connection" : (std::string("recvmsg: ") + std::strerror(errno));
    return false;
  }
  int recvd_fd = -1;
  for (struct cmsghdr* c = CMSG_FIRSTHDR(&msg); c; c = CMSG_NXTHDR(&msg, c)) {
    if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS && c->cmsg_len >= CMSG_LEN(sizeof(int))) {
      std::memcpy(&recvd_fd, CMSG_DATA(c), sizeof(int));
    }
  }
  if (msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) {
    if (recvd_fd >= 0) ::close(recvd_fd);
    if (why) *why = "atticd reply truncated";
    return false;
  }
  reply.assign(buf, (size_t)rn);
  if (reply.find("\"ok\":true") == std::string::npos && reply.find("\"ok\": true") == std::string::npos) {
    if (recvd_fd >= 0) ::close(recvd_fd);
    if (why) *why = "atticd refused: " + reply;
    return false;
  }
  if (out_fd) {
    if (recvd_fd < 0) {
      if (why) *why = "atticd sent no fd with alloc reply";
      return false;
    }
    *out_fd = recvd_fd;
  } else if (recvd_fd >= 0) {
    ::close(recvd_fd);
  }
  return true;
}

bool json_u64(const std::string& json, const char* field, uint64_t& out) {
  std::string pat = std::string("\"") + field + "\"";
  size_t p = json.find(pat);
  if (p == std::string::npos) return false;
  p = json.find(':', p + pat.size());
  if (p == std::string::npos) return false;
  ++p;
  while (p < json.size() && std::isspace((unsigned char)json[p])) ++p;
  if (p >= json.size() || !std::isdigit((unsigned char)json[p])) return false;
  char* end = nullptr;
  out = std::strtoull(json.c_str() + p, &end, 10);
  return end != json.c_str() + p;
}

}  // namespace

size_t probe_largest(std::string* why) {
  Settings s;
  if (!load_settings(s, why)) return 0;
  if (!vmm::api().ok()) {
    if (why) *why = "libcuda.so.1 VMM symbols unavailable";
    return 0;
  }
  int sock = connect_attic(s, why);
  if (sock < 0) return 0;
  std::string reply;
  bool ok = ask(sock, "{\"key\":\"" + s.key + "\",\"op\":\"info\"}", reply, nullptr, why);
  ::close(sock);
  if (!ok) return 0;
  uint64_t largest = 0;
  if (!json_u64(reply, "largest", largest)) {
    if (why) *why = "atticd info missing largest";
    return 0;
  }
  return (size_t)(largest / kSlice * kSlice);
}

Pool::~Pool() { release(); }

void Pool::release() {
  const vmm::Api& c = vmm::api();
  if (va_ && c.ok()) {
    if (h_attic_) c.unmap(va_, attic_);
    if (!h_sys_.empty()) c.unmap(va_ + attic_, h_sys_.size() * kSlice);
    c.addr_free(va_, total_);
  }
  if (h_attic_ && c.ok()) c.release(h_attic_);
  for (const uint64_t h : h_sys_) c.release(h);
  h_sys_.clear();
  va_ = h_attic_ = 0;
  total_ = attic_ = 0;
  if (sock_ >= 0) {
    ::close(sock_);
    sock_ = -1;
  }
}

// attic_bytes from atticd: its lease (sock_) and the memory behind it (h_attic_).
bool Pool::borrow(size_t attic_bytes, std::string* why) {
  Settings s;
  if (!load_settings(s, why)) return false;
  sock_ = connect_attic(s, why);
  if (sock_ < 0) return false;
  char req[256];
  std::snprintf(req, sizeof req, "{\"key\":\"%s\",\"op\":\"alloc\",\"size\":%llu}", s.key.c_str(),
                (unsigned long long)attic_bytes);
  std::string reply;
  int dmabuf_fd = -1;
  if (!ask(sock_, req, reply, &dmabuf_fd, why)) return false;
  uint64_t got_size = 0;
  if (!json_u64(reply, "size", got_size) || got_size != attic_bytes) {
    ::close(dmabuf_fd);
    if (why) *why = "atticd returned unexpected slice size";
    return false;
  }
  const vmm::Api& c = vmm::api();
  const int rc =
      c.import_fd(&h_attic_, reinterpret_cast<void*>(static_cast<uintptr_t>(dmabuf_fd)), vmm::kCuMemHandlePosixFd);
  ::close(dmabuf_fd);
  if (rc != 0) {
    h_attic_ = 0;
    if (why) *why = c.err("cuMemImportFromShareableHandle", rc);
    return false;
  }
  return true;
}

bool Pool::reserve(size_t total_bytes, size_t attic_bytes, std::string* why) {
  release();
  total_bytes = total_bytes / kSlice * kSlice;
  attic_bytes = std::min(total_bytes, attic_bytes / kSlice * kSlice);
  if (total_bytes == 0) {
    if (why) *why = "zero size";
    return false;
  }
  const vmm::Api& c = vmm::api();
  if (!c.ok()) {
    if (why) *why = "libcuda.so.1 VMM unavailable";
    return false;
  }
  const auto fail = [&](const char* what, int rc) {
    if (why && rc) *why = c.err(what, rc);
    release();
    return false;
  };
  if (attic_bytes > 0 && !borrow(attic_bytes, why)) return fail("", 0);
  if (const int rc = c.reserve(&va_, total_bytes, kSlice, 0, 0)) {
    va_ = 0;
    return fail("cuMemAddressReserve", rc);
  }
  total_ = total_bytes, attic_ = attic_bytes;
  if (attic_bytes > 0)
    if (const int rc = c.map(va_, attic_bytes, 0, h_attic_, 0)) {
      c.release(h_attic_);  // not mapped: release() would unmap it
      h_attic_ = 0;
      return fail("cuMemMap(attic)", rc);
    }
  // One handle per slice: cuMemMap maps a handle from its start only, and the live KV maps a slice of the
  // pool at an address of its own (live_kv.h).
  h_sys_.reserve((total_bytes - attic_bytes) / kSlice);
  for (size_t off = attic_bytes; off < total_bytes; off += kSlice) {
    uint64_t h = 0;
    if (const int rc = c.create_device(&h, kSlice)) return fail("cuMemCreate", rc);
    if (const int rc = c.map(va_ + off, kSlice, 0, h, 0)) {
      c.release(h);
      return fail("cuMemMap(sys)", rc);
    }
    h_sys_.push_back(h);
  }
  if (const int rc = c.allow(va_, total_bytes)) return fail("cuMemSetAccess", rc);
  return true;
}

}  // namespace model::attic
