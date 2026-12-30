// Collectives for the ring and switched mesh: bootstrap, RDMA setup and the proxy thread (see ring.h).
#include "comm/ring.h"

#include <arpa/inet.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sched.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "comm/peers.h"
#include "common/check.h"

#define CU_CHECK(x)                                                         \
  do {                                                                      \
    CUresult r_ = (x);                                                      \
    if (r_ != CUDA_SUCCESS) {                                               \
      const char* s_ = "?";                                                 \
      cuGetErrorString(r_, &s_);                                            \
      die("%s:%d: %s: %s", __FILE__, __LINE__, #x, s_);                     \
    }                                                                       \
  } while (0)

namespace comm {
namespace {

#if DSGB10_RANKS == 8
enum FlagIdx { kPost = kNumWait, kSent, kFlagsPerParity };

// The same [slot][source] region on every rank. The local column is the
// send buffer. A remote write uses the sender's column at the same offset.
struct Layout {
  size_t cap, flags, total;
  size_t src(int slot, int sender) const { return (size_t(slot) * kRanks + sender) * cap; }
  size_t flag(int p, int k) const { return flags + size_t(p * kFlagsPerParity + k) * sizeof(Flag); }
};

Layout make_layout(size_t cap) {
  if (!cap || cap > UINT32_MAX - 4095u) die("comm: invalid TP=8 capacity %zu", cap);
  Layout L{};
  L.cap = (cap + 4095) & ~size_t(4095);
  L.flags = kRanks * kSlots * L.cap;
  L.total = L.flags + kSlots * kFlagsPerParity * sizeof(Flag);
  return L;
}
#else
// Flags per buffer set, one cache line each. A/B: first and second half of a neighbour's direct write
// (A is the half this rank relays onward, so it is sent first).
enum FlagIdx { kFromPrevA, kFromPrevB, kFromNextA, kFromNextB, kOpp0, kOpp1, kPost, kSent, kFlagsPerParity };

// Byte offsets inside the region; identical on every rank, so remote address = peer base + offset.
struct Layout {
  size_t cap = 0, send[kSlots], from_prev[kSlots], from_next[kSlots], opp[kSlots], flags = 0, total = 0;
  size_t flag(int p, int k) const { return flags + (size_t)(p * kFlagsPerParity + k) * sizeof(Flag); }
};

Layout make_layout(size_t cap) {
  Layout L;
  L.cap = (cap + 4095) & ~size_t(4095);
  for (int p = 0; p < kSlots; p++) {
    L.send[p] = (0 * kSlots + p) * L.cap;
    L.from_prev[p] = (1 * kSlots + p) * L.cap;
    L.from_next[p] = (2 * kSlots + p) * L.cap;
    L.opp[p] = (3 * kSlots + p) * L.cap;
  }
  L.flags = 4 * kSlots * L.cap;
  L.total = L.flags + kSlots * kFlagsPerParity * sizeof(Flag);
  return L;
}

// The relayed half of an n-byte contribution starts at h; [0, h) goes one way, [h, n) the other.
inline uint32_t split_at(uint32_t n) { return (n / 2) & ~63u; }

// Reduce-scatter: the opposite rank's quarter (q bytes) goes [0, h) through prev and [h, q) through
// next, slow_pct percent of it on the path that crosses the slow link.
inline uint32_t rs_split(int sender, uint32_t q, int slow_pct) {
  const uint32_t part = (uint32_t)((uint64_t)q * slow_pct / 100) & ~63u;
  // through next the path takes links sender and sender + 1 (link i joins ranks i and i + 1)
  const bool next_slow = sender == kSlowLink || (sender + 1) % kRanks == kSlowLink;
  return next_slow ? q - part : part;
}

// A byte range of a contribution; it lands at the same offset in the receiver's buffer.
struct Seg {
  uint32_t off, len;
};

// What `sender`'s post of kind op (n bytes) sends to one neighbour: A, the part that neighbour
// relays on to the sender's opposite rank (sent first, so the relay can start early), and B, the
// rest. All-exchange: the whole contribution; next relays [h, n), prev relays [0, h).
// Reduce-scatter: quarter k (q = n / 4 bytes) is for rank k; a neighbour gets its own quarter (B)
// and relays its share of the opposite rank's (A, rs_split).
void direct_segs(uint32_t op, int sender, bool to_next, uint32_t n, int slow_pct, Seg& a, Seg& b) {
  if (op == kOpReduceScatter) {
    const uint32_t q = n / 4, hq = rs_split(sender, q, slow_pct), opp = (sender + 2) % kRanks * q;
    if (to_next) {
      a = {opp + hq, q - hq};
      b = {(sender + 1) % kRanks * q, q};
    } else {
      a = {opp, hq};
      b = {(sender + kRanks - 1) % kRanks * q, q};
    }
  } else {
    const uint32_t h = split_at(n);
    if (to_next) {
      a = {h, n - h};
      b = {0, h};
    } else {
      a = {0, h};
      b = {h, n - h};
    }
  }
}

// The part of a neighbour's post that `rank` relays: to prev, what next sent it as A; to next,
// what prev sent it as A.
Seg relay_seg(uint32_t op, int rank, bool to_prev, uint32_t n, int slow_pct) {
  Seg a, b;
  if (to_prev)
    direct_segs(op, (rank + 1) % kRanks, false, n, slow_pct, a, b);
  else
    direct_segs(op, (rank + kRanks - 1) % kRanks, true, n, slow_pct, a, b);
  return a;
}

#endif

struct PeerInfo {
  uint32_t qpn, psn, rkey, pad;
  uint64_t base;
  uint8_t gid[16];
};

// One RC queue pair to one neighbour on one PCI domain, with the region registered on its device.
struct Link {
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  ibv_td* td = nullptr;
  ibv_pd* parent = nullptr;
  ibv_qp_ex* ex = nullptr;
  ibv_cq* cq = nullptr;
  ibv_qp* qp = nullptr;
  ibv_mr* mr = nullptr;
  ibv_mtu mtu = IBV_MTU_4096;
  PeerInfo me{}, peer{};
  int gid_index = -1;  // this device's index of the link's RoCE v2 GID (find_gid)
  uint32_t max_inline = 0;
};

enum WrKind : uint64_t { kWrDirect = 0, kWrRelayToPrev = 1, kWrRelayToNext = 2 };
inline uint64_t wr_id(WrKind k, uint64_t seq) {
  if (seq >= (1ull << 56)) die("comm: exhausted WR sequence numbers");
  return (uint64_t(k) << 56) | seq;
}

// At most one direct chain per slot on this QP, plus at most two
// two-WR relays. Even an error CQE per WR fits.
constexpr int kSendWr = 2048, kCqEntries = 4096, kChainWr = 4;
static_assert(kChainWr * kSlots + 2 * 2 <= kSendWr && kSendWr <= kCqEntries);

// ---------------------------------------------------------------- TCP bootstrap
void startup_timeout(int fd, int seconds) {
  timeval t{seconds, 0};
  if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &t, sizeof t) ||
      setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &t, sizeof t))
    die("comm: setting startup socket timeout: %s", strerror(errno));
}

int tcp_listen(const char* ip, int port) {
  int s = socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (inet_pton(AF_INET, ip, &a.sin_addr) != 1) die("bad address %s", ip);
  if (bind(s, (sockaddr*)&a, sizeof a)) die("bind %s:%d: %s", ip, port, strerror(errno));
  if (listen(s, kRanks)) die("listen: %s", strerror(errno));
  return s;
}

int tcp_connect(const char* ip, int port, int timeout_s) {
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (inet_pton(AF_INET, ip, &a.sin_addr) != 1) die("bad address %s", ip);
  auto t0 = std::chrono::steady_clock::now();
  for (;;) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (!connect(s, (sockaddr*)&a, sizeof a)) {
      int one = 1;
      setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
      return s;
    }
    close(s);
    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(timeout_s))
      die("connect %s:%d: %s", ip, port, strerror(errno));
    usleep(100 * 1000);
  }
}

int tcp_accept(int ls, int timeout_s) {
  pollfd pf{ls, POLLIN, 0};
  int r = poll(&pf, 1, timeout_s * 1000);
  if (r == 0) die("comm: %s did not connect within %d s", kRanks == 8 ? "a mesh peer" : "the previous rank", timeout_s);
  if (r < 0) die("poll: %s", strerror(errno));
  int c = accept(ls, nullptr, nullptr);
  if (c < 0) die("accept: %s", strerror(errno));
  int one = 1;
  setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  return c;
}

void send_all(int fd, const void* p, size_t n) {
  const char* c = (const char*)p;
  while (n) {
    ssize_t w = write(fd, c, n);
    if (w <= 0) die("socket write: %s", strerror(errno));
    c += w;
    n -= w;
  }
}

void recv_all(int fd, void* p, size_t n) {
  char* c = (char*)p;
  while (n) {
    ssize_t r = read(fd, c, n);
    if (r <= 0) die("socket read: %s", r ? strerror(errno) : "peer closed");
    c += r;
    n -= r;
  }
}

// ---------------------------------------------------------------- RDMA setup

// The GID as text: a RoCE v2 GID of an IPv4 address (::ffff:a.b.c.d) as that address.
std::string gid_text(const uint8_t* g) {
  static const uint8_t v4[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
  char s[INET6_ADDRSTRLEN] = "?";
  if (!memcmp(g, v4, 12)) inet_ntop(AF_INET, g + 12, s, sizeof s);
  else inet_ntop(AF_INET6, g, s, sizeof s);
  return s;
}

// The index of `want`, an IPv4-mapped address, among the device's RoCE v2 GIDs (port 1): `pref`, the
// fleet's GID_INDEX, when that entry is it, else the first entry that is, or -1. The address is what the
// fleet file pins; the index is the kernel's and can move (docs/ring.md), and it is only used on this
// side (sgid_index): the peer gets the GID itself.
int find_gid(ibv_context* ctx, int pref, const uint8_t* want, int tbl_len, ibv_gid* out) {
  auto is = [&](int i) {
    ibv_gid_entry e{};
    const int rc = ibv_query_gid_ex(ctx, 1, i, &e, 0);
    if (rc == ENODATA) return false;  // an empty entry
    if (rc) die("comm: %s port 1: query_gid_ex(%d): %s", ibv_get_device_name(ctx->device), i, strerror(rc));
    if (e.gid_type != IBV_GID_TYPE_ROCE_V2 || memcmp(e.gid.raw, want, 16)) return false;
    memcpy(out->raw, e.gid.raw, 16);
    return true;
  };
  if (pref < tbl_len && is(pref)) return pref;
  for (int i = 0; i < tbl_len; i++)
    if (i != pref && is(i)) return i;
  return -1;
}

// Setup before starting the proxy, teardown after joining it. The MR stays on
// the underlying PD shared with its parent domain.
void close_queues(Link& l) {
  auto check = [&](int rc, const char* op) {
    if (rc) die("comm: %s: %s failed: %s (rc=%d)", ibv_get_device_name(l.ctx->device), op,
                strerror(rc > 0 ? rc : errno), rc);
  };
  if (l.qp) check(ibv_destroy_qp(l.qp), "ibv_destroy_qp");
  if (l.cq) check(ibv_destroy_cq(l.cq), "ibv_destroy_cq");
  if (l.parent) check(ibv_dealloc_pd(l.parent), "ibv_dealloc_pd(parent)");
  if (l.td) check(ibv_dealloc_td(l.td), "ibv_dealloc_td");
  l.qp = nullptr;
  l.ex = nullptr;
  l.cq = nullptr;
  l.parent = nullptr;
  l.td = nullptr;
}

bool extended_queues(Link& l) {
  ibv_td_init_attr ta{};
  l.td = ibv_alloc_td(l.ctx, &ta);
  if (!l.td) return false;
  ibv_parent_domain_init_attr pa{};
  pa.pd = l.pd;
  pa.td = l.td;
  l.parent = ibv_alloc_parent_domain(l.ctx, &pa);
  if (!l.parent) return false;
  ibv_cq_init_attr_ex ca{};
  ca.cqe = kCqEntries;
  ca.comp_mask = IBV_CQ_INIT_ATTR_MASK_PD;
  ca.parent_domain = l.parent;
  auto* cq = ibv_create_cq_ex(l.ctx, &ca);
  if (!cq) return false;
  l.cq = ibv_cq_ex_to_cq(cq);

  const char* env = std::getenv("DSGB10_RING_INLINE");
  const long requested = env ? std::strtol(env, nullptr, 10) : 924;
  const unsigned limit = requested > 0 ? std::clamp(requested, long(sizeof(Flag) + 16), 65536L) : 256;
  // A provider can reject a size outright, or round it. Even the stack-backed
  // paired flags must fit. Don't recycle in/out capabilities on a retry.
  for (unsigned size : {limit, 912u, 768u, 512u, 256u}) {
    if (size > limit) continue;
    ibv_qp_init_attr_ex a{};
    a.send_cq = a.recv_cq = l.cq;
    a.qp_type = IBV_QPT_RC;
    a.cap = {kSendWr, 1, 1, 1, size};
    a.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
    a.pd = l.parent;
    a.send_ops_flags = IBV_QP_EX_WITH_RDMA_WRITE;
    l.qp = ibv_create_qp_ex(l.ctx, &a);
    if (!l.qp) continue;
    l.ex = ibv_qp_to_qp_ex(l.qp);
    l.max_inline = std::min(limit, a.cap.max_inline_data);
    return l.ex && l.max_inline >= sizeof(Flag) + 16;
  }
  return false;
}

void open_queues(Link& l, const char* devname) {
  const char* ext = std::getenv("DSGB10_RING_EXT_VERBS");
  if (!ext || std::atoi(ext)) {
    if (extended_queues(l)) return;
    close_queues(l);
  }
  l.cq = ibv_create_cq(l.ctx, kCqEntries, nullptr, nullptr, 0);
  if (!l.cq) die("%s: cq", devname);
  ibv_qp_init_attr a{};
  a.send_cq = a.recv_cq = l.cq;
  a.qp_type = IBV_QPT_RC;
  a.cap = {kSendWr, 1, 1, 1, 256};
  l.qp = ibv_create_qp(l.pd, &a);
  if (!l.qp) die("%s: create_qp: %s", devname, strerror(errno));
  l.max_inline = a.cap.max_inline_data;
  if (l.max_inline < sizeof(Flag) + 16) die("%s: inline flags unsupported", devname);
}

void init_queues(Link& L, const char* devname) {
  open_queues(L, devname);
  std::fprintf(stderr, "comm: %s: %s inline limit %u bytes\n", devname, L.ex ? "extended" : "legacy", L.max_inline);
  ibv_qp_attr at{};
  at.qp_state = IBV_QPS_INIT;
  at.pkey_index = 0;
  at.port_num = 1;
  at.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
  if (ibv_modify_qp(L.qp, &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
    die("%s: qp init", devname);
}

#if DSGB10_RANKS == 8
// Seven QPs per rail, but only one registration of the entire region on
// that device. The first peer owns the context, PD and MR until all other
// queues on the rail have been destroyed.
void open_peer(Link& l, const Link& owner, const char* devname, uint32_t psn) {
  l.ctx = owner.ctx;
  l.pd = owner.pd;
  l.mr = owner.mr;
  l.gid_index = owner.gid_index;
  l.mtu = owner.mtu;
  init_queues(l, devname);
  l.me = owner.me;
  l.me.qpn = l.qp->qp_num;
  l.me.psn = psn & 0xffffff;
}
#endif

// The link's device must carry the fleet's address for it (`key`=`ip`) as a RoCE v2 GID, at the fleet's
// GID index or, if that entry is something else, at another (find_gid, with a note): a check that the
// fleet file describes this box, before anything waits on a neighbour.
void open_link(Link& L, const char* devname, int gid_index, const std::string& ip, const std::string& key,
               const std::string& fleet_file, void* region, size_t bytes, uint32_t psn) {
  int n = 0;
  ibv_device** list = ibv_get_device_list(&n);
  for (int i = 0; i < n && !L.ctx; i++)
    if (!strcmp(ibv_get_device_name(list[i]), devname)) L.ctx = ibv_open_device(list[i]);
  ibv_free_device_list(list);
  if (!L.ctx) die("RDMA device %s not found", devname);
  L.pd = ibv_alloc_pd(L.ctx);
  if (!L.pd) die("%s: pd", devname);
  init_queues(L, devname);
  // No relaxed ordering: a flag written after its data must not become visible first.
  L.mr = ibv_reg_mr(L.pd, region, bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  if (!L.mr) die("%s: ibv_reg_mr(%zu bytes): %s", devname, bytes, strerror(errno));
  ibv_port_attr pa{};
  if (ibv_query_port(L.ctx, 1, &pa)) die("%s: query_port", devname);
  L.mtu = pa.active_mtu;
  uint8_t want[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
  if (inet_pton(AF_INET, ip.c_str(), want + 12) != 1)
    die("comm: %s: %s=%s is not an IPv4 address", fleet_file.c_str(), key.c_str(), ip.c_str());
  ibv_gid gid;
  L.gid_index = find_gid(L.ctx, gid_index, want, pa.gid_tbl_len, &gid);
  char host[256] = {0};
  gethostname(host, sizeof host - 1);
  if (L.gid_index < 0) {
    std::string at = "no entry";  // what GID_INDEX holds, if anything, for the message
    ibv_gid_entry e{};
    if (gid_index < pa.gid_tbl_len && !ibv_query_gid_ex(L.ctx, 1, gid_index, &e, 0))
      at = gid_text(e.gid.raw) + (e.gid_type == IBV_GID_TYPE_ROCE_V2 ? " (RoCE v2)" : " (not RoCE v2)");
    die("comm: on %s, %s port 1 has no RoCE v2 GID for %s, the fleet file %s's %s (GID_INDEX=%d holds %s; "
        "table size %d): this box's link is not addressed as the fleet file says, or this is not that rank's box",
        host, devname, ip.c_str(), fleet_file.c_str(), key.c_str(), gid_index, at.c_str(), pa.gid_tbl_len);
  }
  if (L.gid_index != gid_index)
    std::fprintf(stderr, "comm: on %s, %s's RoCE v2 GID %s (%s) is at index %d, not GID_INDEX=%d: using %d\n",
                 host, devname, ip.c_str(), key.c_str(), L.gid_index, gid_index, L.gid_index);
  L.me.qpn = L.qp->qp_num;
  L.me.psn = psn & 0xffffff;
  L.me.rkey = L.mr->rkey;
  L.me.base = (uint64_t)region;
  memcpy(L.me.gid, gid.raw, 16);
}

void connect_link(Link& L, const char* devname) {
  ibv_qp_attr at{};
  at.qp_state = IBV_QPS_RTR;
  at.path_mtu = L.mtu;
  at.dest_qp_num = L.peer.qpn;
  at.rq_psn = L.peer.psn;
  at.max_dest_rd_atomic = 1;
  at.min_rnr_timer = 12;
  at.ah_attr.is_global = 1;
  memcpy(at.ah_attr.grh.dgid.raw, L.peer.gid, 16);
  at.ah_attr.grh.sgid_index = L.gid_index;
  at.ah_attr.grh.hop_limit = 1;
  at.ah_attr.port_num = 1;
  if (ibv_modify_qp(L.qp, &at,
                    IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                        IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
    die("%s: qp rtr: %s", devname, strerror(errno));
  memset(&at, 0, sizeof at);
  at.qp_state = IBV_QPS_RTS;
  at.timeout = 14;
  at.retry_cnt = 7;
  at.rnr_retry = 7;
  at.sq_psn = L.me.psn;
  at.max_rd_atomic = 1;
  if (ibv_modify_qp(L.qp, &at,
                    IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                        IBV_QP_MAX_QP_RD_ATOMIC))
    die("%s: qp rts: %s", devname, strerror(errno));
}

void close_link(Link& L) {
  close_queues(L);
  if (L.mr) ibv_dereg_mr(L.mr);
  if (L.pd) ibv_dealloc_pd(L.pd);
  if (L.ctx) ibv_close_device(L.ctx);
  L = Link{};
}

// ---------------------------------------------------------------- host region

// cuMemCreate on the host NUMA node, mapped for the GPU and the CPU at one address: GPU reads run
// at full DRAM speed (cudaHostAlloc memory reads ~25 % slower, micro/hostmem.cu) and the NIC can
// register it.
struct HostRegion {
  void* ptr = nullptr;
  size_t size = 0;
  CUmemGenericAllocationHandle handle = 0;
};

HostRegion alloc_region(size_t bytes) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  prop.location.id = 0;
  size_t gran = 0;
  CU_CHECK(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  HostRegion R;
  R.size = (bytes + gran - 1) / gran * gran;
  CU_CHECK(cuMemCreate(&R.handle, R.size, &prop, 0));
  CUdeviceptr va = 0;
  CU_CHECK(cuMemAddressReserve(&va, R.size, gran, 0, 0));
  CU_CHECK(cuMemMap(va, R.size, 0, R.handle, 0));
  CUmemAccessDesc acc[2]{};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  acc[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc[0].location.id = dev;
  acc[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  acc[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  acc[1].location.id = 0;
  acc[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CU_CHECK(cuMemSetAccess(va, R.size, acc, 2));
  R.ptr = (void*)va;
  memset(R.ptr, 0, R.size);
  return R;
}

void free_region(HostRegion& R) {
  if (!R.ptr) return;
  cuMemUnmap((CUdeviceptr)R.ptr, R.size);
  cuMemAddressFree((CUdeviceptr)R.ptr, R.size);
  cuMemRelease(R.handle);
  R = HostRegion{};
}

inline uint64_t now_ns() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC_RAW, &t);
  return t.tv_sec * 1000000000ull + t.tv_nsec;
}

inline uint64_t load_acquire(const uint64_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline uint32_t load_relaxed(const uint32_t* p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
// Before handing data that another agent (GPU or NIC) wrote to the NIC: the flag load above is an
// acquire (LDAR); this also orders it against the doorbell for observers in the outer domain.
inline void io_fence() { asm volatile("dmb osh" ::: "memory"); }

}  // namespace

// ---------------------------------------------------------------- Ring

struct Ring::Impl {
  Options opt;
  const Fleet* F = nullptr;  // the fleet file (ring mode, or to find the rank)
  int rank = 0, next = 0, prev = 0;
  Layout L;
  HostRegion region;
  uint8_t* base = nullptr;
#if DSGB10_RANKS == 8
  bool single_rail = true;
  uint32_t single_rail_max = 1024;
  Link links[kRanks][kDomains];
  int sockets[kRanks];
  int first_peer() const { return rank == 0 ? 1 : 0; }
#else
  Link to_next[kDomains], to_prev[kDomains];
  Link to_opp[kDomains];  // direct mode only: straight to the opposite rank
#endif
  bool direct = false;
  bool host_bcast = false;
  bool merge = false;  // direct mode: a small contribution goes to a neighbour as one write and one flag pair
  int rs_bal = 0;      // direct mode: how a reduce-scatter's neighbour quarters use the two domains (Options::rs_bal)
  // statistics (Options::stats_s): proxy thread only
  int stats_s = 0;
  struct StatPend {
    uint64_t post_ns, sent_ns, first_arr, last_arr;
    uint32_t nbytes, op;
    int got;
  } sp[16]{};
  struct StatBucket {
    uint64_t n, bytes, all_ns, sent_ns, lag_ns, gap_ns, early_ns, piped, laggard;
    uint64_t gh[4], gs_ns;  // gaps under 25 us / 100 us / 1 ms / longer, and the sum of those under 1 ms
  } sb[2][33]{};
  uint64_t stat_arrival = 1, stat_fin = 1, stat_prev_last = 0, stat_last_print = 0, stat_printed_n = 0, stat_n = 0;
  int pending[kSlots]{};  // direct chain tails awaiting CQEs, proxy thread only
#if DSGB10_RANKS == 8
  int total_pending = 0;  // sum of pending[0..kSlots), proxy thread only (gates idle poll_mesh)
#endif
  static void signal_send(ibv_send_wr& w, uint64_t seq) {
    w.send_flags |= IBV_SEND_SIGNALED;
    w.wr_id = wr_id(kWrDirect, seq);
  }
  void stat_step();
  void stat_print();
  int sock_listen = -1;
#if DSGB10_RANKS == 4
  int sock_next = -1, sock_prev = -1;
#endif
  DevChannel dev{};
  unsigned long long* d_seq = nullptr;
  unsigned int* d_counters = nullptr;
  std::thread proxy;
  std::thread::id owner;
  std::atomic<bool> stop{false};
  // Only the proxy advances sequences. Diagnostics derive the next ones
  // from atomic counts, so the hot polling loop keeps private cursors.
  uint64_t next_post = 1, next_relay_prev = 1, next_relay_next = 1;
  RelayProgress relay_prev, relay_next;
  std::atomic<uint64_t> done_relay_prev{0}, done_relay_next{0};
  uint64_t held_prev = 0, held_next = 0;  // last relay counted as held back
  struct LiveStats {
    std::atomic<uint64_t> posted{0}, relayed[2]{}, relay_waits{0}, post_retries{0}, post_calls{0}, post_ns{0};
    ProxyStats snapshot() const {
      constexpr auto order = std::memory_order_relaxed;
      return {posted.load(order), {relayed[0].load(order), relayed[1].load(order)}, relay_waits.load(order),
              post_retries.load(order), post_calls.load(order), post_ns.load(order)};
    }
  } st;
  std::vector<TraceRec> tr;
  uint64_t next_arrival = 1;

  Flag* flag(int p, int k) { return (Flag*)(base + L.flag(p, k)); }

  void bootstrap();
  void proxy_loop();
  void check_peers();
  [[noreturn]] void leave(int gone, bool shut, const char* how = "closed its socket (it or a rank beyond it left the ring)");
  int peer_of(const Link& l) const;
  [[noreturn]] void lost(int peer) {
    if constexpr (kRanks == 8) leave(peer, true);
    const auto v = peers::lost(peer == next ? peers::kNext : peers::kPrev);
    leave(peer, v.shut);
  }
  int socket_for(int peer) const {
#if DSGB10_RANKS == 8
    return sockets[peer];
#else
    return peer == next ? sock_next : sock_prev;
#endif
  }
  void put(int peer, const void* p, size_t n);
  void get(int peer, void* p, size_t n);
  std::string describe();
  bool post_chain(Link& l, ibv_send_wr* wrs, int n);
  int poll(Link& l);
#if DSGB10_RANKS == 8
  bool poll_mesh(Link* skip = nullptr) {
    bool progress = false;
    for (int p = 0; p < kRanks; ++p)
      if (p != rank)
        for (Link& l : links[p])
          if (&l != skip) progress |= poll(l) != 0;
    return progress;
  }
#endif
  void post_direct(uint64_t seq, uint32_t n, uint32_t op);
  void post_opp(uint64_t seq, uint32_t n, uint32_t op);
  void post_relay(bool to_prev, uint64_t seq, uint32_t n, uint32_t op);
  void loopback_loop();
};

int rank_from_hostname(const std::string& fleet_file) {
  char h[256] = {0};
  gethostname(h, sizeof h - 1);
  const Fleet& F = fleet(fleet_file);
  for (int r = 0; r < kRanks; r++)
    if (!F.rank[r].hostname.empty() && F.rank[r].hostname == h) return r;
  return -1;
}

Ring::Ring(const Options& o) : impl_(new Impl) {
  Impl& I = *impl_;
  I.opt = o;
  const bool net = o.mode == Options::kRing;
  if (net) {
    const char* e = std::getenv("DSGB10_RING_DIRECT");
    const int v = o.direct >= 0 ? o.direct : (e ? atoi(e) : (kRanks == 8 ? 1 : 0));
    if constexpr (kRanks == 8) {
      if (v != 1 && v != 2)
        die("comm: TP=8 requires switch direct mode (DSGB10_RING_DIRECT=1 or 2), no ring relays");
      I.opt.direct = v;  // agree on the resolved setting, including an environment override
    }
    I.direct = v != 0;
    I.merge = v >= 2;
    const char* bc = std::getenv("DSGB10_RING_BCAST");
    I.host_bcast = !bc || std::atoi(bc);
    const char* b = std::getenv("DSGB10_RING_RSBAL");
    I.rs_bal = o.rs_bal >= 0 ? o.rs_bal : (b ? atoi(b) : 0);
    const char* cs = std::getenv("DSGB10_COMM_STATS");
    I.stats_s = o.stats_s >= 0 ? o.stats_s : (cs ? atoi(cs) : 0);
  }
  if (net || o.rank < 0) I.F = &fleet(o.fleet);
  if (o.rank >= kRanks) die("comm: rank %d, but the ring has %d", o.rank, kRanks);
  I.rank = o.rank >= 0 ? o.rank : rank_from_hostname(o.fleet);
  if (I.rank < 0) {
    char h[256] = {0};
    gethostname(h, sizeof h - 1);
    die("comm: this host, %s, is no RANK<r>_HOSTNAME in the fleet file %s (or pass --rank)", h, I.F->file.c_str());
  }
#if DSGB10_RANKS == 8
  std::fill_n(I.sockets, kRanks, -1);
#endif
  I.next = (I.rank + 1) % kRanks;
  I.prev = (I.rank + kRanks - 1) % kRanks;
  CUDA_CHECK(cudaFree(nullptr));  // create the primary context the driver calls below use
  CU_CHECK(cuInit(0));
  I.L = make_layout(o.cap);
  I.region = alloc_region(I.L.total);
  I.base = (uint8_t*)I.region.ptr;
  if (net) {
    const Fleet& F = *I.F;
    const RankAddr& me = F.rank[I.rank];
    const std::string key = "RANK" + std::to_string(I.rank) + "_";
    std::random_device rd;
    for (int d = 0; d < kDomains; d++) {
      const std::string dd = std::to_string(d);
#if DSGB10_RANKS == 8
      Link& owner = I.links[I.first_peer()][d];
      open_link(owner, me.next_dev[d].c_str(), F.gid_index, me.next_ip[d], key + "NEXT_IP" + dd, F.file,
                I.region.ptr, I.region.size, rd());
      for (int peer = I.first_peer() + 1; peer < kRanks; ++peer)
        if (peer != I.rank) open_peer(I.links[peer][d], owner, me.next_dev[d].c_str(), rd());
#else
      open_link(I.to_next[d], me.next_dev[d].c_str(), F.gid_index, me.next_ip[d], key + "NEXT_IP" + dd, F.file,
                I.region.ptr, I.region.size, rd());
      open_link(I.to_prev[d], me.prev_dev[d].c_str(), F.gid_index, me.prev_ip[d], key + "PREV_IP" + dd, F.file,
                I.region.ptr, I.region.size, rd());
      // The opposite rank is reached through the next-facing device: in a switched fleet every peer is on it.
      if (I.direct)
        open_link(I.to_opp[d], me.next_dev[d].c_str(), F.gid_index, me.next_ip[d], key + "NEXT_IP" + dd, F.file,
                  I.region.ptr, I.region.size, rd());
#endif
    }
    I.bootstrap();
    for (int d = 0; d < kDomains; d++) {
#if DSGB10_RANKS == 8
      for (int peer = 0; peer < kRanks; ++peer)
        if (peer != I.rank) connect_link(I.links[peer][d], me.next_dev[d].c_str());
#else
      connect_link(I.to_next[d], me.next_dev[d].c_str());
      connect_link(I.to_prev[d], me.prev_dev[d].c_str());
      if (I.direct) connect_link(I.to_opp[d], me.next_dev[d].c_str());
#endif
    }
  }
  CUDA_CHECK(cudaMalloc(&I.d_seq, 2 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMalloc(&I.d_counters, 2 * sizeof(unsigned int)));
  CUDA_CHECK(cudaMemset(I.d_seq, 0, 2 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemset(I.d_counters, 0, 2 * sizeof(unsigned int)));

  DevChannel& D = I.dev;
  D.rank = I.rank;
  D.cap = (uint32_t)I.L.cap;
  for (int p = 0; p < kSlots; p++) {
#if DSGB10_RANKS == 8
    for (int r = 0; r < kRanks; ++r) D.src[p][r] = I.base + I.L.src(p, r);
    for (int k = 0; k < kNumWait; ++k) D.wait[p][k] = I.flag(p, k);
#else
    D.src[p][I.rank] = I.base + I.L.send[p];
    D.src[p][I.prev] = I.base + I.L.from_prev[p];
    D.src[p][I.next] = I.base + I.L.from_next[p];
    D.src[p][(I.rank + 2) % kRanks] = I.base + I.L.opp[p];
    D.wait[p][kWaitPrevA] = I.flag(p, kFromPrevA);
    D.wait[p][kWaitPrevB] = I.flag(p, kFromPrevB);
    D.wait[p][kWaitNextA] = I.flag(p, kFromNextA);
    D.wait[p][kWaitNextB] = I.flag(p, kFromNextB);
    D.wait[p][kWaitOpp0] = I.flag(p, kOpp0);
    D.wait[p][kWaitOpp1] = I.flag(p, kOpp1);
#endif
    D.post[p] = I.flag(p, kPost);
    D.sent[p] = net ? I.flag(p, kSent) : nullptr;
  }
  D.seq = I.d_seq;
  D.ready = I.d_seq + 1;
  D.arrive = I.d_counters;
  D.depart = I.d_counters + 1;

  I.tr.assign(o.trace > 0 ? o.trace + 2 : 0, TraceRec{});
  // a barrier (every QP is ready to receive before anyone sends), the proxy, a barrier: peers::kUp
  for (const peers::Step s : peers::kUp) switch (s) {
    case peers::Step::kBarrier: barrier(); break;
    case peers::Step::kStartProxy:
      if (o.mode != Options::kLoopNone) I.proxy = std::thread([&I] {
        if (I.opt.proxy_cpu >= 0) {
          cpu_set_t cs;
          CPU_ZERO(&cs);
          CPU_SET(I.opt.proxy_cpu, &cs);
          pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
        }
        if (I.opt.mode == Options::kRing) I.proxy_loop();
        else I.loopback_loop();
      });
      break;
    default: die("comm: step %d is none of a ring's start", (int)s);
  }
  if (o.verbose || I.direct)
    std::fprintf(stderr, "comm: rank %d (%s) up, region %zu bytes, cap %zu, mtu %d%s\n", I.rank,
                 I.F ? I.F->rank[I.rank].name.c_str() : "loop", I.region.size, I.L.cap,
#if DSGB10_RANKS == 8
                 128 << I.links[I.first_peer()][0].mtu, net ? ", dual-rail direct mesh" : "");
#else
                 128 << I.to_next[0].mtu,
                 I.direct ? (I.merge ? ", direct to the opposite rank (no relays), merged small writes" : ", direct to the opposite rank (no relays)") : "");
  if (I.rs_bal || I.stats_s)
    std::fprintf(stderr, "comm: rank %d reduce-scatter domain balance %d%s, stats every %d s\n", I.rank, I.rs_bal,
                 I.direct ? "" : " (ignored: not direct)", I.stats_s);
#endif
}

Ring::~Ring() {
  Impl& I = *impl_;
  // a barrier, the proxy stopped and joined, a barrier, and only then the sockets: peers::kDown
  for (const peers::Step s : peers::kDown) switch (s) {
    case peers::Step::kBarrier: barrier(); break;
    case peers::Step::kStopProxy: I.stop = true; break;
    case peers::Step::kJoinProxy:
      if (I.proxy.joinable()) I.proxy.join();
      break;
    case peers::Step::kClose:
      for (int d = 0; d < kDomains; d++) {
#if DSGB10_RANKS == 8
        for (int peer = I.first_peer() + 1; peer < kRanks; ++peer)
          if (peer != I.rank) close_queues(I.links[peer][d]);
        close_link(I.links[I.first_peer()][d]);
#else
        close_link(I.to_next[d]);
        close_link(I.to_prev[d]);
        if (I.to_opp[d].ctx) close_link(I.to_opp[d]);
#endif
      }
      free_region(I.region);
      cudaFree(I.d_seq);
      cudaFree(I.d_counters);
#if DSGB10_RANKS == 8
      for (int fd : I.sockets)
        if (fd >= 0) close(fd);
#else
      if (I.sock_next >= 0) close(I.sock_next);
      if (I.sock_prev >= 0) close(I.sock_prev);
#endif
      if (I.sock_listen >= 0) close(I.sock_listen);
      break;
    default: die("comm: step %d is none of a ring's stop", (int)s);
  }
}

int Ring::rank() const { return impl_->rank; }
const DevChannel& Ring::dev() const { return impl_->dev; }
ProxyStats Ring::stats() const { return impl_->st.snapshot(); }
const TraceRec* Ring::trace() const { return impl_->tr.empty() ? nullptr : impl_->tr.data(); }

#if DSGB10_RANKS == 8
// Every lower rank dials every higher rank. Accept lower ranks in any order
// before dialing upward. No handshake waits for a reciprocal connection.
// The three-word prefix has the ring hello's length, with a nonzero rank
// count in the high bits so a legacy slot check also fails closed.
void Ring::Impl::bootstrap() {
  sock_listen = tcp_listen(F->rank[rank].next_ip[0].c_str(), opt.port);
  if (const char* v = std::getenv("DSGB10_TP8_SINGLE_RAIL")) {
    const int iv = std::atoi(v);
    single_rail = iv != 0;
    if (iv > 1) single_rail_max = (uint32_t)iv;
  }
  const mesh::Hello hello{uint32_t(rank), uint32_t(L.cap), uint8_t(opt.direct),
                          mesh::features(host_bcast, single_rail, opt.server_config)};
  auto exchange = [&](int fd, int expected) {
    startup_timeout(fd, opt.bootstrap_timeout_s);
    auto swap_info = [&]<class T>(const T& mine, T& theirs) {
      if (expected >= 0) send_all(fd, &mine, sizeof mine);
      recv_all(fd, &theirs, sizeof theirs);
      if (expected < 0) send_all(fd, &mine, sizeof mine);
    };
    mesh::Hello got{};
    swap_info(hello, got);
    if ((got.features >> 2) != (hello.features >> 2))
      die("comm: server protocol mismatch with rank %u (got %d, expected %d)",
          got.rank, got.features >> 2, hello.features >> 2);
    if (!hello.agrees(got))
      die("comm: TP=8 mesh hello mismatch with rank %u (ranks=%d slots=%d direct=%d features=%d cap=%u, "
          "expected %d/%d/%d/%d/%u)", got.rank, got.ranks, got.slots, got.direct, got.features, got.cap,
          hello.ranks, hello.slots, hello.direct, hello.features, hello.cap);
    if (got.rank >= kRanks || (expected < 0 ? got.rank >= unsigned(rank) : got.rank != unsigned(expected)) ||
        sockets[got.rank] >= 0)
      die("comm: TP=8 rank %d: unexpected or duplicate peer %u", rank, got.rank);
    const int peer = got.rank;
    sockets[peer] = fd;
    for (int d = 0; d < kDomains; ++d) {
      Link& l = links[peer][d];
      swap_info(l.me, l.peer);
      if (gid_text(l.peer.gid) != F->rank[peer].next_ip[d])
        die("comm: TP=8 rank %d rail %d GID disagrees with the fleet", peer, d);
    }
    if (!opt.server_config) startup_timeout(fd, 0);
  };
  for (int i = 0; i < rank; ++i) exchange(tcp_accept(sock_listen, opt.bootstrap_timeout_s), -1);
  for (int p = rank + 1; p < kRanks; ++p)
    exchange(tcp_connect(F->rank[p].next_ip[0].c_str(), opt.port, opt.bootstrap_timeout_s), p);
}
#else
// Rank r listens on its address towards r-1 and connects to r+1's address towards r: both on the
// cable between them. The two sockets then carry the QP details for both domains.
void Ring::Impl::bootstrap() {
  sock_listen = tcp_listen(F->rank[rank].prev_ip[0].c_str(), opt.port);
  sock_next = tcp_connect(F->rank[next].prev_ip[0].c_str(), opt.port, opt.bootstrap_timeout_s);
  sock_prev = tcp_accept(sock_listen, opt.bootstrap_timeout_s);
  if (opt.server_config) {
    startup_timeout(sock_next, opt.bootstrap_timeout_s);
    startup_timeout(sock_prev, opt.bootstrap_timeout_s);
  }
  PeerInfo mine_next[kDomains], mine_prev[kDomains], theirs_next[kDomains], theirs_prev[kDomains];
  for (int d = 0; d < kDomains; d++) {
    mine_next[d] = to_next[d].me;
    mine_prev[d] = to_prev[d].me;
  }
  // Keep the original hello size and fail closed with an old binary.
  const int mode = (kSlots << 8) | hello_flags(direct, host_bcast, opt.server_config);
  int32_t hello[3] = {rank, (int32_t)L.cap, mode}, got_n[3], got_p[3];
  send_all(sock_next, hello, sizeof hello);
  send_all(sock_prev, hello, sizeof hello);
  recv_all(sock_next, got_n, sizeof got_n);
  recv_all(sock_prev, got_p, sizeof got_p);
  if (got_n[0] != next || got_p[0] != prev) die("comm: ring order mismatch (%d, %d)", got_n[0], got_p[0]);
  if (got_n[1] != (int32_t)L.cap || got_p[1] != (int32_t)L.cap) die("comm: ranks disagree on cap");
  if ((got_n[2] >> 8) != kSlots || (got_p[2] >> 8) != kSlots)
    die("comm: ring slot count mismatch (local %d, next %d, prev %d; zero means legacy)", kSlots, got_n[2] >> 8, got_p[2] >> 8);
  if (((got_n[2] ^ mode) | (got_p[2] ^ mode)) & 0xfc)
    die("comm: server protocol mismatch (local %d, next %d, prev %d)",
        (mode & 0xff) >> 2, (got_n[2] & 0xff) >> 2, (got_p[2] & 0xff) >> 2);
  if (got_n[2] != hello[2] || got_p[2] != hello[2]) die("comm: ranks disagree on DSGB10_RING_DIRECT or DSGB10_RING_BCAST");
  send_all(sock_next, mine_next, sizeof mine_next);
  send_all(sock_prev, mine_prev, sizeof mine_prev);
  recv_all(sock_next, theirs_next, sizeof theirs_next);
  recv_all(sock_prev, theirs_prev, sizeof theirs_prev);
  for (int d = 0; d < kDomains; d++) {
    to_next[d].peer = theirs_next[d];
    to_prev[d].peer = theirs_prev[d];
  }
  if (direct) {
    // The opposite rank's queue pairs, passed two steps along the ring: each rank sends its own to next,
    // then forwards what prev sent; the second thing prev sends is the opposite rank's.
    PeerInfo mine_opp[kDomains], hop1[kDomains], hop2[kDomains];
    for (int d = 0; d < kDomains; d++) mine_opp[d] = to_opp[d].me;
    send_all(sock_next, mine_opp, sizeof mine_opp);
    recv_all(sock_prev, hop1, sizeof hop1);
    send_all(sock_next, hop1, sizeof hop1);
    recv_all(sock_prev, hop2, sizeof hop2);
    for (int d = 0; d < kDomains; d++) to_opp[d].peer = hop2[d];
  }
}

#endif

void Ring::finish_config() {
  Impl& I = *impl_;
  if (I.opt.mode != Options::kRing || !I.opt.server_config) return;
  for (int p = 0; p < kRanks; ++p)
    if (kRanks == 8 ? p != I.rank : p == I.next || p == I.prev)
      startup_timeout(I.socket_for(p), 0);
}

// The main thread's writes and reads once the ring is up:
// barrier, broadcast and allgather. A neighbour that has gone ends them as it ends the proxy's look (peers::lost:
// exit 3 and no core), and a read that waits sees it before that look does; they used to abort ("socket
// read: peer closed"), with a core where cores are written, and a write to die of SIGPIPE.
void Ring::Impl::put(int peer, const void* p, size_t n) {
  const char* c = (const char*)p;
  while (n) {
    ssize_t w = send(socket_for(peer), c, n, MSG_NOSIGNAL);
    if (w < 0 && (errno == EPIPE || errno == ECONNRESET)) lost(peer);
    if (w <= 0) die("socket write: %s", strerror(errno));
    c += w;
    n -= w;
  }
}

void Ring::Impl::get(int peer, void* p, size_t n) {
  char* c = (char*)p;
  while (n) {
    ssize_t r = read(socket_for(peer), c, n);
    if (r == 0 || (r < 0 && errno == ECONNRESET)) lost(peer);
    if (r < 0) die("socket read: %s", strerror(errno));
    c += r;
    n -= r;
  }
}

// Root gather/release on the mesh. On the ring a token makes two laps.
void Ring::barrier() {
  Impl& I = *impl_;
  if (I.opt.mode != Options::kRing) return;
  char t = 0;
  if constexpr (kRanks == 8) {
    peers::mesh_barrier(I.rank, kRanks, [&](int p) { I.put(p, &t, 1); }, [&](int p) { I.get(p, &t, 1); });
    return;
  }
  for (int lap = 0; lap < 2; lap++) {
    if (I.rank == 0) {
      I.put(I.next, &t, 1);
      I.get(I.prev, &t, 1);
    } else {
      I.get(I.prev, &t, 1);
      I.put(I.next, &t, 1);
    }
  }
}

void Ring::allgather_host(const void* mine, void* all, size_t n) {
  Impl& I = *impl_;
  if (I.opt.mode != Options::kRing) {
    for (int k = 0; k < kRanks; k++) memcpy((char*)all + k * n, mine, n);
    return;
  }
  if (n > 65536) die("allgather_host: %zu bytes is too large for the bootstrap sockets", n);
  char* a = (char*)all;
  memcpy(a + I.rank * n, mine, n);
  if constexpr (kRanks == 8) {
    // One sender at a time, so even a full socket buffer cannot form a cycle.
    for (int r = 0; r < kRanks; ++r)
      peers::mesh_broadcast(I.rank, kRanks, r, [&](int p) { I.put(p, a + r * n, n); },
                            [&](int p) { I.get(p, a + r * n, n); });
    return;
  }
  for (int step = 0; step < kRanks - 1; step++) {
    int out = (I.rank - step + kRanks) % kRanks, in = (I.rank - step - 1 + kRanks) % kRanks;
    I.put(I.next, a + out * n, n);
    I.get(I.prev, a + in * n, n);
  }
}

// Only rank zero supplies bytes. It writes each chunk directly to all seven
// mesh peers. On the ring rank 1 can forward a piece while 0
// sends it to 3. Each directed stream consumes exactly n bytes or none,
// so a following collective always starts on its own byte boundary.
bool Ring::try_bcast_host(void* data, size_t n) {
  Impl& I = *impl_;
  if (!I.host_bcast) return false;
  auto* p = static_cast<uint8_t*>(data);
  while (n) {
    const size_t len = std::min<size_t>(n, 256 * 1024);
    if constexpr (kRanks == 8) {
      peers::mesh_broadcast(I.rank, kRanks, 0, [&](int peer) { I.put(peer, p, len); },
                            [&](int peer) { I.get(peer, p, len); });
    } else switch (I.rank) {
      case 0: I.put(I.next, p, len); I.put(I.prev, p, len); break;
      case 1: I.get(I.prev, p, len); I.put(I.next, p, len); break;
      case 2: I.get(I.prev, p, len); break;
      case 3: I.get(I.next, p, len); break;
    }
    p += len;
    n -= len;
  }
  return true;
}

std::string Ring::describe() const { return impl_->describe(); }

std::string Ring::Impl::describe() {
  Impl& I = *this;
  const auto counts = st.snapshot();
  char b[512 + 40 * kFlagsPerParity * kSlots];
  int o = snprintf(b, sizeof b,
                   "rank %d proxy: next_post %lu relay(prev %lu next %lu) done(prev %lu next %lu) posted %lu "
                   "relays %lu/%lu waits %lu retries %lu\n",
                   I.rank, counts.posted + 1, counts.relayed[0] + 1, counts.relayed[1] + 1,
                   done_relay_prev.load(std::memory_order_relaxed), done_relay_next.load(std::memory_order_relaxed),
                   counts.posted, counts.relayed[0], counts.relayed[1], counts.relay_waits, counts.post_retries);
#if DSGB10_RANKS == 8
  std::string names[kFlagsPerParity];
  for (int peer = 0; peer < kRanks; ++peer)
    if (peer != rank)
      for (int d = 0; d < kDomains; ++d)
        names[mesh::wait_index(rank, peer, d)] = "rank" + std::to_string(peer) + "/" + std::to_string(d);
  names[kPost] = "post";
  names[kSent] = "sent";
  auto name = [&](int k) { return names[k].c_str(); };
#else
  static const char* names[] = {"fromPrevA", "fromPrevB", "fromNextA", "fromNextB", "opp0", "opp1", "post", "sent"};
  static_assert(sizeof(names) / sizeof(*names) == kFlagsPerParity);
  auto name = [&](int k) { return names[k]; };
#endif
  for (int p = 0; p < kSlots && o < (int)sizeof b; p++) {
    o += snprintf(b + o, sizeof b - o, "  slot %d:", p);
    for (int k = 0; k < kFlagsPerParity && o < (int)sizeof b; k++)
      o += snprintf(b + o, sizeof b - o, " %s=%lu", name(k), (unsigned long)load_acquire(&I.flag(p, k)->seq));
    if (o < (int)sizeof b) o += snprintf(b + o, sizeof b - o, "\n");
  }
  return b;
}

// ---------------------------------------------------------------- proxy

// The rank at the other end of a link.
int Ring::Impl::peer_of(const Link& l) const {
#if DSGB10_RANKS == 8
  for (int p = 0; p < kRanks; ++p)
    for (const Link& k : links[p])
      if (&k == &l) return p;
  return -1;
#else
  for (int d = 0; d < kDomains; ++d) {
    if (&to_prev[d] == &l) return prev;
    if (&to_opp[d] == &l) return (rank + 2) % kRanks;
  }
  return next;
#endif
}

int Ring::Impl::poll(Link& l) {
  assert(owner == std::this_thread::get_id());
  ibv_wc wc[16];
  int n = ibv_poll_cq(l.cq, 16, wc);
  if (n < 0) die("comm: poll_cq failed");
  for (int i = 0; i < n; i++) {
    // The NIC's retries ran out: the peer's box or the cable is gone, or its NIC stopped answering. No socket
    // closes then, so this is the first a rank hears of it. It is that box's fault and not this process's, so
    // leave as for a closed socket: an abort here writes a core, which holds the sockets open meanwhile.
    if (wc[i].status == IBV_WC_RETRY_EXC_ERR || wc[i].status == IBV_WC_RNR_RETRY_EXC_ERR)
      leave(peer_of(l), true, wc[i].status == IBV_WC_RETRY_EXC_ERR
                                  ? "does not answer on the fabric (transport retry counter exceeded)"
                                  : "does not answer on the fabric (receiver-not-ready retry counter exceeded)");
    if (wc[i].status != IBV_WC_SUCCESS)
      die("comm: rank %d work completion error %s (wr_id %lx)", rank, ibv_wc_status_str(wc[i].status),
          (unsigned long)wc[i].wr_id);
    uint64_t kind = wc[i].wr_id >> 56, seq = wc[i].wr_id & ((1ull << 56) - 1);
    if (kind == kWrDirect) {
      const int p = seq % kSlots;
#if DSGB10_RANKS == 8
      assert(total_pending > 0);
      --total_pending;
#endif
      if (--pending[p] == 0) {
        if (stats_s) sp[seq % 16].sent_ns = now_ns();
        __atomic_store_n(&flag(p, kSent)->seq, seq, __ATOMIC_RELEASE);
      }
    } else {
      const bool prev_side = kind == kWrRelayToPrev;
      auto& progress = prev_side ? relay_prev : relay_next;
      progress.complete(seq);
      (prev_side ? done_relay_prev : done_relay_next).store(progress.done, std::memory_order_relaxed);
    }
  }
  return n;
}

// Mesh peers watch one socket for every remote rank. On the four-rank ring:
// A rank that exits, however it does (SIGKILL too), has its bootstrap sockets closed by its kernel, and
// its two neighbours see that here; nothing else tells them: a collective waits on the dead rank's flags
// for ever, and only a rank that writes to it gets a completion error. The neighbours leave, which closes
// their sockets, so the opposite rank follows: the ring is down well under a second after the death (0.4 s
// measured at the client), not after the step watchdog (which the engine arms only inside a step). Only
// the closing of a socket counts, never time, so a long step, a long load and an idle ring are all the
// same to it; a clean stop closes no socket before every proxy has ended (~Ring's barriers). What to do
// with what the sockets show is peers.h's (tests/peers_model.cpp). It does not help where no socket
// closes: a rank that aborts where cores are written keeps its sockets open until the core is (then the
// step watchdog is what is left), and a box that loses power or a cable sends nothing, which an idle ring
// never notices (no watchdog is armed outside a step).
void Ring::Impl::check_peers() {
  const short ask = (short)((peers::kWatch & peers::kClosed ? POLLRDHUP : 0) | (peers::kWatch & peers::kData ? POLLIN : 0));
  const auto seen = [](short re) {
    return (re & (POLLRDHUP | POLLHUP | POLLERR) ? peers::kClosed : 0u) | (re & POLLIN ? peers::kData : 0u);
  };
#if DSGB10_RANKS == 8
  pollfd pf[kRanks];
  for (int p = 0; p < kRanks; ++p) pf[p] = {sockets[p], ask, 0};  // poll ignores self (-1)
  if (::poll(pf, kRanks, 0) <= 0) return;
  unsigned events[kRanks];
  for (int p = 0; p < kRanks; ++p) events[p] = seen(pf[p].revents);
  const int gone = peers::check_mesh(rank, events);
  if (gone != peers::kNone) leave(gone, true);
#else
  pollfd pf[2] = {{sock_next, ask, 0}, {sock_prev, ask, 0}};
  if (::poll(pf, 2, 0) <= 0) return;
  const peers::Verdict v = peers::check(seen(pf[0].revents), seen(pf[1].revents));
  if (v.gone != peers::kNone) leave(v.gone == peers::kPrev ? prev : next, v.shut);
#endif
}

// The exit for a neighbour's death: status 3 and no core (the fault is in another rank, and writing one
// would hold this rank's sockets open meanwhile). The neighbour named may itself have left for a rank
// beyond it. Propagate first, even if stderr is locked or full.
void Ring::Impl::leave(int gone, bool shut, const char* how) {
  constexpr int grace_us = 200000;
  static std::atomic<bool> leaving{false};
  if (leaving.exchange(true)) {  // shutdown may have woken this thread's read
    usleep(grace_us);
    _exit(3);
  }
  if (shut) {  // the neighbours hear of it now, not after this process is torn down
#if DSGB10_RANKS == 8
    for (int fd : sockets)
      if (fd >= 0) shutdown(fd, SHUT_RDWR);
#else
    shutdown(sock_next, SHUT_RDWR);
    shutdown(sock_prev, SHUT_RDWR);
#endif
  }

  // Even a lone caller must exit if the diagnostic write blocks. Only arm this on fatal exit.
  struct sigaction sa{};
  sa.sa_handler = [](int) { _exit(3); };
  sigemptyset(&sa.sa_mask);
  sigset_t alarm_mask;
  sigemptyset(&alarm_mask);
  sigaddset(&alarm_mask, SIGALRM);
  itimerval timer{};
  timer.it_value.tv_usec = grace_us;
  if (sigaction(SIGALRM, &sa, nullptr) || sigaction(SIGPIPE, &sa, nullptr) ||
      pthread_sigmask(SIG_UNBLOCK, &alarm_mask, nullptr) || setitimer(ITIMER_REAL, &timer, nullptr))
    _exit(3);

  // Use immutable ranks and lock-free counters even on the fatal path.
  char buf[512];
  const int n = std::snprintf(buf, sizeof buf,
                              "rank %d proxy sample: posted %lu retries %lu\n"
                              "comm: rank %d: rank %d %s; leaving the ring\n",
                              rank, st.posted.load(std::memory_order_relaxed),
                              st.post_retries.load(std::memory_order_relaxed), rank, gone, how);
  if (n > 0 && n < (int)sizeof buf) {
    const ssize_t written = write(STDERR_FILENO, buf, n);
    (void)written;
  }
  _exit(3);
}

// Every chain signals the final inline flag, retiring at most four WRs. A QP
// holds at most one direct chain per slot and two relays (4*kSlots + 2*2 WRs).
bool Ring::Impl::post_chain(Link& l, ibv_send_wr* wrs, int n) {
  assert(owner == std::this_thread::get_id());
  for (int i = 0; i + 1 < n; i++) wrs[i].next = &wrs[i + 1];
  wrs[n - 1].next = nullptr;
  assert(wrs[n - 1].send_flags & IBV_SEND_SIGNALED);
  const ibv_send_wr* first = wrs;
  uint64_t retry_start = 0, last_progress = 0, last_check = 0, attempts = 0;
  for (;;) {
    int completions = 0;
    ibv_send_wr* bad = nullptr;
    const uint64_t start = stats_s ? now_ns() : 0;
    int e;
    if (auto* ex = l.ex) {
      ibv_wr_start(ex);
      for (auto* w = wrs; w; w = w->next) {
        const auto& sg = *w->sg_list;
        ex->wr_id = w->wr_id;
        ex->wr_flags = w->send_flags;
        ibv_wr_rdma_write(ex, w->wr.rdma.rkey, w->wr.rdma.remote_addr);
        if (w->send_flags & IBV_SEND_INLINE)
          ibv_wr_set_inline_data(ex, reinterpret_cast<void*>(sg.addr), sg.length);
        else
          ibv_wr_set_sge(ex, sg.lkey, sg.addr, sg.length);
      }
      e = ibv_wr_complete(ex);
      // A failed complete aborts the whole batch. Outside the critical
      // region we can post that same chain via the legacy API on this QP.
      if (e) {
        if (e != ENOMEM) {
          std::fprintf(stderr, "comm: rank %d QP %u ibv_wr_complete: %s (%d), switching to legacy posts\n",
                       rank, l.me.qpn, strerror(e), e);
          l.ex = nullptr;
        } else {
          st.post_retries.fetch_add(1, std::memory_order_relaxed);
        }
        completions = poll(l);
        e = ibv_post_send(l.qp, wrs, &bad);
        st.post_calls.fetch_add(1, std::memory_order_relaxed);
      }
    } else {
      e = ibv_post_send(l.qp, wrs, &bad);
    }
    st.post_calls.fetch_add(1, std::memory_order_relaxed);
    if (stats_s) st.post_ns.fetch_add(now_ns() - start, std::memory_order_relaxed);
    if (!e) return true;
    if (e != ENOMEM || !bad)
      die("comm: rank %d QP %u->%u post_send: %s (%d), bad_wr=%p", rank, l.me.qpn, l.peer.qpn,
          strerror(e), e, (void*)bad);
    st.post_retries.fetch_add(1, std::memory_order_relaxed);
    completions += poll(l);
    const uint64_t t = now_ns();
    if (!attempts++) retry_start = last_progress = t;
    if (bad != wrs || completions) last_progress = t;
    if (t - last_check >= 10'000'000ull) {
      last_check = t;
      check_peers();
      // Service the other CQs too. Their progress cannot reset this QP's deadline.
#if DSGB10_RANKS == 8
      poll_mesh(&l);
#else
      for (int d = 0; d < kDomains; ++d) {
        if (&to_next[d] != &l) poll(to_next[d]);
        if (&to_prev[d] != &l) poll(to_prev[d]);
        if (direct && &to_opp[d] != &l) poll(to_opp[d]);
      }
#endif
    }
    const bool stopping = stop.load(std::memory_order_relaxed);
    if (stopping || t - last_progress >= 5'000'000'000ull || t - retry_start >= 30'000'000'000ull)
      die("comm: rank %d %s QP %u->%u post_send ENOMEM at WR %td/%d (id %lx, next_post %lu): "
          "%lu retries, %.1f ms elapsed, %.1f ms without progress, shutdown=%d; check SQ and fabric health",
          rank, ibv_get_device_name(l.ctx->device), l.me.qpn, l.peer.qpn, bad - first + 1, n,
          (unsigned long)bad->wr_id, next_post, attempts, (t - retry_start) / 1e6, (t - last_progress) / 1e6, stopping);
    wrs = bad;  // resume from the first request that was not taken
  }
}

namespace {
struct Chain {
  ibv_send_wr wr[kChainWr];
  ibv_sge sg[kChainWr];
  Flag flag[2];  // inline sources: copied into the request at post time
  int n = 0;
  void write(const Link& l, const uint8_t* local, uint32_t len, uint64_t remote_off) {
    if (!len) return;
    ibv_send_wr& w = wr[n];
    ibv_sge& s = sg[n];
    w = ibv_send_wr{};
    s.addr = (uint64_t)local;
    s.length = len;
    s.lkey = l.mr->lkey;
    w.opcode = IBV_WR_RDMA_WRITE;
    w.sg_list = &s;
    w.num_sge = 1;
    w.send_flags = len <= l.max_inline ? IBV_SEND_INLINE : 0;
    w.wr.rdma.remote_addr = l.peer.base + remote_off;
    w.wr.rdma.rkey = l.peer.rkey;
    n++;
  }
  void set_flag(const Link& l, int slot, uint64_t seq, uint32_t nbytes, uint32_t op, uint64_t remote_off) {
    flag[slot].seq = seq;
    flag[slot].nbytes = nbytes;
    flag[slot].op = op;
    ibv_send_wr& w = wr[n];
    ibv_sge& s = sg[n];
    w = ibv_send_wr{};
    s.addr = (uint64_t)&flag[slot];
    s.length = 16;
    s.lkey = 0;
    w.opcode = IBV_WR_RDMA_WRITE;
    w.sg_list = &s;
    w.num_sge = 1;
    w.send_flags = IBV_SEND_INLINE;
    w.wr.rdma.remote_addr = l.peer.base + remote_off;
    w.wr.rdma.rkey = l.peer.rkey;
    n++;
  }
  // Two flags that are neighbours in the region (remote_off is the first), in one inline write of the first
  // flag's line and the second's {seq, nbytes, op}.
  void set_flag_pair(const Link& l, uint64_t seq, uint32_t nbytes, uint32_t op, uint64_t remote_off) {
    for (int k = 0; k < 2; k++) {
      memset(&flag[k], 0, sizeof(Flag));
      flag[k].seq = seq;
      flag[k].nbytes = nbytes;
      flag[k].op = op;
    }
    ibv_send_wr& w = wr[n];
    ibv_sge& s = sg[n];
    w = ibv_send_wr{};
    s.addr = (uint64_t)&flag[0];
    s.length = sizeof(Flag) + 16;
    s.lkey = 0;
    w.opcode = IBV_WR_RDMA_WRITE;
    w.sg_list = &s;
    w.num_sge = 1;
    w.send_flags = IBV_SEND_INLINE;
    w.wr.rdma.remote_addr = l.peer.base + remote_off;
    w.wr.rdma.rkey = l.peer.rkey;
    n++;
  }
};
}  // namespace

#if DSGB10_RANKS == 8
void Ring::Impl::post_direct(uint64_t seq, uint32_t n, uint32_t op) {
  const int slot = seq % kSlots;
  if (n > L.cap || op > kOpReduceScatter || (op == kOpReduceScatter && n % kRanks))
    die("comm: invalid mesh post %lu: op %u, bytes %u, cap %zu", seq, op, n, L.cap);
  // A retry may poll any CQ, so account for every signalled tail before
  // issuing the first write. Even an empty segment sends its own flag.
  assert(!pending[slot]);
  const auto plan = mesh::plan(op, n, single_rail, single_rail_max);
  pending[slot] = plan.tails();
  total_pending += plan.tails();
  const size_t src = L.src(slot, rank);
  for (int step = 1; step < kRanks; ++step) {
    const int peer = (rank + step) % kRanks;
    for (int i = 0; i < plan.chains_per_peer(); ++i) {
      Link& l = links[peer][plan.rail(rank, peer, seq, i)];
      const auto seg = plan.payload(peer, i);
      Chain c;
      c.write(l, base + src + seg.off, seg.len, src + seg.off);
      const auto arrival = L.flag(slot, mesh::wait_index(peer, rank, i));
      if (plan.paired) c.set_flag_pair(l, seq, n, op, arrival);
      else c.set_flag(l, 0, seq, n, op, arrival);
      signal_send(c.wr[c.n - 1], seq);
      post_chain(l, c.wr, c.n);
    }
  }
  st.posted.fetch_add(1, std::memory_order_relaxed);
}
#else
// This rank's contribution to collective seq goes to both neighbours (direct_segs). Each neighbour
// relays part A onward to the opposite rank, so A is sent first, with its own flag. Large
// contributions send A on domain 0 and B on domain 1 at the same time; consumers wait for both.
void Ring::Impl::post_direct(uint64_t seq, uint32_t n, uint32_t op) {
  const int p = seq % kSlots;
  const uint8_t* mine = base + L.send[p];
  const bool split = n >= opt.split_domains_from;
  // Count before posting anything: even a partial post can poll CQs on retry.
  // One chain per destination and domain, including flag-only chains.
  assert(!pending[p]);
  pending[p] = (direct ? 3 : 2) * (split ? 2 : 1);
  struct Side {
    Link* l[2];
    size_t buf, fa, fb;
    bool to_next;
  };
  Side sides[2] = {
      {{&to_next[0], &to_next[split ? 1 : 0]}, L.from_prev[p], L.flag(p, kFromPrevA), L.flag(p, kFromPrevB), true},
      {{&to_prev[0], &to_prev[split ? 1 : 0]}, L.from_next[p], L.flag(p, kFromNextA), L.flag(p, kFromNextB), false},
  };
  for (Side& sd : sides) {
    Seg a, b;
    direct_segs(op, rank, sd.to_next, n, opt.rs_slow_pct, a, b);
    // Direct mode: nobody relays. An all-exchange still sends each neighbour all of it (A and B); a
    // reduce-scatter sends a neighbour only its own quarter (B), with A's flag for the waiters.
    if (direct && op == kOpReduceScatter) a.len = 0;
    static_assert(kFromPrevB == kFromPrevA + 1 && kFromNextB == kFromNextA + 1, "the A and B flags must be neighbours");
    if (direct && merge && !split) {
      // nobody relays, so A need not go first: the neighbour's bytes in one write, both flags in one
      Chain c;
      if (op == kOpReduceScatter) c.write(*sd.l[0], mine + b.off, b.len, sd.buf + b.off);
      else c.write(*sd.l[0], mine, n, sd.buf);
      c.set_flag_pair(*sd.l[0], seq, n, op, sd.fa);
      signal_send(c.wr[c.n - 1], seq);
      post_chain(*sd.l[0], c.wr, c.n);
    } else if (!split) {
      Chain c;
      c.write(*sd.l[0], mine + a.off, a.len, sd.buf + a.off);
      c.set_flag(*sd.l[0], 0, seq, n, op, sd.fa);
      c.write(*sd.l[0], mine + b.off, b.len, sd.buf + b.off);
      c.set_flag(*sd.l[0], 1, seq, n, op, sd.fb);
      signal_send(c.wr[c.n - 1], seq);
      post_chain(*sd.l[0], c.wr, c.n);
    } else {
      Chain ca, cb;
      if (direct && op == kOpReduceScatter && rs_bal) {
        // nobody relays, so A is empty and today's B (the neighbour's whole quarter) loads domain 1 with 2.5 quarters
        // against domain 0's 0.5. Spread it: in halves (1), or next's on domain 0 and prev's on domain 1 (2). The
        // bytes land where they did; flag A follows what domain 0 carries, flag B what domain 1 carries.
        const uint32_t h = rs_bal == 1 ? split_at(b.len) : sd.to_next ? b.len : 0;
        ca.write(*sd.l[0], mine + b.off, h, sd.buf + b.off);
        ca.set_flag(*sd.l[0], 0, seq, n, op, sd.fa);
        cb.write(*sd.l[1], mine + b.off + h, b.len - h, sd.buf + b.off + h);
        cb.set_flag(*sd.l[1], 0, seq, n, op, sd.fb);
      } else {
        ca.write(*sd.l[0], mine + a.off, a.len, sd.buf + a.off);
        ca.set_flag(*sd.l[0], 0, seq, n, op, sd.fa);
        cb.write(*sd.l[1], mine + b.off, b.len, sd.buf + b.off);
        cb.set_flag(*sd.l[1], 0, seq, n, op, sd.fb);
      }
      signal_send(ca.wr[ca.n - 1], seq);
      signal_send(cb.wr[cb.n - 1], seq);
      post_chain(*sd.l[0], ca.wr, ca.n);
      post_chain(*sd.l[1], cb.wr, cb.n);
    }
  }
  if (direct) post_opp(seq, n, op);
  st.posted.fetch_add(1, std::memory_order_relaxed);
}

// Direct mode: this rank's contribution (reduce-scatter: the opposite rank's quarter) straight into the
// opposite rank's opp buffer, at the offsets the relays would have used, then the two flags the relays
// would have set. Small ones go as one write on opt.relay_domain, so the two NIC functions share the
// three peers; large ones as two halves on the two domains, like the neighbours' parts.
void Ring::Impl::post_opp(uint64_t seq, uint32_t n, uint32_t op) {
  const int p = seq % kSlots;
  const uint8_t* mine = base + L.send[p];
  uint32_t off = 0, len = n;
  if (op == kOpReduceScatter) {
    len = n / 4;
    off = (rank + 2) % kRanks * len;
  }
  static_assert(kOpp1 == kOpp0 + 1, "the opp flags must be neighbours");
  if (n < opt.split_domains_from) {
    Link& l = to_opp[opt.relay_domain];
    Chain c;
    c.write(l, mine + off, len, L.opp[p] + off);
    c.set_flag_pair(l, seq, n, op, L.flag(p, kOpp0));
    signal_send(c.wr[c.n - 1], seq);
    post_chain(l, c.wr, c.n);
  } else {
    const uint32_t h = split_at(len);
    Chain c0, c1;
    c0.write(to_opp[0], mine + off, h, L.opp[p] + off);
    c0.set_flag(to_opp[0], 0, seq, n, op, L.flag(p, kOpp0));
    c1.write(to_opp[1], mine + off + h, len - h, L.opp[p] + off + h);
    c1.set_flag(to_opp[1], 0, seq, n, op, L.flag(p, kOpp1));
    signal_send(c0.wr[c0.n - 1], seq);
    signal_send(c1.wr[c1.n - 1], seq);
    post_chain(to_opp[0], c0.wr, c0.n);
    post_chain(to_opp[1], c1.wr, c1.n);
  }
}

// Forward a neighbour's part A to the other neighbour, for whom it comes from the opposite rank:
// what next sent goes to prev as its opp flag 0, what prev sent goes to next as its opp flag 1.
// All-exchange relays travel on opt.relay_domain; reduce-scatter relays on the other domain, which
// then carries part A plus the relay while B has the first one to itself.
void Ring::Impl::post_relay(bool to_prev_side, uint64_t seq, uint32_t n, uint32_t op) {
  const int p = seq % kSlots;
  const Seg r = relay_seg(op, rank, to_prev_side, n, opt.rs_slow_pct);
  const int d = op == kOpReduceScatter ? 1 - opt.relay_domain : opt.relay_domain;
  Chain c;
  if (to_prev_side) {
    Link& l = to_prev[d];
    c.write(l, base + L.from_next[p] + r.off, r.len, L.opp[p] + r.off);
    c.set_flag(l, 0, seq, n, op, L.flag(p, kOpp0));
    c.wr[c.n - 1].send_flags |= IBV_SEND_SIGNALED;
    c.wr[c.n - 1].wr_id = wr_id(kWrRelayToPrev, seq);
    post_chain(l, c.wr, c.n);
    st.relayed[0].fetch_add(1, std::memory_order_relaxed);
  } else {
    Link& l = to_next[d];
    c.write(l, base + L.from_prev[p] + r.off, r.len, L.opp[p] + r.off);
    c.set_flag(l, 0, seq, n, op, L.flag(p, kOpp1));
    c.wr[c.n - 1].send_flags |= IBV_SEND_SIGNALED;
    c.wr[c.n - 1].wr_id = wr_id(kWrRelayToNext, seq);
    post_chain(l, c.wr, c.n);
    st.relayed[1].fetch_add(1, std::memory_order_relaxed);
  }
}

#endif

// Statistics (Options::stats_s), direct mode. Per collective, on this box's clock: `sent` = own doorbell seen -> the
// last of this rank's writes acknowledged (its data is in every peer's memory: time on the wire, with the peers'
// traffic on the same ports); `all` = own doorbell -> the last of the arrival flags (what a kernel that posts and
// then waits sees; 0 and counted as `laggard` when everything was here before this rank posted); `lag` = all - sent
// when positive (the peers posted later than this rank, or their path was slower); `early` = how long before this
// rank's own post the last flag arrived, for the laggard ones; `gap` = the previous collective's last arrival -> this
// doorbell (the GPU side: reduce, compute, copy in; `piped` counts posts made before the previous one had arrived).
void Ring::Impl::stat_step() {
  {
    StatPend& A = sp[stat_arrival % 16];
    const int p = stat_arrival % kSlots;
    for (int k = 0; k < kNumWait; k++)
      if (!(A.got >> k & 1) && load_acquire(&flag(p, k)->seq) == stat_arrival) {
        A.got |= 1 << k;
        A.last_arr = now_ns();
        if (!A.first_arr) A.first_arr = A.last_arr;
      }
    if (A.got == (1 << kNumWait) - 1) {
      A.got |= 1 << kNumWait;  // complete
      stat_arrival++;
    }
  }
  while (stat_fin < next_post && stat_fin < stat_arrival && sp[stat_fin % 16].sent_ns) {
    StatPend& P = sp[stat_fin % 16];
    int b = 0;
    while (b < 32 && (1u << b) < P.nbytes) b++;
    StatBucket& B = sb[P.op == kOpReduceScatter][b];
    B.n++, B.bytes += P.nbytes;
    B.sent_ns += P.sent_ns - P.post_ns;
    if (P.last_arr > P.post_ns) {
      B.all_ns += P.last_arr - P.post_ns;
      if (P.last_arr > P.sent_ns) B.lag_ns += P.last_arr - P.sent_ns;
    } else {
      B.laggard++, B.early_ns += P.post_ns - P.last_arr;
    }
    if (stat_prev_last) {
      if (P.post_ns >= stat_prev_last) {
        const uint64_t g = P.post_ns - stat_prev_last;
        if (g < 50000000ull) B.gap_ns += g;  // not the idle time
        B.gh[g < 25000 ? 0 : g < 100000 ? 1 : g < 1000000 ? 2 : 3]++;
        if (g < 1000000) B.gs_ns += g;
      } else {
        B.piped++;
      }
    }
    stat_prev_last = P.last_arr;
    P.got = 0, P.first_arr = P.last_arr = 0;
    stat_fin++, stat_n++;
  }
  if (!(++stat_last_print & 0xfff)) {
    static uint64_t next_ns = 0;
    const uint64_t t = now_ns();
    if (!next_ns) next_ns = t + (uint64_t)stats_s * 1000000000ull;
    if (t >= next_ns) {
      next_ns = t + (uint64_t)stats_s * 1000000000ull;
      if (stat_n != stat_printed_n) stat_print();
      stat_printed_n = stat_n;
    }
  }
}

void Ring::Impl::stat_print() {
  timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  for (int o = 0; o < 2; o++)
    for (int b = 0; b <= 32; b++) {
      const StatBucket& B = sb[o][b];
      if (!B.n) continue;
      std::fprintf(stderr,
                   "comm-stats t=%ld rank=%d op=%s le=%u n=%lu bytes=%lu all_us=%.0f sent_us=%.0f lag_us=%.0f gap_us=%.0f "
                   "early_us=%.0f piped=%lu laggard=%lu g25=%lu g100=%lu g1000=%lu gmore=%lu gshort_us=%.0f\n",
                   (long)ts.tv_sec, rank, o ? "rs" : "ax", b >= 32 ? 0xffffffffu : 1u << b, (unsigned long)B.n,
                   (unsigned long)B.bytes, B.all_ns / 1e3, B.sent_ns / 1e3, B.lag_ns / 1e3, B.gap_ns / 1e3, B.early_ns / 1e3,
                   (unsigned long)B.piped, (unsigned long)B.laggard, (unsigned long)B.gh[0], (unsigned long)B.gh[1],
                   (unsigned long)B.gh[2], (unsigned long)B.gh[3], B.gs_ns / 1e3);
    }
}

// Diagnostics: answer each GPU post by setting the wait flags locally.
void Ring::Impl::loopback_loop() {
  while (!stop.load(std::memory_order_relaxed)) {
    Flag* f = flag(next_post % kSlots, kPost);
    if (load_acquire(&f->seq) == next_post) {
      const int p = next_post % kSlots;
      for (int k = 0; k < kNumWait; ++k)
        __atomic_store_n(&flag(p, k)->seq, next_post, __ATOMIC_RELEASE);
      st.posted.fetch_add(1, std::memory_order_relaxed);
      next_post++;
    }
  }
}

// One thread, busy-polling: the GPU's doorbell, the two neighbours' "part A arrived" flags, and the
// completion queues. A relay of collective s may only be posted once the relay of s - 1 in the
// other direction has completed. The neighbour that next overwrites the buffer relay s - 1 read
// from (with s - 1 + kSlots) must first pass wait_all(s), which needs relay s: by then the NIC
// is done with that buffer. The thread spins while there is traffic; after opt.idle_backoff_ms
// without any, it polls every opt.idle_poll_us (checked every 1024 rounds, off the hot path).
void Ring::Impl::proxy_loop() {
  owner = std::this_thread::get_id();
  const uint64_t backoff_ns = (uint64_t)opt.idle_backoff_ms * 1000000ull;
  uint64_t last_work = now_ns(), last_peers = last_work;
  unsigned rounds = 0;
  bool worked = false;
  // DSGB10_PROXY_YIELD_US=N > 0 (low-power waits, server/main.cpp): N microseconds after the last round that found
  // work, every empty round ends in sched_yield(), a short WFET wait (DSGB10_YIELD_WFE_NS); within N us of work the
  // proxy still spins, so a burst of collectives sees no added latency. Unset or 0: the busy poll.
  const char* yv = getenv("DSGB10_PROXY_YIELD_US");
  const uint64_t yield_ns = yv ? (uint64_t)std::max(0, atoi(yv)) * 1000ull : 0;
  uint64_t last_did = now_ns();
  while (peers::proxy_runs(stop.load(std::memory_order_relaxed))) {
    const bool worked_before = worked;
    worked = false;  // this round's own work (low-power waits), folded back below
    {
      Flag* f = flag(next_post % kSlots, kPost);
      if (load_acquire(&f->seq) == next_post) {
        io_fence();
        if (next_post < tr.size()) tr[next_post].post = now_ns();
        if (stats_s) {
          StatPend& P = sp[next_post % 16];
          P.post_ns = now_ns(), P.sent_ns = 0;
          P.nbytes = load_relaxed(&f->nbytes), P.op = load_relaxed(&f->op);
        }
        post_direct(next_post, load_relaxed(&f->nbytes), load_relaxed(&f->op));
        next_post++;
        worked = true;
      }
    }
#if DSGB10_RANKS == 8
    static const bool poll_gate =
        !std::getenv("DSGB10_TP8_POLL_GATE") || std::atoi(std::getenv("DSGB10_TP8_POLL_GATE")) != 0;
    if (!poll_gate || total_pending > 0) worked |= poll_mesh();
#else
    if (!direct) {
      Flag* f = flag(next_relay_prev % kSlots, kFromNextA);
      if (load_acquire(&f->seq) == next_relay_prev) {
        if (done_relay_next.load(std::memory_order_relaxed) + 1 >= next_relay_prev) {
          io_fence();
          post_relay(true, next_relay_prev, load_relaxed(&f->nbytes), load_relaxed(&f->op));
          if (next_relay_prev < tr.size()) tr[next_relay_prev].relay[0] = now_ns();
          next_relay_prev++;
          worked = true;
        } else if (held_prev != next_relay_prev) {
          held_prev = next_relay_prev;
          st.relay_waits.fetch_add(1, std::memory_order_relaxed);
        }
      }
    }
    if (!direct) {
      Flag* f = flag(next_relay_next % kSlots, kFromPrevA);
      if (load_acquire(&f->seq) == next_relay_next) {
        if (done_relay_prev.load(std::memory_order_relaxed) + 1 >= next_relay_next) {
          io_fence();
          post_relay(false, next_relay_next, load_relaxed(&f->nbytes), load_relaxed(&f->op));
          if (next_relay_next < tr.size()) tr[next_relay_next].relay[1] = now_ns();
          next_relay_next++;
          worked = true;
        } else if (held_next != next_relay_next) {
          held_next = next_relay_next;
          st.relay_waits.fetch_add(1, std::memory_order_relaxed);
        }
      }
    }
    for (int d = 0; d < kDomains; d++) {
      if (poll(to_next[d])) worked = true;
      if (poll(to_prev[d])) worked = true;
      if (direct && poll(to_opp[d])) worked = true;
    }
#endif
    const bool did = worked;
    worked = worked || worked_before;
    if (yield_ns) {
      if (did) last_did = now_ns();
      else if (now_ns() - last_did > yield_ns) sched_yield();
    }
    if (++rounds >= 1024) {
      rounds = 0;
      const uint64_t t = now_ns();
      if (t - last_peers > 10 * 1000000ull) {  // one system call every 10 ms, off the hot path
        last_peers = t;
        check_peers();
      }
      if (backoff_ns && worked) {
        last_work = t;
        worked = false;
      } else if (backoff_ns && t - last_work > backoff_ns) {
        static const bool deep_idle = !getenv("DSGB10_PROXY_DEEP_IDLE") || atoi(getenv("DSGB10_PROXY_DEEP_IDLE")) != 0;
        const uint64_t idle_ns = t - last_work;
        const unsigned sleep_us = (deep_idle && idle_ns > 5 * backoff_ns)
                                      ? std::min<unsigned>(opt.idle_poll_us * 10u, 5000u)
                                      : opt.idle_poll_us;
        usleep(sleep_us);
        rounds = 1023;  // backed off: check after every round
      }
    }
    if (stats_s) stat_step();
    if (next_arrival < tr.size()) {
      const int p = next_arrival % kSlots;
      int got = 0;
      for (int k = 0; k < kNumWait; k++) {
        uint64_t& t = tr[next_arrival].arrive[k];
        if (!t && load_acquire(&flag(p, k)->seq) == next_arrival) t = now_ns();
        got += t != 0;
      }
      if (got == kNumWait) next_arrival++;
    }
  }
  if (stats_s && stat_n != stat_printed_n) stat_print();
}

}  // namespace comm
