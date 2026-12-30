// Host side of the four-rank ring (docs/ring.md) and the eight-rank switched mesh.
// On the ring, neighbours relay halves to the opposite rank unless direct mode is enabled.
// On the mesh, each peer is one hop away on both rails. All-exchange delivers all contributions,
// reduce-scatter only the destination's slice. Consumers always fold in ascending source order.
//
// Buffers live in one host region (cuMemCreate on the host NUMA node: CPU- and GPU-mapped at the
// same address, registered with every RDMA device).
// All ranks execute the same sequence (P = kDmrDepth). Before writing s a rank has waited for all arrivals
// through s - P. Before posting s it has also finished reading through s - P. Thus every peer
// posted s - P and finished reading through s - 2P. Plain and bulk collectives meet these
// bounds too (bulk can pre-copy s after wait_all(s - 2)). See docs/ring.md for NIC lifetimes.
// A CPU proxy thread turns GPU doorbells into RDMA writes and relays neighbours' data.
// GPUs only touch memory, so a whole step, collectives included, can be one CUDA graph.
#pragma once
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "comm/ring_config.h"

namespace comm {

// One cache line per flag. Writers set nbytes and op, then seq; waiters compare seq for equality.
struct alignas(64) Flag {
  uint64_t seq;
  uint32_t nbytes;
  uint32_t op;  // Op
  uint32_t pad[12];
};

// What a post sends. kOpAllExchange: the whole contribution to every rank. kOpReduceScatter: the
// contribution has kRanks equal slices. Rank k receives slice k of every other
// rank's contribution, at the same offset as in the sender's buffer.
enum Op : uint32_t { kOpAllExchange = 0, kOpReduceScatter = 1 };

#if DSGB10_RANKS == 4
// The flags a rank waits on before reading a collective's contributions: both halves of each
// neighbour's direct write (they may travel on different PCI domains) and the two relayed halves.
enum WaitFlag { kWaitPrevA, kWaitPrevB, kWaitNextA, kWaitNextB, kWaitOpp0, kWaitOpp1, kNumWait };
#else
constexpr int kNumWait = (kRanks - 1) * kDomains;
#endif

// Buffer sets: collective s uses set s % kSlots.
constexpr int kDmrDepth = 3;
constexpr int kSlots = 6;
static_assert(kDmrDepth >= 2 && kSlots >= 2 * kDmrDepth);
constexpr int kSendLag = kSlots - kDmrDepth;  // wait_all(s) also retires local sends of s - kSendLag

// Both 12-byte hellos reserve bits 2..7 of the flags byte for the server's
// startup protocol. Zero denotes legacy peers and transport-only tools.
// + 32: this fork's RankConfig and Cmd differ from upstream's, so a mixed set of ranks fails at the hello.
constexpr uint8_t kServerProtocol = (kRanks == 8 ? 8 : 7) + 32;
static_assert(kServerProtocol > 0 && kServerProtocol < 64);
constexpr uint8_t hello_flags(bool bit0, bool bit1, bool server) {
  return uint8_t(bit0) | (bit1 ? 2 : 0) | (server ? kServerProtocol << 2 : 0);
}

#if DSGB10_RANKS == 8
namespace mesh {
// Same 12-byte prefix as the ring. On GB10 (little-endian) the high
// byte of the old slot field now carries the rank count.
// Bit 0 retains the broadcast setting. Bit 1 negotiates the paired-flag
// single-rail protocol (configurable byte threshold, default 1 KiB), so a
// split-only peer rejects it at bootstrap.
constexpr uint8_t features(bool broadcast, bool single_rail, bool server = false) {
  return hello_flags(broadcast, single_rail, server);
}
struct Hello {
  uint32_t rank, cap;
  uint8_t direct, features, slots = kSlots, ranks = kRanks;

  bool agrees(const Hello& peer) const {
    return cap == peer.cap && direct == peer.direct && features == peer.features &&
           slots == peer.slots && ranks == peer.ranks;
  }
};
static_assert(sizeof(Hello) == 12);

// Wait flags are ordered by sender, skipping the receiver, then by rail.
constexpr int wait_index(int receiver, int sender, int rail) {
  return (sender - (sender > receiver)) * kDomains + rail;
}

struct Segment {
  uint32_t off, len;
};
constexpr Segment segment(uint32_t op, uint32_t bytes, int peer, int rail) {
  const uint32_t len = op == kOpReduceScatter ? bytes / kRanks : bytes;
  const uint32_t off = op == kOpReduceScatter ? peer * len : 0;
  const uint32_t half = len / 2;
  return rail == 0 ? Segment{off, half} : Segment{off + half, len - half};
}

// A chain always finishes on the payload QP. In paired mode that tail
// publishes both adjacent flags and accounts for exactly one local CQE.
struct PostPlan {
  uint32_t op, bytes;
  bool paired;
  constexpr int chains_per_peer() const { return paired ? 1 : kDomains; }
  constexpr int tails() const { return (kRanks - 1) * chains_per_peer(); }
  constexpr int rail(int sender, int peer, uint64_t seq, int chain) const {
    return paired ? int((sender + peer + seq) & 1) : chain;
  }
  constexpr Segment payload(int peer, int chain) const {
    if (!paired) return segment(op, bytes, peer, chain);
    const uint32_t len = op == kOpReduceScatter ? bytes / kRanks : bytes;
    return {op == kOpReduceScatter ? peer * len : 0, len};
  }
};
constexpr PostPlan plan(uint32_t op, uint32_t bytes, bool single_rail, uint32_t single_rail_max = 1024) {
  const uint32_t len = op == kOpReduceScatter ? bytes / kRanks : bytes;
  return {op, bytes, single_rail && len <= single_rail_max};
}
}  // namespace mesh
#endif

// A relay of n + 2 needs the reverse relay of n + 1, which needs completion of n.
// Hence at most two per direction can be outstanding. Adjacent relays on different
// PCI domains can complete out of order. Only advance over a contiguous prefix.
struct RelayProgress {
  uint64_t done = 0;
  bool second = false;
  void complete(uint64_t s) {
    if (s == done + 1) {
      done += 1 + second;
      second = false;
    } else {
      assert(s == done + 2 && !second);
      second = true;
    }
  }
};

// What a kernel needs to take part in collectives. Plain data, passed by value.
struct DevChannel {
  int rank;
  uint32_t cap;                        // max bytes of one rank's contribution
  uint8_t* src[kSlots][kRanks];        // [slot][rank]: that rank's contribution (own: send buffer)
  Flag* wait[kSlots][kNumWait];        // [slot][arrival]: all equal seq ⇒ src[slot][*] complete
  Flag* post[kSlots];                  // [slot]: GPU → proxy doorbell
  Flag* sent[kSlots];                  // [slot]: all local send chains completed (null in loopback)
  unsigned long long* seq;             // device memory: sequence number of the last finished collective
  unsigned long long* ready;           // device memory: last collective whose arrival block 0 has seen
  unsigned int* arrive;                // device memory: grid arrival counter for post_grid
  unsigned int* depart;                // device memory: grid departure counter for finish_grid
};

static_assert(sizeof(DevChannel) <= 2048, "leave room for other kernel arguments");

struct Options {
  std::string fleet;                   // the fleet file (ring_config.h); "": fleet.conf beside the executable
  int rank = -1;                       // -1: from the hostname (the fleet's RANK<r>_HOSTNAME)
  size_t cap = 1 << 20;                // max bytes of one rank's contribution (region: kRanks * kSlots * cap)
  int port = 18620;                    // TCP bootstrap port on the ring-link addresses
  int bootstrap_timeout_s = 600;       // give up if a neighbour has not connected by then
  // Pin the proxy thread. X925 cores 5-8 are for comm proxies (9: Engram worker, 15: the engine's
  // main thread); a sleeping core takes up to 433 us to wake, so the proxy spins. -1: no pin.
  int proxy_cpu = 5;
  // After this long without traffic the proxy polls every idle_poll_us instead of spinning, so an
  // idle engine does not burn a core; the first collective after that pays ~0.5 ms. 0: always spin.
  int idle_backoff_ms = 1000;
  int idle_poll_us = 50;
  bool verbose = false;
  // Single-box diagnostics, no network: kLoopProxy - the proxy answers each post by setting the
  // local wait flags itself (GPU → proxy → GPU); kLoopNone - no proxy at all (kernels fake arrival).
  enum Mode { kRing, kLoopProxy, kLoopNone } mode = kRing;
  int trace = 0;  // record proxy-side timestamps for the first `trace` collectives (diagnostics)
  // Contributions of at least this many bytes send their two halves on the two PCI domains at once
  // (each NIC function DMA-reads its half in parallel); smaller ones use domain 0 only.
  uint32_t split_domains_from = 4096;
  int relay_domain = 1;  // the PCI domain all-exchange relays travel on (reduce-scatter: the other)
  // Reduce-scatter: percent of the opposite rank's quarter that takes the path across the slow link
  // (kSlowLink); the rest goes the other way round. 50 splits it evenly. 25 would load L0 with 1.5
  // instead of 2 quarters per direction, as much as the busier PCI domain of a 200G link, but measured
  // slower (14.4 against 18.4 GB/s at 64 MiB): relays are store-and-forward, so a post's time follows
  // its larger relayed part over two hops, not the links' loads.
  int rs_slow_pct = 50;
  // TP=8 always uses both rails directly, including for small posts. An explicit
  // direct=0 is invalid. split_domains_from, relay_domain, rs_slow_pct and rs_bal
  // apply only to TP=4, as do the direct-mode tuning options described below.
  // Direct mode, for fleets where every rank reaches every other in one hop (a switch): each rank also
  // connects to the opposite rank and writes its contribution there itself, so no proxy relays anything
  // and the opposite rank's data takes one hop instead of two. The buffers, the six flags, the device
  // side and the order of every sum are unchanged, so results are the same bits. Every rank must agree
  // (checked at the bootstrap). -1: from the environment (DSGB10_RING_DIRECT=1), off if unset.
  // 2: also send a small contribution (below split_domains_from) to each neighbour as one write and one write of
  // both flags, instead of two halves with a flag each (the halves existed so a relay could start early).
  int direct = -1;
  // Direct mode, reduce-scatter posts of split_domains_from bytes or more: how a neighbour's quarter is spread over
  // the two PCI domains. 0 (today): the whole quarter on domain 1, so domain 0 carries 0.5 and domain 1 2.5 quarters
  // of a post. 1: each neighbour's quarter in two halves, one per domain (1.5 quarters each). 2: next's quarter on
  // domain 0, prev's on domain 1 (1.5 each, whole messages). Only the queue pair a byte travels on changes: the
  // buffers, the flags and every sum are the same. -1: from the environment (DSGB10_RING_RSBAL), 0 if unset.
  int rs_bal = -1;
  // Proxy-side statistics per (op, size class), printed to stderr every stats_s seconds while there is traffic
  // (diagnostics: every data chain is then signalled). -1: from the environment (DSGB10_COMM_STATS), 0 = off.
  int stats_s = -1;
  bool server_config = false;  // version the hello and keep socket timeouts until finish_config()
};

// Proxy-side timeline of one collective, CLOCK_MONOTONIC_RAW ns on this box (0: not seen).
struct TraceRec {
  uint64_t post;          // GPU doorbell seen
  uint64_t relay[2];      // relay posted: [0] to prev, [1] to next
  uint64_t arrive[kNumWait];  // wait flags seen by the CPU, WaitFlag order
};

struct ProxyStats {
  uint64_t posted;        // collectives sent for the local GPU
  uint64_t relayed[2];    // [0] next's data to prev, [1] prev's data to next
  uint64_t relay_waits;   // relays held back until the other direction's previous relay completed
  uint64_t post_retries;  // send-queue full
  uint64_t post_calls;    // ibv_post_send calls
  uint64_t post_ns;       // time spent in them
};

class Ring {
 public:
  explicit Ring(const Options& o);
  ~Ring();
  Ring(const Ring&) = delete;
  Ring& operator=(const Ring&) = delete;

  int rank() const;
  const DevChannel& dev() const;
  ProxyStats stats() const;
  const TraceRec* trace() const;       // Options::trace records, indexed by seq (valid once idle)
  std::string describe() const;        // proxy and flag state, for diagnosing a hang

  // Host-side helpers over the bootstrap sockets (setup and tests only, ~100 µs).
  void finish_config();  // remove startup timeouts before normal service
  void barrier();
  bool try_bcast_host(void* data, size_t n);  // rank 0 -> all, false for legacy allgather or loopback
  void allgather_host(const void* mine, void* all, size_t n);  // all = kRanks × n bytes, rank order

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

int rank_from_hostname(const std::string& fleet_file = "");  // -1 if this box is not in the fleet

}  // namespace comm
