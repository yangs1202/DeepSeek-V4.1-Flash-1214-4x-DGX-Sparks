// The Engram row store: one worker thread per store owns an io_uring, a hot-row cache and the
// bookkeeping of reads in flight. The control thread hands it Requests through a ring; the worker
// resolves each owned cell from the cache, by joining a read already in flight, or by a new
// O_DIRECT read of the smallest 512-byte-aligned window around the record.
#include <fcntl.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "common/check.h"
#include "engram/cache.h"
#include "engram/engram.h"
#include "engram/uring.h"
#include "weights/safetensors.h"

namespace engram {

namespace {

constexpr uint32_t kNone = kNoSlot;
constexpr unsigned kWin = 1024;  // the largest aligned window around a record of <= 264 bytes
constexpr uint64_t kShardMagic = 0x31344E4531565344ull;
constexpr uint64_t kDiscard = uint64_t(1) << 63;  // user_data of reads whose data is not wanted:
constexpr uint64_t kKeepAlive = kDiscard | 1;       //   keeping the SSD awake
constexpr uint64_t kPad = kDiscard | 2;             //   rounding a batch up to read_batch
constexpr uint64_t kCancel = kDiscard | 3;          //   cancelling a speculative read
constexpr uint64_t kDrainNs = 5'000'000'000ull;
constexpr uint64_t kHintNs = 30'000'000'000ull;

inline uint64_t key_of(int layer, uint32_t row) { return (uint64_t(layer) << 32) | row; }
inline uint64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// The hot-row cache: a CLOCK index over slots of kRowBytes.
struct RowCache {
  ClockIndex idx;
  uint8_t* data = nullptr;

  void init(size_t bytes, bool prefault = false) {
    const size_t slots = bytes / kRowBytes;
    if (!slots) return;
    data = static_cast<uint8_t*>(big_alloc(slots * kRowBytes));
    idx.init(slots);
    if (prefault) {
      const auto t0 = std::chrono::steady_clock::now();
      prefault_pages(data, slots * kRowBytes);
      const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      printf("engram: row cache %zu MiB committed at start in %.2f s\n", (slots * kRowBytes) >> 20, secs);
    }
  }
  ~RowCache() {
    if (data) munmap(data, idx.slots() * kRowBytes);
  }
  void clear() { idx.clear(); }
  const uint8_t* find(uint64_t key, bool decode = true) {
    const uint32_t s = idx.find(key, decode);
    return s == kNoSlot ? nullptr : data + size_t(s) * kRowBytes;
  }
  // Returns true if a row was evicted.
  bool insert(uint64_t key, const uint8_t* rec, bool decode = false) {
    bool evicted;
    const uint32_t s = idx.insert(key, &evicted, decode);
    if (s != kNoSlot) std::memcpy(data + size_t(s) * kRowBytes, rec, kRowBytes);
    return evicted;
  }
};

}  // namespace

struct Store::Impl {
  StoreConfig cfg;
  Split sp;
  int64_t table_rows[kLayers];

  // where a layer's rows are read from
  struct Src {
    int file = -1, sfile = -1;  // registered file indices (sfile: the scale's file, Checkpoint only)
    uint64_t base = 0, sbase = 0;
    uint64_t lo = 0, hi = 0;  // rows this source holds
  } src[kLayers];
  uint8_t* resident[kLayers] = {};
  std::vector<int> fds;
  bool two_part = false;

  std::unique_ptr<Uring> ring;
  int qd = 0;
  uint8_t* bounce = nullptr;  // qd slots x 2 parts x kWin, then one kWin for keep-alive reads
  size_t bounce_bytes = 0;
  uint64_t last_io = 0;       // when the last read was issued
  bool ka_inflight = false;
  uint32_t unseen = 0;        // reads submitted whose completions have not been reaped
  uint64_t ka_rnd = 0x9E3779B97F4A7C15ull;

  struct Slot {
    uint32_t miss = kNone;
    uint8_t parts_left = 0;
    bool speculative = false;
    uint64_t hint_deadline = 0;
    uint16_t rec_off[2] = {0, 0};
    uint16_t need[2] = {0, 0};  // bytes the read must return (a window may run past the end of the file)
  };
  std::vector<Slot> slots;
  std::vector<uint32_t> free_slots;

  struct Miss {
    uint64_t key = kNoKey;
    uint32_t waiters = kNone;  // head of the waiter list
    uint32_t next = kNone;     // pending FIFO link
    bool queued = false;       // on the pending FIFO: no read issued yet
  };
  std::vector<Miss> misses;
  std::vector<uint32_t> free_misses;
  uint32_t pend_head = kNone, pend_tail = kNone;
  SlotTable inflight;  // key -> miss
  uint32_t n_inflight_reads = 0;

  struct Waiter {
    uint8_t* dest;
    uint32_t req;
    uint32_t next;
  };
  std::vector<Waiter> waiters;
  std::vector<uint32_t> free_waiters;

  RowCache cache;

  // One optional position, published by the same producer as demand.
  // Only row IDs cross threads. No pointers into a session or output ring.
  bool prefetch_on = false;
  // DSGB10_ENGRAM_DECODE_FIRST=1: a decode step's request (n_pos <= 64) is scanned and its reads are issued
  // ahead of a prefill chunk's. Unset, a step that follows a chunk's first slice waits for every read of
  // the chunk's two layers (8192 rows: about 100 ms). The records and the outputs are the same.
  bool decode_first = false;
  // With DSGB10_PF_NEST=N too, a nested read's request (n_pos <= N) goes ahead in the same way: it runs
  // between the layer slices of a long chunk, whose lookups (and its next chunk's) may still be in flight.
  int first_rows = 64;
  std::atomic<bool> hinted{false};
  uint32_t hint[kLayers * kCols];
  unsigned hint_reads = 0;
  uint64_t next_hint_check = 0;


  // requests: a single-producer ring; the worker scans them in order and they complete in any order
  static constexpr uint32_t kQ = 256;
  struct Active {
    Request r;
    int p = 0, c = 0;
    uint32_t k = 0, pending = 0;
    bool scanned = false, complete = false;
  };
  Active q[kQ];
  std::atomic<uint32_t> q_tail{0}, q_head{0};
  uint32_t q_scan = 0;  // worker: next request to scan

  std::atomic<uint32_t> futex_word{0};
  std::atomic<bool> sleeping{false}, stop{false};
  std::atomic<int> clear_state{0};
  std::thread worker;

  std::atomic<uint64_t> st_requests{0}, st_lookups{0}, st_hits{0}, st_joined{0}, st_reads{0}, st_bytes{0},
      st_evictions{0}, st_pads{0}, st_ram{0};

  Impl(const StoreConfig& c, const HashMap& m) : cfg(c) {
    if (cfg.ram) {
      if (cfg.source != Source::KitShard || cfg.rank < 0) die("engram: RAM mode requires packed rank shards");
      // Bound the split multiplication before constructing the ownership table.
      for (auto n : m.num_embeddings)
        if (n <= 0 || n > UINT32_MAX) die("engram: invalid RAM table size");
    }
    sp = Split::of(m);
    for (int l = 0; l < kLayers; l++) table_rows[l] = m.num_embeddings[l];
    if (cfg.rank < -1 || cfg.rank >= kWorld) die("engram: bad rank %d", cfg.rank);
    open_sources(m);
    if (cfg.ram) {
      worker = std::thread([this] { run(); });
      return;
    }
    qd = cfg.queue_depth < 1 ? 1 : cfg.queue_depth;
    ring = std::make_unique<Uring>(unsigned(2 * qd));
    ring->register_files(fds.data(), unsigned(fds.size()));
    bounce_bytes = (size_t(qd) * 2 + 1) * kWin;
    bounce = static_cast<uint8_t*>(big_alloc(bounce_bytes));
    std::memset(bounce, 0, bounce_bytes);
    iovec iov{bounce, bounce_bytes};
    ring->register_buffers(&iov, 1);
    slots.resize(qd);
    for (int i = qd - 1; i >= 0; i--) free_slots.push_back(uint32_t(i));
    const size_t max_miss = size_t(1) << 17, max_wait = size_t(1) << 19;
    misses.resize(max_miss);
    for (size_t i = max_miss; i-- > 0;) free_misses.push_back(uint32_t(i));
    inflight.init(max_miss * 2);
    waiters.resize(max_wait);
    for (size_t i = max_wait; i-- > 0;) free_waiters.push_back(uint32_t(i));
    cache.init(cfg.cache_bytes, cfg.prefault_cache);
    const char* pf = std::getenv("DSGB10_ENGRAM_PREFETCH");
    prefetch_on = (!pf || std::atoi(pf)) && !two_part && cfg.read_batch == 1 && cache.idx.slots();
    const char* df = std::getenv("DSGB10_ENGRAM_DECODE_FIRST");
    decode_first = df && std::strcmp(df, "1") == 0;
    const char* nest = std::getenv("DSGB10_PF_NEST");
    if (nest && std::atoi(nest) > 64) first_rows = std::atoi(nest);
    worker = std::thread([this] { run(); });
  }

  ~Impl() {
    stop.store(true, std::memory_order_seq_cst);
    wake();
    worker.join();
    for (int l = 0; l < kLayers; ++l)
      if (resident[l]) munmap(resident[l], (src[l].hi - src[l].lo) * kRowBytes);
    ring.reset();  // all CQEs retired, release the registration before the mapping
    if (bounce) munmap(bounce, bounce_bytes);
    for (int fd : fds) close(fd);
  }

  static void read_exact(int fd, const char* path, void* dst, size_t bytes, off_t off) {
    auto* p = static_cast<uint8_t*>(dst);
    while (bytes) {
      const ssize_t n = pread(fd, p, bytes, off);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) die("engram: %s at %lld: %s", path, (long long)off, n ? strerror(errno) : "unexpected EOF");
      p += n;
      bytes -= n;
      off += n;
    }
  }

  void load_ram(int l, int fd, const struct stat& before) {
    const char* path = cfg.shard[l].c_str();
    const auto& s = src[l];
    if (s.hi < s.lo || s.hi - s.lo > (INT64_MAX - s.base) / kRowBytes)
      die("engram: %s: invalid range", path);
    const uint64_t bytes = (s.hi - s.lo) * kRowBytes;
    if (!S_ISREG(before.st_mode) || bytes > SIZE_MAX || before.st_size != off_t(s.base + bytes))
      die("engram: %s: expected %llu bytes", path, (unsigned long long)(s.base + bytes));
    if (bytes) {
      auto* data = static_cast<uint8_t*>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
      if (data == MAP_FAILED) die("engram: mmap %s: %s", path, strerror(errno));
      madvise(data, bytes, MADV_WILLNEED);
      posix_fadvise(fd, s.base, bytes, POSIX_FADV_SEQUENTIAL);
      // Release each copied range promptly on unified memory, even after short reads.
      for (size_t pos = 0; pos < bytes;) {
        const size_t chunk = std::min<size_t>(bytes - pos, 8u << 20);
        const off_t off = s.base + pos;
        read_exact(fd, path, data + pos, chunk, off);
        posix_fadvise(fd, off, chunk, POSIX_FADV_DONTNEED);
        pos += chunk;
      }
      posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);  // header and any partial pages at EOF
      if (mprotect(data, bytes, PROT_READ)) die("engram: mprotect %s: %s", path, strerror(errno));
      struct rlimit lim{};
      if (!getrlimit(RLIMIT_MEMLOCK, &lim) && lim.rlim_cur < bytes)
        std::fprintf(stderr, "engram: %s: unlocked (memlock limit %llu bytes)\n", path, (unsigned long long)lim.rlim_cur);
      else if (mlock(data, bytes))
        std::fprintf(stderr, "engram: %s: unlocked (mlock: %s)\n", path, strerror(errno));
      else
        std::fprintf(stderr, "engram: %s: locked %llu bytes\n", path, (unsigned long long)bytes);
      resident[l] = data;
    }
    struct stat after{};
    if (stat(path, &after) || before.st_dev != after.st_dev || before.st_ino != after.st_ino ||
        before.st_size != after.st_size || before.st_ctim.tv_sec != after.st_ctim.tv_sec ||
        before.st_ctim.tv_nsec != after.st_ctim.tv_nsec)
      die("engram: %s changed during preload", path);
    close(fd);
  }

  void open_sources(const HashMap& m) {
    if (cfg.source == Source::KitShard) {
      if (cfg.rank < 0) die("engram: the kit shards hold one rank each; single-box mode reads the checkpoint");
      for (int l = 0; l < kLayers; l++) {
        const int fd = open(cfg.shard[l].c_str(), O_RDONLY | (cfg.ram ? O_CLOEXEC : O_DIRECT));
        if (fd < 0) die("engram: open %s: %s", cfg.shard[l].c_str(), strerror(errno));
        uint64_t h[6];
        struct stat before{};
        if (cfg.ram) {
          if (fstat(fd, &before)) die("engram: stat %s: %s", cfg.shard[l].c_str(), strerror(errno));
          read_exact(fd, cfg.shard[l].c_str(), h, sizeof(h), 0);
        } else if (pread(fd, h, sizeof(h), 0) != sizeof(h)) {
          // O_DIRECT may refuse a small unaligned read; fall back to a buffered descriptor
          const int bfd = open(cfg.shard[l].c_str(), O_RDONLY);
          if (bfd < 0 || pread(bfd, h, sizeof(h), 0) != sizeof(h)) die("engram: %s: header", cfg.shard[l].c_str());
          close(bfd);
        }
        if (h[0] != kShardMagic || h[5] != uint64_t(kRowBytes) || int64_t(h[1]) != m.layer_ids[l] ||
            int64_t(h[4]) != m.num_embeddings[l])
          die("engram: %s is not the layer-%lld shard of this model", cfg.shard[l].c_str(), (long long)m.layer_ids[l]);
        if (int64_t(h[2]) != sp.lo[l][cfg.rank] || int64_t(h[3]) != sp.lo[l][cfg.rank + 1])
          die("engram: %s holds rows [%llu, %llu), rank %d owns [%lld, %lld)", cfg.shard[l].c_str(),
              (unsigned long long)h[2], (unsigned long long)h[3], cfg.rank, (long long)sp.lo[l][cfg.rank],
              (long long)sp.lo[l][cfg.rank + 1]);
        src[l] = {int(fds.size()), -1, 4096, 0, h[2], h[3]};
        if (cfg.ram) load_ram(l, fd, before);
        else fds.push_back(fd);
      }
    } else {
      const dsw::Checkpoint ck = dsw::Checkpoint::open(cfg.checkpoint);
      two_part = true;
      std::vector<int> shard_file(ck.shards.size(), -1);
      auto file_of = [&](int shard) {
        if (shard_file[shard] < 0) {
          const int fd = open(ck.shards[shard].c_str(), O_RDONLY | O_DIRECT);
          if (fd < 0) die("engram: open %s: %s", ck.shards[shard].c_str(), strerror(errno));
          shard_file[shard] = int(fds.size());
          fds.push_back(fd);
        }
        return shard_file[shard];
      };
      for (int l = 0; l < kLayers; l++) {
        const std::string pre = "layers." + std::to_string(m.layer_ids[l]) + ".engram.embed.";
        const dsw::SrcTensor& w = ck.at(pre + "weight");
        const dsw::SrcTensor& s = ck.at(pre + "scale");
        if (int64_t(w.shape[0]) != m.num_embeddings[l] || w.shape[1] != uint64_t(kWeightBytes) ||
            s.shape[1] != uint64_t(kRowBytes - kWeightBytes))
          die("engram: checkpoint table shapes do not match");
        src[l] = {file_of(w.shard), file_of(s.shard), w.offset, s.offset, 0, uint64_t(m.num_embeddings[l])};
      }
    }
  }

  // ---- control thread side ----
  void submit(const Request& r) {
    const uint32_t t = q_tail.load(std::memory_order_relaxed);
    while (t - q_head.load(std::memory_order_acquire) >= kQ) {
    }
    Active& a = q[t % kQ];
    a.r = r;
    a.p = a.c = 0;
    a.k = a.pending = 0;
    a.scanned = a.complete = false;
    q_tail.store(t + 1, std::memory_order_seq_cst);
    if (sleeping.load(std::memory_order_seq_cst)) wake();
  }
  void prefetch(const uint32_t* ids) {
    if (!prefetch_on || !ids || hinted.load(std::memory_order_acquire) || clear_state.load()) return;
    std::memcpy(hint, ids, sizeof hint);
    hinted.store(true);
    if (sleeping.load()) wake();
  }
  void wake() {
    futex_word.fetch_add(1, std::memory_order_seq_cst);
    syscall(SYS_futex, &futex_word, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
  }

  // ---- worker ----
  void complete(Active& a) {
    a.complete = true;
    st_requests.fetch_add(1, std::memory_order_relaxed);
    a.r.done->store(a.r.seq, std::memory_order_release);
  }

  // No cache, joins or speculative work. Publish only after the last copy,
  // including the case where this rank owns none of the requested rows.
  bool scan_ram() {
    const uint32_t tail = q_tail.load(std::memory_order_acquire);
    if (q_scan == tail) return false;
    while (q_scan != tail) {
      Active& a = q[q_scan % kQ];
      const Request& r = a.r;
      const auto& s = src[r.layer];
      size_t count = 0;
      for (int p = 0; p < r.n_pos; ++p) {
        const uint32_t* ids = r.ids + (size_t(p) * kLayers + r.layer) * kCols;
        for (int c = 0; c < kCols; ++c) {
          const uint64_t row = ids[c];
          if (row < s.lo || row >= s.hi) continue;
          std::memcpy(r.out + count++ * kRowBytes, resident[r.layer] + (row - s.lo) * kRowBytes, kRowBytes);
        }
      }
      st_lookups.fetch_add(count, std::memory_order_relaxed);
      st_ram.fetch_add(count, std::memory_order_relaxed);
      complete(a);
      ++q_scan;
    }
    retire();
    return true;
  }

  // The pending FIFO: a prefill chunk's misses at the tail, a decode step's (front) at the head.
  void pend_push(uint32_t mi, bool front) {
    Miss& m = misses[mi];
    m.queued = true;
    if (front) {
      m.next = pend_head;
      pend_head = mi;
      if (pend_tail == kNone) pend_tail = mi;
    } else {
      m.next = kNone;
      if (pend_tail == kNone) pend_head = mi;
      else misses[pend_tail].next = mi;
      pend_tail = mi;
    }
  }
  // A decode step joined a miss that still waits on the FIFO: its read goes first.
  void pend_to_front(uint32_t mi) {
    if (pend_head == mi) return;
    uint32_t prev = pend_head;
    while (prev != kNone && misses[prev].next != mi) prev = misses[prev].next;
    if (prev == kNone) die("engram: queued miss %u is not on the pending FIFO", mi);
    misses[prev].next = misses[mi].next;
    if (pend_tail == mi) pend_tail = prev;
    misses[mi].next = pend_head;
    pend_head = mi;
  }

  struct ScanCount {
    uint64_t lookups = 0, hits = 0, joined = 0;
  };
  // Resolves the remaining cells of request qi. False when resources ran out before its last cell.
  bool scan_one(uint32_t qi, bool front, ScanCount& n, bool& did) {
    Active& a = q[qi % kQ];
    const Request& r = a.r;
    for (; a.p < r.n_pos; a.p++, a.c = 0) {
      const uint32_t* ids = r.ids + (size_t(a.p) * kLayers + r.layer) * kCols;
      for (; a.c < kCols; a.c++) {
        const uint32_t row = ids[a.c];
        uint8_t* dest;
        if (cfg.rank >= 0) {
          if (sp.owner(r.layer, row) != cfg.rank) continue;
          dest = r.out + size_t(a.k) * kRowBytes;
        } else {
          dest = r.out + (size_t(a.p) * kCols + a.c) * kRowBytes;
        }
        const uint64_t key = key_of(r.layer, row);
        const bool decode = r.n_pos <= 64;
        if (const uint8_t* hit = cache.find(key, decode)) {
          std::memcpy(dest, hit, kRowBytes);
          n.hits++;
        } else {
          if (free_waiters.empty()) return false;
          uint32_t mi = inflight.find(key, [this](uint32_t i) { return misses[i].key; });
          if (mi == kNone) {
            if (free_misses.empty()) return false;
            mi = free_misses.back();
            free_misses.pop_back();
            Miss& m = misses[mi];
            m.key = key;
            m.waiters = kNone;
            inflight.insert(key, mi);
            pend_push(mi, front);
          } else {
            n.joined++;
            if (front && misses[mi].queued) pend_to_front(mi);
          }
          const uint32_t wi = free_waiters.back();
          free_waiters.pop_back();
          waiters[wi] = {dest, qi, misses[mi].waiters};
          misses[mi].waiters = wi;
          a.pending++;
        }
        n.lookups++;
        a.k++;
        did = true;
      }
    }
    a.scanned = true;
    did = true;
    if (a.pending == 0) complete(a);
    return true;
  }

  // Resolves the cells of requests in order until resources run out. Returns true on progress.
  // decode_first: the decode steps' requests behind an unfinished one are resolved before it.
  bool scan() {
    bool did = false;
    const uint32_t tail = q_tail.load(std::memory_order_acquire);
    ScanCount n;
    if (decode_first)
      for (uint32_t qi = q_scan; qi != tail; qi++) {
        const Active& a = q[qi % kQ];
        if (a.scanned || a.r.n_pos > first_rows) continue;
        if (!scan_one(qi, true, n, did)) break;
      }
    while (q_scan != tail) {
      if (!q[q_scan % kQ].scanned && !scan_one(q_scan, false, n, did)) break;
      q_scan++;
    }
    st_lookups.fetch_add(n.lookups, std::memory_order_relaxed);
    st_hits.fetch_add(n.hits, std::memory_order_relaxed);
    st_joined.fetch_add(n.joined, std::memory_order_relaxed);
    retire();
    return did;
  }

  void retire() {
    uint32_t h = q_head.load(std::memory_order_relaxed);
    while (h != q_scan && q[h % kQ].complete) h++;
    q_head.store(h, std::memory_order_release);
  }

  // Never put a hint on the demand FIFO. At QD=1 use only an idle
  // slot. At higher depths reserve one slot for demand. Drop excess
  // hints and discard the whole mailbox on clear/stop, even when full.
  void issue_hints() {
    if (!hinted.load(std::memory_order_acquire)) return;
    if (!clear_state.load() && !stop.load()) {
      if (pend_head != kNone || q_scan != q_tail.load() || free_slots.empty()) return;
      for (int i = 0; i < kLayers * kCols; ++i) {
        if (free_slots.size() <= unsigned(qd > 1) || free_misses.empty() ||
            q_scan != q_tail.load() || clear_state.load() || stop.load()) break;
        const int layer = i / kCols;
        const auto& sr = src[layer];
        const uint32_t row = hint[i];
        if (row < sr.lo || row >= sr.hi) continue;
        const uint64_t key = key_of(layer, row);
        if (cache.find(key, false) ||
            inflight.find(key, [this](uint32_t j) { return misses[j].key; }) != kNone) continue;
        const uint32_t si = free_slots.back(), mi = free_misses.back();
        const uint64_t off = sr.base + (row - sr.lo) * kRowBytes;
        const unsigned delta = off & 511, bytes = (delta + kRowBytes + 511) & ~511u;
        if (!ring->try_read_fixed(sr.file, bounce + size_t(si) * 2 * kWin, bytes,
                                  off - delta, uint64_t(si) << 1)) break;
        free_slots.pop_back();
        free_misses.pop_back();
        // scan() promotes by attaching a real waiter to this exact key.
        misses[mi] = {key, kNone, kNone, false};
        inflight.insert(key, mi);
        Slot& s = slots[si];
        s.miss = mi;
        s.parts_left = 1;
        s.speculative = true;
        s.rec_off[0] = delta;
        s.need[0] = delta + kRowBytes;
        last_io = now_ns();
        s.hint_deadline = last_io + kHintNs;
        if (!hint_reads) next_hint_check = s.hint_deadline;
        ++hint_reads;
        ++n_inflight_reads;
        ++unseen;
        st_reads.fetch_add(1, std::memory_order_relaxed);
        st_bytes.fetch_add(bytes, std::memory_order_relaxed);
      }
    }
    hinted.store(false, std::memory_order_release);
  }

  // Starts reads for pending misses while slots are free. Returns true if any were queued.
  bool issue() {
    bool did = false;
    while (pend_head != kNone && !free_slots.empty()) {
      const uint32_t mi = pend_head;
      pend_head = misses[mi].next;
      if (pend_head == kNone) pend_tail = kNone;
      misses[mi].queued = false;
      const uint32_t si = free_slots.back();
      free_slots.pop_back();
      Slot& s = slots[si];
      s.miss = mi;
      const int layer = int(misses[mi].key >> 32);
      const uint64_t row = misses[mi].key & 0xffffffffu;
      const Src& sr = src[layer];
      uint8_t* buf = bounce + size_t(si) * 2 * kWin;
      auto part = [&](int idx, int file, uint64_t off, unsigned len) {
        const uint64_t a = off & ~uint64_t(511), e = (off + len + 511) & ~uint64_t(511);
        io_uring_sqe* q = ring->sqe();
        if (!q) die("engram: submission ring full");
        ring->prep_read_fixed(q, file, buf + idx * kWin, unsigned(e - a), a, 0, (uint64_t(si) << 1) | unsigned(idx));
        unseen++;
        s.rec_off[idx] = uint16_t(off - a);
        s.need[idx] = uint16_t(off - a + len);
        st_bytes.fetch_add(e - a, std::memory_order_relaxed);
      };
      if (!two_part) {
        part(0, sr.file, sr.base + (row - sr.lo) * kRowBytes, kRowBytes);
        s.parts_left = 1;
      } else {
        part(0, sr.file, sr.base + row * kWeightBytes, kWeightBytes);
        part(1, sr.sfile, sr.sbase + row * (kRowBytes - kWeightBytes), kRowBytes - kWeightBytes);
        s.parts_left = 2;
      }
      n_inflight_reads++;
      st_reads.fetch_add(1, std::memory_order_relaxed);
      did = true;
    }
    if (!did) return false;
    // With nothing more to issue, round the reads outstanding up to a multiple of read_batch, so the
    // last completion trips the SSD's interrupt threshold instead of its timer. While misses are
    // still pending (deep prefill queues) completions keep coming and no padding is needed.
    if (cfg.read_batch > 1 && pend_head == kNone)
      while (unseen % unsigned(cfg.read_batch) && discard_read(kPad)) st_pads.fetch_add(1, std::memory_order_relaxed);
    last_io = now_ns();
    return true;
  }

  // One 512-byte read of a random record window of layer 1's source, into a scratch window and
  // discarded on completion. Returns false if the submission ring is full.
  bool discard_read(uint64_t tag) {
    ka_rnd ^= ka_rnd << 13;
    ka_rnd ^= ka_rnd >> 7;
    ka_rnd ^= ka_rnd << 17;
    const Src& sr = src[0];
    const uint64_t rows = (sr.hi - sr.lo) - 2;  // keep the window inside the table
    const uint64_t off = two_part ? sr.base + (ka_rnd % rows) * kWeightBytes : sr.base + (ka_rnd % rows) * kRowBytes;
    io_uring_sqe* q = ring->sqe();
    if (!q) return false;
    ring->prep_read_fixed(q, sr.file, bounce + size_t(qd) * 2 * kWin, 512, off & ~uint64_t(511), 0, tag);
    unseen++;
    return true;
  }
  void keepalive() {
    if (!discard_read(kKeepAlive)) return;
    ka_inflight = true;
    last_io = now_ns();
  }

  // Handles completed reads. Returns true if any of the store's own reads completed.
  bool reap() {
    const unsigned n = ring->cq_ready();
    if (!n) return false;
    bool did = false;
    for (unsigned i = 0; i < n; i++) {
      const io_uring_cqe& c = ring->cqe(i);
      if (c.user_data & kDiscard) {
        if (c.user_data == kKeepAlive) ka_inflight = false;
        continue;
      }
      did = true;
      const uint32_t si = uint32_t(c.user_data >> 1);
      const unsigned idx = unsigned(c.user_data & 1);
      Slot& s = slots[si];
      if (s.speculative) {
        --hint_reads;
        s.speculative = false;
        if (c.res < int(s.need[idx])) {
          // Discard failed hints. If already promoted, retry as ordinary
          // demand with the waiter list intact. Never cache a short read.
          Miss& m = misses[s.miss];
          if (m.waiters == kNone) {
            release_miss(s.miss);
          } else {
            pend_push(s.miss, true);
          }
          release_slot(si);
          continue;
        }
      }
      if (c.res < int(s.need[idx])) die("engram: read returned %d, needed %u", c.res, unsigned(s.need[idx]));
      if (--s.parts_left == 0) finish(si);
    }
    ring->cq_advance(n);
    unseen -= n;
    return did;
  }

  void finish(uint32_t si) {
    Slot& s = slots[si];
    const uint8_t* buf = bounce + size_t(si) * 2 * kWin;
    uint8_t tmp[kRowBytes];
    const uint8_t* rec = buf + s.rec_off[0];
    if (two_part) {
      std::memcpy(tmp, buf + s.rec_off[0], kWeightBytes);
      std::memcpy(tmp + kWeightBytes, buf + kWin + s.rec_off[1], kRowBytes - kWeightBytes);
      rec = tmp;
    }
    Miss& m = misses[s.miss];
    bool any_decode = false;
    for (uint32_t wi = m.waiters; wi != kNone; wi = waiters[wi].next) {
      if (q[waiters[wi].req % kQ].r.n_pos <= 64) {
        any_decode = true;
        break;
      }
    }
    if (cache.insert(m.key, rec, any_decode)) st_evictions.fetch_add(1, std::memory_order_relaxed);
    for (uint32_t wi = m.waiters; wi != kNone;) {
      const Waiter w = waiters[wi];
      std::memcpy(w.dest, rec, kRowBytes);
      Active& a = q[w.req % kQ];
      if (--a.pending == 0 && a.scanned) complete(a);
      free_waiters.push_back(wi);
      wi = w.next;
    }
    release_miss(s.miss);
    release_slot(si);
    retire();
  }

  void release_miss(uint32_t mi) {
    Miss& m = misses[mi];
    inflight.erase(m.key, [this](uint32_t i) { return misses[i].key; });
    m.key = kNoKey;
    free_misses.push_back(mi);
  }
  void release_slot(uint32_t si) {
    slots[si].miss = kNone;
    free_slots.push_back(si);
    n_inflight_reads--;
  }

  // StoreConfig::iowq_avoid: the io-wq mask, applied once, after this thread's first submit
  cpu_set_t iowq_mask;
  std::string iowq_list;
  bool iowq_pending = false;
  void iowq_set() {
    iowq_pending = false;
    const int r = ring->iowq_affinity(iowq_mask);
    if (r == 0) std::fprintf(stderr, "engram: rank %d: worker on CPU %d, io-wq workers on CPUs %s\n", cfg.rank, cfg.cpu, iowq_list.c_str());
    else std::fprintf(stderr, "engram: rank %d: io-wq affinity not set (%s); its workers share CPU %d\n", cfg.rank, strerror(-r), cfg.cpu);
  }

  void submit_reads() {
    ring->submit();
    // Don't strand a demand slot behind a partial submission or sleep
    // waiting for a CQE for a read the kernel hasn't taken yet.
    if (ring->pending()) {
      const uint64_t start = now_ns();
      do {
        // Even on stop, finish handing off accepted demands before draining.
        const bool closing = stop.load() || clear_state.load() == 1;
        if (now_ns() - start >= (closing ? kDrainNs : kHintNs))
          die("engram: rank %d stalled submitting SQEs (draining=%d outstanding=%u hints=%u)",
              cfg.rank, closing, unseen, hint_reads);
        ring->poll();
        reap();
        ring->submit();
      } while (ring->pending());
    }
    if (iowq_pending) iowq_set();
  }

  // Only when demand is idle. The cancel CQE never releases the slot:
  // the original read must retire too, including on ENOENT or EALREADY.
  void cancel_hints() {
    for (int i = 0; i < qd; ++i) {
      if (!slots[i].speculative) continue;
      auto* q = ring->sqe();
      if (!q) die("engram: no SQE for hint cancellation");
      q->opcode = IORING_OP_ASYNC_CANCEL;
      q->addr = uint64_t(i) << 1;
      q->user_data = kCancel;
      ++unseen;
    }
    submit_reads();
  }

  void sleep_worker(timespec* top) {
    const uint32_t v = futex_word.load(std::memory_order_seq_cst);
    sleeping.store(true, std::memory_order_seq_cst);
    if (q_tail.load(std::memory_order_seq_cst) == q_scan && !stop.load(std::memory_order_seq_cst) &&
        clear_state.load(std::memory_order_seq_cst) != 1 && !hinted.load())
      syscall(SYS_futex, &futex_word, FUTEX_WAIT_PRIVATE, v, top, nullptr, 0);
    sleeping.store(false, std::memory_order_seq_cst);
  }

  void run_ram() {
    const uint64_t spin_ns = cfg.spin_us < 0 ? UINT64_MAX : uint64_t(cfg.spin_us) * 1000;
    uint64_t last = now_ns();
    for (;;) {
      if (scan_ram()) last = now_ns();
      // Observe stop/clear before checking for newly accepted work.
      const bool stopping = stop.load();
      if (stopping || clear_state.load() == 1) {
        if (q_scan != q_tail.load()) continue;
        if (stopping) break;
        clear_state.store(2, std::memory_order_release);
      }
      if (now_ns() - last >= spin_ns) sleep_worker(nullptr);
    }
  }

  void run() {
    if (cfg.cpu >= 0) {
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(cfg.cpu, &set);
      pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    if (cfg.ram) return run_ram();
    if (cfg.cpu >= 0) {
      // the io-wq workers off cfg.cpu (StoreConfig::iowq_avoid): measured on GB10 + ZFS, 1 KiB O_DIRECT
      // random reads at depth 128 give 19.5k/s with every worker on one CPU and 241k/s across the rest.
      // The mask goes on after this thread's first submit (iowq_set): the ring was made on another thread,
      // and the kernel has no io-wq for this one until it submits (before that: EINVAL, measured).
      CPU_ZERO(&iowq_mask);
      const long n = sysconf(_SC_NPROCESSORS_ONLN);
      for (int c = 0; c < n && c < CPU_SETSIZE; ++c) {
        if (c == cfg.cpu || std::find(cfg.iowq_avoid.begin(), cfg.iowq_avoid.end(), c) != cfg.iowq_avoid.end()) continue;
        CPU_SET(c, &iowq_mask);
        iowq_list += (iowq_list.empty() ? "" : ",") + std::to_string(c);
      }
      iowq_pending = CPU_COUNT(&iowq_mask) > 0;
    }
    const uint64_t spin_ns = cfg.spin_us < 0 ? ~uint64_t(0) : uint64_t(cfg.spin_us) * 1000;
    const uint64_t ka_ns = uint64_t(cfg.keepalive_ms < 0 ? 0 : cfg.keepalive_ms) * 1000000;
    uint64_t last = now_ns();
    last_io = last;
    uint64_t drain_start = 0;
    bool cancelled = false;
    for (;;) {
      bool did = scan();
      if (issue()) {
        submit_reads();
        did = true;
      }
      did |= reap();
      if (prefetch_on) issue_hints();
      const uint64_t t = now_ns();
      const bool stopping = stop.load();
      if (stopping || clear_state.load() == 1) {
        if (!drain_start) drain_start = t;
        const bool idle = q_head.load() == q_tail.load();
        if (idle && !unseen) {
          if (stopping) break;
          hinted.store(false, std::memory_order_release);
          cache.clear();
          drain_start = 0;
          cancelled = false;
          clear_state.store(2, std::memory_order_release);
          continue;
        }
        if (t - drain_start >= kDrainNs)
          die("engram: rank %d %s timed out draining %u outstanding CQEs (%u hints)",
              cfg.rank, stopping ? "stop" : "clear_cache", unseen, hint_reads);
        if (idle && hint_reads && !cancelled) {
          cancel_hints();
          cancelled = true;
        }
        ring->poll();
        continue;
      }
      if (hint_reads && t >= next_hint_check) {
        // Unrelated demand progress must not mask a stuck (possibly promoted) read.
        next_hint_check = t + kHintNs;
        for (int i = 0; i < qd; ++i) {
          if (!slots[i].speculative) continue;
          if (t >= slots[i].hint_deadline) die("engram: rank %d stalled hint in slot %d", cfg.rank, i);
          next_hint_check = std::min(next_hint_check, slots[i].hint_deadline);
        }
      }
      if (did) {
        last = t;
        continue;
      }
      if (hint_reads) {
        ring->poll();
        continue;
      }
      if (ka_ns && !ka_inflight && !n_inflight_reads && t - last_io >= ka_ns) {
        keepalive();
        submit_reads();
        continue;
      }
      if (t - last < spin_ns) {  // spin: lowest latency for the next request or completion
        // DSGB10_ENGRAM_YIELD=1 (low-power waits, server/main.cpp): each round of the spin (cfg.spin_us, 1 s by default,
        // so under any traffic the worker never sleeps) waits in sched_yield(), a WFET wait of at most
        // DSGB10_YIELD_WFE_NS; unset: the busy poll
        static const bool spin_yield = getenv("DSGB10_ENGRAM_YIELD") && atoi(getenv("DSGB10_ENGRAM_YIELD")) != 0;
        if (spin_yield) sched_yield();
        continue;
      }
      if (n_inflight_reads) {
        ring->wait_for_events(10);  // periodically recheck stop/clear even on stalled I/O
        ring->poll();
        continue;
      }
      // idle: sleep until submit() wakes us or the next keep-alive read is due
      timespec to, *top = nullptr;
      if (ka_ns) {
        const uint64_t due = last_io + ka_ns;
        const uint64_t rem = ka_inflight || due <= t ? 1000000 : due - t;
        to = {time_t(rem / 1000000000), long(rem % 1000000000)};
        top = &to;
      }
      sleep_worker(top);
      // `last` stays: a request that woke us counts as work on the next pass, a timeout does not
    }
  }
};

Store::Store(const StoreConfig& cfg, const HashMap& map) : impl_(std::make_unique<Impl>(cfg, map)) {}
Store::~Store() = default;
void Store::submit(const Request& r) { impl_->submit(r); }
void Store::prefetch(const uint32_t* ids) { impl_->prefetch(ids); }
const Split& Store::split() const { return impl_->sp; }

StoreStats Store::stats() const {
  StoreStats s;
  s.requests = impl_->st_requests.load(std::memory_order_relaxed);
  s.lookups = impl_->st_lookups.load(std::memory_order_relaxed);
  s.hits = impl_->st_hits.load(std::memory_order_relaxed);
  s.joined = impl_->st_joined.load(std::memory_order_relaxed);
  s.reads = impl_->st_reads.load(std::memory_order_relaxed);
  s.read_bytes = impl_->st_bytes.load(std::memory_order_relaxed);
  s.evictions = impl_->st_evictions.load(std::memory_order_relaxed);
  s.ram_loads = impl_->st_ram.load(std::memory_order_relaxed);
  s.pad_reads = impl_->st_pads.load(std::memory_order_relaxed);
  return s;
}

void Store::clear_cache() {
  impl_->clear_state.store(1, std::memory_order_seq_cst);
  impl_->wake();
  while (impl_->clear_state.load(std::memory_order_acquire) != 2) {
  }
  impl_->clear_state.store(0, std::memory_order_release);
}

}  // namespace engram
