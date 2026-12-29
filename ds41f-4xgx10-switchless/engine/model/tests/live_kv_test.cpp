// The live KV's bookkeeping (live_kv.h) against a stand-in for CUDA's virtual memory: no GPU. Slots grow and
// shrink at random with chunks from a small pool; after each move every address a session may touch is mapped
// and allowed, nothing past it is, no chunk serves two addresses, and every chunk is where it should be.
//   g++ -std=c++20 -I engine -I <cuda>/include engine/model/tests/live_kv_test.cpp engine/model/live_kv.cpp
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <set>

#include "model/live_kv.h"

namespace {

using model::detail::LiveKv;
constexpr size_t kChunk = LiveKv::kChunk;

int failed = 0;
#define CHECK(x) \
  do { \
    if (!(x)) std::printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #x), ++failed; \
  } while (0)

uint64_t next_va = 1ull << 40, next_handle = 1;
std::map<uint64_t, uint64_t> mapped;  // chunk address -> handle
std::set<uint64_t> allowed, handles;
std::map<uint64_t, uint64_t> reserved;  // address -> bytes

int f_reserve(uint64_t* va, size_t bytes, size_t align, uint64_t, uint64_t) {
  *va = next_va, next_va += (bytes + (1ull << 30)) / align * align;
  reserved[*va] = bytes;
  return 0;
}
int f_create(uint64_t* h, size_t bytes, const model::vmm::CuMemAllocProp*, uint64_t) {
  CHECK(bytes == kChunk);
  handles.insert(*h = next_handle++);
  return 0;
}
int f_map(uint64_t va, size_t bytes, size_t off, uint64_t h, uint64_t) {
  CHECK(bytes == kChunk && off == 0 && va % kChunk == 0);  // as the driver wants it
  const auto r = std::prev(reserved.upper_bound(va));
  CHECK(va + bytes <= r->first + r->second);
  CHECK(!mapped.count(va) && handles.count(h));
  mapped[va] = h;
  return 0;
}
int f_allow(uint64_t va, size_t bytes, const model::vmm::CuMemAccessDesc*, size_t) {
  for (uint64_t a = va; a < va + bytes; a += kChunk) {
    CHECK(mapped.count(a));
    allowed.insert(a);
  }
  return 0;
}
int f_unmap(uint64_t va, size_t bytes) {
  for (uint64_t a = va; a < va + bytes; a += kChunk) {
    CHECK(mapped.erase(a) == 1);
    allowed.erase(a);
  }
  return 0;
}
int f_free(uint64_t va, size_t) { return reserved.erase(va) == 1 ? 0 : 1; }
int f_release(uint64_t h) {
  for (const auto& [va, x] : mapped) CHECK(x != h);
  return handles.erase(h) == 1 ? 0 : 1;
}
int f_gran(size_t* g, const model::vmm::CuMemAllocProp*, int) { return *g = kChunk, 0; }
int f_import(uint64_t*, void*, int) { return 1; }

bool usable(const uint8_t* p) {
  const uint64_t a = reinterpret_cast<uint64_t>(p) / kChunk * kChunk;
  return mapped.count(a) && allowed.count(a);
}

}  // namespace

const model::vmm::Api& model::vmm::api() {
  static const Api a = [] {
    Api c;
    c.lib = &failed;
    c.gran = f_gran, c.import_fd = f_import, c.create = f_create, c.reserve = f_reserve, c.map = f_map;
    c.set_access = f_allow, c.unmap = f_unmap, c.addr_free = f_free, c.release = f_release;
    return c;
  }();
  return a;
}

int main() {
  struct Src {
    int ratio, cap, step;
    uint8_t* p[4];
  };
  constexpr size_t kEntry[4] = {256, 32, 64, 4};
  constexpr int kCtx = 1 << 20, kSlots = 5, kUnitCtx = kCtx / 4;
  // two slots of 4 units each, three of one (Options::big_slots)
  const int unit[kSlots] = {0, 4, 8, 9, 10}, ctx[kSlots] = {kCtx, kCtx, kUnitCtx, kUnitCtx, kUnitCtx};
  {
    LiveKv kv;
    Src src[4];
    for (int k = 0; k < 4; ++k) {
      Src& s = src[k];
      s.ratio = k < 3 ? 2 : 1, s.cap = kUnitCtx / s.ratio + 64, s.step = LiveKv::step(s.cap);
      CHECK(s.step >= s.cap && s.step * 4 % kChunk == 0);
      for (int a = 0; a < 4; ++a) s.p[a] = kv.plane(kEntry[a], s.ratio, s.step, 11);
    }
    for (int s = 0; s < kSlots; ++s) kv.slot(s, unit[s], ctx[s]);
    CHECK(mapped.empty() && kv.bytes() == 0);

    // the pool: 700 chunks at offsets of its own; when it has none, chunks of their own
    std::set<size_t> pool;
    std::map<size_t, uint64_t> pool_handle;
    for (size_t i = 0; i < 700; ++i) {
      uint64_t h;
      f_create(&h, kChunk, nullptr, 0);
      pool.insert(i * kChunk), pool_handle[i * kChunk] = h;
    }
    std::mt19937 rng(1);
    int held_to[kSlots] = {}, owned = 0, most_owned = 0;
    const auto take = [&]() -> LiveKv::Chunk {
      if (pool.empty()) return most_owned = std::max(most_owned, ++owned), LiveKv::own_chunk();
      const size_t off = *pool.rbegin();
      pool.erase(off);
      return {pool_handle[off], off};
    };
    const auto give = [&](const LiveKv::Chunk& c) {
      if (c.off == LiveKv::kOwn) --owned, LiveKv::free_own(c);
      else CHECK(pool.insert(c.off).second);
    };
    for (int it = 0; it < 3000; ++it) {
      const int s = rng() % kSlots;
      const int to = rng() % 8 == 0 ? ctx[s] + 31 : (int)(rng() % (rng() % 4 ? 60000 : ctx[s]));
      if (to > kv.covered(s)) {
        size_t fresh = 0;
        const size_t before = kv.bytes();
        kv.grow(s, to, take, [&](uint64_t va, size_t n) {
          CHECK(usable(reinterpret_cast<uint8_t*>(va)) && usable(reinterpret_cast<uint8_t*>(va + n - 1)));
          fresh += n;
        });
        CHECK(kv.bytes() == before + fresh);
        CHECK(kv.covered(s) >= to);
        held_to[s] = std::max(held_to[s], to);
      } else {
        kv.shrink(s, to, give);
        CHECK(kv.held(s) == kv.need(s, to));
        held_to[s] = to;
      }
      size_t held = 0;
      for (int t = 0; t < kSlots; ++t) held += kv.held(t);
      CHECK(held == mapped.size() && held * kChunk == kv.bytes());
      std::set<uint64_t> once;
      for (const auto& [va, h] : mapped) CHECK(once.insert(h).second);
      // the first and the last entry of every array as far as the session goes, and one in between
      for (const Src& q : src)
        for (int a = 0; a < 4; ++a) {
          const uint8_t* base = q.p[a] + (size_t)unit[s] * q.step * kEntry[a];
          const size_t n = (held_to[s] + q.ratio - 1) / q.ratio;
          if (!n) continue;
          CHECK(usable(base) && usable(base + (n - 1) * kEntry[a]) && usable(base + (rng() % n) * kEntry[a]));
          // and no more than a chunk past it, where that is still the slot's (the next extent is another slot's)
          const size_t past = n * kEntry[a] + kChunk, extent = (s < 2 ? 4 : 1) * q.step * kEntry[a];
          if (past < extent && kv.held(s) == kv.need(s, held_to[s])) CHECK(!usable(base + past));
        }
    }
    CHECK(most_owned > 0);  // the pool ran out at least once
    for (int s = 0; s < kSlots; ++s) kv.shrink(s, 0, give);
    CHECK(mapped.empty() && kv.bytes() == 0 && pool.size() == 700 && owned == 0 && handles.size() == 700);
    // a whole context: what the slots took before, to within a chunk per array
    const size_t entries = 356ull * (3 * kCtx / 2 + kCtx), one = kv.need(0, kCtx) * kChunk;
    CHECK(one >= entries && one < entries + 16 * kChunk);
    kv.grow(2, 100, take, [](uint64_t, size_t) {});  // left for the destructor
  }
  CHECK(mapped.empty() && reserved.empty());
  std::printf(failed ? "%d checks FAILED\n" : "ok\n", failed);
  return failed != 0;
}
