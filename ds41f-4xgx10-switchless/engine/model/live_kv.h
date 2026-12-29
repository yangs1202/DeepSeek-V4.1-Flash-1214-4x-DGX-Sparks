// The live KV: the compressed caches and index keys of the sessions in the slots, one plane per array and
// kv source, the same extent for every slot. A slot's extent holds a whole context, so that a position's
// address is fixed (the step graphs keep it) and a session can grow to any length in place. The memory
// behind it is another matter: an extent is an address range, backed from its start in chunks of 2 MiB
// as far as the slot's session has got. A slot of 1M positions with a session of 100k takes a tenth.
//
// The chunks come from the session store's pool (state.h), so what the live sessions do not use holds
// stored ones, and what the store holds gives way when a live session grows. Every rank maps and unmaps
// at the same points of the same commands, so the pool's blocks stay the same on every rank. Before the
// pool is reserved (the warm-up at startup), and should it ever have none to give, a chunk is memory of
// its own.
//
// Nothing reads past a session's own positions: every kernel bounds its KV reads by the row's position,
// and Impl::kv_ensure maps what a step or a chunk may write, before it is queued. A read past that is a
// GPU fault, not another session's data.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "model/vmm.h"

namespace model::detail {

class LiveKv {
 public:
  static constexpr size_t kChunk = vmm::kChunk;
  static constexpr size_t kOwn = SIZE_MAX;  // Chunk::off of a chunk that is not the pool's
  struct Chunk {
    uint64_t handle = 0;
    size_t off = kOwn;  // its offset in the store's pool
  };
  // the arrays' entries per slot unit: whole chunks for the narrowest one (4 bytes an entry), so for all
  static constexpr int kStep = (int)(kChunk / 4);
  static int step(int cap) { return (cap + kStep - 1) / kStep * kStep; }

  ~LiveKv();
  // An array of `entry` bytes per `ratio` positions: `units` extents of `step` entries. Its address; dies
  // without one.
  uint8_t* plane(size_t entry, int ratio, int step, int units);
  // Slot s: its extents start at `unit`; it holds at most `positions`, and up to kTail more may be written past
  // them (a prefill chunk's rows padded to equal parts per rank). After the planes.
  static constexpr int kTail = 64;
  void slot(int s, int unit, int positions);

  // the positions slot s has memory for, from 0 on
  int covered(int s) const { return slots_[s].covered; }
  // the chunks slot s holds, and would with memory for `positions`
  size_t held(int s) const;
  size_t need(int s, int positions) const;
  size_t bytes() const { return chunks_ * kChunk; }  // every slot's, now
  size_t full_bytes() const;                         // every slot's, each with a whole context

  // Slot s grows to `positions` with need() - held() chunks from take(); fresh(address, bytes) sees each new
  // range. The other way round for shrink, which hands the chunks to give(): nothing on the GPU may still
  // use them.
  template <class Take, class Fresh>
  void grow(int s, int positions, Take take, Fresh fresh) {
    Slot& x = slots_[s];
    for (size_t p = 0; p < planes_.size(); ++p) {
      std::vector<Chunk>& h = x.held[p];
      const size_t from = h.size(), to = chunks(p, x, positions);
      while (h.size() < to) {
        const Chunk c = take();
        map(at(p, x, h.size()), c.handle);
        h.push_back(c);
        ++chunks_;
      }
      if (to > from) {
        allow(at(p, x, from), (to - from) * kChunk);
        fresh(at(p, x, from), (to - from) * kChunk);
      }
    }
    settle(x);
  }
  template <class Give>
  void shrink(int s, int positions, Give give) {
    Slot& x = slots_[s];
    for (size_t p = 0; p < planes_.size(); ++p) {
      std::vector<Chunk>& h = x.held[p];
      const size_t to = chunks(p, x, positions);
      if (h.size() <= to) continue;
      unmap(at(p, x, to), (h.size() - to) * kChunk);
      for (; h.size() > to; h.pop_back(), --chunks_) give(h.back());
    }
    settle(x);
  }
  static Chunk own_chunk();             // memory of its own; dies without
  static void free_own(const Chunk& c);  // after shrink

 private:
  struct Plane {
    uint64_t base = 0;
    size_t entry = 0, unit = 0, bytes = 0;  // bytes per entry, per unit, in all
    int ratio = 1;
  };
  struct Slot {
    int unit = 0, positions = 0, covered = 0;
    std::vector<std::vector<Chunk>> held;  // by plane, from the extent's start
  };
  size_t chunks(size_t p, const Slot& x, int positions) const;
  uint64_t at(size_t p, const Slot& x, size_t chunk) const {
    return planes_[p].base + x.unit * planes_[p].unit + chunk * kChunk;
  }
  void settle(Slot& x) const;
  static void map(uint64_t va, uint64_t handle);
  static void allow(uint64_t va, size_t bytes);
  static void unmap(uint64_t va, size_t bytes);

  std::vector<Plane> planes_;
  std::vector<Slot> slots_;
  size_t chunks_ = 0;
};

}  // namespace model::detail
