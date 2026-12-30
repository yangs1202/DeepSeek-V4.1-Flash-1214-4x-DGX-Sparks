// CPU counterexamples only. No server entry point or flag.
// From engine: c++ -std=c++20 -O2 -I. server/tests/weave_wall_test.cpp -o /tmp/weave_wall_test
#include "server/weave.h"
#ifdef NDEBUG
#error Run this CPU probe with assertions enabled
#endif
#include <cassert>
#include <cstdio>

using namespace srv::weave;

// Synthetic microseconds. A previous maximum is NOT a bound on future work.
// The caller must cover every live decoder through its next enqueue, including
// handoff, drain and any other turns. Unknown coverage disables the extra join.
struct Window {
  uint32_t age, decode, handoff, pair;
  bool covered;

  bool allow(bool enabled = false) const {
    if (!enabled || !covered || !decode || !pair) return false;
    const uint64_t cost = uint64_t(age) + decode + handoff + pair;
    const uint64_t off_gap = cost - pair + pair / 2;
    return cost <= 90000 && cost * 100 <= uint64_t(off_gap) * 105;
  }
};

// Only charge wall time actually spent advancing the owner. Waiting for
// unrelated decodes earns no credit. A nest includes setup through restore.
// Excess time cannot be undone; block further nests for this owner on overrun.
struct Owner {
  uint64_t progress = 0, parked = 0;
  int last = -1;
  bool overrun = false;

  bool admit(int layer, uint32_t bound, bool enabled = false) const {
    return enabled && !overrun && bound && nest_at(1024, true, false, false, false, 8192, layer, 20, last) &&
           parked <= progress && bound <= progress - parked;
  }

  void restore(int layer, uint32_t bound, uint32_t elapsed) {
    last = layer;
    parked += elapsed;
    overrun |= elapsed > bound;
  }
};

static void timed_nests() {
  constexpr double threshold = .192;
  NestClock c;
  assert(!c.due(4, 1, 1, threshold));
  c.finish(1, 1.25, false);
  assert(!c.due(4, 1, 1.499, threshold));
  assert(c.due(4, 1, 1.5, threshold));
  assert(!c.due(3, 1, 2, threshold));
  assert(!c.waited(0, 2, threshold) && !c.waited(1.81, 2, threshold) && c.waited(1.8, 2, threshold));
  c.finish(2, 2.125, true);
  assert(!c.due(8, 5, 3, threshold));

  // Each bit marks a layer boundary with an eligible, already aged short read.
  // A turn taken early spends the following layer's opportunity, including
  // when the original opportunity would have been the last one in the chunk.
  int exercised = 0;
  for (unsigned mask = 0; mask < (1u << 17); ++mask) {
    NestClock clock;
    int reserved = -1, count = 0, advances = 0;
    double now = 1;
    for (int at = 1; at <= 17; ++at) {
      now += .080;
      if (!(mask & (1u << (at - 1)))) continue;
      auto eligible = [&](int layer) { return nest_at(1024, true, false, false, false, 8192, layer, 20, reserved); };
      const bool early = !eligible(at);
      if (early && !(eligible(at + 1) && clock.due(at, reserved, now, threshold))) continue;
      const int next = at + int(early);
      assert(next <= 17 && (reserved < 0 || next - reserved >= kNestGap));
      reserved = next;
      ++count;
      advances += early;
      clock.finish(now, now + .2, early);
      now += .2;
    }
    assert(count <= 5 && advances <= 1);
    exercised += advances;
    if (mask == 0x1ffff) assert(count == 5 && advances == 1);
  }
  assert(exercised > 0);
  std::printf("synthetic aged nest: %d of 131072 masks advanced once\n", exercised);
}

int main() {
  timed_nests();
  // The production helper alone permits 79 ms against a 63 ms reference.
  // serve.cpp has additional eligibility gates, which this probe does not relax.
  assert(tail_slice_end(3, 2304, 20, 0, 90000, 2000, 45000, 32000, true) == 5);
  Window warning{2000, 45000, 0, 32000, true};
  assert(!warning.allow(true));
  Window edge{2000, 72000, 2000, 8000, true};
  assert(!edge.allow() && edge.allow(true));
  edge.pair += 2;
  assert(!edge.allow(true));
  edge.pair = 8000;
  edge.covered = false;
  assert(!edge.allow(true));
  unsigned accepted = 0, attempts = 0;
  for (uint32_t rows = 2049; rows <= 3072; ++rows)
    for (uint32_t decode : {26000u, 38000u, 45000u, 55000u, 63000u, 79000u}) {
      Window w{2000, decode, 0, 2 * (7000 + (346 * rows + 99) / 100), true};
      ++attempts;
      assert(!w.allow());
      accepted += w.allow(true);
    }
  assert(!accepted && attempts == 6144);
  Window overflow{UINT32_MAX, UINT32_MAX, 0, 2, true};
  assert(!overflow.allow(true));
  std::printf("synthetic window %u/%u eligible, 63->79 rejected\n", accepted, attempts);

  for (uint32_t cost : {80000u, 300000u, 600000u}) {
    Owner owner;
    int old_last = -1, before = 0, after = 0;
    for (int layer = 1; layer <= 20; ++layer) {
      owner.progress += 35000;
      if (nest_at(1024, true, false, false, false, 8192, layer, 20, old_last)) {
        old_last = layer;
        ++before;
      }
      assert(!owner.admit(layer, cost));
      if (owner.admit(layer, cost, true)) {
        owner.restore(layer, cost, cost);
        ++after;
      }
      assert(owner.parked <= owner.progress);
    }
    assert(before == 5 && after == (cost == 80000 ? 4 : cost == 300000 ? 1 : 0));
    std::printf("nest %u us: %d -> %d admitted in 20 layers\n", cost, before, after);
  }
  Owner miss;
  miss.progress = 100000;
  assert(!miss.admit(4, 0, true) && miss.admit(4, 80000, true));
  miss.restore(4, 80000, 120000);
  miss.progress += 500000;
  assert(!miss.admit(12, 80000, true));

  // A refusal must leave the short read on the normal weave queue.
  // Even with a fresh 16-row competitor each turn, the 192 ms aging
  // rule picks the waiting 600-row read on the next age-eligible turn.
  // This bounds picks for this trace only, not time spent inside a chunk.
  struct Read {
    int n, pos;
    uint64_t picked;
    double t_chunk;
  };
  for (int phase = 0; phase < 4; ++phase) {
    int served = 0;
    for (int turn = 1; turn <= 4; ++turn) {
      Read reads[] = {{600, 0, 1, 0.0}, {16, 0, 0, 0.25}};
      const int no = phase + turn;
      auto next = aged_read(reads, reads + 2, no, 0.25 - 0.192);
      if (next == reads + 2) next = pick(reads, reads + 2, no);
      if (next == reads) {
        served = turn;
        break;
      }
    }
    assert(served && (phase + served) % 4 == 2);
  }
}
