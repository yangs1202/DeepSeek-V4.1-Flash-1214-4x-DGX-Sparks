// c++ -std=c++20 -O2 -I engine engine/server/tests/fork_anchor_test.cpp
#include "server/snap.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <set>

using namespace srv;
constexpr int p = 11658, n = 32768, every = 1024, a = 11264;
static_assert(fork_anchor(p, n, every, 0, 0) == a);
static_assert(fork_anchor(a, a + 128, every, 2, a) == a);
static_assert(fork_anchor(p, p + 127, every, 0, p) == -1);
static_assert(fork_anchor(p, n, every, 2, a - 1) == -1);
static_assert(fork_anchor(p, n, 1023, 0, p) == -1);
static_assert(fork_anchor(127, n, 64, 0, p) == -1);
static_assert(retained_anchor(a, a) == a && retained_anchor(a, a - 1) == -1);
static_assert(keep_snap(a, p + 128, every, -1) && !keep_snap(a, n, every, -1));
static_assert(keep_snap(a, n, every, retained_anchor(a, p)));

// Snapshot-only restart with enough store space. Each child becomes the next base.
int replay(bool on) {
  std::set<int> snaps;
  int loss = 0;
  for (int turn = 0; turn <= 4; ++turn) {
    const int common = turn == 4 ? 13600 : p;  // move past the old exception
    int q = 0;
    for (int sn : snaps)
      if (sn <= common) q = sn;
    if (turn && turn <= 3) {
      std::printf("on=%d fork=%d q=%d recompute=%d\n", on, turn, q, common - q);
      loss += common - q;
    }
    const int anchor = on && turn ? fork_anchor(common, n, every, 2, n) : -1;
    snaps.erase(snaps.upper_bound(q), snaps.end());
    for (int pos = q; pos < n; pos += 4096) {
      int32_t out[16];
      const int count = prefill_snaps(out, pos, std::min(4096, n - pos), n, every, true, anchor);
      snaps.insert(out, out + count);
      if (!snaps.empty() && *snaps.rbegin() > n) std::abort();
    }
    std::erase_if(snaps, [&](int sn) { return !keep_snap(sn, n, every, anchor); });
    for (int sn = every; sn <= n; sn += every)
      if (snaps.count(sn) != (sn == anchor || keep_snap(sn, n, every, -1))) std::abort();
  }
  return loss;
}

int main() {
  int32_t out[16];
  if (prefill_snaps(out, 0, a, n, every, true, a) != 3 || out[2] != a) return 1;  // cold fork
  if (prefill_snaps(out, 0, n, n, every, false, a) != 16 || out[15] != 16 * every) return 1;
  // A paired chunk can fill the command without the optional window.
  int32_t baseline[16];
  if (prefill_snaps(baseline, 0, n, n, every, true, -1) != 16 || baseline[15] != n) return 1;
  if (prefill_snaps(out, 0, n, n, every, true, a) != 16) return 1;
  for (int i = 0; i < 16; ++i)
    if (out[i] != baseline[i]) return 1;
  const int off = replay(false), on = replay(true);
  std::printf("prefix recompute off=%d on=%d\n", off, on);
  return off != 10398 || on != 4254;
}
