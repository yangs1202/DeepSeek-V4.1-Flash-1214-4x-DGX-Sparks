#pragma once
#include <cstddef>
#include <cstdint>

namespace srv {

constexpr int kReplay = 128;  // CED's decoder replay

// Only a periodic, carry-free window. Never move the restart chosen for this read.
// Mark even a currently dense window so that it survives as the child grows.
constexpr int fork_anchor(int p, int n, int every, int exact, int src_pf) {
  if (every <= 0 || (every & 1) || n - p < kReplay) return -1;
  const int a = p / every * every;
  return a >= kReplay && (exact < 2 || a <= src_pf) ? a : -1;
}

// state_drop keeps windows through q, inclusive.
constexpr int retained_anchor(int anchor, int q) { return anchor <= q ? anchor : -1; }

// The window snapshots a session keeps, by their distance d from its history's end E: every one (each
// `every` positions) while d < 8 * every; further back those at multiples of every * 2^k, k = 1, 2, ...
// as d passes 8, 16, 32, ... times every. That is four per doubling of d: a restart d positions before
// the end re-prefills at most d / 3 positions from the snapshot below it (at most a third of what the
// client dropped), and a session holds O(log E) snapshots (28 at 250k positions, not 245). As E grows
// the multiples coarsen, so a snapshot dropped once is never wanted again.
constexpr bool keep_snap(int s, int E, int every, int anchor) {
  if (s == anchor) return true;
  const int64_t d = (int64_t)E - s, dense = 8ll * every;
  if (d < dense) return true;
  int64_t g = 2ll * every;
  for (int64_t lim = 2 * dense; d >= lim; lim *= 2) g *= 2;
  return s % g == 0;
}

// The sliced and unsliced commands have the same bounded, ordered snapshot list.
template <std::size_t N>
int prefill_snaps(int32_t (&out)[N], int pos, int rows, int n, int every, bool thin, int anchor) {
  int count = 0, extra = -1;
  for (int sn = (pos / every + 1) * every; sn <= pos + rows && count < (int)N; sn += every) {
    if (sn < kReplay) continue;
    if (!thin || keep_snap(sn, n, every, -1)) out[count++] = sn;
    else if (sn == anchor) extra = count;
  }
  // Never displace a regular window, especially the one at the prompt end.
  if (extra >= 0 && count < (int)N) {
    for (int i = count; i > extra; --i) out[i] = out[i - 1];
    out[extra] = anchor;
    ++count;
  }
  return count;
}

}  // namespace srv
