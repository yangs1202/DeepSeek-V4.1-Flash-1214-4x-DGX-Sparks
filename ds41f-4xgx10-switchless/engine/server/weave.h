// The prefill interleave's decisions (serve.cpp: weave, chunk, run), apart from the server's commands and
// I/O, so that tests/weave_model.cpp runs these same functions through every state of a small universe.
// Plain values only: no clock, no I/O.
#pragma once
#include <algorithm>
#include <cstdint>

namespace srv::weave {

// A span ending at the confirmed restart point is already in KV. A partial hit
// still installs image rows in the model shared by all reads.
constexpr bool needs_image_rows(uint32_t start, uint32_t rows, int pos) {
  return uint64_t(start) + rows > uint64_t(pos);
}

constexpr bool can_interleave(int weave_ms, bool ced, bool owns_images) {
  return weave_ms > 0 && ced && !owns_images;
}

// Advance live ring/carry bounds after a prefill chunk [pos, pos + rows).
// When `skips_carry` is true (local ratio-2 pair compression), carries for
// positions in the chunk were not written, so `clo` advances past the chunk.
constexpr void note_prefilled(int& w, int& clo, int pos, int rows, bool skips_carry) {
  w = std::max(w, pos + rows);
  if (skips_carry) clo = std::max(clo, pos + rows);
}

// Latest valid restart <= cap from a ring ending at `end`, whose ring entries
// are exact for [max(lo, w - 256), end) and carries for [max(clo, w - 16), end).
constexpr int ring_restart(int end, int cap, int lo, int clo, int w) {
  int q = std::min(cap, end);
  if ((q & 1) && q - 1 < std::max(clo, w - 16)) --q;
  return q >= 0 && std::max(0, q - 128) >= std::max(lo, w - 256) ? q : -1;
}

// End layer of a prefill slice starting at `begin`. Scales CED encoder slices down
// as chunk rows grow so large mixed chunks (--weave-rows > 512) keep full GEMM
// width without blowing decode ITL, while skipping layers in `no_yield_mask`
// (Engram producer/consumer boundaries).
constexpr int slice_end(bool ced, bool replay, int begin, int rows, int end_layer, uint64_t no_yield_mask) {
  if (replay) return begin < 30 ? 30 : end_layer;
  if (!ced) return std::min(end_layer, (begin / 10 + 1) * 10);
  const int step = std::clamp(4096 / std::max(rows, 1), 1, 7);
  int end = std::min(end_layer, begin + step);
  while (end < end_layer && ((no_yield_mask >> end) & 1u)) ++end;
  return end;
}

constexpr bool tail_rows(int rows) { return rows >= 2049 && rows <= 3072; }

// Only join two single-layer slices, reserving time for the pending decode
// and keeping Engram pairs intact. Wider pieces require an aged CED read.
constexpr int tail_slice_end(int begin, int rows, int end_layer, uint64_t no_yield_mask,
                             uint32_t budget_us, uint32_t age_us, uint32_t decode_us, uint32_t pair_us,
                             bool aged = false) {
  const int first = slice_end(true, false, begin, rows, end_layer, no_yield_mask);
  if ((!tail_rows(rows) && !(aged && rows > 3072)) || first != begin + 1 || first == end_layer ||
      !budget_us || !decode_us || !pair_us || uint64_t(age_us) + decode_us + pair_us > budget_us)
    return first;
  const int second = slice_end(true, false, first, rows, end_layer, no_yield_mask);
  return second == first + 1 ? second : first;
}

// A length/context stop can require another KV step even on a one-step turn.
constexpr int fair_batch_rows(int total, int next_rows, int left, int room, bool cancelled) {
  const int next = std::max(1, next_rows);
  if (cancelled || next >= std::min(left, room) || next > 16 - total) return 0;
  return total + next;
}

// Pair only within [2,13), between the two mandatory CED Engram pairs.
// The peak observed there may underestimate the cost after the second pair.
constexpr bool fair_batch_start(int begin) { return begin >= 2 && begin <= 11; }

// Charge 4 ms plus 125% of the slowest measured pair.
constexpr int fair_batch_slice_end(int begin, int rows, int end_layer, uint64_t no_yield_mask,
                                   int bs, int decode_rows, uint32_t budget_us, uint32_t age_us,
                                   uint32_t step_us, uint32_t tail_us, uint32_t pair_us, bool aged) {
  const uint64_t guarded = 4000 + (uint64_t(pair_us) * 5 + 3) / 4;
  if (!aged || bs < 3 || bs > 4 || decode_rows < bs || decode_rows > 16 ||
      rows < 2049 || rows > 2816 || end_layer != 20 || !fair_batch_start(begin) ||
      !step_us || !tail_us || !pair_us || guarded > budget_us)
    return slice_end(true, false, begin, rows, end_layer, no_yield_mask);
  return tail_slice_end(begin, rows, end_layer, no_yield_mask, budget_us, age_us,
                        std::max(step_us, tail_us), (uint32_t)guarded);
}

constexpr uint64_t kWaitedEvery = 4;  // every fourth chunk is the longest-waiting read's

// TP4 mixed CED only. Reserve a decode step and the guard before spending
// time on the next non-preemptible Engram pair. Never defer the same turn
// twice: a blocked decoder or an impossible target must not stop the read.
struct FairBudget {
  uint32_t target_us, guard_us, age_us, decode_us;

  uint32_t slack_us() const {
    const uint64_t spent = uint64_t(guard_us) + age_us + decode_us;
    return spent < target_us ? target_us - spent : 0;
  }

  bool decode_first(bool deferred, int rows, uint32_t pair_us_per_row) const {
    return !deferred && uint64_t(std::min(rows, 2048)) * pair_us_per_row > slack_us();
  }

  int rows(int limit, uint32_t pair_us_per_row) const {
    // Below 2048 rows the normal slice grows to multiple layers, so
    // further shrinking no longer reliably reduces the time to yield.
    if (limit <= 2048 || !pair_us_per_row) return limit;
    const uint32_t fit = slack_us() / pair_us_per_row;
    if (fit >= uint32_t(limit)) return limit;
    return std::max(2048, int(fit / 128) * 128);
  }
};

// Keep odd picks for short requests and every fourth pick for the original
// FIFO rule. On the intervening even picks use elapsed wait, not total age.
template <class It>
It aged_read(It first, It last, uint64_t no, double cutoff) {
  if (no % kWaitedEvery != 2) return last;
  It oldest = last;
  for (It it = first; it != last; ++it)
    if (it->t_chunk <= cutoff && (oldest == last || it->t_chunk < oldest->t_chunk)) oldest = it;
  return oldest;
}

// A prompt read in progress, as the decisions see it.
struct Entry {
  uint64_t serial = 0;  // the server's count of reads
  int n = 0, pos = 0;   // the prompt's positions; the next to read
  bool ced = false;     // a CED read: its sampling chunk replays the last `replay` positions its chunks kept
  bool again = true;    // its next chunk comes right after this one, as far as the server can tell
  uint64_t picked = 0;  // the count of chunks given when it last had one
};

// The read that has chunk number `no`, of the reads in progress: the one with the fewest rows left (a short
// prompt is not held up by a long one); every kWaitedEvery-th chunk the one that waited longest for one
// (every read keeps going whatever arrives).
template <class It>
It pick(It first, It last, uint64_t no) {
  It it = first;
  const bool waited = no % kWaitedEvery == 0;
  for (It k = first; k != last; ++k)
    if (waited ? k->picked < it->picked : k->n - k->pos < it->n - it->pos) it = k;
  return it;
}

// The model's prefill state (the Engram lookups started ahead, CED's kept positions) is that of the read
// whose chunk the last prefill command was, up to where that chunk ended.
struct Last {
  uint64_t serial = 0;
  int end = -1;
};

// A read's next prefill command.
struct Piece {
  int rows = 0;
  bool last = false;       // the read's last: it samples
  bool fresh = false;      // it does not go on from the last prefill command (kPfFresh)
  bool lookahead = false;  // the piece after it comes next: its Engram lookups start with this one
  bool more = false;       // the piece after it may not be parted from this one: it is issued at once
};
// Prevent a CED remainder shorter than `replay` (which would force Piece::more = true and run two chunks
// back-to-back without yielding to decode).
inline int ced_chunk_rows(int rem, int cr, int replay) {
  if (rem > cr && rem < cr + replay) {
    const int lead = rem - replay;
    if (lead > 0) return lead;
  }
  return cr;
}

inline Piece piece(const Entry& e, Last& pf, int chunk_rows, int replay) {
  Piece p;
  p.rows = std::min(chunk_rows, e.n - e.pos);
  p.last = e.pos + p.rows == e.n;
  p.fresh = pf.serial != e.serial || pf.end != e.pos;
  pf = {e.serial, e.pos + p.rows};
  const int rest = e.n - e.pos - p.rows;
  // a CED remainder shorter than the replay needs the positions the chunk before it kept
  p.more = rest > 0 && e.ced && rest < replay;
  p.lookahead = rest > 0 && (p.more || e.again);
  return p;
}

// What the loop does with reads in progress: a chunk of one, then a run of the requests decoding (which
// the interleave pauses after weave_ms; nothing, when none decodes), and so on.
struct Sched {
  uint64_t reads = 0;       // reads begun
  uint64_t picks = 0;       // chunks given
  bool decode_due = false;  // a chunk ran since the last run: a run is next, else a chunk (chunk_to)
  Last pf;

  // A read begins. It has waited for a chunk from now on: a new read never passes for the one that waited
  // longest, or reads that keep arriving would take every chunk of the longest-waiting read's.
  void admit(Entry& e) {
    e.serial = ++reads;
    e.picked = picks;
  }
  // The requests decoding had a run (one that a new request cut short does not count), with reads in
  // progress or without: a read that arrives after it has its first chunk before their next.
  void ran() { decode_due = false; }
  // With fair scheduling a stream of new submits must not keep replay's
  // decode_due latched, even when replay itself did not set a deadline.
  void after_run(bool interrupted, bool fair_read_waiting) {
    if (!interrupted || fair_read_waiting) ran();
  }
  // The read that has the next chunk, of chunk_rows rows at most. Its `again`: whether the chunk after
  // that is its own too when nothing arrives.
  template <class It>
  It chunk_to(It first, It last, int chunk_rows) {
    return assign(first, last, pick(first, last, picks + 1), chunk_rows);
  }
  template <class It>
  It assign(It first, It last, It it, int chunk_rows) {
    ++picks;
    it->picked = picks;
    it->pos += chunk_rows;
    it->again = it->pos < it->n && pick(first, last, picks + 1) == it;
    it->pos -= chunk_rows;
    decode_due = true;
    return it;
  }
};

// Turns (--slice) under the interleave: a request's run that the interleave paused after `sampled` tokens
// goes on with what is left of its turn in its next run; without this a run cut every weave_ms would never
// give the requests waiting for a slot their turn.
inline int turn_left(int turn, int slice) { return std::max(1, slice - turn); }
// true: the turn is over (its runs' tokens add up to a turn's)
inline bool turn_spent(int& turn, int slice, int sampled) {
  turn += sampled;
  if (turn < slice) return false;
  turn = 0;
  return true;
}

}  // namespace srv::weave
