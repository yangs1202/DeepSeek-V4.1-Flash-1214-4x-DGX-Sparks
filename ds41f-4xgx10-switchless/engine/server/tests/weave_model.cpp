// The prefill interleave's decisions (server/weave.h), model checked: the functions serve.cpp calls, run
// breadth-first through every state a small universe reaches, against an environment that does its worst
// (requests arrive and cancel at any time, between any two steps of the loop). Beside the state the checker carries
// ghosts of what the model keeps between prefill commands (model/prefill.cu: the Engram lookups started
// ahead, matched by position and rows only; CED's kept positions) with the read each came from, which the
// model itself does not know.
//   c++ -std=c++17 -O2 -I engine -o /tmp/weave_model engine/server/tests/weave_model.cpp && /tmp/weave_model
//   python3 engine/server/tests/weave_mutants.py     # each deliberate bug in weave.h must fail this
//
// Invariants, at every state:
//   1  a chunk never takes Engram lookups that were started for another read
//   2  a read's sampling chunk finds the last kReplay positions kept, each by that read (else the model dies,
//      or replays another prompt's rows)
//   3  the requests decoding have a run after every chunk (their pause is one chunk)
//   4  with reads in progress a chunk follows every run: reads keep going, and one that arrives while
//      requests decode has its first chunk before their next run
//   5  no read waits more than kMaxWait chunks for one, whatever arrives
//   6  two chunks in a row never both pass over the read with the fewest rows left
//   7  when nothing arrived since the last chunk: lookups started ahead are used, and a chunk that goes on
//      from the one before has them
//   8  a chunk is held to the one before it only when the replay needs it (the others wait one chunk)
// and from every state, once the environment keeps still, every read ends within the chunks it has left
// and a run after each.
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "server/weave.h"

using srv::weave::Entry;
using srv::weave::Piece;
using srv::weave::Sched;

// The universe. A chunk of 4 rows and a replay of 2 give every kind of read the real sizes (8,192 and 128) do.
constexpr int kChunk = 4, kReplay = 2;
constexpr int kMaxReads = 4;  // contention, and reads that are neither the shortest nor the longest-waiting
struct Spec {
  int n;
  bool ced;
};
// reads that take turns: one chunk and a remainder shorter than the replay (not parted from it); one chunk
// and a remainder of exactly the replay (a chunk of its own); two chunks and a short remainder
constexpr Spec kReads[] = {{5, true}, {6, true}, {9, true}};
// reads that run whole on arrival: a short one without CED, one chunk, and one with images (two chunks and
// a remainder: serve.cpp whole() never gives it turns)
constexpr Spec kWhole[] = {{1, false}, {4, true}, {9, true}};
// lowered until the search failed, then raised by one (with 3 reads: 8): every kWaitedEvery-th chunk goes
// to the read that waited longest, and each of the others in progress may be before it
constexpr int kMaxWait = (kMaxReads - 1) * srv::weave::kWaitedEvery;

struct Lookup {  // the model's pending lookups (one set at most is pending)
  bool on = false;
  uint64_t owner = 0;
  int pos = 0, rows = 0;
};
struct Node {
  Sched s;
  std::vector<Entry> reads;
  // ghosts
  Lookup la;
  int ced_end = -1;
  int kept_pos[kReplay] = {-1, -1};
  uint64_t kept_by[kReplay] = {0, 0};
  bool quiet = false;  // nothing arrived or was cancelled since the last chunk
  int chunks_since_run = 0, runs_since_chunk = 0;
  std::vector<int> waited;    // per read: chunks given to others since its last
  uint64_t passed_over = 0;   // the shortest read, when the last chunk passed over it
  std::string trace;
};

int fails = 0;
void fail(const Node& nd, int inv, const char* what) {
  if (fails++ < 5) std::printf("INVARIANT %d violated: %s\n  trace:%s\n", inv, what, nd.trace.c_str());
}

// What model/prefill.cu does with a prefill command, with the ghosts' owners.
void model_prefill(Node& nd, const Entry& e, const Piece& p, bool in_turn) {
  // Model::prefill_fresh drops the pending lookups; else they are matched by position and rows
  const bool match = !p.fresh && nd.la.on && nd.la.pos == e.pos && nd.la.rows == p.rows;
  if (p.fresh) nd.ced_end = -1;
  if (match && nd.la.owner != e.serial) fail(nd, 1, "a chunk took another read's Engram lookups");
  if (in_turn && nd.quiet) {
    if (nd.la.on && !match) fail(nd, 7, "lookups started ahead were not used, though nothing arrived");
    if (!p.fresh && !match) fail(nd, 7, "a chunk went on from the one before without its lookups, though nothing arrived");
  }
  nd.la.on = false;
  const int a = e.pos, end = e.pos + p.rows;
  if (e.ced && a != nd.ced_end)
    for (int i = 0; i < kReplay; ++i) nd.kept_pos[i] = -1;
  nd.ced_end = e.ced ? end : -1;
  if (e.ced) {
    for (int q = std::max(a, end - kReplay); q < end; ++q) nd.kept_pos[q % kReplay] = q, nd.kept_by[q % kReplay] = e.serial;
    if (p.last)
      for (int q = e.n - kReplay; q < e.n; ++q) {
        if (nd.kept_pos[q % kReplay] != q) fail(nd, 2, "the sampling chunk's replay misses a kept position (the model dies)");
        else if (nd.kept_by[q % kReplay] != e.serial) fail(nd, 2, "the replay reads a position another read kept");
      }
  }
  if (p.lookahead) {
    const int rest = e.n - end;
    if (rest <= 0) fail(nd, 7, "lookups started ahead past the prompt's end");
    nd.la = {true, e.serial, end, std::min(kChunk, rest)};
  }
}

// serve.cpp chunk(): the read's next piece, and those that may not be parted from it. True: the read is over.
bool chunk(Node& nd, Entry& e, bool in_turn, bool step_path = false) {
  for (;;) {
    const Piece p = srv::weave::piece(e, nd.s.pf, kChunk, kReplay);
    if (p.rows < 1 || e.pos + p.rows > e.n) fail(nd, 2, "a piece outside the prompt");
    if (!step_path) model_prefill(nd, e, p, in_turn);  // a short remainder as a decode step leaves the prefill state
    e.pos += p.rows;
    if (e.pos == e.n) return true;
    if (p.more && e.n - e.pos >= kReplay) fail(nd, 8, "a chunk held to the one before it without need");
    if (!p.more) return false;
  }
}

// serve.cpp run(): the requests decoding have a run (nothing, when none decodes). A run that a new request
// cuts short changes nothing here: it is that request's arrival, and the run is still next.
void run(Node& nd) {
  nd.s.ran();
  if (!nd.reads.empty() && ++nd.runs_since_chunk > 1) fail(nd, 4, "two runs without a chunk between, with reads in progress");
  nd.runs_since_chunk = 1;
  nd.chunks_since_run = 0;
}

// serve.cpp weave(): one round of the loop with reads in progress.
void round(Node& nd) {
  if (nd.s.decode_due) return run(nd);
  // the shortest read, when there is one alone
  int u = 0, ties = 0;
  for (size_t i = 0; i < nd.reads.size(); ++i) {
    const int a = nd.reads[i].n - nd.reads[i].pos, b = nd.reads[u].n - nd.reads[u].pos;
    if (a < b) u = (int)i, ties = 0;
    else if (a == b && (int)i != u) ++ties;
  }
  const auto it = nd.s.chunk_to(nd.reads.begin(), nd.reads.end(), kChunk);
  const int k = (int)(it - nd.reads.begin());
  if (ties == 0 && k != u) {
    if (nd.passed_over == nd.reads[u].serial) fail(nd, 6, "two chunks in a row passed over the read with the fewest rows left");
    nd.passed_over = nd.reads[u].serial;
  } else {
    nd.passed_over = 0;
  }
  for (size_t i = 0; i < nd.reads.size(); ++i)
    if ((int)i == k) nd.waited[i] = 0;
    else if (++nd.waited[i] > kMaxWait) fail(nd, 5, "a read waited more than kMaxWait chunks");
  if (++nd.chunks_since_run > 1) fail(nd, 3, "two chunks without a run between");
  nd.runs_since_chunk = 0;
  const bool over = chunk(nd, *it, true);
  nd.quiet = true;
  if (over) nd.reads.erase(it), nd.waited.erase(nd.waited.begin() + k);
}

// The visited set's key: what future behaviour or an invariant reads, with the unbounded counters (serials,
// the count of chunks) as the code reads them: serials by equality, `picked` by order, the count modulo
// kWaitedEvery (quotient_holds checks that nothing else of them matters).
using Key = std::vector<int>;
Key key(const Node& nd) {
  Key k;
  auto who = [&](uint64_t serial) {  // a serial as the read that has it (-1: none in progress)
    for (size_t i = 0; i < nd.reads.size(); ++i)
      if (nd.reads[i].serial == serial) return (int)i;
    return -1;
  };
  k.push_back((int)(nd.s.picks % srv::weave::kWaitedEvery));
  k.push_back(nd.s.decode_due);
  const int pf = who(nd.s.pf.serial);
  k.push_back(pf), k.push_back(pf < 0 ? -1 : nd.s.pf.end);
  for (const Entry& e : nd.reads) {
    int rank = 0;  // its `picked` among the reads'
    for (const Entry& x : nd.reads) rank += x.picked < e.picked;
    k.insert(k.end(), {e.n, e.pos, e.ced, e.again, rank});
  }
  k.push_back(-2);
  k.insert(k.end(), {nd.la.on, nd.la.on ? who(nd.la.owner) : -1, nd.la.on ? nd.la.pos : 0, nd.la.on ? nd.la.rows : 0});
  k.push_back(nd.ced_end);
  for (int i = 0; i < kReplay; ++i) k.push_back(nd.kept_pos[i]), k.push_back(nd.kept_pos[i] < 0 ? -1 : who(nd.kept_by[i]));
  k.push_back(nd.quiet), k.push_back(nd.chunks_since_run), k.push_back(nd.runs_since_chunk);
  k.insert(k.end(), nd.waited.begin(), nd.waited.end());
  k.push_back(nd.passed_over ? who(nd.passed_over) : -1);
  return k;
}

// The environment's moves from a state, and the loop's own round.
std::vector<Node> successors(const Node& nd) {
  std::vector<Node> out;
  auto next = [&](const std::string& label) -> Node& {
    out.push_back(nd);
    out.back().trace += " " + label;
    return out.back();
  };
  if ((int)nd.reads.size() < kMaxReads)
    for (const Spec& sp : kReads) {  // a long read arrives: serve.cpp start(), begin()
      Node& x = next("arrive" + std::to_string(sp.n));
      Entry e;
      e.n = sp.n, e.ced = sp.ced;
      x.s.admit(e);
      if (e.picked != x.s.picks || e.serial == 0) fail(x, 5, "a read admitted without its place in the waiting order");
      x.reads.push_back(e), x.waited.push_back(0);
      x.quiet = false;
    }
  for (const Spec& sp : kWhole)  // a read that runs whole arrives: start(), then its chunks at once
    for (int step = 0; step < (sp.ced ? 1 : 2); ++step) {
      Node& x = next("whole" + std::to_string(sp.n) + (step ? "step" : ""));
      Entry e;
      e.n = sp.n, e.ced = sp.ced;
      x.s.admit(e);
      x.quiet = false;
      while (!chunk(x, e, false, step)) {
      }
    }
  for (size_t i = 0; i < nd.reads.size(); ++i) {  // a read is cancelled between its chunks: sweep()
    Node& x = next("cancel" + std::to_string(i));
    x.reads.erase(x.reads.begin() + (long)i), x.waited.erase(x.waited.begin() + (long)i);
    x.quiet = false;
  }
  if (nd.reads.empty()) run(next("run"));  // serve.cpp loop(): no read in progress
  else round(next("round"));
  return out;
}

// From nd with a still environment: every read ends within its chunks and a run after each.
void converges(const Node& from) {
  Node nd = from;
  int chunks = 0;
  for (const Entry& e : nd.reads) chunks += (e.n - e.pos + kChunk - 1) / kChunk;
  int rounds = 0;
  while (!nd.reads.empty() && rounds <= 2 * chunks) round(nd), ++rounds;
  if (!nd.reads.empty()) fail(from, 0, "the reads did not end within their chunks and a run after each");
}

// The key's quotient: random histories, and beside each the same one with every serial and count shifted;
// the decisions must be the same.
bool quotient_holds() {
  std::mt19937 rng(1);
  for (int walk = 0; walk < 2000; ++walk) {
    Node a, b;
    b.s.reads = 1000 + rng() % 1000, b.s.picks = srv::weave::kWaitedEvery * (1 + rng() % 1000);
    b.s.pf.serial = b.s.reads;  // a read long gone
    for (int i = 0; i < 60; ++i) {
      const std::vector<Node> sa = successors(a), sb = successors(b);
      if (sa.size() != sb.size()) return false;
      const size_t m = rng() % sa.size();
      a = sa[m], b = sb[m];
      a.trace.clear(), b.trace.clear();
      if (key(a) != key(b)) return false;
    }
  }
  return true;
}

// Turns under the interleave: every way of cutting a turn into runs ends it once its tokens add up to a
// turn's, and each run may decode a token at least.
bool turns() {
  constexpr int kSlice = 4;
  for (int cuts = 0; cuts < 1 << 8; ++cuts) {
    int turn = 0, total = 0;
    for (int i = 0; i < 8; ++i) {
      const int left = srv::weave::turn_left(turn, kSlice);
      if (left < 1 || left > kSlice - turn) return false;
      const int sampled = 1 + (cuts >> i & 1) * (left - 1);  // one token, or all that is left
      total += sampled;
      if (srv::weave::turn_spent(turn, kSlice, sampled)) {
        if (total != kSlice || turn != 0) return false;
        total = 0;
      } else if (total >= kSlice || turn != total) {
        return false;
      }
    }
  }
  return true;
}

bool ced_boundaries() {
  constexpr int kCr = 1088, kRep = 128;
  for (int n : {128, 256, 512, 513, 639, 640, 1088, 1089, 1150, 1215, 1216, 2176, 2177, 2303, 2304, 3500}) {
    Entry e{};
    e.serial = 1;
    e.n = n;
    e.pos = 0;
    e.ced = true;
    srv::weave::Last pf{};
    int steps = 0;
    while (e.pos < e.n) {
      const int cr = srv::weave::ced_chunk_rows(e.n - e.pos, kCr, kRep);
      const Piece p = srv::weave::piece(e, pf, cr, kRep);
      if (p.rows < 1 || p.rows > kCr || p.more) return false;
      e.pos += p.rows;
      if (++steps > 16) return false;
    }
    if (e.pos != e.n) return false;
  }
  return true;
}

// Same span decisions as the image upload and whole-read guards.
static bool image_turns() {
  using namespace srv::weave;
  const auto eligible = [](int restart, bool appended) {
    const bool installed = needs_image_rows(20, 100, restart) ||
                           (appended && needs_image_rows(500, 60, restart));
    return can_interleave(100, true, installed);
  };
  return eligible(120, false) && eligible(300, false) && !eligible(119, false) &&
         !eligible(0, false) && !eligible(120, true) && !eligible(559, true) &&
         eligible(560, true) && !can_interleave(0, true, false) &&
         !can_interleave(100, false, false) && can_interleave(100, true, false);
}

// Local-pair prefill chunks skip per-row carry writes; odd rewinds into them must step back to even.
static bool local_pair_rewind() {
  using namespace srv::weave;
  int w = 0, clo = 0;
  note_prefilled(w, clo, 0, 1024, /*skips_carry=*/true);
  if (w != 1024 || clo != 1024) return false;
  if (ring_restart(1024, 1023, 0, clo, w) != 1022) return false;
  if (ring_restart(1024, 1024, 0, clo, w) != 1024) return false;
  note_prefilled(w, clo, 1024, 32, /*skips_carry=*/false);
  if (w != 1056 || clo != 1024) return false;
  if (ring_restart(1056, 1055, 0, clo, w) != 1055) return false;
  return true;
}

// Scaled CED slice boundaries preserve [0,7)[7,15)[15,20) at rows<=512 and skip Engram layers.
static bool slice_boundaries() {
  using namespace srv::weave;
  constexpr uint64_t kMask = (1ull << 1) | (1ull << 14);
  if (slice_end(true, false, 0, 512, 20, kMask) != 7) return false;
  if (slice_end(true, false, 7, 512, 20, kMask) != 15) return false;
  if (slice_end(true, false, 15, 512, 20, kMask) != 20) return false;
  if (slice_end(true, false, 0, 12288, 20, kMask) != 2) return false;
  if (slice_end(true, false, 13, 12288, 20, kMask) != 15) return false;
  if (slice_end(false, true, 20, 128, 40, kMask) != 30) return false;
  if (slice_end(false, true, 30, 128, 40, kMask) != 40) return false;
  for (int rows : {1, 64, 512, 2048, 4096, 12288, 16384}) {
    int l = 0, iters = 0;
    while (l < 20) {
      int next = slice_end(true, false, l, rows, 20, kMask);
      if (next <= l || next > 20 || (next < 20 && ((kMask >> next) & 1u))) return false;
      l = next;
      if (++iters > 20) return false;
    }
  }
  return true;
}

static bool tail_slices() {
  using namespace srv::weave;
  constexpr uint64_t kMask = (1ull << 1) | (1ull << 14);
  for (int rows : {2049, 3072}) {
    int baseline = 0, paired = 0;
    for (int l = 0; l < 20; ++baseline) {
      const int normal = slice_end(true, false, l, rows, 20, kMask);
      if (normal <= l || tail_slice_end(l, rows, 20, kMask, 100, 11, 40, 50) != normal) return false;
      l = normal;
    }
    for (int l = 0; l < 20; ++paired) {
      const int next = tail_slice_end(l, rows, 20, kMask, 100, 10, 40, 50);
      if (next <= l || next > l + 2 || next > 20 || ((kMask >> next) & 1u)) return false;
      l = next;
    }
    if (baseline != 18 || paired != 11) return false;
  }
  for (int rows : {0, 512, 2048, 3073, 4096})
    if (tail_slice_end(2, rows, 20, kMask, 100, 0, 40, 50) != slice_end(true, false, 2, rows, 20, kMask))
      return false;
  if (tail_slice_end(2, 2500, 20, kMask, 0, 0, 40, 50) != 3 ||
      tail_slice_end(2, 2500, 20, kMask, 100, 0, 0, 50) != 3 ||
      tail_slice_end(2, 2500, 20, kMask, 100, 0, 40, 0) != 3 ||
      tail_slice_end(2, 2500, 20, kMask, 100, UINT32_MAX, 40, 50) != 3) return false;
  // Slack changes between slices. A masked second boundary must not extend a pair to three layers.
  return tail_slice_end(2, 2500, 20, kMask, 100, 0, 40, 50) == 4 &&
         tail_slice_end(4, 2500, 20, kMask, 100, 11, 40, 50) == 5 &&
         tail_slice_end(5, 2500, 20, kMask, 100, 9, 40, 50) == 7 &&
         tail_slice_end(12, 2500, 20, kMask, 100, 0, 40, 50) == 13 &&
         tail_slice_end(13, 2500, 20, kMask, 100, 0, 40, 50) == 15 &&
         tail_slice_end(19, 2500, 20, kMask, 100, 0, 40, 50) == 20;
}

static bool fair_turns() {
  using namespace srv::weave;
  const FairBudget single{96000, 6000, 0, 26000}, batch{96000, 6000, 0, 38000};
  if (single.rows(7680, 8) != 7680 || batch.rows(7680, 8) != 6400 ||
      batch.rows(512, 8) != 512 || batch.rows(7680, 10) != 5120) return false;
  const FairBudget late{96000, 6000, 40000, 38000};
  if (!late.decode_first(false, 7680, 8) || late.decode_first(true, 7680, 8) ||
      late.decode_first(false, 128, 8) || late.rows(7680, 8) != 2048) return false;
  const FairBudget impossible{30000, UINT32_MAX, UINT32_MAX, 38000};
  if (impossible.slack_us() || impossible.decode_first(true, 7680, UINT32_MAX)) return false;

  // Keep the original every-fourth FIFO and short odd turns. Even with
  // new short arrivals the aged long read can advance on the second turn.
  struct Read : Entry { double t_chunk; };
  std::vector<Read> q(3);
  Sched s;
  s.decode_due = true;
  s.after_run(true, false);
  if (!s.decode_due) return false;
  s.after_run(true, true);
  if (s.decode_due) return false;
  for (auto& r : q) s.admit(r);
  q[0].n = 30000; q[0].t_chunk = 1.0;
  q[1].n = 40000; q[1].t_chunk = 0.5;
  q[2].n = 300; q[2].t_chunk = 1.2;
  auto b = q.begin(), e = q.end();
  if (aged_read(b, e, 2, 0.49) != e || aged_read(b, e, 2, 0.5) != b + 1) return false;
  for (int turn = 1; turn <= 4; ++turn) {
    const auto aged = aged_read(b, e, turn, 1.0);
    if ((aged != e) != (turn == 2)) return false;
    auto it = aged == e ? s.chunk_to(b, e, 128) : s.assign(b, e, aged, 128);
    if (it != b + (turn % 2 ? 2 : turn == 2 ? 1 : 0) ||
        it->picked != uint64_t(turn) || !s.decode_due) return false;
    it->pos += 128;
    it->t_chunk = 1.3;
    s.after_run(true, true);
    if (s.decode_due) return false;
  }
  // Changing caps between pieces must never strand a short CED replay.
  for (int n = 128; n < 33000; ++n) {
    Entry r;
    r.ced = true;
    r.n = n;
    Last pf;
    for (int i = 0; r.pos < n; ++i) {
      const int cap = (i % 2 ? late : batch).rows(7680, 8);
      const auto p = piece(r, pf, ced_chunk_rows(n - r.pos, cap, 128), 128);
      if (p.rows < 128 || p.rows > cap || p.more || p.last != (r.pos + p.rows == n)) return false;
      r.pos += p.rows;
    }
  }
  constexpr uint64_t mask = (1ull << 1) | (1ull << 14);
  return tail_slice_end(2, 6400, 20, mask, 90000, 0, 38000, 52000, true) == 4 &&
         tail_slice_end(2, 6400, 20, mask, 90000, 1, 38000, 52000, true) == 3 &&
         tail_slice_end(12, 6400, 20, mask, 90000, 0, 38000, 52000, true) == 13;
}

// Deterministic policy comparison, not a GPU benchmark. Two decoders
// stay runnable. Assume 4 us per row/layer and one 38 ms step per yield.
static bool fair_replay() {
  using namespace srv::weave;
  constexpr uint64_t mask = (1ull << 1) | (1ull << 14);
  const FairBudget budget{96000, 6000, 0, 38000};
  int baseline = 0;
  for (bool fair : {false, true}) {
    int turns = 0, peak = 0, chunks = 0, misses = 0;
    for (int rem = 146847; rem > 0; ++chunks) {
      const int cap = fair ? budget.rows(7680, 8) : 7680;
      const int rows = std::min(rem, ced_chunk_rows(rem, cap, 128));
      const int before = turns;
      for (int l = 0; l < 20;) {
        const bool aged = fair && (turns - before) * 38000 >= 192000;
        const bool tail = rem == rows && chunks && tail_rows(rows);
        const int end = l && (aged || tail)
            ? tail_slice_end(l, rows, 20, mask, 90000, 0, 38000, rows * 8, aged)
            : slice_end(true, false, l, rows, 20, mask);
        if (end <= l || end > 20 || ((mask >> end) & 1u)) return false;
        const int gap = (end - l) * rows * 4 + 38000;
        peak = std::max(peak, gap);
        if (gap > 96000) ++misses;
        ++turns;
        l = end;
      }
      rem -= rows;
    }
    std::printf("synthetic fair=%d chunks=%d turns=%d peak_us=%d encoder_wait_us=%d misses=%d\n",
                int(fair), chunks, turns, peak, turns * 38000, misses);
    if (!fair) baseline = turns;
    else if (turns >= baseline || peak > 90000) return false;
  }
  return true;
}

// DSGB10_PF_ENGRAM_YIELD: no layer is held back. Above 2048 rows every slice is one layer, the
// Engram layers 1 and 14 included, and the widest slice is the normal step. Off keeps the mask.
static bool engram_yield_slices() {
  using namespace srv::weave;
  constexpr uint64_t kMask = (1ull << 1) | (1ull << 14);
  if (no_yield_layers(false, kMask) != kMask || no_yield_layers(true, kMask) != 0) return false;
  const uint64_t open = no_yield_layers(true, kMask);
  if (slice_end(true, false, 0, 12288, 20, open) != 1 || slice_end(true, false, 1, 12288, 20, open) != 2 ||
      slice_end(true, false, 13, 12288, 20, open) != 14 || slice_end(true, false, 14, 12288, 20, open) != 15 ||
      slice_end(true, false, 12, 2048, 20, open) != 14 || slice_end(true, false, 7, 512, 20, open) != 14 ||
      slice_end(false, true, 20, 128, 40, open) != 30 || slice_end(false, false, 10, 64, 40, open) != 20)
    return false;
  // A tail join waits for a measured slice holding an Engram layer (serve.cpp tail_end).
  if (covers_layers(kMask, 0, 1) || !covers_layers(kMask, 1, 2) || !covers_layers(kMask, 0, 2) ||
      covers_layers(kMask, 2, 14) || !covers_layers(kMask, 13, 15) || covers_layers(kMask, 15, 20) ||
      covers_layers(kMask, 3, 3))
    return false;
  for (int rows : {1, 64, 512, 2048, 2049, 3072, 4096, 8192, 12288, 16384}) {
    int on = 0, off = 0, widest_on = 0, widest_off = 0;
    bool at1 = false, at14 = false;
    for (int l = 0; l < 20; ++on) {
      const int next = slice_end(true, false, l, rows, 20, open);
      if (next <= l || next > 20 || on > 20) return false;
      widest_on = std::max(widest_on, next - l);
      at1 |= next == 1, at14 |= next == 14;
      l = next;
    }
    for (int l = 0; l < 20; ++off) {
      const int next = slice_end(true, false, l, rows, 20, kMask);
      widest_off = std::max(widest_off, next - l);
      l = next;
    }
    if (widest_on != std::clamp(4096 / rows, 1, 7) || on < off) return false;
    if (rows > 2048 && (on != 20 || !at1 || !at14 || off != 18 || widest_off != 2)) return false;
  }
  // Tail joins may now pair any two layers, but never three.
  for (int rows : {2049, 2500, 3072}) {
    int paired = 0;
    for (int l = 0; l < 20; ++paired) {
      const int next = tail_slice_end(l, rows, 20, open, 100, 10, 40, 50);
      if (next != std::min(20, l + 2)) return false;
      l = next;
    }
    if (paired != 10) return false;
  }
  return tail_slice_end(13, 2500, 20, open, 100, 11, 40, 50) == 14 &&
         tail_slice_end(0, 6400, 20, open, 90000, 0, 38000, 52000, true) == 2 &&
         tail_slice_end(0, 6400, 20, open, 90000, 1, 38000, 52000, true) == 1;
}

// DSGB10_PF_NEST: which chunk is set aside for a short read, where, and how often. The synthetic part
// uses the production costs (a layer of 8192 rows 35 ms, a decode step 45 ms, a nested read 300 ms)
// with a short read always waiting, the worst case for the long chunk.
static bool nest_policy() {
  using namespace srv::weave;
  constexpr int kCap = 1024;
  if (nest_at(0, true, false, false, false, 8192, 5, 20, -1)) return false;        // off
  if (!nest_at(kCap, true, false, false, false, 8192, 1, 20, -1)) return false;    // after its first slice
  if (nest_at(kCap, true, false, false, false, 8192, 0, 20, -1)) return false;     // never before it began
  if (nest_at(kCap, false, false, false, false, 8192, 10, 40, -1) ||               // an exact pass
      nest_at(kCap, true, true, false, false, 8192, 25, 40, -1) ||                 // the replay
      nest_at(kCap, true, false, true, false, 8192, 5, 20, -1) ||                  // a pair
      nest_at(kCap, true, false, false, true, 8192, 5, 20, -1))                    // cancelled: it just ends
    return false;
  if (nest_at(kCap, true, false, false, false, kCap, 5, 20, -1) ||                 // no longer than the read
      !nest_at(kCap, true, false, false, false, kCap + 1, 5, 20, -1))
    return false;
  if (!nest_at(kCap, true, false, false, false, 8192, 20 - kNestLeft, 20, -1) ||   // layers left
      nest_at(kCap, true, false, false, false, 8192, 20 - kNestLeft + 1, 20, -1))
    return false;
  if (nest_at(kCap, true, false, false, false, 8192, 5 + kNestGap - 1, 20, 5) ||   // layers since the last one
      !nest_at(kCap, true, false, false, false, 8192, 5 + kNestGap, 20, 5))
    return false;
  if (nest_fits(kCap, 0) || !nest_fits(kCap, 1) || !nest_fits(kCap, kCap) || nest_fits(kCap, kCap + 1) ||
      nest_fits(0, 1))
    return false;
  if (nest_at(kCap, true, false, false, false, 8192, 5 + 2 * kNestGap - 1, 20, 5, 2) ||  // for each read of the last one
      !nest_at(kCap, true, false, false, false, 8192, 5 + 2 * kNestGap, 20, 5, 2) ||
      !nest_at(kCap, true, false, false, false, 8192, 5 + kNestGap, 20, 5, 0))           // none ran then: as for one
    return false;
  if (!nest_at(kCap, true, false, false, false, 8192, 12, 20, 5, 1, kNestChunk - 1) ||   // reads inside one chunk
      nest_at(kCap, true, false, false, false, 8192, 12, 20, 5, 1, kNestChunk))
    return false;
  if (!nest_more(0, 0) || !nest_more(kNestRun - 1, kNestRun - 1) || nest_more(kNestRun, kNestRun) ||
      !nest_more(1, kNestChunk - 1) || nest_more(1, kNestChunk))
    return false;
  // `burst`: a short read always waits (kNestRun run each time); else one arrives at each boundary.
  for (const bool burst : {false, true}) {
    int own_ms = 0, nested_ms = 0, nests = 0, last = -1, ran = 1, longest_wait_ms = 0, since_ms = 0;
    for (int layer = 0; layer < 20;) {
      own_ms += 35 + 45, since_ms += 35 + 45;
      ++layer;
      if (layer < 20 && nest_at(kCap, true, false, false, false, 8192, layer, 20, last, ran, nests)) {
        longest_wait_ms = std::max(longest_wait_ms, since_ms);
        ran = 0;
        do nested_ms += 300, ++nests, ++ran;
        while (burst && nest_more(ran, nests));
        last = layer, since_ms = 0;
      }
    }
    // The chunk keeps at least half of the time (1,600 ms for the whole chunk without nesting), and a
    // short read waits kNestGap slices for each read of the last nest at most.
    std::printf("synthetic nest burst=%d chunk_ms=%d nested_ms=%d nests=%d longest_wait_ms=%d\n", burst, own_ms,
                nested_ms, nests, longest_wait_ms);
    if (nests != kNestChunk || 2 * own_ms < own_ms + nested_ms ||
        longest_wait_ms != (burst ? kNestRun : 1) * kNestGap * (35 + 45))
      return false;
  }
  return true;
}

// The fair budget on one layer's cost. Fixed costs from the production regression (7 ms + 3.46 us
// per row and layer, Engram layers alike), not a GPU benchmark: a solo decoder (26 ms step) keeps
// 8192-row chunks; a batch (62 ms step, 28 ms of slack) lifts chunks off the 2048-row floor.
static bool engram_yield_budget() {
  using namespace srv::weave;
  if (layer_us_per_row(70600, 8192) != 5 || layer_us_per_row(28172, 2048) != 7 ||
      layer_us_per_row(1, 8192) != 1 || layer_us_per_row(16384, 8192) != 1 || layer_us_per_row(16385, 8192) != 2 ||
      layer_us_per_row(UINT32_MAX, 2048) != 1048576 || layer_us_per_row(100, 0) != 0 ||
      layer_us_per_row(0, 8192) != 1) return false;
  const FairBudget solo{96000, 6000, 0, 26000}, batch{96000, 6000, 0, 62000};
  if (solo.rows(8192, 9) != 7040 || solo.rows(8192, layer_us_per_row(70600, 8192)) != 8192) return false;
  if (batch.slack_us() != 28000 || batch.rows(8192, 14) != 2048 ||
      batch.rows(8192, layer_us_per_row(28172, 2048)) != 3968) return false;
  constexpr uint64_t kMask = (1ull << 1) | (1ull << 14);
  auto layer_us = [](int rows) { return 7000 + rows * 346 / 100; };
  for (const bool batched : {false, true})
    for (int n : {60000, 146847}) {
      const FairBudget& b = batched ? batch : solo;
      int chunks[2] = {}, peak[2] = {};
      uint64_t gpu[2] = {};
      for (bool on : {false, true}) {
        uint32_t pair_pr = 8, layer_pr = 4;  // serve.cpp Read's initial estimates
        for (int rem = n; rem > 0; ++chunks[on]) {
          const int cap = b.rows(8192, on ? layer_pr : pair_pr);
          const int rows = std::min(rem, ced_chunk_rows(rem, cap, 128));
          uint32_t pair_us = 0;
          for (int l = 0; l < 20;) {
            const int end = slice_end(true, false, l, rows, 20, no_yield_layers(on, kMask));
            const int us = (end - l) * layer_us(rows);
            gpu[on] += us, peak[on] = std::max(peak[on], us);
            if (end < 20 && rows >= 2048) pair_us = std::max<uint32_t>(pair_us, 2 * us / (end - l));
            l = end;
          }
          if (rows >= 2048 && pair_us) {
            pair_pr = std::max(1u, (pair_us + rows - 1) / rows);
            if (on) layer_pr = layer_us_per_row(pair_us, rows);
          }
          rem -= rows;
        }
      }
      std::printf("synthetic engram_yield slack_us=%u rows=%d chunks=%d->%d encoder_ms=%llu->%llu peak_us=%d->%d\n",
                  b.slack_us(), n, chunks[0], chunks[1], (unsigned long long)gpu[0] / 1000,
                  (unsigned long long)gpu[1] / 1000, peak[0], peak[1]);
      if (chunks[1] > chunks[0] || gpu[1] > gpu[0] || peak[1] > 36000 || peak[1] >= peak[0]) return false;
      if (batched && (2 * chunks[1] > chunks[0] || 4 * gpu[1] > 3 * gpu[0])) return false;
    }
  return true;
}

static bool decode_budget() {
  using namespace srv::weave;
  if (!DecodeBudget::fits_long_read(10, 8320, 8192, 128) ||
      DecodeBudget::fits_long_read(11, 8320, 8192, 128) ||
      DecodeBudget::fits_long_read(1, 8319, 8192, 128) ||
      DecodeBudget::fits_long_read(1, 8320, 1024, 128)) return false;
  if (DecodeBudget::can_extend(true, false, 10, 1) || DecodeBudget::can_extend(false, false, 1, 1) ||
      DecodeBudget::can_extend(false, false, 5, 5) || !DecodeBudget::can_extend(false, false, 6, 5)) return false;
  auto fourth = [](FairBudget b, uint64_t decoder, uint64_t read, bool small, uint64_t pause, uint64_t first) {
    DecodeBudget d;
    d.spent_us = decoder;
    d.turns = 3;
    return d.allow(b, read, small, pause, first);
  };
  const FairBudget b{96000, 6000, 50000, 40000};
  // A one-row estimate fits in 26 ms, but a five-row continuation does not.
  if (!fourth({96000, 6000, 64000, 19928}, 0, 0, false, 30000, 22000) ||
      fourth({96000, 6000, 64000, 32648}, 0, 0, false, 30000, 22000) ||
      fourth({96000, 6000, 22000, 32648}, 1974000, 0, false, 30000, 22000) ||
      fourth({96000, 6000, 22000, 32648}, 0, 1974000, false, 30000, 22000)) return false;
  if (!fourth(b, 1960000, 1960000, false, 10000, 40000) ||
      fourth(b, 1960001, 0, false, 10000, 40000) || fourth(b, 0, 1960001, false, 10000, 40000) ||
      fourth(b, 0, 1, true, 10000, 40000) || fourth(b, 0, 0, false, 9999, 40000) ||
      fourth(b, 0, 0, false, 20000, 40001) || fourth({96000, 6000, 50001, 40000}, 0, 0, false, 20000, 40000) ||
      fourth({96000, 96000, 0, 1}, 0, 0, false, 20000, 1)) return false;
  DecodeBudget d;
  uint64_t read = 0;
  for (int i = 1; i <= 12; ++i) {
    const bool extra = d.allow(b, read, true, 30000, 30000);
    if (extra != (i == 4 || i == 12)) return false;
    if (extra) d.charge(read, 42000);
    if (i == 9) read = 0;  // next read inherits neither the old charge nor a fresh decoder
  }
  return d.spent_us == 84000 && read == 42000 && d.extras == 2;
}

// Fixed service times, not wall-clock GPU measurements. One decoder and
// either a long encoder or consecutive small reads (4 interior boundaries,
// then the final encoder slice and two replay slices). Preserve total work.
static bool decode_replay(int steps, bool small, bool queued = false) {
  using namespace srv::weave;
  const int pieces = small ? 70 * 7 : 720;
  const int slice = 29000, step = 29000;
  int baseline = 0;
  int baseline_prefill = 0;
  for (bool enabled : {false, true}) {
    DecodeBudget d;
    uint64_t read = 0;
    int left = steps, now = 0, decoded = 0, prefilled = 0;
    for (int i = 0; i < pieces; ++i) {
      if (small && i % 7 == 0) read = 0;
      now += slice;
      if (i + 1 == pieces) prefilled = now;
      if (!left) continue;
      now += step;
      if (!--left) decoded = now;
      // Long fixture: 72 ten-slice chunks at the minimum fair width.
      const bool interior = small ? i % 7 < 4 : i % 10 != 9;
      const int future = (71 - i / 10) * 2048;
      if (enabled && interior && DecodeBudget::can_extend(false, queued, left, 1) &&
          (small || DecodeBudget::fits_long_read(left, future, 2048, 128)) &&
          d.allow({96000, 6000, step, step}, read, small, slice, step)) {
        now += step;
        d.charge(read, step);
        if (!--left) decoded = now;
      }
    }
    if (left) decoded = now += left * step;
    std::printf("synthetic budget=%d small=%d queued=%d steps=%d decode_ms=%d prefill_ms=%d extras=%u\n",
                int(enabled), int(small), int(queued), steps, decoded / 1000, prefilled / 1000, d.extras);
    if (now != steps * step + pieces * slice || d.spent_us > DecodeBudget::limit_us) return false;
    if (!enabled) {
      baseline = decoded;
      baseline_prefill = prefilled;
    } else if (prefilled != baseline_prefill) return false;
    else if (queued || steps >= pieces) {
      if (d.turns || d.extras || decoded != baseline) return false;
    } else {
      // Four interior boundaries earn one extension per seven-slice read.
      // A long owner reaches the shared time cap before decode finishes.
      const unsigned expected = small ? steps / 8 : DecodeBudget::limit_us / step;
      if (d.extras != expected || (steps < pieces ? decoded >= baseline : decoded != baseline)) return false;
    }
  }
  return true;
}

int main() {
  if (!decode_budget() || !decode_replay(570, false) || !decode_replay(900, false) ||
      !decode_replay(420, true) || !decode_replay(420, true, true))
    return std::printf("decode budget failed\n"), 1;
  if (!fair_turns() || !fair_replay()) return std::printf("fair scheduling failed\n"), 1;
  if (!engram_yield_slices() || !engram_yield_budget()) return std::printf("engram yield failed\n"), 1;
  if (!nest_policy()) return std::printf("nest policy failed\n"), 1;
  if (!local_pair_rewind()) return std::printf("local_pair_rewind failed\n"), 1;
  if (!slice_boundaries()) return std::printf("slice_boundaries failed\n"), 1;
  if (!tail_slices()) return std::printf("tail_slices failed\n"), 1;
  if (!image_turns()) return std::printf("image restart boundary failed\n"), 1;
  if (!turns()) return std::printf("turns: a turn cut into runs does not end at its tokens\n"), 1;
  if (!ced_boundaries()) return std::printf("ced_boundaries: CED chunking triggered pc.more or out-of-range rows\n"), 1;
  std::map<Key, bool> seen;
  std::deque<Node> queue;
  queue.push_back(Node{});
  seen[key(queue.front())] = true;
  size_t states = 0;
  while (!queue.empty() && fails == 0) {
    const Node nd = std::move(queue.front());
    queue.pop_front();
    ++states;
    converges(nd);
    for (Node& x : successors(nd))
      if (seen.emplace(key(x), true).second) queue.push_back(std::move(x));
  }
  if (fails) return 1;
  constexpr size_t kFloor = 420000;  // about half of a healthy run: a search that stops exploring fails
  if (states < kFloor) return std::printf("only %zu states explored (floor %zu)\n", states, kFloor), 1;
  if (!quotient_holds()) return std::printf("the key's quotient does not hold: a decision reads more of the counters\n"), 1;
  std::printf("weave_model: %zu states, 8 invariants and convergence hold\n", states);
  return 0;
}
