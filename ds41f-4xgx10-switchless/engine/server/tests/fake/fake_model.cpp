#include "server/tests/fake/fake_model.h"

#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <thread>

#include "attn/attn.h"
#include "common/check.h"
#include "comm/ring.h"
#include "dspark/dspark.h"
#include "model/model.h"
#include "model/v18_flags.h"

namespace fake {
Shared* g_shared = nullptr;
int g_fd = -1;
}  // namespace fake

namespace comm {
struct Ring::Impl {
  int rank;
};
Ring::Ring(const Options& o) : impl_(new Impl{o.rank}) {}
Ring::~Ring() = default;
int Ring::rank() const { return impl_->rank; }
std::string Ring::describe() const { return "fake ring"; }
bool Ring::try_bcast_host(void* data, size_t n) {
  uint64_t len = n;
  auto all = [&](void* p, size_t k) {
    for (size_t i = 0; i < k;) {
      const ssize_t r = impl_->rank == 0 ? write(fake::g_fd, (char*)p + i, k - i) : read(fake::g_fd, (char*)p + i, k - i);
      if (r <= 0) die("fake ring: rank %d's peer is gone", impl_->rank);
      i += (size_t)r;
    }
  };
  all(&len, sizeof len);
  if (len != n) die("fake ring: rank %d reads a payload of %zu bytes, rank 0 sent %llu", impl_->rank, n, (unsigned long long)len);
  all(data, n);
  return true;
}
void Ring::allgather_host(const void*, void*, size_t) { die("fake ring: allgather_host"); }
}  // namespace comm

namespace dspark {
int draft_rows() { return 0; }
int draft_rows_batch() { return 0; }
}  // namespace dspark

namespace model {
namespace {
constexpr int kReplayRows = 128, kWin = attn::kWindow, kRingRows = attn::kRing, kEnc = 20;

int env_int(const char* k, int d) {
  const char* v = std::getenv(k);
  return v && *v ? std::atoi(v) : d;
}

struct Rings {  // position and prefix hash of each ring row
  int pos[kRingRows];
  uint64_t h[kRingRows];
  Rings() { std::fill(pos, pos + kRingRows, -1), std::fill(h, h + kRingRows, 0); }
  void put(int p, uint64_t v) { pos[p % kRingRows] = p, h[p % kRingRows] = v; }
};
struct Slot {
  std::vector<int32_t> hist;
  std::vector<uint64_t> kv;  // the prefix hash through each position
  Rings enc, dec;
};
struct Snap {
  uint64_t enc[kWin], dec[kWin];
  bool has_dec;
};
struct Sess {
  std::vector<uint64_t> kv;
  std::map<int, Snap> snaps;
  int end_pos = -1;
  Rings enc, dec;
};
struct Pf {  // one set of the prefill path's buffers
  int cap = 0;
  bool active = false, replay = false, pair = false, ced = false;
  int slot = -1, slot2 = -1, handle = -1, a = 0, M = 0, next_L = 0;
  int ced_pos[kReplayRows], ced_end = -1;
  Pf() { std::fill(ced_pos, ced_pos + kReplayRows, -1); }
};
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
void until(double t) {
  while (now() < t) std::this_thread::sleep_for(std::chrono::microseconds(std::clamp((int)(1e6 * (t - now())), 1, 1000)));
}
}  // namespace

int gsample_mode() { return 0; }
int verified_publish() { return 0; }
int pf_segment() { return env_int("DSGB10_PF_SEGMENT", 2); }
bool pf_local_pair() { return true; }
bool pf_engram_yield() { return env_int("DSGB10_PF_ENGRAM_YIELD", 0) == 1; }
int pf_nest_rows() { return env_int("DSGB10_PF_NEST", 0); }

struct Model::Impl {
  int rank;
  Options opt;
  std::vector<Slot> slots;
  int cur = 0;
  std::map<int, Sess> store;
  Pf pf[2];
  bool side = false;
  uint64_t n_steps = 0;
  SampleOut out[ops::kOutSlots];
  double done[ops::kOutSlots] = {}, ms[ops::kOutSlots] = {};
  double busy = 0, last_ms = 0;
  std::vector<int32_t> fb;  // the last step's sampled tokens
  struct Late {
    int slot, pos;
    int32_t token;
  };
  std::vector<Late> late;  // rows of the last step launched whose tokens were left to the device
  uint32_t ctl = 0;

  Pf& p() { return pf[side]; }
  Slot& s(int i) {
    if (i < 0 || i >= (int)slots.size()) die("fake: slot %d", i);
    return slots[i];
  }
  void window(const Slot& t, const Rings& r, int a, int s, const char* what) {
    if ((int)t.kv.size() < a) die("fake: rank %d slot %d: rows from %d on a KV of %zu", rank, s, a, t.kv.size());
    for (int q = std::max(0, a - kWin + 1); q < a; ++q)
      if (r.pos[q % kRingRows] != q || r.h[q % kRingRows] != t.kv[q])
        die("fake: rank %d slot %d: the %s window of position %d lacks %d (holds %d)", rank, s, what, a, q,
            r.pos[q % kRingRows]);
  }
  void grow(Slot& t, int a, int M) {
    if ((int)t.hist.size() < a + M) die("fake: rows [%d, +%d) with %zu tokens", a, M, t.hist.size());
    t.kv.resize(a);
    uint64_t h = a ? t.kv[a - 1] : 0;
    for (int q = a; q < a + M; ++q) t.kv.push_back(h = fake::mix(h, (uint64_t)(uint32_t)t.hist[q]));
  }
  void put(Slot& t, Rings& r, int a, int b) {
    for (int q = std::max(a, b - kRingRows); q < b; ++q) r.put(q, t.kv[q]);
  }
  void spend(double us) { busy = std::max(busy, now()) + 1e-6 * us; }
  void drain() { until(busy); }

  struct Row {
    int slot, pos;
    const Sampling* sp;
  };
  uint64_t step(const std::vector<Row>& rows, double us) {
    const uint64_t n = n_steps++;
    SampleOut& o = out[n % ops::kOutSlots];
    std::memset(&o, 0, sizeof o);
    o.rows = o.step_rows = (int)rows.size();
    o.pos0 = rows[0].pos;
    fb.clear();
    uint64_t dg = 1469598103934665603ull;
    for (size_t r = 0; r < rows.size(); ++r) {
      const uint64_t h = s(rows[r].slot).kv.at(rows[r].pos);
      o.row[r].token = fake::token_of(h, rows[r].sp->temperature, rows[r].sp->seed);
      o.row[r].logprob = o.row[r].value = fake::logprob_of(h);
      o.n_top = std::max(o.n_top, rows[r].sp->n_top);
      fb.push_back(o.row[r].token);
      dg = fake::mix(fake::mix(dg, h), rows[r].pos);
    }
    const size_t i = n & 0xffff;
    if (rank == 0) {
      fake::g_shared->digest[i] = dg;
      ++fake::g_shared->steps;
    }
    dgs[n % ops::kOutSlots] = dg;
    spend(us);
    done[n % ops::kOutSlots] = busy, ms[n % ops::kOutSlots] = us / 1000;
    o.seq = (uint32_t)n + 1;
    return n;
  }
  uint64_t dgs[ops::kOutSlots] = {};

  void row(int slot, int pos, int32_t token) {
    Slot& t = s(slot);
    for (const Pf& x : pf)
      if (x.active && (x.slot == slot || x.slot2 == slot)) die("fake: a step in slot %d inside its own prefill chunk", slot);
    if (pos >= opt.max_ctx) die("fake: position %d", pos);
    window(t, t.enc, pos, slot, "encoder"), window(t, t.dec, pos, slot, "decoder");
    if (token < 0) {
      if (-1 - token >= (int)fb.size()) die("fake: feedback row %d of %zu", -1 - token, fb.size());
      token = fb[-1 - token];
      late.push_back({slot, pos, token});
    }
    t.hist.resize(pos);
    t.hist.push_back(token);
    grow(t, pos, 1);
    put(t, t.enc, pos, pos + 1), put(t, t.dec, pos, pos + 1);
  }
  void snap(int h, int slot, int pos, bool with_dec) {
    if (h < 0) die("fake: a snapshot of no session");
    const Slot& t = s(slot);
    if (pos < kWin || (int)t.kv.size() < pos) die("fake: a snapshot at %d of %zu", pos, t.kv.size());
    Snap x;
    x.has_dec = with_dec;
    for (int i = 0; i < kWin; ++i) x.enc[i] = x.dec[i] = t.kv[pos - kWin + i];
    store[h].snaps[pos] = x;
    if (rank == 0) ++fake::g_shared->snaps;
  }
  static double prefill_us(int M, int layers) { return 250.0 * layers / kLayers + 20.0 * M * layers / kLayers; }

  uint64_t prefill(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snaps, bool ced, int lbeg, int lend) {
    drain();
    Pf& x = p();
    const int L_max = ced ? kEnc : kLayers, l0 = lend ? lbeg : 0, l1 = lend ? lend : L_max;
    if (M < 1 || M > (ced && !lend && !side ? 2 : 1) * x.cap) die("fake: a chunk of %d rows in buffers of %d", M, x.cap);
    if (l0 < 0 || l0 >= l1 || l1 > L_max) die("fake: slice [%d, %d) of %d", l0, l1, L_max);
    if (sp && l1 != L_max) die("fake: a slice that samples before the last layer");
    if (ced && sp && a + M < kReplayRows) die("fake: CED ends at %d", a + M);
    Slot& t = s(cur);
    if (l0 == 0) {
      if (x.active) die("fake: a chunk in slot %d starts inside slot %d's", cur, x.slot);
      window(t, t.enc, a, cur, "encoder");
      if (!ced) window(t, t.dec, a, cur, "decoder");
      if (ced && a != x.ced_end) std::fill(x.ced_pos, x.ced_pos + kReplayRows, -1);
      x.ced_end = ced ? a + M : -1;
      x.replay = x.pair = false, x.ced = ced, x.slot = cur, x.slot2 = -1, x.handle = handle, x.a = a, x.M = M;
      for (int q : snaps)
        if (q <= a || q > a + M || q < kWin) die("fake: a snapshot at %d outside (%d, %d]", q, a, a + M);
    } else if (!x.active || x.replay || x.pair || x.ced != ced || x.slot != cur || x.handle != handle || x.a != a ||
               x.M != M || x.next_L != l0) {
      die("fake: slice [%d, %d) of [%d, +%d) in slot %d does not go on from [%d, +%d) in slot %d at %d", l0, l1, a, M, cur,
          x.a, x.M, x.slot, x.next_L);
    }
    x.active = l1 != L_max, x.next_L = l1;
    if (rank == 0 && lend) ++fake::g_shared->slices;
    if (rank == 0 && side) {
      ++fake::g_shared->side_chunks;
      if (!pf[0].active) die("fake: a side chunk with no chunk set aside");
      if (pf[0].slot == cur) die("fake: a side chunk in the slot of the chunk set aside");
    }
    spend(prefill_us(M, l1 - l0));
    if (x.active) return ~0ull;
    window(t, t.enc, a, cur, "encoder");
    grow(t, a, M);
    put(t, t.enc, a, a + M);
    if (!ced) put(t, t.dec, a, a + M);
    for (int q : snaps) snap(handle, cur, q, !ced);
    if (ced)
      for (int q = std::max(a, a + M - kReplayRows); q < a + M; ++q) x.ced_pos[q % kReplayRows] = q;
    if (ced && sp) return replay(a + M, *sp, handle, snaps);
    return sp ? step({{cur, a + M - 1, sp}}, 300) : ~0ull;
  }
  uint64_t replay(int P, const Sampling& sp, int handle, const std::vector<int>& snaps) {
    Pf& x = p();
    Slot& t = s(cur);
    for (int q = P - kReplayRows; q < P; ++q)
      if (x.ced_pos[q % kReplayRows] != q) die("fake: a replay to %d without %d", P, q);
    put(t, t.dec, P - kReplayRows, P);
    if (std::count(snaps.begin(), snaps.end(), P)) {
      const auto it = store.find(handle);
      if (it != store.end() && it->second.snaps.count(P)) it->second.snaps[P].has_dec = true;
    }
    if (rank == 0) ++fake::g_shared->replays;
    return step({{cur, P - 1, &sp}}, 300);
  }
  uint64_t replay_only(int P, const Sampling& sp, int handle, const std::vector<int>& snaps, int lbeg, int lend) {
    drain();
    Pf& x = p();
    const int l0 = lend ? lbeg : kEnc, l1 = lend ? lend : kLayers;
    if (l0 < kEnc || l0 >= l1 || l1 > kLayers) die("fake: replay slice [%d, %d)", l0, l1);
    if (x.ced_end != P) die("fake: a replay at %d after an encoder that ended at %d", P, x.ced_end);
    if (l0 == kEnc) {
      if (x.active) die("fake: a replay starts inside a chunk");
      x.replay = true, x.pair = false, x.slot = cur, x.slot2 = -1, x.handle = handle, x.a = P;
    } else if (!x.active || !x.replay || x.slot != cur || x.handle != handle || x.a != P || x.next_L != l0) {
      die("fake: replay slice [%d, %d) at %d does not go on", l0, l1, P);
    }
    x.active = l1 != kLayers, x.next_L = l1;
    spend(prefill_us(kReplayRows, l1 - l0));
    return x.active ? ~0ull : replay(P, sp, handle, snaps);
  }
  void pack(const PackSeg* g, int n, int lbeg, int lend, uint64_t* outs, int* rows) {
    drain();
    Pf& x = p();
    const int l0 = lend ? lbeg : 0, l1 = lend ? lend : kLayers;
    if (side) die("fake: a pack in the side buffers");
    if (n < 2 || n > (pf_pack4() ? 4 : 2)) die("fake: a pack of %d", n);
    if (n > 2 && (l0 || l1 != kLayers)) die("fake: a sliced pack of %d", n);
    int M = 0;
    for (int i = 0; i < n; ++i) {
      if (g[i].rows < 9 || g[i].rows > (pf_pair127() ? 127 : 63) || (g[i].rows >= 64) != (g[0].rows >= 64))
        die("fake: a pack segment of %d rows beside %d", g[i].rows, g[0].rows);
      for (int j = 0; j < i; ++j)
        if (g[i].slot == g[j].slot || g[i].handle == g[j].handle) die("fake: a pack with a slot or session twice");
      if (g[i].sp && l1 != kLayers) die("fake: a slice that samples before the last layer");
      M += g[i].rows;
    }
    if (M > x.cap) die("fake: a pack of %d rows in buffers of %d", M, x.cap);
    if (l0 == 0) {
      if (x.active) die("fake: a pack starts inside a chunk");
      x.pair = true, x.replay = false, x.slot = g[0].slot, x.slot2 = g[1].slot, x.M = M, x.ced_end = -1;
    } else if (!x.active || !x.pair || x.slot != g[0].slot || x.slot2 != g[1].slot || x.M != M || x.next_L != l0) {
      die("fake: a pack slice does not go on");
    }
    if (rank == 0 && l1 - l0 != kLayers) {  // only packs beside decodes are sliced
      if (!l0) ++fake::g_shared->sliced_packs;
      if ((int)fake::g_shared->sliced_pack_rows < M) fake::g_shared->sliced_pack_rows = M;
    }
    x.active = l1 != kLayers, x.next_L = l1;
    spend(prefill_us(M, l1 - l0));
    if (x.active) return;
    x.pair = false;
    if (rank == 0) ++fake::g_shared->packs[n];
    std::vector<Row> head;
    std::vector<int> seg;
    for (int i = 0; i < n; ++i) {
      Slot& t = s(g[i].slot);
      grow(t, 0, g[i].rows);
      put(t, t.enc, 0, g[i].rows), put(t, t.dec, 0, g[i].rows);
      outs[i] = ~0ull;
      if (rows) rows[i] = 0;
      if (g[i].sp) head.push_back({g[i].slot, g[i].rows - 1, g[i].sp}), seg.push_back(i);
    }
    if (pf_pack_head() && head.size() >= 2) {  // one step for every segment's last row
      if (!rows) die("fake: a shared head without its rows");
      const uint64_t k = step(head, 300);
      if (rank == 0) ++fake::g_shared->shared_heads;
      for (size_t j = 0; j < seg.size(); ++j) outs[seg[j]] = k, rows[seg[j]] = (int)j;
    } else {
      for (size_t j = 0; j < seg.size(); ++j) outs[seg[j]] = step({head[j]}, 300);
    }
  }
};

Model::Model(int rank, const Options& o) : d_(new Impl) {
  d_->rank = rank, d_->opt = o;
  d_->slots.resize(o.slots);
  d_->pf[0].cap = o.prefill_rows;
  d_->pf[1].cap = pf_nest_rows() ? pf_nest_rows() + 64 : 0;
}
Model::~Model() = default;
int Model::rank() const { return d_->rank; }
void Model::use_slot(int s) { d_->s(s), d_->cur = s; }
int Model::slot() const { return d_->cur; }
int Model::slots() const { return (int)d_->slots.size(); }
int Model::slot_ctx(int) const { return d_->opt.max_ctx; }
int Model::kv_pool() const { return 0; }
int Model::kv_base(int) const { return 0; }
void Model::bind_kv(int, int, int, int) { die("fake: bind_kv"); }

uint64_t Model::launch(int R, int pos0, const int32_t* tokens, const Sampling& sp, uint32_t, Sink*) {
  std::vector<Impl::Row> rows;
  d_->late.clear();
  for (int r = 0; r < R; ++r) d_->row(d_->cur, pos0 + r, tokens[r]), rows.push_back({d_->cur, pos0 + r, &sp});
  return d_->step(rows, 3000 + 100 * R);
}
uint64_t Model::launch_batch(const Batch& b) {
  std::vector<Impl::Row> rows;
  d_->late.clear();
  for (int r = 0; r < b.R; ++r) d_->row(b.slot[r], b.pos[r], b.tokens[r]), rows.push_back({b.slot[r], b.pos[r], &b.sp[b.sess[r]]});
  return d_->step(rows, 3000 + 100 * b.R);
}
void Model::engram_late(int pos0, int R, const int32_t* t) {
  for (int r = 0; r < R; ++r)
    if ((size_t)r >= d_->late.size() || d_->late[r].pos != pos0 + r || d_->late[r].token != t[r]) die("fake: engram_late");
}
void Model::engram_late_batch(const int32_t* t) {
  for (size_t r = 0; r < d_->late.size(); ++r)
    if (d_->late[r].token != t[r]) die("fake: engram_late_batch row %zu", r);
}
const SampleOut& Model::wait(uint64_t n) {
  SampleOut& o = d_->out[n % ops::kOutSlots];
  if (n >= d_->n_steps || o.seq != (uint32_t)n + 1) die("fake: rank %d waits for step %llu of %llu", d_->rank,
                                                        (unsigned long long)n, (unsigned long long)d_->n_steps);
  until(d_->done[n % ops::kOutSlots]);
  std::atomic<uint64_t>& w = fake::g_shared->step[n & 0xffff];
  if (d_->rank == 0) {
    if (w.load() >> 32 != n + 1) o.ctl = d_->ctl, w = (n + 1) << 32 | d_->ctl;
  } else {
    while (w.load() >> 32 != n + 1) {
      if (w.load() >> 32 > n + 1) die("fake: the follower is a step ring behind");
      if (getppid() == 1) _exit(1);  // rank 0 is gone
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    o.ctl = (uint32_t)w.load();
    if (fake::g_shared->digest[n & 0xffff] != d_->dgs[n % ops::kOutSlots])
      die("fake: step %llu differs between the ranks", (unsigned long long)n);
    ++fake::g_shared->follower_steps;
  }
  d_->last_ms = d_->ms[n % ops::kOutSlots];
  return o;
}
bool Model::try_verified(uint64_t, const SampleOut**) const { return false; }
bool Model::final_ready(uint64_t) const { return true; }
void Model::set_ctl(uint32_t v) { d_->ctl = v; }
void Model::set_tokens(int pos0, int n, const int32_t* t) {
  auto& h = d_->s(d_->cur).hist;
  h.resize(pos0);  // as prefill.cu: a fork in a new slot gets its tokens from 3 before its restart point only
  h.insert(h.end(), t, t + n);
}
const std::vector<int32_t>& Model::history(int s) const { return d_->s(s).hist; }
void Model::prefill_lookup(int, int) {}
void Model::prefill_fresh() { d_->p().ced_end = -1; }
void Model::prefill_side(bool on) {
  if (on && !d_->pf[1].cap) die("fake: no side buffers");
  d_->side = on;
}
int Model::prefill_paired_rows() const { return 2 * d_->opt.prefill_rows; }
uint64_t Model::prefill(int a, int M, const Sampling* sp, int h, const std::vector<int>& snaps, bool ced, int l0, int l1) {
  return d_->prefill(a, M, sp, h, snaps, ced, l0, l1);
}
uint64_t Model::prefill_ced_replay(int P, const Sampling& sp, int h, const std::vector<int>& snaps, int l0, int l1) {
  return d_->replay_only(P, sp, h, snaps, l0, l1);
}
void Model::prefill_pack(const PackSeg* g, int n, int l0, int l1, uint64_t* outs, int* rows) { d_->pack(g, n, l0, l1, outs, rows); }
void Model::prefill_pair(int s0, int M0, int h0, const Sampling* p0, int s1, int M1, int h1, const Sampling* p1, int l0,
                         int l1, uint64_t* o0, uint64_t* o1, int* r0, int* r1) {
  const PackSeg g[2] = {{s0, M0, h0, p0}, {s1, M1, h1, p1}};
  uint64_t o[2] = {~0ull, ~0ull};
  int r[2] = {};
  d_->pack(g, 2, l0, l1, o, r);
  *o0 = o[0], *o1 = o[1], *r0 = r[0], *r1 = r[1];
}
void Model::prefill_split(float* ms) const { std::fill(ms, ms + 4, 0.f); }
void Model::mark(int) {}
float Model::mark_ms(int, int) const { return 0; }
void Model::drain() { d_->drain(); }
float Model::last_gpu_ms() const { return (float)d_->last_ms; }
float Model::gpu_ms(uint64_t n) const { return (float)d_->ms[n % ops::kOutSlots]; }

size_t Model::state_capacity() const { return (size_t)64 << 30; }
size_t Model::state_pool() const { return (size_t)64 << 30; }
size_t Model::state_bytes() const { return 0; }
size_t Model::kv_bytes(int) const { return 0; }
size_t Model::state_disk_capacity() const { return 0; }
size_t Model::state_disk_bytes() const { return 0; }
void Model::state_pin(const std::vector<int>&, const std::vector<int>&) {}
std::vector<int> Model::state_evicted() { return {}; }
std::vector<int> Model::state_sessions() const { return {}; }
uint64_t Model::state_kept() const { return 0; }
void Model::state_keep(uint64_t) {}
void Model::state_spill(int h) { state_free(h); }
void Model::state_unspill(int, int, int, bool) {}
void Model::kv_trim(int s, int n) {
  auto& kv = d_->s(s).kv;
  if ((int)kv.size() > n) kv.resize(n);
}
void Model::state_save(int h, int from, int to) {
  Sess& x = d_->store[h];
  const auto& kv = d_->s(d_->cur).kv;
  if (from > (int)x.kv.size() || to > (int)kv.size() || from > to)
    die("fake: session %d saves [%d, %d) after %zu of %zu", h, from, to, x.kv.size(), kv.size());
  x.kv.resize(from);
  x.kv.insert(x.kv.end(), kv.begin() + from, kv.begin() + to);
}
void Model::state_load(int h, int to) {
  const Sess& x = d_->store.at(h);
  if (to > (int)x.kv.size()) die("fake: session %d loads %d of %zu", h, to, x.kv.size());
  d_->s(d_->cur).kv.assign(x.kv.begin(), x.kv.begin() + to);
}
void Model::state_snap(int h, int pos) {
  const Slot& t = d_->s(d_->cur);
  for (int q = pos - kWin; q < pos; ++q)
    if (t.enc.pos[q % kRingRows] != q) die("fake: a snapshot at %d from a ring without %d", pos, q);
  bool dec = true;
  for (int q = pos - kWin; q < pos; ++q) dec &= t.dec.pos[q % kRingRows] == q;
  d_->snap(h, d_->cur, pos, dec);
}
void Model::state_snap_end(int h, int pos) {
  Sess& x = d_->store[h];
  x.end_pos = pos, x.enc = d_->s(d_->cur).enc, x.dec = d_->s(d_->cur).dec;
}
void Model::state_restore(int h, int pos) {
  const Snap& x = d_->store.at(h).snaps.at(pos);
  Slot& t = d_->s(d_->cur);
  t.enc = t.dec = Rings();
  for (int i = 0; i < kWin; ++i) {
    t.enc.put(pos - kWin + i, x.enc[i]);
    if (x.has_dec) t.dec.put(pos - kWin + i, x.dec[i]);
  }
}
void Model::state_restore_end(int h) {
  const Sess& x = d_->store.at(h);
  if (x.end_pos < 0) die("fake: session %d has no end", h);
  d_->s(d_->cur).enc = x.enc, d_->s(d_->cur).dec = x.dec;
}
void Model::state_drop(int h, int from) {
  const auto it = d_->store.find(h);
  if (it == d_->store.end()) return;
  Sess& x = it->second;
  x.snaps.erase(x.snaps.upper_bound(from), x.snaps.end());
  if (x.end_pos > from) x.end_pos = -1;
  if ((int)x.kv.size() > from) x.kv.resize(from);
}
void Model::state_free(int h) { d_->store.erase(h); }
void Model::state_copy_snaps(int a, int b, int upto) {
  const auto it = d_->store.find(a);
  if (it == d_->store.end()) return;
  const std::map<int, Snap> from = it->second.snaps;
  for (const auto& [pos, x] : from)
    if (pos <= upto) d_->store[b].snaps[pos] = x;
}
void Model::state_drop_snap(int h, int pos) {
  const auto it = d_->store.find(h);
  if (it != d_->store.end()) it->second.snaps.erase(pos);
}
Model::StateInfo Model::state_info(int h) const {
  StateInfo i;
  const auto it = d_->store.find(h);
  if (it == d_->store.end()) return i;
  i.saved = (int)it->second.kv.size(), i.end_pos = it->second.end_pos;
  for (const auto& [pos, x] : it->second.snaps) i.snaps.push_back(pos);
  return i;
}

// What the fake has no use for: images, drafts, golden steps, diagnostics.
void Model::set_images(int n, const int32_t*, const int32_t*, const uint16_t*) {
  if (n) die("fake: images");
}
bool Model::spec() const { return false; }
bool Model::spec_copy() const { return false; }
int Model::spec_batch_entries() const { return 0; }
int Model::spec_batch_rows() const { return 0; }
int Model::spec_layout(uint64_t, const ops::SpecState*, ops::StepIn*, int*) const { die("fake: spec"); }
uint64_t Model::launch_spec(int, int, const int32_t*, const Sampling&, const SpecCfg&, bool) { die("fake: spec"); }
uint64_t Model::launch_verify(const Sampling&, const SpecCfg&, int) { die("fake: spec"); }
uint64_t Model::launch_spec_batch(const SpecBatch&) { die("fake: spec"); }
uint64_t Model::launch_verify_batch(const SpecBatch&) { die("fake: spec"); }
void Model::engram_late_rows(int, const int32_t*, const int32_t*, const int32_t*) { die("fake: spec"); }
void Model::engram_prefetch(uint64_t, int, int, int) {}
void Model::step(const Ctl&, int32_t*, Sink*) { die("fake: a golden step"); }
bool Model::cert_stats(uint32_t*) const { return false; }
const uint16_t* Model::mh_dump(uint64_t) const { return nullptr; }

}  // namespace model
