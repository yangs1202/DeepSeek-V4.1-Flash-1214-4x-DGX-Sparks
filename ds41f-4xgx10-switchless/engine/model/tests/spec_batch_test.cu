// B3 (docs/batching.md): spec_batch.h's layout and verdicts against a host reference, on the host (no
// GPU; the CMake target spec_batch_test). Random entries on and off, random rows per entry within the
// budget, random samples with matches planted: the device's layout of a verify step (k_spec_in_batch)
// and the verdicts per entry (k_sample) must equal what each entry gets in a step of its own under the
// one-session rule; a given step's row0 and verdicts too.
#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "model/batch_cost.h"
#include "model/model.h"
#include "model/prefill.h"
#include "model/spec_batch.h"
#include "model/v18_flags.h"
#include "server/copy.h"

using namespace model;
using namespace model::ops;

namespace {

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
  g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
  return (uint32_t)(g_rng >> 33);
}
int fails = 0, checks = 0;
void check(bool ok, const char* what, int it) {
  ++checks;
  if (ok) return;
  if (++fails <= 20) std::printf("FAIL (iteration %d): %s\n", it, what);
}

// the one-session rule for a step of R rows: fb[r] row r's sample, tok[r] what it was fed; the rows it
// emits (sample.cu's k_sample for one session)
int lone_rows(int R, const int32_t* fb, const int32_t* tok, bool verify) {
  int n = R - 1;
  if (verify) {
    n = 0;
    while (n < R - 1 && fb[n] == tok[n + 1]) ++n;
  }
  return n + 1;
}

// Check the generated source against an exhaustive backwards search.
// Its newest occurrence is always the just-appended tail, so the next
// most recent occurrence with a continuation must win.
void check_copy() {
  for (int alphabet : {1, 2, 7, 31}) {
    srv::CopySAM sam;
    std::vector<int32_t> seq;
    uint32_t seed = 42;
    for (int i = 0; i < 512; ++i) {
      seed = seed * 1664525u + 1013904223u;
      seq.push_back((seed >> 16) % alphabet);
      sam.append(seq.data(), i);
      int len = 0, best = -1, longest = 0;
      const int at = sam.find(seq.data(), i + 1, seq.data(), i + 1, &len, -1);
      for (int j = i - 1; j >= 0; --j) {
        int l = 0;
        while (l <= j && l < srv::CopyIndex::kBack && seq[i - l] == seq[j - l]) ++l;
        if (l >= srv::CopyIndex::kGram && l > longest) longest = l, best = j + 1;
      }
      check(at == best && len == longest, "SAM: longest earlier suffix, latest tie", i);
    }
  }
  srv::CopyCorpus prompt;
  const int32_t a[] = {1,2,3,4,5, 1,2,3,4,6, 1,2,3,4,7};
  prompt.set(a, 15);
  int len;
  check(prompt.find(a, 4, &len, 4) == 4, "copy: first anchor", 0);
  check(prompt.find(a, 4, &len, 9) == 9, "copy: previous anchor", 0);
  check(prompt.find(a, 4, &len, -1) == 14, "copy: latest anchor", 0);
  const int32_t fork[] = {7,6,5,4,3,2,1};
  prompt.set(fork, 7);
  check(prompt.find(a, 4, &len, -1) < 0, "copy: fork drops old matches", 0);
  srv::CopySrc ranks[4];
  for (int r = 0; r < 4; ++r) {
    auto& src = ranks[r];
    src.init(&prompt, fork, 7, a[0], {});
    for (int j = 1; j < 9; ++j) src.feed(a[j]);
    int32_t token = -1;
    const int n = src.window(&token, 1);
    check(srv::CopyKnobs::get().self ? (n == 1 && token == 5) : n == 0, "copy: private history", r);
    src.init(&prompt, fork, 7, a[0], {});
    check(!src.ready(1), "copy: restart drops generated suffixes", r);
  }
}

// Exercise the actual in-place gather descriptors without launching a collective.
// Every remote window read, snapshot and ring writeback must see the same rows
// as a full gather. Deliberately include positions straddling owner boundaries.
void check_swa() {
  using detail::SwaGather;
  constexpr int a = 137, M = 12288, Q = M / kRanks;
  check(!SwaGather::plan(a, M - 1, Q, {}).count, "SWA: padded tail", 0);
  check(!SwaGather::plan(a, kRanks * 256, 256, {}).count, "SWA: short owners", 0);
  check(!SwaGather::plan(a, M, Q, {a + 150, a + 350, a + 550, a + 750, a + 950}).count,
        "SWA: too many spans", 0);
  std::vector<uint8_t> kv(M * kHead), sc(M * kHead / 32);
  auto verify = [&](const std::vector<int>& snaps, int rows) {
    const auto plan = SwaGather::plan(a, M, Q, snaps);
    comm::AgSeg ag[comm::kMaxAgSegs];
    check(plan.count > 0, "SWA: active", rows);
    check(!plan.segments(ag, 2 * plan.count - 1, kv.data(), sc.data(), 0, Q), "SWA: segment limit", rows);
    std::vector<bool> seen(M);
    for (int r = 0; r < kRanks; ++r) {
      const int n = plan.segments(ag, comm::kMaxAgSegs, kv.data(), sc.data(), r * Q, Q);
      int sent = 0;
      for (int i = 0; i < n; i += 2) {
        const int lo = (static_cast<uint8_t*>(ag[i].out) - kv.data()) / kHead;
        const int len = ag[i].bytes / kHead;
        check(lo >= 0 && len > 0 && lo + len <= Q, "SWA: extent", r);
        if (lo < 0 || len <= 0 || lo + len > Q) return;
        for (int j = 0; j < 2; ++j) {
          const auto& seg = ag[i + j];
          uint8_t* base = j ? sc.data() : kv.data();
          const size_t width = j ? kHead / 32 : kHead;
          check(seg.in == base + (r * Q + lo) * width && seg.out == base + lo * width &&
                seg.bytes == len * width && seg.out_stride == Q * width, "SWA: in-place pitch", r);
        }
        for (int t = r * Q + lo; t < r * Q + lo + len; ++t) {
          check(!seen[t], "SWA: disjoint writes", t);
          seen[t] = true;
        }
        sent += len;
      }
      check(sent == rows, "SWA: sent rows", r);
    }
    for (int end = Q; end <= M; end += Q)
      for (int i = end - attn::kRing; i < end; ++i) check(seen[i], "SWA: owner tail", i);
    for (int pos : snaps)
      for (int i = std::max(0, pos - a - detail::kSnapRows); i < pos - a; ++i)
        check(seen[i], "SWA: snapshot", i);
  };
  verify({}, 256);
  verify({a + Q, a + M}, 256);
  verify({a + 1, a + Q + 50, a + 2 * Q + 130}, 386);
  verify({a + 1024, a + 2048, a + 3072, a + 4096}, 512);
}

}  // namespace

int main() {
  check_swa();
  check_copy();
  constexpr int kIters = 20000;
  for (int it = 0; it < kIters; ++it) {
    StepIn d{};
    SpecState ss[kMaxSess]{};
    const int ns = 1 + (int)(rnd() % kMaxSess);
    d.nsess = ns;
    d.spec = kSpecVerify;
    d.sbatch = 1;
    // the entries: on or off (one on at least), each in a slot; their rows within the host's cap
    int S = 0;
    for (int k = 0; k < ns; ++k) {
      d.sess_on[k] = rnd() % 4 != 0;
      d.sess_slot[k] = (k * 3 + 1) % kMaxSlots;
      S += d.sess_on[k];
    }
    if (!S) d.sess_on[rnd() % ns] = 1, S = 1;
    const int cap = std::min(kDrafts, (kDecodeRows - S) / S);
    int want_R = 0, row0_ref[kMaxSess] = {};
    for (int k = 0; k < ns; ++k) {
      ss[k].next_rows = 1 + (int)(rnd() % (cap + 1));
      ss[k].next_pos0 = 100 * (k + 1) + (int)(rnd() % 50);
      for (int j = 0; j < kMaxRows; ++j) ss[k].next_tok[j] = 1000 * (k + 1) + j;
      row0_ref[k] = want_R;
      if (d.sess_on[k]) want_R += ss[k].next_rows;
    }
    // the verify step's layout
    int row0[kMaxSess];
    const int R = spec_batch_layout(d, ss, row0);
    check(R == want_R && d.rows == R && R >= 1 && R <= kMaxRows, "layout: the row count is the entries' sum", it);
    for (int k = 0; k < ns; ++k) {
      check(row0[k] == row0_ref[k], "layout: row0", it);
      if (!d.sess_on[k]) continue;
      for (int j = 0; j < ss[k].next_rows; ++j) {
        const int r = row0[k] + j;
        check(d.tokens[r] == ss[k].next_tok[j] && d.pos[r] == ss[k].next_pos0 + j && d.slot[r] == d.sess_slot[k] &&
                  d.sess[r] == k,
              "layout: an entry's rows (its tokens, positions, slot and entry index)", it);
      }
    }
    for (int r = R; r < kMaxRows; ++r)
      check(d.tokens[r] == d.tokens[R - 1] && d.pos[r] == d.pos[R - 1] && d.slot[r] == d.slot[R - 1] && d.sess[r] == d.sess[R - 1],
            "layout: the entries past R repeat the last row's", it);
    // B3 phase 2a: the draft passes' compact list and slot tables (k_spec_in_batch, the switch over the entries on)
    int bent[kMaxSess], pstab[kMaxSess * kDrafts];
    const int Sp = spec_batch_passes(d, bent, pstab);
    check(Sp == S, "passes: the count is the entries on", it);
    int c = 0;
    for (int k = 0; k < ns; ++k) {
      if (!d.sess_on[k]) continue;
      check(c < Sp && bent[c] == k, "passes: the compact list is the entries on, in order", it);
      for (int j = 0; j < kDrafts; ++j)
        check(pstab[c * kDrafts + j] == d.sess_slot[k], "passes: an entry's rows take its slot", it);
      ++c;
    }
    for (; c < kMaxSess; ++c) {
      check(bent[c] == 0, "passes: the list past the entries on is 0", it);
      for (int j = 0; j < kDrafts; ++j) check(pstab[c * kDrafts + j] == 0, "passes: the tables past the entries on are 0", it);
    }
    // the verdicts: samples with matches planted (row r's sample is row r + 1's token, two times in three)
    int32_t fb[kMaxRows];
    for (int r = 0; r < kMaxRows; ++r)
      fb[r] = rnd() % 3 ? d.tokens[std::min(r + 1, kMaxRows - 1)] : (int32_t)(5000 + rnd() % 7);
    SpecVerdict v[kMaxSess];
    spec_batch_verdicts(d, fb, true, v);
    for (int k = 0; k < kMaxSess; ++k) {
      if (k >= ns || !d.sess_on[k]) {
        check(v[k].step_rows == 0 && v[k].rows == 0, "verdicts: an entry off has no rows", it);
        continue;
      }
      const int nk = ss[k].next_rows, r0 = row0[k];
      const int rows = lone_rows(nk, fb + r0, d.tokens + r0, true);
      check(v[k].row0 == r0 && v[k].step_rows == nk, "verdicts: the entry's rows", it);
      check(v[k].rows == rows && v[k].pos0 == d.pos[r0] && v[k].bonus == fb[r0 + rows - 1],
            "verdicts: the one-session rule over the entry's rows alone", it);
    }
    // a given step: one row per entry on, the host's layout; row0 and the verdicts (every row final)
    StepIn g{};
    g.nsess = ns;
    g.spec = kSpecGiven;
    g.sbatch = 1;
    int r = 0;
    for (int k = 0; k < ns; ++k) {
      g.sess_on[k] = d.sess_on[k], g.sess_slot[k] = d.sess_slot[k];
      if (!g.sess_on[k]) continue;
      g.tokens[r] = 7000 + k, g.pos[r] = 300 + 10 * k, g.slot[r] = g.sess_slot[k], g.sess[r] = k;
      ++r;
    }
    g.rows = r;
    for (int q = r; q < kMaxRows; ++q) g.tokens[q] = 0, g.pos[q] = g.pos[r - 1], g.slot[q] = g.slot[r - 1], g.sess[q] = g.sess[r - 1];
    int row0g[kMaxSess];
    spec_batch_row0(g, row0g);
    for (int q = 0; q < kMaxRows; ++q) fb[q] = 9000 + q;
    spec_batch_verdicts(g, fb, false, v);
    int rr = 0;
    for (int k = 0; k < ns; ++k) {
      if (!g.sess_on[k]) {
        check(v[k].step_rows == 0, "given: an entry off has no rows", it);
        continue;
      }
      check(row0g[k] == rr, "given: row0", it);
      check(v[k].row0 == rr && v[k].step_rows == 1 && v[k].rows == 1 && v[k].pos0 == g.pos[rr] && v[k].bonus == fb[rr],
            "given: one final row per entry", it);
      ++rr;
    }
  }
  // Verify batch_cost tables, monotonic bucket costs, tail caps, and TP=4/TP=8 invariants.
  for (int S = 1; S <= kMaxSess; ++S) {
    const uint32_t* row = batch_cost_row(S);
    for (int b = 2; b < kBatchCostBuckets; ++b) {
      check(row[b] >= row[b - 1] && row[b] > 0, "batch_cost: monotonic positive row", S * 100 + b);
      check(batch_tail_us(S, b) >= row[b], "batch_cost: tail >= base", S * 100 + b);
    }
    const uint32_t mask = batch_allowed_mask(S, kMaxRows, batch_max_step_us(S));
    const int b0 = spec_body(S) + 1;
    check(((mask >> b0) & 1u) != 0, "batch_cost: mandatory R=S always allowed", S);
  }
  if (!std::getenv("DSGB10_TP8_COST") && !std::getenv("DSGB10_WIDE_S") && !std::getenv("DSGB10_BATCH_MAX_STEP_US")) {
    if constexpr (comm::kRanks == 8) {
      check(batch_tp8_cost_on(), "batch_cost: TP=8 cost enabled by default", 0);
      check(batch_wide_min_sessions() == 4, "batch_cost: TP=8 default WIDE_S == 4", 0);
      check(batch_lambda_max() >= 1.49, "batch_cost: TP=8 lambda max >= 1.50", 0);
      const uint32_t m16 = batch_allowed_mask(16, kMaxRows, batch_max_step_us(16));
      check(((m16 >> (spec_body(32) + 1)) & 1u) != 0, "batch_cost: TP=8 unlocks Rb=32 at S=16", 16);
      check(((m16 >> (spec_body(40) + 1)) & 1u) != 0, "batch_cost: TP=8 unlocks Rb=40 at S=16", 16);
      // v18 dynamic qualification check: before moe_init() publishes target64 cap, tp8_cost_v18 is inactive;
      // after publishing target64=true (when wide_exact selects moe_rows), Rb=64 unlocks cleanly at S=16.
      check(sizeof(RankConfig) == 72, "fork: TP=8 RankConfig is 72 bytes", 0);
      if (!std::getenv("DSGB10_V18") && !std::getenv("DSGB10_V17") && !std::getenv("DSGB10_TP8_COST_V18") &&
          !std::getenv("DSGB10_TP8_COST_V17") && !std::getenv("DSGB10_TP8_DOWN_RG64") &&
          !std::getenv("DSGB10_TP8_DOWN_RG56") && !std::getenv("DSGB10_DOWN_RG32") &&
          !std::getenv("DSGB10_DOWN_GEOM")) {
        check(!tp8_cost_v18(), "v18: cost_v18 inactive before compact64 cap publish", 0);
        const uint32_t fp_before = batch_cost_fingerprint();
        tp8_v18_publish_moe_caps(true, true, true);
        if (tp8_wide_exact_moe_rows()) {
          check(tp8_cost_v18(), "v18: cost_v18 active after compact64 cap publish + wide_exact=95", 0);
          check((v18_config_flags() & (1u << 9)) != 0, "v18: v18_flags bit 9 set after cap publish", 0);
          check(batch_cost_fingerprint() != fp_before, "v18: fingerprint changes when Rb=64 refit activates", 0);
          const uint32_t m16_v18 = batch_allowed_mask(16, kMaxRows, batch_max_step_us(16));
          check(((m16_v18 >> (spec_body(64) + 1)) & 1u) != 0, "v18: TP=8 unlocks Rb=64 at S=16", 16);
          for (int S = 1; S <= kMaxSess; ++S) {
            const uint32_t* row = batch_cost_row(S);
            for (int b = 2; b < kBatchCostBuckets; ++b)
              check(row[b] >= row[b - 1] && row[b] > 0, "v18: monotonic positive row", S * 100 + b);
          }
        } else {
          check(!tp8_cost_v18(), "v18: cost_v18 stays inactive when wide_exact does not select moe_rows", 0);
          check((v18_config_flags() & (1u << 6)) != 0, "v18: target64 bit 6 set after cap publish", 0);
        }
        tp8_v18_cap_bits().store(0u, std::memory_order_release);
      }
      if (!std::getenv("DSGB10_V18")) {
        if (!std::getenv("DSGB10_TP8_PF_PAIR127"))
          check((v18_config_flags() & (1u << 25)) != 0u, "v21: TP=8 enables PF_PAIR127 bit 25 by default", 0);
        if (!std::getenv("DSGB10_TP8_PF_UNFUSE_2K"))
          check((v18_config_flags() & (1u << 26)) != 0u, "v21: TP=8 enables PF_UNFUSE_2K bit 26 by default", 0);
        if (!std::getenv("DSGB10_TP8_MOE9_M1"))
          check((v18_config_flags() & (1u << 27)) != 0u, "v21: TP=8 enables MOE9_M1 bit 27 by default", 0);
        if (!std::getenv("DSGB10_TP8_PF_TOA_A2A"))
          check((v18_config_flags() & (1u << 28)) != 0u, "v22: TP=8 enables PF_TOA_A2A bit 28 by default", 0);
        if (!std::getenv("DSGB10_TP8_PF_PACK4"))
          check((v18_config_flags() & (1u << 30)) != 0u, "v22: TP=8 enables PF_PACK4 bit 30 by default", 0);
        if (!std::getenv("DSGB10_TP8_UNFUSED_R5"))
          check((v18_config_flags() & (1u << 31)) != 0u, "v22: TP=8 enables UNFUSED_R5 bit 31 by default", 0);
        if (!std::getenv("DSGB10_TP8_COST_V23") && !std::getenv("DSGB10_TP8_COST_V20") &&
            !std::getenv("DSGB10_TP8_UNFUSED_R5"))
          check((v18_config_flags() & (1u << 15)) != 0u, "v23: TP=8 enables COST_V23 bit 15 by default", 0);
        if (!std::getenv("DSGB10_TP8_PF_PACK_HEAD"))
          check((v18_config_flags() & (1u << 22)) != 0u, "v23: TP=8 enables PF_PACK_HEAD bit 22 by default", 0);
        if (!std::getenv("DSGB10_TP8_PF_ACCEPT_BATCH"))
          check((v18_config_flags() & (1u << 29)) != 0u, "v23: TP=8 enables PF_ACCEPT_BATCH bit 29 by default", 0);
        if (!std::getenv("DSGB10_TP8_PF_SMALL_OPT"))
          check((v18_config_flags() & (1u << 12)) != 0u, "v24: TP=8 enables PF_SMALL_OPT bit 12 by default", 0);
        for (int m = 1; m <= 65; ++m) {
          const int q = model::detail::q_rows_small(m);
          check(q >= 2 && (q & 1) == 0 && kRanks * q >= m, "v24: q_rows_small valid & 2-aligned", m);
          if (m >= 64) check(q == model::detail::q_rows(m), "v24: q_rows_small matches q_rows for M>=64", m);
        }
        for (int S = 1; S <= 4; ++S) {
          const uint32_t* row = kBatchCostUsTp8V23Low[S];
          for (int b = 2; b < kBatchCostBuckets; ++b)
            check(row[b] >= row[b - 1] && row[b] > 0, "v23: monotonic positive V23Low row", S * 100 + b);
        }
      }
    } else {
      check(sizeof(RankConfig) == 72, "fork: TP=4 RankConfig is 72 bytes", 0);
      constexpr uint32_t kTp8OnlyV18Mask = (1u << 9) | (1u << 11) | (1u << 13) | (1u << 14) | (1u << 15) |
                                           (1u << 16) | (1u << 19) | (1u << 23) | (1u << 26) | (1u << 27);
      check((v18_config_flags() & kTp8OnlyV18Mask) == 0u, "v18: TP=4 clears TP=8-only v18_flags bits", 0);
      if (!std::getenv("DSGB10_V18")) {
        if (!std::getenv("DSGB10_PF_SMALL_OPT"))
          check((v18_config_flags() & (1u << 12)) != 0u, "v24: TP=4 enables PF_SMALL_OPT bit 12 by default", 0);
        if (!std::getenv("DSGB10_PF_AB_2K"))
          check((v18_config_flags() & (1u << 21)) != 0u, "v20: TP=4 enables PF_AB_2K bit 21 by default", 0);
        if (!std::getenv("DSGB10_PF_PACK_HEAD"))
          check((v18_config_flags() & (1u << 22)) != 0u, "v23: TP=4 enables PF_PACK_HEAD bit 22 by default", 0);
        if (!std::getenv("DSGB10_GUMBEL_V20"))
          check((v18_config_flags() & (1u << 24)) != 0u, "v20: TP=4 enables GUMBEL_V20 bit 24 by default", 0);
        if (!std::getenv("DSGB10_PF_PAIR127"))
          check((v18_config_flags() & (1u << 25)) != 0u, "v21: TP=4 enables PF_PAIR127 bit 25 by default", 0);
        if (!std::getenv("DSGB10_PF_TOA_A2A"))
          check((v18_config_flags() & (1u << 28)) != 0u, "v22: TP=4 enables PF_TOA_A2A bit 28 by default", 0);
        if (!std::getenv("DSGB10_PF_ACCEPT_BATCH"))
          check((v18_config_flags() & (1u << 29)) != 0u, "v23: TP=4 enables PF_ACCEPT_BATCH bit 29 by default", 0);
        if (!std::getenv("DSGB10_PF_PACK4"))
          check((v18_config_flags() & (1u << 30)) != 0u, "v22: TP=4 enables PF_PACK4 bit 30 by default", 0);
        if (!std::getenv("DSGB10_UNFUSED_R5"))
          check((v18_config_flags() & (1u << 31)) != 0u, "v22: TP=4 enables UNFUSED_R5 bit 31 by default", 0);
        for (int m = 1; m <= 65; ++m) {
          const int q = model::detail::q_rows_small(m);
          check(q >= 2 && (q & 1) == 0 && kRanks * q >= m, "v24: TP=4 q_rows_small valid & 2-aligned", m);
          if (m >= 64) check(q == model::detail::q_rows(m), "v24: TP=4 q_rows_small matches q_rows for M>=64", m);
        }
        if (!std::getenv("DSGB10_PF_CED_A2A"))
          check((v17_config_flags() & (1u << 2)) != 0u, "v17: TP=4 enables CED A2A bit 2 by default", 0);
        if (!std::getenv("DSGB10_PF_LOCAL_WOB"))
          check((v18_config_flags() & (1u << 0)) != 0u, "v18: TP=4 enables LOCAL_WOB bit 0 by default", 0);
        if (!std::getenv("DSGB10_PF_TOA_XPOSE"))
          check((v18_config_flags() & (1u << 1)) != 0u, "v18: TP=4 enables TOA_XPOSE bit 1 by default", 0);
        if (!std::getenv("DSGB10_PF_LAST39"))
          check((v18_config_flags() & (1u << 3)) != 0u, "v18: TP=4 enables LAST39 bit 3 by default", 0);
        if (!std::getenv("DSGB10_PF_LAST39") && !std::getenv("DSGB10_PF_SKIP39"))
          check((v18_config_flags() & (1u << 4)) != 0u, "v18: TP=4 enables SKIP39 bit 4 by default", 0);
        if (!std::getenv("DSGB10_PF_LOCAL_WOB256"))
          check((v18_config_flags() & (1u << 5)) != 0u, "v18: TP=4 enables LOCAL_WOB256 bit 5 by default", 0);
        if (!std::getenv("DSGB10_PF_DMR_DISCARD"))
          check((v18_config_flags() & (1u << 10)) != 0u, "v18: TP=4 enables DMR_DISCARD bit 10 by default", 0);
      }
      // Verify ragged SWA boundary gather spans on TP=4 (e.g., M=9502, Q=2376 -> n_last=2374).
      {
        const auto g = model::detail::SwaGather::plan(0, 9502, 2376, {1024, 2048, 4096, 8192}, true);
        check(g.count > 0, "swa: TP=4 ragged M=9502 plans boundary gather", 9502);
        const auto g_off = model::detail::SwaGather::plan(0, 9502, 2376, {1024, 2048, 4096, 8192}, false);
        check(g_off.count == 0, "swa: TP=4 ragged disabled falls back to full gather", 9502);
      }
      check(!tp8_cost_v18(), "v18: TP=4 cost_v18 always false", 0);
      check(!batch_tp8_cost_on(), "batch_cost: TP=4 retains V7 table", 0);
      check(batch_wide_min_sessions() == 6, "batch_cost: TP=4 default WIDE_S == 6", 0);
    }
  }
  std::printf("spec_batch_test: %d checks over %d iterations, %d failed\n", checks, kIters, fails);
  return fails ? 1 : 0;
}
