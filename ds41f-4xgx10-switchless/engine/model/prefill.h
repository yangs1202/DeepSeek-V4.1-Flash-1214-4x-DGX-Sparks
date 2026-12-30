// The many-row path (prefill.cu): buffers for chunks of up to `cap` rows, made on the first prefill.
#pragma once
#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "model/impl.h"
#include "model/v17_flags.h"
#include "model/vmm.h"

namespace model::detail {

// A window snapshot: the ring slots of positions [pos - 128, pos) of every layer (state.cu keeps them).
constexpr int kSnapRows = 128;
constexpr size_t kSnapKv = (size_t)kSnapRows * kHead;       // bytes per layer
constexpr size_t kSnapSc = (size_t)kSnapRows * kHead / 32;
constexpr size_t kSnapBytes = kLayers * (kSnapKv + kSnapSc);
inline uint8_t* snap_kv(uint8_t* b, int L) { return b + L * kSnapKv; }
inline uint8_t* snap_sc(uint8_t* b, int L) { return b + kLayers * kSnapKv + L * kSnapSc; }

// Sequence parallel: of a chunk of M rows, rank r owns rows [r q, r q + n) with q = q_rows(M) (n = q
// but for the last ranks): their residual stream, mixes, sublayer boundaries and the row-split work.
// Arrays of every row have kRanks*q rows, rank r's at row r q, so that all-gathers fill them in place; the
// rows past M are padding.
inline int q_rows(int M) { return ((M + kRanks - 1) / kRanks + 7) & ~7; }
// v24 Bet 1B: 2-aligned per-rank rows for M < 64 (toa, local_pair, SwaGather, index_stride, plan.ab all inactive;
// every collective segment stays 16-byte aligned while cutting 2x-4x dead padded rows from small-M RDMA).
inline int q_rows_small(int M) {
  if (M > 0 && M < 64) return ((M + kRanks - 1) / kRanks + 1) & ~1;
  return q_rows(M);
}

inline bool pf_swa_cover() {
  if constexpr (kRanks != 4) return false;
  static const char* const v = std::getenv("DSGB10_PF_SWA_COVER");
  static const bool on = v && std::strcmp(v, "1") == 0;
  return on;
}

// In TOA, queries read this owner's keys and at most kWindow-1 preceding rows.
// Replicate each owner's tail for those reads and the full ring writeback.
// Replicate interior snapshot windows at the same offsets in every owner.
struct SwaGather {
  struct Span { int lo, hi; };
  static constexpr int kMaxSpans = comm::kMaxAgSegs / 2;
  Span spans[kMaxSpans] = {};
  int count = 0;  // zero selects the ordinary full gather
  bool cover = false;

  // Disjoint windows: closing a gap costs exactly its width and leaves all other gaps unchanged.
  static int fit(Span* s, int n, int limit, int Q) {
    if (limit < 1) return 0;
    if (n > limit) std::sort(s, s + n, [](Span x, Span y) { return x.lo < y.lo; });
    while (n > limit) {
      int j = 1;
      for (int i = 2; i < n; ++i)
        if (s[i].lo - s[i - 1].hi < s[j].lo - s[j - 1].hi) j = i;
      s[j - 1].hi = s[j].hi;
      for (int i = j + 1; i < n; ++i) s[i - 1] = s[i];
      --n;
    }
    return n == 1 && s[0].hi - s[0].lo == Q ? 0 : n;
  }

  static SwaGather plan(int a, int M, int Q, const std::vector<int>& snap_pos, bool allow_ragged = false,
                        bool cover = false) {
    static_assert(attn::kRing >= attn::kWindow && attn::kRing >= kSnapRows);
    SwaGather g;
    if (Q <= attn::kRing || M > kRanks * Q) return g;
    if (!allow_ragged && M != kRanks * Q) return g;
    const int n_last = M - (kRanks - 1) * Q;
    if (n_last < attn::kRing) return g;
    g.cover = kRanks == 4 && cover;
    // Form the exact union before filling any gaps (server/cmd.h: at most 16 snapshots).
    constexpr int kWindows = 1 + 16;
    Span pending[kWindows];
    Span* spans = g.cover ? pending : g.spans;
    spans[g.count++] = {n_last - attn::kRing, Q};
    for (int pos : snap_pos) {
      // A window crossing an owner boundary already has its prefix in the
      // preceding tail (or the previous chunk's ring for owner zero).
      const int end = (pos - a - 1) % Q + 1;
      Span s{std::max(0, end - kSnapRows), end};
      for (int i = 0; i < g.count;) {
        const Span t = spans[i];
        if (t.hi < s.lo || t.lo > s.hi) {
          ++i;
          continue;
        }
        s = {std::min(s.lo, t.lo), std::max(s.hi, t.hi)};
        spans[i] = spans[--g.count];
      }
      if (g.count == (g.cover ? kWindows : kMaxSpans) || s.hi - s.lo == Q) return {};
      spans[g.count++] = s;
    }
    if (g.cover) {
      if (g.count > kMaxSpans) g.count = fit(pending, g.count, kMaxSpans, Q);
      std::copy_n(pending, g.count, g.spans);
    }
    return g;
  }

  // Each span contributes one code and one scale segment. Keep both in place
  // with the original Q-row pitch, including when the gather spans pieces.
  int segments(comm::AgSeg* dst, int available, uint8_t* kv, uint8_t* sc, int r0, int Q) const {
    Span local[kMaxSpans];
    const Span* chosen = spans;
    int len = count;
    if (2 * count > available) {
      if (!cover || available < 2) return 0;
      std::copy_n(spans, count, local);
      len = fit(local, count, available / 2, Q);
      chosen = local;
    }
    int n = 0;
    for (int i = 0; i < len; ++i) {
      const Span s = chosen[i];
      auto add = [&](uint8_t* buf, size_t row) {
        dst[n++] = {buf + (r0 + s.lo) * row, buf + s.lo * row, (s.hi - s.lo) * row, Q * row};
      };
      add(kv, kHead);
      add(sc, kHead / 32);
    }
    return n;
  }
};

// CED (docs/ced.md): the decoder replays the last kReplay positions. Its input is layer 20's input as
// the encoder left it, kept per position (slot = position mod kReplay) in records of kCedRow bytes: the
// stream x, the normed input y with its act_quant (yq, ys) and layer 20's attention mixes.
constexpr int kReplay = 128;
// The dense index scans' rows per batch (dsk::index_topk_p: a batch's keys are selected while in L2).
constexpr int kIdxBatch = 128;
constexpr size_t kCedX = 0, kCedY = kCedX + (size_t)kHcDim * 2, kCedYq = kCedY + (size_t)kDim * 2,
                 kCedYs = kCedYq + kDim, kCedPre = kCedYs + kDim / 32, kCedPost = kCedPre + kHc * 4,
                 kCedComb = kCedPost + kHc * 4, kCedRow = kCedComb + kHc * kHc * 4;

// The MoE's down and combine run in column groups, and each group's reduce-scatter goes out on the
// comm stream while the next group computes.
constexpr int kColGroups = 4, kGroupCols = kDim / kColGroups;
constexpr int kRsBlocks = 8;  // blocks of a column group's reduce-scatter (the rest of the GPU keeps computing)
constexpr int kCombRsBlocks = 32;  // blocks of 256 threads of the MoE's combine fused into its reduce-scatter

// Weights the sequence-parallel parts need whole: every rank's slices, gathered on the first prefill.
struct PLayer {
  uint8_t *wqa = nullptr, *sqa = nullptr, *wkv = nullptr, *skv = nullptr;  // wq_a [1280], wkv [512] (L1), scales
  uint8_t *ckv = nullptr, *cgate = nullptr;  // compressor wkv / wgate [512] (kv sources), bf16 tiled (L2)
  uint8_t *ewkv = nullptr, *eskv = nullptr;  // Engram wkv: [rank][kEngramN] (L1), scales [rank][kEngramN/32][192]
  uint8_t *wob = nullptr, *sob = nullptr;    // wo_b: [rank][5120][kOPart] (L1, each rank's K slice), scales
  // Token-owner 64-head encoder attention (DSGB10_PF_TOA, L < 20): all ranks' wq_b, wo_a, and attn_sink
  uint8_t *wqb = nullptr, *sqb = nullptr, *woa = nullptr, *soa = nullptr;
  float* sink = nullptr;
};

struct Prefill {
  int cap = 0, Q = 0;        // Q = q_rows(cap)
  int rq = 0, r0 = 0, n = 0;  // the chunk in progress: rows per rank, this rank's first row and count
  int a_cur = 0;              // vision: the chunk's (or the replay's) first position
  bool toa = false;           // token-owner 64-head encoder attention (DSGB10_PF_TOA, L < 20)
  bool swa_boundary = false;  // unanimous TOA startup vote
  bool paired = false;        // paired 2-chunk W1/W3 prefill (DSGB10_PF_PAIRED, TP=4 L < 20)
  SwaGather swa;              // computed once per chunk and retained across layer slices
  // this rank's rows (row 0 = the chunk's row r0)
  bf16 *x, *mid, *y, *yraw, *sub;
  // paired 2nd chunk rank-local state (when paired == true)
  bf16 *p2_x = nullptr, *p2_mid = nullptr, *p2_y = nullptr;
  int* p2_topk = nullptr;
  // the mixes: the attention's own (post, comb) and the FFN's pre (from x), the FFN's own and the next
  // attention's pre (from mid)
  float *a_pre, *a_post, *a_comb, *pm, *f_post, *f_comb;
  float *p2_a_pre = nullptr, *p2_a_post = nullptr, *p2_a_comb = nullptr;
  float *p2_pm = nullptr, *p2_f_post = nullptr, *p2_f_comb = nullptr;
  float *ysum, *gl, *wpf, *wpf_all, *wpf_s;
  bf16 *iq, *e_kv;
  // every row
  bf16 *part, *qa, *kvx, *qr, *q, *o;
  float *ckvf, *cscf, *rwts, *ymoe;
  uint8_t *yq, *ys, *qq, *qs, *qq_s, *qs_s, *oq, *os, *gath;
  uint8_t *oqa, *osa;  // every rank's wo_a output (act_quant) for this rank's rows: [rank][Q][kOPart], scales
  uint8_t *lin_kv, *lin_sc;  // one layer's window: up to 127 positions before the chunk, then the chunk
  int *tok, *pos, *pos_s, *ridx, *counters, *topk_mine, *topk_tmp, *topk[kIdxSlots], *pool;
  // keys: a batch of the dense scans' rows (kIdxBatch x kstride), or the Reindex scans' rows (Q x the pool)
  uint16_t *keys, *bkeys, *topkey, *poolkey;
  uint8_t* iqf;  // the dense scans' queries (attn::IndexQ): codes, scales, head weights of this rank's rows
  uint32_t* iqsc;
  float* iqw;
  uint8_t* moe_ws;
  cudaStream_t cs = nullptr;  // the reduce-scatters of the column groups (high priority)
  cudaEvent_t ev_grp[kColGroups], ev_cs;
  int32_t* tok_h;  // pinned staging of the chunk's tokens
  // CED: this rank's records of the positions kept (its own rows of them), every rank's (the replay's
  // all-gather); per slot the position (-1: none) and the rank whose row it was; the end of the last
  // encoder chunk (a chunk that does not continue it starts a new run of positions)
  uint8_t *ced_rows, *ced_gath;
  int ced_pos[kReplay], ced_src[kReplay];
  int ced_end = -1;
  // Engram: two sets of lookups, so the next chunk's run while this one computes
  uint8_t *e_send[2][2], *e_gath, *e_xq, *e_xs, *e_part;
  model::vmm::Growing e_send_mem[2][2], e_gath_mem;  // what backs e_send and e_gath: as much as the lookups needed
  uint32_t* e_off[2][2];
  int *e_usrc = nullptr, *e_umap = nullptr;  // device staging for exact Engram projection dedup
  int *e_usrc_h = nullptr, *e_umap_h = nullptr;  // pinned host staging
  uint64_t *e_done, *e_wait;  // pinned [set][layer]: the store's completion flags, the seqs to wait for
  size_t e_seg[2][2] = {};
  int e_pos0[2] = {-1, -1}, e_n[2] = {0, 0};  // the positions of each set's pending lookups (-1: none)
  int e_last = 1;  // the set of the chunk enqueued last: the next chunk's lookups go to the other
  int e_ag_prepped = -1;  // layer whose Engram allgather was already launched asynchronously on p.cs
  std::vector<uint32_t> ids[2];
  // Interruptible prefill slice continuation state (v8 Bet 1; zero extra VRAM)
  bool sl_active = false;
  bool sl_ced = false;
  bool sl_replay = false;
  bool sl_pair = false;
  int sl_slot = -1;
  int sl_slot2 = -1;
  int sl_handle = -1;
  int sl_handle2 = -1;
  int sl_a = 0, sl_M = 0;
  int sl_M1 = 0, sl_M2 = 0;
  int sl_next_L = 0;
  int sl_set = -1;
  std::vector<std::pair<int, uint8_t*>> sl_snaps;
  PLayer pl[kLayers];
};

}  // namespace model::detail
