// Prefill in chunks of many rows (model.h prefill): every layer, every row, with the prefill GEMMs
// (engine/kernels prefill.cu) and the attention kernels' multi-row forms. The arithmetic follows the
// decode step (model.cu): the same weights, sums in rank order, bf16 roundings at the same points, so
// a position's state does not depend on which path computed it beyond summation order.
//
// Sequence parallel around the residual stream (prefill.h): rank r owns rows [r q, r q + n) of the
// chunk. Its stream, the mixes and each sublayer boundary (dsk::hc_boundary_p: hc_post, the next
// sublayer's mixes, hc_pre, its norm and act_quant) cover those rows only, and a sublayer's partial
// sums arrive by a reduce-scatter by rows instead of an all-reduce. Per layer:
// - attention: wq_a, wkv (and the compressor's wkv / wgate) for this rank's rows with every rank's
//   weights (PLayer), one all-gather of the results; then on every row, as the decode step splits it:
//   the window through a linear buffer (the 127 positions before the chunk, from the ring, then the
//   chunk; the last 256 back into the ring), q_norm, wq_b (this rank's heads), the index layers' top-k
//   (the indexer for this rank's rows, all-gathered), sparse attention, wo_a; an all-to-all of wo_a's
//   outputs, so that wo_b runs on this rank's rows with every rank's slice of it (PLayer), the four
//   partial sums added in rank order as a reduce-scatter adds them; the boundary into the FFN;
// - FFN: the router for this rank's rows; one all-gather of the FFN input's act_quant and the routes;
//   the MoE over every row (this rank's 576 columns of every expert); a reduce-scatter in fp32
//   (model.py's), with the experts' combine inside it unless the MoE fuses it into its down kernel;
//   the boundary into the next layer;
// - Engram (layers 1 and 14): this rank's rows with every rank's wkv (PLayer).
//
// CED (docs/ced.md "What the engine has to do"): an encoder chunk runs layers 0-19, then layer 20's
// compressor for its rows (the decoder's global KV and index keys, the exact path's), and keeps its
// last 128 positions' layer-20 input (ced_keep). The chunk that samples then replays layers 20-39 over
// [P - 128, P) as a chunk of 128 rows whose window starts at P - 128 (ced_replay), and the head reads it.
#include "model/prefill.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "kernels/prefill_attn.h"
#include "dspark/dspark.h"
#include "model/nvtx.h"
#include "model/scratch_arena.h"
#include "model/state.h"
#include "model/v18_flags.h"

namespace model {

using namespace detail;

namespace {

// On unified-memory GPUs (e.g. GB10, cudaDevAttrIntegrated == 1), cudaMemGetInfo() reports Linux
// MemFree and ignores reclaimable Inactive(file) page cache even though cudaMalloc reclaims it
// transparently. Return max(dfree, MemAvailable) (capped at dtotal) so stale page cache on any
// rank never falsely skips DSGB10_PF_TOA=1.
size_t effective_device_free(size_t dfree, size_t dtotal) {
  int dev = 0, integrated = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev) != cudaSuccess || !integrated) {
    return dfree;
  }
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return dfree;
  char line[256];
  size_t kb = 0;
  while (std::fgets(line, sizeof line, f)) {
    if (std::sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
  }
  std::fclose(f);
  const size_t avail = kb << 10;
  return std::min(dtotal, std::max(dfree, avail));
}

}  // namespace

void Model::Impl::use_gathered(int g, int n) {
  if (!graphs.empty()) die("model: the steps' weights cannot move after a step graph is captured");
  for (int L = 0; L < n; ++L) {
    LayerW& w = lw[L];
    const PLayer& G = pf->pl[L];
    if (g == 2) {
      w.wqa = G.wqa + (size_t)rank * kQaPart * kDim, w.sqa = G.sqa + (size_t)rank * (kQaPart / 32) * (kDim / 32);
      w.wkv = G.wkv + (size_t)rank * kKvPart * kDim, w.skv = G.skv + (size_t)rank * (kKvPart / 32) * (kDim / 32);
      w.wob = G.wob + (size_t)rank * kDim * kOPart, w.sob = G.sob + (size_t)rank * (kDim / 32) * (kOPart / 32);
    } else {
      w.wqb = G.wqb + (size_t)rank * kQ * kQLora, w.sqb = G.sqb + (size_t)rank * (kQ / 32) * (kQLora / 32);
      w.woa = G.woa + (size_t)rank * kOPart * kWoaK, w.soa = G.soa + (size_t)rank * (kOPart / 32) * (kWoaK / 32);
    }
  }
  if (const uint64_t b = file->drop(g))
    std::printf("rank %d: %.2f GiB of attention weights freed: the steps read the prefill's gathered copy\n", rank,
                b / 1073741824.0);
}

// A Prefill's own buffers and streams, for chunks of up to M rows: everything but the gathered weights (pl).
void Model::Impl::prefill_buffers(Prefill& p, int M) {
  const int Q = q_rows(M), padded = kRanks * Q;
  p.cap = M, p.Q = Q;
  int mf = M;  // the largest chunk whose MoE fuses its combine: only those use ymoe and ysum
  // Preserve TP=8 old fused upper bound (P*(256+kInterTile) <= 12 MiB, M<=3640) so ymoe/ysum can never overflow on fallback.
  auto may_fuse = [](int m) {
    if (dsk::moe_prefill_fuses(m)) return true;
    if constexpr (kRanks == 8) return (size_t)m * kTopK * (256 + kInterTile) <= (12u << 20);
    return false;
  };
  while (mf > 1 && !may_fuse(mf)) --mf;
  p.x = dalloc<bf16>((size_t)Q * kHcDim);
  p.mid = dalloc<bf16>((size_t)Q * kHcDim);
  p.y = dalloc<bf16>((size_t)Q * kDim);
  p.yraw = dalloc<bf16>((size_t)Q * kDim);
  p.sub = dalloc<bf16>((size_t)Q * kDim);
  p.a_pre = dalloc<float>((size_t)Q * kHc);
  p.a_post = dalloc<float>((size_t)Q * kHc);
  p.a_comb = dalloc<float>((size_t)Q * kHc * kHc);
  p.pm = dalloc<float>((size_t)Q * kHc);
  p.f_post = dalloc<float>((size_t)Q * kHc);
  p.f_comb = dalloc<float>((size_t)Q * kHc * kHc);
  p.ysum = dalloc<float>((size_t)q_rows(mf) * kDim);
  p.gl = dalloc<float>((size_t)Q * kExperts);
  p.rwts = dalloc<float>((size_t)padded * kTopK);
  p.ymoe = dalloc<float>((size_t)kRanks * q_rows(mf) * kDim);
  p.yq = dalloc<uint8_t>((size_t)padded * kDim);
  p.ys = dalloc<uint8_t>((size_t)padded * kDim / 32);
  p.gath = dalloc<uint8_t>((size_t)Model::kMaxPackSegs * kRanks * kDim * 2);
  p.tok = dalloc<int>(M);
  p.pos = dalloc<int>(M);
  p.ridx = dalloc<int>((size_t)padded * kTopK);
  p.counters = dalloc<int>(Q);
  p.pool = dalloc<int>((size_t)Q * kPoolBlocks);
  // A chunk's phases follow one another, so their temporaries share one buffer (below). Wave probes overlap two
  // layers' attention and FFN, and keep theirs apart.
  const bool scratch_reuse = pf_scratch() != 0 && opt.wave_probe == 0;
  const size_t topk_elems = (size_t)padded * kIdxTopk;
  const size_t moe_bytes = dsk::moe_prefill_workspace_bytes(M, kExperts);
  const auto bind_scratch = [&](detail::ScratchArena& arena) {
    auto bind = [&]<class T>(T*& ptr, size_t count) { arena.bind(ptr, count, dalloc<T>); };
    // Phase 1 (attention prep & window): live until WO completes on st and ring_copy joins.
    bind(p.q, (size_t)M * kQ);
    bind(p.qa, (size_t)padded * kQLora);
    bind(p.kvx, (size_t)padded * kHead);
    bind(p.qr, (size_t)M * kQLora);
    bind(p.qq, (size_t)padded * kQLora);
    bind(p.qs, (size_t)padded * kQLora / 32);
    bind(p.ckvf, (size_t)padded * kHead);
    bind(p.cscf, (size_t)padded * kHead);
    bind(p.lin_kv, (size_t)(padded + 127) * kHead);
    bind(p.lin_sc, (size_t)(padded + 127) * kHead / 32);

    // Phase 2a (indexer): completes and joins st before attention writes O.
    const size_t idx_mark = arena.mark();
    bind(p.wpf, (size_t)Q * kIdxHeads);
    bind(p.wpf_all, (size_t)padded * kIdxHeads);
    bind(p.wpf_s, (size_t)Q * kIdxHeads);
    bind(p.iq, (size_t)Q * kIdxQ);
    bind(p.qq_s, (size_t)Q * kQLora);
    bind(p.qs_s, (size_t)Q * kQLora / 32);
    bind(p.pos_s, (size_t)Q);
    bind(p.iqf, (size_t)Q * kIdxHeads * 64);
    bind(p.iqsc, (size_t)Q * kIdxHeads);
    bind(p.iqw, (size_t)Q * kIdxHeads);
    bind(p.keys, std::max((size_t)kIdxBatch * kstride, (size_t)Q * kPoolBlocks * 8));
    bind(p.bkeys, (size_t)kIdxBatch * kstride / 8);
    bind(p.topk_mine, (size_t)Q * kIdxTopk);
    bind(p.topkey, (size_t)Q * kIdxTopk);
    bind(p.poolkey, (size_t)Q * kPoolBlocks);
    if (scratch_reuse) bind(p.topk_tmp, topk_elems);

    // Phase 2b (attention output & WO projection): disjoint from indexer, joins before MoE.
    arena.reset(idx_mark);
    bind(p.o, (size_t)M * kQ);
    bind(p.part, (size_t)padded * kDim);
    bind(p.oq, (size_t)padded * kOPart);
    bind(p.os, (size_t)padded * kOPart / 32);
    bind(p.oqa, (size_t)padded * kOPart);
    bind(p.osa, (size_t)padded * kOPart / 32);

    // Phase 3 (Engram): runs on st after prior MoE joins and before attention prep.
    arena.reset(0);
    bind(p.e_xq, (size_t)Q * kEngramK);
    bind(p.e_xs, (size_t)Q * kEngramK / 32);
    bind(p.e_kv, (size_t)kRanks * Q * kEngramN);
    bind(p.e_part, (size_t)kRanks * Q * kEngramPartBytes);

    // Phase 4 (MoE workspace): dominates peak and aliases offset 0 once attention/WO joins.
    arena.reset(0);
    bind(p.moe_ws, moe_bytes);
  };
  detail::ScratchArena arena;
  uint8_t* backing = nullptr;
  if (scratch_reuse) {
    // index_source(L) is monotonically non-decreasing across layers (and yields),
    // so one live top-k slot suffices while index_p stages gathers in arena topk_tmp.
    int* topk_live = dalloc<int>(topk_elems);
    for (auto& t : p.topk) t = topk_live;
    bind_scratch(arena);
    backing = dalloc<uint8_t>(arena.peak);
  } else {
    for (auto& t : p.topk) t = dalloc<int>(topk_elems);
    p.topk_tmp = p.topk[kIdxSlots - 1];
  }
  arena.begin_bind(backing);
  bind_scratch(arena);
  if (backing) {
    const size_t topk_slot_bytes = detail::ScratchArena::align(topk_elems * sizeof(int));
    const size_t baseline_bytes = (arena.separate - topk_slot_bytes) + (size_t)kIdxSlots * topk_slot_bytes;
    const size_t reused_bytes = arena.peak + topk_slot_bytes;
    std::printf("rank %d: prefill scratch %zu bytes, saved %zu bytes for %d rows\n", rank, arena.peak,
                baseline_bytes > reused_bytes ? baseline_bytes - reused_bytes : 0, M);
  }
  {
    int lo = 0, hi = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&p.cs, cudaStreamNonBlocking, hi));
    for (auto& e : p.ev_grp) CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_cs, cudaEventDisableTiming));
  }
  p.tok_h = halloc<int32_t>(2 * M);
  p.ced_rows = dalloc<uint8_t>((size_t)kReplay * kCedRow);
  p.ced_gath = dalloc<uint8_t>((size_t)kRanks * kReplay * kCedRow);
  std::fill(p.ced_pos, p.ced_pos + kReplay, -1);
  // One rank may own every cell (a prompt of one token over and over), and then a segment is this large; as a rule
  // it is a quarter. prefill_engram() backs what a chunk's lookups need.
  const size_t seg = (size_t)M * kEngramCols * kEngramRow;
  for (int set = 0; set < 2; ++set)
    for (int e = 0; e < 2; ++e) {
      p.e_send[set][e] = p.e_send_mem[set][e].reserve(seg, true);
      p.e_off[set][e] = halloc<uint32_t>((size_t)M * kEngramCols);
    }
  p.e_done = halloc<uint64_t>(4);
  p.e_wait = halloc<uint64_t>(4);
  p.e_gath = p.e_gath_mem.reserve(kRanks * seg, false);
  p.e_usrc = dalloc<int>((size_t)Q);
  p.e_umap = dalloc<int>((size_t)Q);
  p.e_usrc_h = halloc<int>((size_t)4 * Q);
  p.e_umap_h = halloc<int>((size_t)4 * Q);
}

void Model::Impl::prefill_alloc(comm::Ring* ring) {
  if (pf) return;
  dsk::prefill_tune_env(rank);  // DSGB10_PF_TUNE
  size_t free0 = 0, free1 = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free0, &total));
  pf = std::make_unique<Prefill>();
  Prefill& p = *pf;
  const int M = std::max(opt.prefill_rows, kReplay), Q = q_rows(M), padded = kRanks * Q;  // CED replays 128 rows
  prefill_buffers(p, M);
  // bf16 weights the prefill GEMMs read in the GEMV's tiled layout (tile_fp8 with 2 bytes per element),
  // and every rank's slices of the weights this rank's rows need whole (PLayer)
  uint8_t* tmp = dalloc<uint8_t>((size_t)kHead * kDim * 2);  // a gathered compressor matrix before tiling
  const size_t ewb = (size_t)kEngramN * kEngramK, esb = (size_t)kEngramN / 32 * (kEngramK / 32);
  for (int L = 0; L < kLayers; ++L) {
    LayerW& w = lw[L];
    PLayer& g = p.pl[L];
    if (w.ix_wproj) {
      w.p_wproj = dalloc<uint8_t>((size_t)kIdxHeads * kDim * 2);
      dsk::tile_fp8(reinterpret_cast<const uint8_t*>(w.ix_wproj), w.p_wproj, kIdxHeads, kDim * 2, st);
    }
    for (int h = 0; h < 2; ++h) {
      w.p_hcfn[h] = reinterpret_cast<uint32_t*>(dalloc<uint8_t>(dsk::hc_fn_parts_bytes()));
      dsk::hc_fn_parts(w.hc_fn[h], w.p_hcfn[h], st);
    }
    g.wqa = dalloc<uint8_t>((size_t)kQLora * kDim);
    g.sqa = dalloc<uint8_t>((size_t)kQLora / 32 * (kDim / 32));
    g.wkv = dalloc<uint8_t>((size_t)kHead * kDim);
    g.skv = dalloc<uint8_t>((size_t)kHead / 32 * (kDim / 32));
    g.wob = dalloc<uint8_t>((size_t)kRanks * kDim * kOPart);
    g.sob = dalloc<uint8_t>((size_t)kRanks * (kDim / 32) * (kOPart / 32));
    if (kv_src(L)) {
      g.ckv = dalloc<uint8_t>((size_t)kHead * kDim * 2);
      if (w.c_wgate) g.cgate = dalloc<uint8_t>((size_t)kHead * kDim * 2);
    }
    if (engram_layer(L) && store) g.ewkv = dalloc<uint8_t>(kRanks * ewb), g.eskv = dalloc<uint8_t>(kRanks * esb);
  }
  if (ring) ring->barrier();
  for (int L = 0; L < kLayers; ++L) {
    const LayerW& w = lw[L];
    PLayer& g = p.pl[L];
    // L1 tiles of 8 rows and scale rows of 32 concatenate, so the gathered slices are the whole matrices
    const comm::AgSeg ga[6] = {{w.wqa, g.wqa, (size_t)kQaPart * kDim},
                               {w.sqa, g.sqa, (size_t)kQaPart / 32 * (kDim / 32)},
                               {w.wkv, g.wkv, (size_t)kKvPart * kDim},
                               {w.skv, g.skv, (size_t)kKvPart / 32 * (kDim / 32)},
                               {w.wob, g.wob, (size_t)kDim * kOPart},
                               {w.sob, g.sob, (size_t)(kDim / 32) * (kOPart / 32)}};
    comm::allgather_multi(ch, ga, 6, st);
    if (kv_src(L)) {  // this rank's rows of each compressor matrix, gathered, then tiled
      comm::allgather(ch, w.c_wkv, tmp, (size_t)kCompPart * kDim * 2, st);
      dsk::tile_fp8(tmp, g.ckv, kHead, kDim * 2, st);
      if (w.c_wgate) {
        comm::allgather(ch, w.c_wgate, tmp, (size_t)kCompPart * kDim * 2, st);
        dsk::tile_fp8(tmp, g.cgate, kHead, kDim * 2, st);
      }
    }
    if (engram_layer(L) && store) {
      const comm::AgSeg ge[2] = {{w.e_wkv, g.ewkv, ewb}, {w.e_skv, g.eskv, esb}};
      comm::allgather_multi(ch, ge, 2, st);
    }
  }
  sync();
  CUDA_CHECK(cudaFree(tmp));
  if (ring) use_gathered(2, kLayers);
  CUDA_CHECK(cudaMemGetInfo(&free1, &total));
  const size_t eff_free1 = effective_device_free(free1, total);
  const double delta_gib = free0 >= free1 ? (double)(free0 - free1) / 1073741824.0 : 0.0;
  std::printf("rank %d: prefill buffers and gathered weights for %d-row chunks: %.2f GiB (%.2f GiB free, %.2f GiB avail)\n",
              rank, M, delta_gib, free1 / 1073741824.0, eff_free1 / 1073741824.0);
  // Token-owner 64-head encoder attention (DSGB10_PF_TOA, L < 20): replicate wq_b, wo_a, and attn_sink across
  // all ranks (~1.06 GiB/rank) when every rank has >= 10.0 GiB effective free memory, eliminating all 20
  // WO-A all-to-alls and 17 of 20 Q-LoRA all-gathers while preserving bit-identical rank-order WO-B partials.
  static const bool want_toa = !std::getenv("DSGB10_PF_TOA") || std::atoi(std::getenv("DSGB10_PF_TOA")) != 0;
  if (want_toa && opt.n_layers >= 20) {
    uint64_t f_loc[2] = {(uint64_t)eff_free1, 0};
    // Reuse the spare word in the TOA vote. A disabled or older rank votes
    // zero, so all ranks keep the full KV gather in that case.
    {
      const char* v = std::getenv("DSGB10_PF_SWA_BOUNDARY_AG");
      f_loc[1] = !v || std::atoi(v) != 0;
    }
    uint64_t f_all[kRanks][2] = {};
    CUDA_CHECK(cudaMemcpyAsync(p.gath + (size_t)rank * 16, f_loc, 16, cudaMemcpyHostToDevice, st));
    comm::allgather(ch, p.gath + (size_t)rank * 16, p.gath, 16, st);
    CUDA_CHECK(cudaMemcpyAsync(f_all, p.gath, sizeof(f_all), cudaMemcpyDeviceToHost, st));
    sync();
    uint64_t min_free = f_all[0][0];
    for (int r = 1; r < kRanks; ++r) min_free = std::min(min_free, f_all[r][0]);
    // less what is promised and not taken yet: the live KV's memory, which comes with the sessions
    const uint64_t kv_owed = live ? live->full_bytes() - std::min(live->full_bytes(), live->bytes()) : 0;
    min_free -= std::min(min_free, kv_owed);
    if (min_free >= (uint64_t)(10.0 * 1073741824.0)) {
      const size_t wqb_b = (size_t)kQ * kQLora, sqb_b = (size_t)(kQ / 32) * (kQLora / 32);
      const size_t woa_b = (size_t)kOPart * kWoaK, soa_b = (size_t)(kOPart / 32) * (kWoaK / 32);
      for (int L = 0; L < 20; ++L) {
        PLayer& g = p.pl[L];
        g.wqb = dalloc<uint8_t>(kRanks * wqb_b);
        g.sqb = dalloc<uint8_t>(kRanks * sqb_b);
        g.woa = dalloc<uint8_t>(kRanks * woa_b);
        g.soa = dalloc<uint8_t>(kRanks * soa_b);
        g.sink = dalloc<float>((size_t)kRanks * kHeads);
      }
      if (ring) ring->barrier();
      for (int L = 0; L < 20; ++L) {
        const LayerW& w = lw[L];
        PLayer& g = p.pl[L];
        const comm::AgSeg gt[5] = {{w.wqb, g.wqb, wqb_b},
                                   {w.sqb, g.sqb, sqb_b},
                                   {w.woa, g.woa, woa_b},
                                   {w.soa, g.soa, soa_b},
                                   {w.sink, g.sink, (size_t)kHeads * sizeof(float)}};
        comm::allgather_multi(ch, gt, 5, st);
      }
      sync();
      if (ring) use_gathered(3, 20);
      p.toa = true;
      p.swa_boundary = true;
      for (const auto& vote : f_all) p.swa_boundary &= vote[1] == 1;
      size_t free2 = 0;
      CUDA_CHECK(cudaMemGetInfo(&free2, &total));
      if (rank == 0)
        std::printf("rank 0: prefill token-owner 64-head attention (DSGB10_PF_TOA=1): %.2f GiB (%.2f GiB free)\n",
                    (double)(free1 - free2) / 1073741824.0, free2 / 1073741824.0);
      // Paired 2-chunk encoder W1/W3 (DSGB10_PF_PAIRED): holds two chunks' rank-local residual/mixes
      // (~0.29-0.33 GiB) so layers 0..19 read all 384 routed W1/W3 experts once across up to 2*cap rows while
      // keeping Direct-MR W2 separate per chunk (<= 12 MiB L2-hot). 0-ULP bit-identical to separate chunks.
      static const bool want_paired =
          (kRanks == 4)
              ? (!std::getenv("DSGB10_PF_PAIRED") || std::atoi(std::getenv("DSGB10_PF_PAIRED")) != 0)
              : model::v18_knob("DSGB10_PF_PAIRED", true);
      if (M >= 8192 && min_free >= (uint64_t)(10.5 * 1073741824.0)) {
        uint64_t p_vote[2] = {want_paired ? 1ull : 0ull, 0ull}, p_all[kRanks][2] = {};
        CUDA_CHECK(cudaMemcpyAsync(p.gath + (size_t)rank * 16, p_vote, 16, cudaMemcpyHostToDevice, st));
        comm::allgather(ch, p.gath + (size_t)rank * 16, p.gath, 16, st);
        CUDA_CHECK(cudaMemcpyAsync(p_all, p.gath, sizeof(p_all), cudaMemcpyDeviceToHost, st));
        sync();
        bool all_ok = true;
        for (int r = 0; r < kRanks; ++r) all_ok &= (p_all[r][0] == 1);
        if (all_ok) {
          // Reallocate yq/ys/ridx/rwts to 2*padded rows contiguous so [C0 | C1] feeds joint W1/W3 with zero copy.
          CUDA_CHECK(cudaFree(p.yq));
          CUDA_CHECK(cudaFree(p.ys));
          CUDA_CHECK(cudaFree(p.ridx));
          CUDA_CHECK(cudaFree(p.rwts));
          p.yq = dalloc<uint8_t>((size_t)2 * padded * kDim);
          p.ys = dalloc<uint8_t>((size_t)2 * padded * kDim / 32);
          p.ridx = dalloc<int>((size_t)2 * padded * kTopK);
          p.rwts = dalloc<float>((size_t)2 * padded * kTopK);
          p.p2_x = dalloc<bf16>((size_t)Q * kHcDim);
          p.p2_mid = dalloc<bf16>((size_t)Q * kHcDim);
          p.p2_y = dalloc<bf16>((size_t)Q * kDim);
          p.p2_topk = dalloc<int>((size_t)padded * kIdxTopk);
          p.p2_a_pre = dalloc<float>((size_t)Q * kHc);
          p.p2_a_post = dalloc<float>((size_t)Q * kHc);
          p.p2_a_comb = dalloc<float>((size_t)Q * kHc * kHc);
          p.p2_pm = dalloc<float>((size_t)Q * kHc);
          p.p2_f_post = dalloc<float>((size_t)Q * kHc);
          p.p2_f_comb = dalloc<float>((size_t)Q * kHc * kHc);
          p.paired = true;
          size_t free3 = 0;
          CUDA_CHECK(cudaMemGetInfo(&free3, &total));
          if (rank == 0)
            std::printf("rank 0: prefill paired 2-chunk W1/W3 (DSGB10_PF_PAIRED=1): max %d rows (%.2f GiB, %.2f GiB free)\n",
                        2 * M, (free2 > free3 ? (double)(free2 - free3) : 0.0) / 1073741824.0, free3 / 1073741824.0);
        }
      }
    } else if (rank == 0) {
      std::printf("rank 0: prefill token-owner attention skipped (min free %.2f GiB < 10.0 GiB; preserving session store)\n",
                  min_free / 1073741824.0);
    }
  }
  // DSGB10_PF_NEST: a second, small set of buffers. A short read's chunks run in it between the layer
  // slices of a long chunk, whose state stays in the first set (prefill_side). The gathered weights are
  // shared. Its capacity covers the padded rows (4 q_rows(M) <= M + 31), so that a chunk of at most
  // pf_nest_rows() rows takes the same kernels in either set.
  if (const int nest = pf_nest_rows()) {
    size_t free2 = 0, free3 = 0;
    CUDA_CHECK(cudaMemGetInfo(&free2, &total));
    pf_alt = std::make_unique<Prefill>();
    Prefill& s = *pf_alt;
    prefill_buffers(s, std::max(nest, kReplay) + 64);
    std::copy(std::begin(p.pl), std::end(p.pl), std::begin(s.pl));
    s.toa = p.toa;
    s.swa_boundary = p.swa_boundary;
    sync();
    CUDA_CHECK(cudaMemGetInfo(&free3, &total));
    std::printf("rank %d: prefill side buffers for nested chunks of up to %d rows (DSGB10_PF_NEST): %.2f GiB\n", rank,
                nest, free2 >= free3 ? (double)(free2 - free3) / 1073741824.0 : 0.0);
  }
}

void Model::prefill_side(bool on) {
  Impl& d = *d_;
  if (on == d.pf_side) return;
  if (!d.pf || !d.pf_alt) die("model: prefill_side without the side buffers (DSGB10_PF_NEST)");
  std::swap(d.pf, d.pf_alt);
  d.pf_side = on;
}

#ifdef DSGB10_NVTX
// Profiling builds: DSGB10_ROUTE_DUMP=<dir> has rank 0 write each pass's routes (every row, after the
// FFN's all-gather) to <dir>/a<pos>.m<M>.L<LL>.i32, int32 [M][6] (bench_kernels moereal's layout). It
// synchronizes the stream once a layer: for counting the experts a turn touches, never for timing.
static const char* route_dump_dir() {
  static const char* d = std::getenv("DSGB10_ROUTE_DUMP");
  return d && *d ? d : nullptr;
}
static int g_dump_a = -1;  // the pass's first position (the replay's: P - 128)
static void dump_routes(const Prefill& p, int L, int M, cudaStream_t st) {
  std::vector<int> h((size_t)kRanks * p.rq * kTopK), rows;
  CUDA_CHECK(cudaMemcpyAsync(h.data(), p.ridx, h.size() * 4, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  for (int r = 0; r < kRanks; ++r) {
    const int n = std::max(0, std::min(p.rq, M - r * p.rq));
    rows.insert(rows.end(), h.begin() + (size_t)r * p.rq * kTopK, h.begin() + ((size_t)r * p.rq + n) * kTopK);
  }
  char path[512];
  std::snprintf(path, sizeof path, "%s/a%d.m%d.L%02d.i32", route_dump_dir(), g_dump_a, M, L);
  FILE* f = std::fopen(path, "wb");
  if (!f) die("route dump: cannot write %s", path);
  std::fwrite(rows.data(), 4, rows.size(), f);
  std::fclose(f);
}
#endif


// ---- drafter2: feature dump for drafter self-distillation (DSGB10_FEAT_DUMP=<dir>; data collection only) ----
static const std::string& feat_dir() {
  static const std::string d = [] {
    const char* e = std::getenv("DSGB10_FEAT_DUMP");
    std::string v = e ? e : "";
    if (v.rfind("~/", 0) == 0 && std::getenv("HOME")) v = std::string(std::getenv("HOME")) + v.substr(1);
    return v;
  }();
  return d;
}
static int feat_rank() {
  static const int r = std::getenv("DSGB10_FEAT_RANK") ? std::atoi(std::getenv("DSGB10_FEAT_RANK")) : kRanks - 1;
  return r;
}
constexpr int kFeatRow = dspark::kMainK + kDim;  // bf16 values per row: main_hidden, then the final collapse
static uint16_t *g_feat = nullptr, *g_feat_all = nullptr;
static int g_feat_rows = 0;
static long g_feat_ctr = 0;
static void feat_hidden(const Prefill& p, int L, cudaStream_t st) {
  if (g_feat_rows < p.Q) {
    CUDA_CHECK(cudaStreamSynchronize(st));
    if (g_feat) CUDA_CHECK(cudaFree(g_feat));
    if (g_feat_all) CUDA_CHECK(cudaFree(g_feat_all));
    g_feat = dalloc<uint16_t>((size_t)p.Q * kFeatRow);
    g_feat_all = dalloc<uint16_t>((size_t)kRanks * p.Q * kFeatRow);
    g_feat_rows = p.Q;
  }
  for (int r = 0; r < p.n; r += dspark::kMaxHidden) {
    const int m = std::min(dspark::kMaxHidden, p.n - r);
    // main_hidden writes columns [5120 * slot, +5120) of rows of stride kMainK; here rows of stride kFeatRow
    dspark::main_hidden(U(p.x) + (size_t)r * kHcDim, m, L - 37, g_feat_all + (size_t)r * dspark::kMainK, false, st);
    CUDA_CHECK(cudaMemcpy2DAsync(g_feat + (size_t)r * kFeatRow + (L - 37) * kDim, (size_t)kFeatRow * 2,
                                 g_feat_all + (size_t)r * dspark::kMainK + (L - 37) * kDim, (size_t)dspark::kMainK * 2,
                                 (size_t)kDim * 2, m, cudaMemcpyDeviceToDevice, st));
  }
}
static void feat_write(const Prefill& p, const comm::DevChannel& ch, int a, int M, int rank, const int32_t* toks,
                       cudaStream_t st) {
  if (p.n > 0)
    CUDA_CHECK(cudaMemcpy2DAsync(g_feat + dspark::kMainK, (size_t)kFeatRow * 2, p.yraw, (size_t)kDim * 2,
                                 (size_t)kDim * 2, p.n, cudaMemcpyDeviceToDevice, st));
  comm::allgather(ch, g_feat, g_feat_all, (size_t)p.Q * kFeatRow * 2, st);  // every rank, the same order
  const long c = g_feat_ctr++;
  if (rank != feat_rank()) return;
  CUDA_CHECK(cudaStreamSynchronize(st));
  char path[1024];
  std::snprintf(path, sizeof path, "%s/c%07ld.a%d.bin", feat_dir().c_str(), c, a);
  FILE* f = std::fopen(path, "wb");
  if (!f) die("feat dump: cannot write %s", path);
  const int32_t hdr[8] = {0x44465432, a, M, p.rq, 0, 0, 0, 0};
  std::fwrite(hdr, 4, 8, f);
  std::fwrite(toks, 4, M, f);
  std::vector<uint16_t> h((size_t)p.rq * kFeatRow);
  for (int r = 0; r < kRanks; ++r) {
    const int n = std::max(0, std::min(p.rq, M - r * p.rq));
    if (n == 0) continue;
    CUDA_CHECK(cudaMemcpy(h.data(), g_feat_all + (size_t)r * p.Q * kFeatRow, (size_t)n * kFeatRow * 2,
                          cudaMemcpyDeviceToHost));
    std::fwrite(h.data(), 2, (size_t)n * kFeatRow, f);
  }
  std::fclose(f);
}

// ---- Engram ---------------------------------------------------------------------------------------

void Model::Impl::prefill_engram(int a, int M, int set) {
  Prefill& p = *pf;
  p.e_pos0[set] = a, p.e_n[set] = M;
  if (!store) return;
  // a lookup no chunk used (a cancelled request's) may still be writing the set's buffers
  for (int i = 2 * set; i < 2 * set + 2; ++i)
    while (__atomic_load_n(&p.e_done[i], __ATOMIC_ACQUIRE) < p.e_wait[i]) {
    }
  if ((int)hist.size() < a + M) die("prefill: Engram lookups for [%d, %d) with %zu tokens", a, a + M, hist.size());
  p.ids[set].resize((size_t)M * 2 * kEngramCols);
  engram::hash_positions(*emap, hist.data(), nullptr, a, M, p.ids[set].data());
  for (int e = 0; e < 2; ++e) {
    engram::CellMap cm;
    cm.build(store->split(), e, p.ids[set].data(), M);
    cm.offsets(p.e_off[set][e]);
    p.e_seg[set][e] = cm.seg_bytes();
    p.e_send_mem[set][e].ensure(p.e_seg[set][e]);
    p.e_gath_mem.ensure(kRanks * p.e_seg[set][e]);
    engram::Request rq;
    rq.layer = e;
    rq.ids = p.ids[set].data();
    rq.n_pos = M;
    rq.out = p.e_send[set][e];
    rq.done = reinterpret_cast<std::atomic<uint64_t>*>(&p.e_done[2 * set + e]);
    rq.seq = p.e_wait[2 * set + e] = ++e_seq;
    store->submit(rq);
  }
}

void Model::Impl::prefill_engram_pack(const int* units, const int* lens, int nseg, int set) {
  Prefill& p = *pf;
  p.e_pos0[set] = -1, p.e_n[set] = 0;  // never alias a singleton lookup
  if (!store) return;
  for (int i = 2 * set; i < 2 * set + 2; ++i)
    while (__atomic_load_n(&p.e_done[i], __ATOMIC_ACQUIRE) < p.e_wait[i]) {
    }
  int M = 0;
  for (int i = 0; i < nseg; ++i) {
    const auto& hi = hist_of(units[i]);
    if ((int)hi.size() < lens[i])
      die("prefill_pack: Engram history too short for seg %d (%zu<%d)", i, hi.size(), lens[i]);
    M += lens[i];
  }
  p.ids[set].resize((size_t)M * 2 * kEngramCols);
  int off = 0;
  for (int i = 0; i < nseg; ++i) {
    const auto& hi = hist_of(units[i]);
    engram::hash_positions(*emap, hi.data(), nullptr, 0, lens[i], p.ids[set].data() + (size_t)off * 2 * kEngramCols);
    off += lens[i];
  }
  for (int e = 0; e < 2; ++e) {
    engram::CellMap cm;
    cm.build(store->split(), e, p.ids[set].data(), M);
    cm.offsets(p.e_off[set][e]);
    p.e_seg[set][e] = cm.seg_bytes();
    p.e_send_mem[set][e].ensure(p.e_seg[set][e]);
    p.e_gath_mem.ensure(kRanks * p.e_seg[set][e]);
    engram::Request rq;
    rq.layer = e;
    rq.ids = p.ids[set].data();
    rq.n_pos = M;
    rq.out = p.e_send[set][e];
    rq.done = reinterpret_cast<std::atomic<uint64_t>*>(&p.e_done[2 * set + e]);
    rq.seq = p.e_wait[2 * set + e] = ++e_seq;
    store->submit(rq);
  }
}

// This rank's rows: the lookups (every rank's cells, all-gathered), then every rank's quarter of the
// keys and the value with every rank's weights (one GEMM of four segments), the partial dots in the
// decode step's per-rank pieces, and the combine summing them in rank order.
void Model::Impl::engram_apply_p(int L, int M, int set, int next_set_ag) {
  NVTX_RANGE("engram L%02d", L);
  Prefill& p = *pf;
  const int e = engram_index(L);
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  if (p.e_ag_prepped == L) {
    CUDA_CHECK(cudaEventRecord(p.ev_cs, p.cs));
    CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_cs, 0));
    p.e_ag_prepped = -1;
  } else {
    ops::wait_seq(&p.e_done[2 * set + e], &p.e_wait[2 * set + e], st);
    comm::allgather(ch, p.e_send[set][e], p.e_gath, p.e_seg[set][e], st);
  }
  const int n = p.n;
  if (n == 0) return;
  static const bool pf_engram_dedup =
      !std::getenv("DSGB10_PF_ENGRAM_DEDUP") || std::atoi(std::getenv("DSGB10_PF_ENGRAM_DEDUP")) != 0;
  int U = n;
  const int* d_usrc = nullptr;
  const int* d_umap = nullptr;
  if (pf_engram_dedup && n >= 64) {
    // Exact 24-ID row deduplication: identical 24 Engram IDs produce bit-identical packed rows and WKV outputs.
    // Image tokens all share identical blocked-lookback IDs, collapsing vision spans to 1 unique row automatically.
    int* const usrc = p.e_usrc_h + (size_t)(2 * set + e) * p.Q;
    int* const umap = p.e_umap_h + (size_t)(2 * set + e) * p.Q;
    uint32_t tab_sz = 128;
    while (tab_sz < (uint32_t)(n * 2)) tab_sz <<= 1;
    std::vector<int> ht(tab_sz, -1);
    const uint32_t mask = tab_sz - 1;
    const uint32_t* const all_ids = p.ids[set].data();
    auto row_ids = [&](int i) -> const uint32_t* {
      return all_ids + ((size_t)(p.r0 + i) * 2 + e) * kEngramCols;
    };
    int nu = 0;
    for (int i = 0; i < n; ++i) {
      const uint32_t* const id = row_ids(i);
      uint64_t h = 14695981039346656037ULL;
      for (int c = 0; c < kEngramCols; ++c) h = (h ^ id[c]) * 1099511628211ULL;
      uint32_t slot = (uint32_t)((h ^ (h >> 32)) & mask);
      int found = -1;
      while (ht[slot] >= 0) {
        const int u = ht[slot];
        if (std::memcmp(row_ids(usrc[u]), id, kEngramCols * sizeof(uint32_t)) == 0) {
          found = u;
          break;
        }
        slot = (slot + 1) & mask;
      }
      if (found < 0) {
        found = nu;
        usrc[nu++] = i;
        ht[slot] = found;
      }
      umap[i] = found;
    }
    if (nu * 100 <= n * 85) {
      U = nu;
      CUDA_CHECK(cudaMemcpyAsync(p.e_usrc, usrc, (size_t)U * sizeof(int), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(p.e_umap, umap, (size_t)n * sizeof(int), cudaMemcpyHostToDevice, st));
      d_usrc = p.e_usrc;
      d_umap = p.e_umap;
    }
  }
  ops::engram_pack(p.e_gath, p.e_off[set][e] + (size_t)p.r0 * kEngramCols, U, p.e_xq, p.e_xs, st, d_usrc);
  if (next_set_ag >= 0) {
    // p.e_gath is dead once engram_pack finishes: overlap C1's Engram NVMe wait + allgather on p.cs
    // behind C0's ~15 ms Engram GEMM + partial + combine + fresh boundary!
    CUDA_CHECK(cudaEventRecord(p.ev_grp[0], st));
    CUDA_CHECK(cudaStreamWaitEvent(p.cs, p.ev_grp[0], 0));
    ops::wait_seq(&p.e_done[2 * next_set_ag + e], &p.e_wait[2 * next_set_ag + e], p.cs);
    comm::allgather(ch, p.e_send[next_set_ag][e], p.e_gath, p.e_seg[next_set_ag][e], p.cs);
  }
  const size_t wb = (size_t)kEngramN * kEngramK, sb = (size_t)kEngramN / 32 * (kEngramK / 32);
  dsk::Fp8Seg seg[kRanks];
  for (int r = 0; r < kRanks; ++r) seg[r] = {g.ewkv + r * wb, g.eskv + r * sb, p.e_kv + (size_t)r * p.Q * kEngramN, kEngramN};
  dsk::gemm_fp8_p(p.e_xq, p.e_xs, U, seg, kRanks, kEngramK, st);
  ops::engram_partial_all(p.x, p.e_kv, (size_t)p.Q * kEngramN, w.e_w, n, p.e_part, st, d_umap);
  if (!img_span.empty())  // vision: image rows pass through (gate * 0), as model.py's token_mask
    img_runs(p.a_cur + p.r0, n, [&](size_t, int i0, int i1) {
      for (int r = 0; r < kRanks; ++r)
        CUDA_CHECK(cudaMemset2DAsync(p.e_part + ((size_t)r * n + i0) * kEngramPartBytes + 32, kEngramPartBytes, 0,
                                     (size_t)kEngramSeg * 2, i1 - i0, st));
    });
  ops::engram_combine(p.x, p.e_part, n, p.x, st);
  if (next_set_ag >= 0) {
    // Join before C0's attention_p uses p.cs (already completed ~12 ms earlier during C0's Engram compute!).
    CUDA_CHECK(cudaEventRecord(p.ev_cs, p.cs));
    CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_cs, 0));
    p.e_ag_prepped = L;
  }
  (void)M;
}

// ---- mHC -------------------------------------------------------------------------------------------

// A sublayer boundary on this rank's M rows (model.py's single-pass mHC; every pointer at the rank's
// first row): the stream out = hc_post(sub, res, post, comb) (no sub: res itself, not copied), then for
// the next sublayer (nL, nh) its input y = norm(hc_pre(out, pre)) with yq / ys (at the rank's rows of the
// all-row arrays), and its mixes from out (pre_out: the pre of the sublayer after it). nL < 0: nothing to
// prepare (the stream changes before the next sublayer: an Engram layer; or the head's collapse, which
// takes yraw = hc_pre(out, pre) without a norm).
void Model::Impl::boundary_p(int M, const bf16* sub, const bf16* res, const float* post, const float* comb,
                             const float* pre, bf16* out, int nL, int nh, float* pre_out, float* post_out,
                             float* comb_out) {
  Prefill& p = *pf;
  dsk::HcBoundary b;
  b.sub = U(sub), b.res = U(res), b.post = post, b.comb = comb, b.pre = pre, b.y = U(out);
  b.x_out = U(p.yraw);
  if (nL >= 0) {
    const LayerW& w = lw[nL];
    b.fn_parts = w.p_hcfn[nh], b.scale = w.hc_scale[nh], b.base = w.hc_base[nh];
    b.norm_w = U(nh ? w.ffn_norm : w.attn_norm);
    b.x_out = U(p.y), b.xq = p.yq + (size_t)p.r0 * kDim, b.xs = p.ys + (size_t)p.r0 * (kDim / 32);
    b.pre_out = pre_out, b.post_out = post_out, b.comb_out = comb_out;
    // Attention layers without compressor or indexer read only p.yq/p.ys (never BF16 p.y).
    b.skip_x_write = (nh == 0 && !kv_src(nL) && !idx_src(nL));
  }
  dsk::hc_boundary_p(b, M, st);
}

// ---- row-split pieces ------------------------------------------------------------------------------

// Strided causal load balancing for encoder prefill index_p (L < 20):
// rank r processes interleaved rows row = kRanks*i + r so every rank sees identical causal scan lengths.
__global__ void __launch_bounds__(160) k_idx_gather(const uint8_t* __restrict__ qq, const uint8_t* __restrict__ qs,
                                                    const float* __restrict__ wpf_all, const int* __restrict__ pos,
                                                    uint8_t* __restrict__ qq_s, uint8_t* __restrict__ qs_s,
                                                    float* __restrict__ wpf_s, int* __restrict__ pos_s, int rank) {
  const int i = blockIdx.x, t = threadIdx.x;
  const int row = i * kRanks + rank;
  // kQLora = 1280 bytes = 160 * 8 bytes (uint2 per thread)
  reinterpret_cast<uint2*>(qq_s + (size_t)i * kQLora)[t] =
      reinterpret_cast<const uint2*>(qq + (size_t)row * kQLora)[t];
  if (t < kQLora / 32) qs_s[(size_t)i * (kQLora / 32) + t] = qs[(size_t)row * (kQLora / 32) + t];
  if (t < kIdxHeads) wpf_s[(size_t)i * kIdxHeads + t] = wpf_all[(size_t)row * kIdxHeads + t];
  if (t == 0) pos_s[i] = pos[row];
}

__global__ void __launch_bounds__(128) k_idx_unperm(const int* __restrict__ src, int* __restrict__ dst, int Q) {
  const int row = blockIdx.x, t = threadIdx.x;
  const int r = row & (kRanks - 1), i = row / kRanks;
  // kIdxTopk = 512 ints = 128 uint4s
  reinterpret_cast<uint4*>(dst + (size_t)row * kIdxTopk)[t] =
      reinterpret_cast<const uint4*>(src + (size_t)(r * Q + i) * kIdxTopk)[t];
}

// Query preparation for index_p (p_wproj, ix_wqb, index_q_prep): depends only on p.y, p.qq/p.qs, and p.pos,
// so attention_p can run it on st before rs_join to overlap with ring_copy + kv_write + compressor_emit_p on p.cs.
void Model::Impl::index_prep_p(int L, int M, bool wpf_ready) {
  NVTX_RANGE("index_prep L%02d", L);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  static const bool idx_stride = !std::getenv("DSGB10_PF_IDX_STRIDE") || std::atoi(std::getenv("DSGB10_PF_IDX_STRIDE")) != 0;
  if (idx_stride && L < 20 && !reindex(L) && M >= 512) {
    if (!wpf_ready) {
      if (n > 0) {
        dsk::gemm_bf16_p(p.y, n, w.p_wproj, kIdxHeads, kDim, p.wpf, st);
        ops::round_bf16(p.wpf, (size_t)n * kIdxHeads, st);
      }
      comm::allgather(ch, p.wpf, p.wpf_all, (size_t)Q * kIdxHeads * 4, st);
    }
    const int ns = rank < M ? (M - 1 - rank) / kRanks + 1 : 0;
    if (ns > 0) {
      k_idx_gather<<<ns, 160, 0, st>>>(p.qq, p.qs, p.wpf_all, p.pos, p.qq_s, p.qs_s, p.wpf_s, p.pos_s, rank);
      CUDA_CHECK(cudaGetLastError());
      const dsk::Fp8Seg qs{w.ix_wqb, w.ix_sqb, p.iq, kIdxQ};
      dsk::gemm_fp8_p(p.qq_s, p.qs_s, ns, &qs, 1, kQLora, st);
      const attn::IndexQ q{p.iqf, p.iqsc, p.iqw};
      attn::index_q_prep(U(p.iq), p.wpf_s, p.pos_s, rope_yarn, q, nullptr, ns, st);
    }
    return;
  }
  if (n > 0) {
    const dsk::Fp8Seg qs{w.ix_wqb, w.ix_sqb, p.iq, kIdxQ};
    dsk::gemm_fp8_p(p.qq + (size_t)r0 * kQLora, p.qs + (size_t)r0 * kQLora / 32, n, &qs, 1, kQLora, st);
    dsk::gemm_bf16_p(p.y, n, w.p_wproj, kIdxHeads, kDim, p.wpf, st);
    ops::round_bf16(p.wpf, (size_t)n * kIdxHeads, st);  // a bf16 F.linear, as the decode step's
    if (!reindex(L)) {
      const attn::IndexQ q{p.iqf, p.iqsc, p.iqw};
      attn::index_q_prep(U(p.iq), p.wpf, p.pos + r0, rope_yarn, q, nullptr, n, st);
    }
  }
}

// An index layer's top-k (layer 20: also the candidate pool) for this rank's rows, all-gathered into
// the layer's slot. On entry qq/qs hold every row's queries' act_quant and y this rank's normed input.
void Model::Impl::index_p(int L, int a, int M, bool prepped, bool wpf_ready, bool async_ag) {
  NVTX_RANGE("index L%02d", L);
  Prefill& p = *pf;
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const int ratio = ratio_of(L), slot = idx_slot(L);
  static const bool idx_stride = !std::getenv("DSGB10_PF_IDX_STRIDE") || std::atoi(std::getenv("DSGB10_PF_IDX_STRIDE")) != 0;
  if (!prepped) index_prep_p(L, M, wpf_ready);
  if (idx_stride && L < 20 && !reindex(L) && M >= 512) {
    const int ns = rank < M ? (M - 1 - rank) / kRanks + 1 : 0;
    if (ns > 0) {
      const attn::IndexKeys ik = kvs[kv_slot(kv_source(L))].keys();
      const int max_scan =
          std::min(kstride, ((a + M) / ratio + attn::kScoreAlign) / attn::kScoreAlign * attn::kScoreAlign);
      const attn::IndexQ q{p.iqf, p.iqsc, p.iqw};
      // 96 = 2 * 48 SMs: zero tail wave in select_kernel and best across 64K/128K/256K.
      const int idx_b = std::min(kIdxBatch, 96);
      dsk::index_topk_p(q, p.pos_s, ns, ratio, ik, max_scan, idx_b, p.keys, kstride, kIdxTopk, p.topk_mine,
                        p.topkey, nullptr, kPoolBlocks, p.pool, p.poolkey, st, a + rank, kRanks);
    }
    int* tmp = p.topk_tmp;
    if (async_ag) {
      CUDA_CHECK(cudaEventRecord(p.ev_grp[0], st));
      CUDA_CHECK(cudaStreamWaitEvent(p.cs, p.ev_grp[0], 0));
      comm::allgather(ch, p.topk_mine, tmp, (size_t)Q * kIdxTopk * 4, p.cs);
      k_idx_unperm<<<M, 128, 0, p.cs>>>(tmp, p.topk[slot], Q);
    } else {
      comm::allgather(ch, p.topk_mine, tmp, (size_t)Q * kIdxTopk * 4, st);
      k_idx_unperm<<<M, 128, 0, st>>>(tmp, p.topk[slot], Q);
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  if (n > 0) {
    const attn::IndexKeys ik = kvs[kv_slot(kv_source(L))].keys();
    if (reindex(L)) {  // layer 20's pool: a CTA per (2048 positions, row)
      attn::IndexScan sc;
      sc.blocks = p.pool;
      sc.nblocks = kPoolBlocks;
      const attn::IndexSel top{kIdxTopk, p.topk_mine, p.topkey, kIdxTopk};
      attn::index_fused(U(p.iq), p.wpf, p.pos + r0, rope_yarn, n, ratio, ik, sc, kPoolBlocks * 8, p.keys,
                        kPoolBlocks * 8, nullptr, 0, top, attn::IndexSel{}, p.counters, false, st);
    } else {  // every position so far: the prefill scan, a CTA per 256 positions and rows, in batches of rows
      const int max_scan =
          std::min(kstride, ((a + M) / ratio + attn::kScoreAlign) / attn::kScoreAlign * attn::kScoreAlign);
      const attn::IndexQ q{p.iqf, p.iqsc, p.iqw};
      dsk::index_topk_p(q, p.pos + r0, n, ratio, ik, max_scan, kIdxBatch, p.keys, kstride, kIdxTopk, p.topk_mine,
                        p.topkey, L == 20 ? p.bkeys : nullptr, kPoolBlocks, p.pool, p.poolkey, st);
    }
  }
  comm::allgather(ch, p.topk_mine, p.topk[slot], (size_t)Q * kIdxTopk * 4, st);
}

// ---- the window ------------------------------------------------------------------------------------

__global__ void k_pair_idx_fill(const int* pos, int M, int ratio, int* topk) {
  const int r = blockIdx.x;
  if (r >= M) return;
  const int len = (pos[r] + 1) / ratio;
  int* dst = topk + (size_t)r * kIdxTopk;
  for (int j = threadIdx.x; j < kIdxTopk; j += blockDim.x) dst[j] = j < len ? j : -1;
}

void Model::Impl::ring_copy(int L, int p0, int p1, int base, bool to_lin, cudaStream_t s,
                            uint8_t* rk_override, uint8_t* rs_override, int lin_off) {
  Prefill& p = *pf;
  const cudaStream_t stream = s ? s : st;
  uint8_t* const rk_base = rk_override ? rk_override : ring_kv[L];
  uint8_t* const rs_base = rs_override ? rs_override : ring_sc[L];
  constexpr size_t kv = kHead, sc = kHead / 32;
  for (int q = p0; q < p1;) {
    const int slot = q & (attn::kRing - 1), n = std::min(p1 - q, attn::kRing - slot);
    uint8_t* rk = rk_base + slot * kv;
    uint8_t* rs = rs_base + slot * sc;
    uint8_t* lk = p.lin_kv + (size_t)(lin_off + q - base) * kv;
    uint8_t* ls = p.lin_sc + (size_t)(lin_off + q - base) * sc;
    CUDA_CHECK(cudaMemcpyAsync(to_lin ? lk : rk, to_lin ? rk : lk, n * kv, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(to_lin ? ls : rs, to_lin ? rs : ls, n * sc, cudaMemcpyDeviceToDevice, stream));
    q += n;
  }
}

// ---- column groups -----------------------------------------------------------------------------------

// The comm stream continues after the main stream's work so far (column group c is complete): the
// collective issued next on it overlaps what the main stream does next. The comm stream runs the
// collectives in order and the main stream issues none until rs_join, so every rank still sees one
// sequence of collectives.
static void cs_after(Prefill& p, cudaStream_t st, int c) {
  CUDA_CHECK(cudaEventRecord(p.ev_grp[c], st));
  CUDA_CHECK(cudaStreamWaitEvent(p.cs, p.ev_grp[c], 0));
}

// The main stream waits for the column groups' reduce-scatters.
static void rs_join(Prefill& p, cudaStream_t st) {
  CUDA_CHECK(cudaEventRecord(p.ev_cs, p.cs));
  CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_cs, 0));
}

// ---- attention ---------------------------------------------------------------------------------------

int pf_ab_wo_k0() {
  static const int k0 = [] {
    const int kDef = comm::kRanks == 8 ? 2 : (v18_on() ? 1 : -1);
    const char* e = std::getenv("DSGB10_PF_AB_WO_K0");
    if (!e || !*e) return kDef;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(e, &end, 10);
    if (errno != 0 || end == e || *end != '\0' || v < -1 || v >= kRanks)
      die("DSGB10_PF_AB_WO_K0=%s: expected -1 or 0..%d", e, kRanks - 1);
    if ((int)v != kDef) std::fprintf(stderr, "pf: DSGB10_PF_AB_WO_K0=%ld\n", v);
    return (int)v;
  }();
  return k0;
}

bool pf_ab_4k() {
  static const bool on = [] {
    const int kDef = comm::kRanks == 8 ? 1 : (v18_on() ? 1 : 0);
    const char* e = std::getenv("DSGB10_PF_AB_4K");
    if (!e || !*e) return kDef != 0;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(e, &end, 10);
    if (errno != 0 || end == e || *end != '\0' || (v != 0 && v != 1))
      die("DSGB10_PF_AB_4K=%s: expected 0 or 1", e);
    if ((int)v != kDef) std::fprintf(stderr, "pf: DSGB10_PF_AB_4K=%ld\n", v);
    return v != 0;
  }();
  return on;
}

struct PfWoPlan {
  bool ab = false;          // AB_FFN active (skipping attention_p boundary_p, running Half A/B in ffn_p)
  bool grouped_pq = false;  // TP8 multi-slice grouped PQ deferral (k0..kRanks-1 in ffn_p)
  bool legacy_wo = false;   // opt-in DSGB10_PF_AB_WO=1 (non-PQ all-slice deferral)
  bool legacy_wob3 = false; // legacy DSGB10_PF_AB_WOB3=1 (k=kRanks-1 WO_B+sum4 deferral)
  int k0 = kRanks;          // first deferred slice in [0, kRanks]
};

static inline bool has_wave_probe(uint64_t mask, int L) { return L >= 0 && L < 64 && ((mask >> L) & 1ull) != 0; }

static PfWoPlan resolve_pf_wo_plan(bool p_toa, int L, int win_lo, int M, int Q, int n, size_t ch_cap, int cap,
                                   bool has_wp, bool is_pair) {
  static const bool ab_on = !std::getenv("DSGB10_PF_AB_FFN") || std::atoi(std::getenv("DSGB10_PF_AB_FFN")) != 0;
  static const bool dmr_on = [] {
    const char* lb = std::getenv("CUDA_LAUNCH_BLOCKING");
    if (lb && std::atoi(lb) != 0) return false;
    const char* mc = std::getenv("CUDA_DEVICE_MAX_CONNECTIONS");
    if (mc && std::atoi(mc) == 1) return false;
    return !std::getenv("DSGB10_PF_W2_DMR") || std::atoi(std::getenv("DSGB10_PF_W2_DMR")) != 0;
  }();
  static const bool pf_attn64 =
      !std::getenv("DSGB10_PF_ATTN64") || std::atoi(std::getenv("DSGB10_PF_ATTN64")) != 0;
  const bool pf_woa_fp8 = model::pf_woa_fp8();
  static const bool pf_woa_pq =
      !std::getenv("DSGB10_PF_WOA_PQ") || std::atoi(std::getenv("DSGB10_PF_WOA_PQ")) != 0;
  static const bool pf_sum4_fuse =
      !std::getenv("DSGB10_PF_SUM4_FUSE") || std::atoi(std::getenv("DSGB10_PF_SUM4_FUSE")) != 0;
  static const bool ab_wob3_env =
      !std::getenv("DSGB10_PF_AB_WOB3") || std::atoi(std::getenv("DSGB10_PF_AB_WOB3")) != 0;
  static const bool ab_wo_env =
      std::getenv("DSGB10_PF_AB_WO") && std::atoi(std::getenv("DSGB10_PF_AB_WO")) != 0;

  PfWoPlan plan;
  const bool toa_enc = p_toa && L < 20 && win_lo < 0 && !is_pair;
  const bool m_ok = M >= 8192 || (pf_ab_4k() && toa_enc &&
                                  (M >= 4096 || (model::pf_ab_2k() && M >= 2048)));
  const bool ragged_ok = pf_ab_ragged() && M <= kRanks * Q && (kRanks * Q - M) < (Q / 2);
  plan.ab = ab_on && dmr_on && m_ok && (M == kRanks * Q || ragged_ok) && (Q % 2) == 0 && !dsk::moe_prefill_fuses(M) &&
            (size_t)kRanks * Q * 256 * 4 <= ch_cap;
  if (!plan.ab) return plan;
  // Ragged chunks pack oq_all/p.oq by rank-local stride n while p.part uses stride Q.
  const bool can_toa_wo = toa_enc && !has_wp && pf_attn64 && Q * kRanks <= cap && n > Q / 2;
  if (!can_toa_wo) return plan;
  const int min_qh = model::pf_ab_2k() ? 128 : 256;
  if (ab_wo_env && M == kRanks * Q && n == Q) {
    plan.legacy_wo = true;
    plan.k0 = 0;
  } else if (pf_woa_fp8 && pf_woa_pq && pf_sum4_fuse && n >= 256 && (Q / 2) >= min_qh && pf_ab_wo_k0() >= 0) {
    plan.grouped_pq = true;
    plan.k0 = pf_ab_wo_k0();
  } else if (ab_wob3_env && pf_sum4_fuse && (Q / 2) >= 256 && M == kRanks * Q && n == Q) {
    plan.legacy_wob3 = true;
    plan.k0 = kRanks - 1;
  }
  return plan;
}

static bool pf_prof_on(int rank, int L, int M) {
  static const int mode = std::getenv("DSGB10_PF_PROFILE") ? std::atoi(std::getenv("DSGB10_PF_PROFILE")) : 0;
  return mode && (rank == 0 || mode >= 3) && (mode >= 2 || L == 10) && M >= 4096;
}
static cudaEvent_t g_pev[12] = {};
static void pev_rec(int i, cudaStream_t st) {
  if (!g_pev[0])
    for (auto& e : g_pev) CUDA_CHECK(cudaEventCreate(&e));
  CUDA_CHECK(cudaEventRecord(g_pev[i], st));
}

// On entry y / yq / ys hold this rank's rows' normed input and a_pre / a_post / a_comb their mixes.
void Model::Impl::attention_p(int L, int a, int M, const std::vector<std::pair<int, uint8_t*>>& snaps, int win_lo) {
  NVTX_RANGE("attn L%02d", L);
  const bool prof = pf_prof_on(rank, L, M);
  if (prof) pev_rec(0, st);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  // this rank's rows of wq_a, wkv, compressor, and (on encoder strided index layers) wproj, then one all-gather
  const int ncomp = kv_src(L) && win_lo < 0 ? (ratio_of(L) > 1 ? 2 : 1) : 0;
  static const bool idx_stride = !std::getenv("DSGB10_PF_IDX_STRIDE") || std::atoi(std::getenv("DSGB10_PF_IDX_STRIDE")) != 0;
  static const bool pf_wpf_fuse = !std::getenv("DSGB10_PF_WPF_FUSE") || std::atoi(std::getenv("DSGB10_PF_WPF_FUSE")) != 0;
  static const bool pf_pack_qkv = !std::getenv("DSGB10_PF_PACK_QKV") || std::atoi(std::getenv("DSGB10_PF_PACK_QKV")) != 0;
  const bool pf_local_pair = model::pf_local_pair();
  const bool fuse_wpf = pf_wpf_fuse && idx_stride && idx_src(L) && L < 20 && !reindex(L) && M >= 512;
  const int base = win_lo >= 0 ? win_lo : std::max(0, a - 127);
  const float2* tab = L < 2 ? rope_plain : rope_yarn;
  const attn::Window win{p.lin_kv, p.lin_sc, -1, base};
  const bool toa = p.toa && L < 20 && win_lo < 0 && M >= 64;
  static const bool pf_attn64 =
      !std::getenv("DSGB10_PF_ATTN64") || std::atoi(std::getenv("DSGB10_PF_ATTN64")) != 0;
  const bool has_wp = has_wave_probe(opt.wave_probe, L);
  const PfWoPlan plan = resolve_pf_wo_plan(p.toa, L, win_lo, M, Q, n, ch.cap, p.cap, has_wp, false);
  // v22 Bet 1A: 1x local w.wqb + alltoall_rows + sparse_attn_p64 + alltoall_rows + 1x local w.woa/w.wob
  // for M in [64, 512] (0-bit exact, kRanks-x less L<20 attention weight DRAM traffic).
  const bool local_toa_a2a = model::pf_toa_a2a() && pf_toa_xpose() && toa && pf_attn64 &&
                             M >= 64 && M <= 512 && kRanks * Q <= p.cap && !plan.ab && !plan.legacy_wo && !has_wp;
  const bool pack_qkv = (pf_pack_qkv && M >= 64) || toa;
  const bool need_q_ag = !toa || local_toa_a2a || (idx_stride && idx_src(L) && M >= 512);
  const bool local_pair = ncomp == 2 && model::prefill_uses_local_pair(a, M, pf_local_pair) &&
                          (a / 2 + kRanks * (Q / 2)) <= kvs[kv_slot(L)].cap;
  if (n > 0) {
    const dsk::Fp8Seg seg[2] = {{g.wqa, g.sqa, p.qa + (size_t)r0 * kQLora, kQLora},
                                {g.wkv, g.skv, p.kvx + (size_t)r0 * kHead, kHead}};
    dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, seg, 2, kDim, st);
    if (pack_qkv) {
      attn::q_norm(U(p.qa + (size_t)r0 * kQLora), U(w.q_norm), U(p.qr), n, st);
      dsk::act_quant(p.qr, n, kQLora, p.qq + (size_t)r0 * kQLora, p.qs + (size_t)r0 * (kQLora / 32), st);
      attn::kv_write(U(p.kvx + (size_t)r0 * kHead), U(w.kv_norm), p.pos + r0, tab, win, nullptr, n, st);
    }
    if (ncomp) {
      dsk::gemm_bf16_p(p.y, n, g.ckv, kHead, kDim, p.ckvf + (size_t)r0 * kHead, st);
      if (ncomp > 1) dsk::gemm_bf16_p(p.y, n, g.cgate, kHead, kDim, p.cscf + (size_t)r0 * kHead, st);
      else ops::round_bf16(p.ckvf + (size_t)r0 * kHead, (size_t)n * kHead, st);  // ratio 1: model.py projects in bf16
      if (local_pair) {
        const KvSrc& k = kvs[kv_slot(L)];
        const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
        dsk::compressor_emit_p(p.ckvf + (size_t)r0 * kHead, p.cscf + (size_t)r0 * kHead, p.pos + r0, n, cw,
                               attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn, k.compressed(), k.keys(), st,
                               false);
      }
    }
    if (fuse_wpf) {
      dsk::gemm_bf16_p(p.y, n, w.p_wproj, kIdxHeads, kDim, p.wpf, st);
      ops::round_bf16(p.wpf, (size_t)n * kIdxHeads, st);
    }
  }
  comm::AgSeg ag[comm::kMaxAgSegs];
  int nag = 0;
  if (pack_qkv) {
    uint8_t* const lk0 = p.lin_kv + (size_t)(a - base) * kHead;
    uint8_t* const ls0 = p.lin_sc + (size_t)(a - base) * (kHead / 32);
    if (need_q_ag) {
      ag[nag++] = {p.qq + (size_t)r0 * kQLora, p.qq, (size_t)Q * kQLora};
      ag[nag++] = {p.qs + (size_t)r0 * (kQLora / 32), p.qs, (size_t)Q * (kQLora / 32)};
    }
    const int reserved = (local_pair ? 4 : ncomp) + int(fuse_wpf);
    const int nswa = toa
        ? p.swa.segments(ag + nag, comm::kMaxAgSegs - nag - reserved, lk0, ls0, r0, Q) : 0;
    if (nswa) {
      nag += nswa;
    } else {
      ag[nag++] = {lk0 + (size_t)r0 * kHead, lk0, (size_t)Q * kHead};
      ag[nag++] = {ls0 + (size_t)r0 * (kHead / 32), ls0, (size_t)Q * (kHead / 32)};
    }
  } else {
    ag[nag++] = {p.qa + (size_t)r0 * kQLora, p.qa, (size_t)Q * kQLora * 2};
    ag[nag++] = {p.kvx + (size_t)r0 * kHead, p.kvx, (size_t)Q * kHead * 2};
  }
  if (local_pair) {
    const KvSrc& k = kvs[kv_slot(L)];
    const attn::Compressed ckv = k.compressed();
    const attn::IndexKeys ik = k.keys();
    const size_t j0 = (size_t)(a / 2), jr = (size_t)(r0 / 2), jq = (size_t)(Q / 2);
    ag[nag++] = {ckv.kv + (j0 + jr) * 256, ckv.kv + j0 * 256, jq * 256};
    ag[nag++] = {ckv.sc + (j0 + jr) * 32, ckv.sc + j0 * 32, jq * 32};
    ag[nag++] = {ik.k + (j0 + jr) * 64, ik.k + j0 * 64, jq * 64};
    ag[nag++] = {ik.sc + (j0 + jr) * 4, ik.sc + j0 * 4, jq * 4};
  } else if (ncomp) {
    ag[nag++] = {p.ckvf + (size_t)r0 * kHead, p.ckvf, (size_t)Q * kHead * 4};
    if (ncomp > 1) ag[nag++] = {p.cscf + (size_t)r0 * kHead, p.cscf, (size_t)Q * kHead * 4};
  }
  if (fuse_wpf) ag[nag++] = {p.wpf, p.wpf_all, (size_t)Q * kIdxHeads * 4};
  static const bool pf_wqb_ov =
      !std::getenv("DSGB10_PF_WQB_OV") || std::atoi(std::getenv("DSGB10_PF_WQB_OV")) != 0;
  const bool wqb_ov_qkv = !local_toa_a2a && pf_wqb_ov && toa && !idx_src(L) && pf_attn64 && Q * kRanks <= p.cap;
  const bool wqb_ov_idx = !local_toa_a2a && pf_wqb_ov && toa && idx_src(L) && idx_stride && L < 20 && !reindex(L) &&
                          M >= 512 && pf_attn64 && Q * kRanks <= p.cap;
  auto run_local_wqb = [&]() {
    if (n <= 0) return;
    const size_t wqb_b = (size_t)kQ * kQLora, sqb_b = (size_t)(kQ / 32) * (kQLora / 32);
    const uint8_t* const qq_loc = p.qq + (size_t)r0 * kQLora;
    const uint8_t* const qs_loc = p.qs + (size_t)r0 * (kQLora / 32);
    for (int k = 0; k < kRanks; ++k) {
      const dsk::Fp8Seg qseg{g.wqb + k * wqb_b, g.sqb + k * sqb_b, p.q + (size_t)k * n * kQ, kQ};
      dsk::gemm_fp8_p(qq_loc, qs_loc, n, &qseg, 1, kQLora, st);
    }
  };
  if (wqb_ov_qkv) {
    // Non-index TOA layer: overlap QKV/compressor allgather + ring_copy on p.cs with local wq_b on st!
    cs_after(p, st, 0);
    comm::allgather_multi(ch, ag, nag, p.cs, 8);
    ring_copy(L, base, a, base, true, p.cs);
    if (!pack_qkv) attn::kv_write(U(p.kvx), U(w.kv_norm), p.pos, tab, win, nullptr, M, p.cs);
    if (ncomp && !local_pair) {
      const KvSrc& k = kvs[kv_slot(L)];
      const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
      dsk::compressor_emit_p(p.ckvf, p.cscf, p.pos, M, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn,
                             k.compressed(), k.keys(), p.cs);
    }
    if (prof) pev_rec(1, st);
    run_local_wqb();
    rs_join(p, st);
    if (prof) pev_rec(2, st);
  } else {
    comm::allgather_multi(ch, ag, nag, st);
    // the window: the 127 positions before the chunk (none in the replay), then the chunk's own keys.
    // Overlap ring_copy (+ kv_write + compressor_emit_p when not packed/local) on p.cs with wq_b on st.
    cs_after(p, st, 0);
    ring_copy(L, base, a, base, true, p.cs);
    if (!pack_qkv) attn::kv_write(U(p.kvx), U(w.kv_norm), p.pos, tab, win, nullptr, M, p.cs);
    if (ncomp && !local_pair) {
      const KvSrc& k = kvs[kv_slot(L)];
      const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
      dsk::compressor_emit_p(p.ckvf, p.cscf, p.pos, M, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn,
                             k.compressed(), k.keys(), p.cs);
    }
  }
  // queries: q_norm, act_quant (when not packed), wq_b (+ pure-compute index query prep overlapped with p.cs); then join p.cs
  static const bool pf_idx_ov = std::getenv("DSGB10_PF_IDX_OVERLAP") && std::atoi(std::getenv("DSGB10_PF_IDX_OVERLAP")) != 0;
  const bool do_idx_prep = pf_idx_ov && idx_src(L);
  if (toa) {
    if (!wqb_ov_qkv) {
      if (do_idx_prep) index_prep_p(L, M, fuse_wpf);
      rs_join(p, st);
      if (idx_src(L)) index_p(L, a, M, do_idx_prep, fuse_wpf, wqb_ov_idx);
      if (wqb_ov_idx) {
        if (prof) pev_rec(1, st);
        run_local_wqb();
        rs_join(p, st);
        if (prof) pev_rec(2, st);
      }
    }
    // Ring writeback + snapshot copies only read p.lin_kv/p.lin_sc: overlap on p.cs with all 4 local head groups.
    cs_after(p, st, 0);
    ring_copy(L, std::max(base, a + M - attn::kRing), a + M, base, false, p.cs);
    for (const auto& sn : snaps) {
      const size_t off = (size_t)(sn.first - kSnapRows - base);
      CUDA_CHECK(cudaMemcpyAsync(snap_kv(sn.second, L), p.lin_kv + off * kHead, kSnapKv, cudaMemcpyDeviceToDevice, p.cs));
      CUDA_CHECK(cudaMemcpyAsync(snap_sc(sn.second, L), p.lin_sc + off * (kHead / 32), kSnapSc, cudaMemcpyDeviceToDevice, p.cs));
    }
    const bool local_toa_wo = !local_toa_a2a && pf_toa_xpose() && toa && pf_attn64 &&
                              (M == 64 || M == 128) && M == kRanks * Q && kRanks * Q <= p.cap &&
                              !plan.ab && !plan.legacy_wo && !has_wp;
    if (local_toa_a2a) {
      if (prof) pev_rec(1, st);
      const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.o, kQ};
      dsk::gemm_fp8_p(p.qq, p.qs, M, &qseg, 1, kQLora, st);
      constexpr size_t rb = (size_t)kQ * sizeof(bf16);
      const comm::A2aSeg q_a2a{p.o, rb, p.q, rb, rb};
      comm::alltoall_rows(ch, &q_a2a, 1, Q, st, kRsBlocks);
      if (prof) pev_rec(2, st);
      if (n > 0) {
        const int kmax = L < 2 ? 0 : kIdxTopk;
        const int* tk_r0 = L < 2 ? nullptr : p.topk[idx_slot(index_source(L))] + (size_t)r0 * kIdxTopk;
        const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : kvs[kv_slot(kv_source(L))].compressed();
        dsk::sparse_attn_p64(U(p.q), (size_t)Q * kQ, p.pos + r0, n, tab, win, ckv, tk_r0, kmax, g.sink, U(p.o), st, 0,
                             nullptr, nullptr);
      }
      if (prof) pev_rec(3, st);
      rs_join(p, st);
      const comm::A2aSeg o_a2a{p.o, rb, p.q, rb, rb};
      comm::alltoall_rows(ch, &o_a2a, 1, Q, st, kRsBlocks);
      dsk::gemm_woa_p(p.q, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
      local_wob_rs_p(L, M, false, prof);
      return;
    }
    if (n > 0) {
      const int kmax = L < 2 ? 0 : kIdxTopk;
      const int* tk_r0 = L < 2 ? nullptr : p.topk[idx_slot(index_source(L))] + (size_t)r0 * kIdxTopk;
      const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : kvs[kv_slot(kv_source(L))].compressed();
      const size_t wqb_b = (size_t)kQ * kQLora, sqb_b = (size_t)(kQ / 32) * (kQLora / 32);
      const size_t woa_b = (size_t)kOPart * kWoaK, soa_b = (size_t)(kOPart / 32) * (kWoaK / 32);
      const uint8_t* const qq_loc = p.qq + (size_t)r0 * kQLora;
      const uint8_t* const qs_loc = p.qs + (size_t)r0 * (kQLora / 32);
      if (pf_attn64 && n * kRanks <= p.cap) {
        if (!wqb_ov_qkv && !wqb_ov_idx) {
          if (prof) pev_rec(1, st);
          run_local_wqb();
          if (prof) pev_rec(2, st);
        }
        const bool pf_woa_fp8 = model::pf_woa_fp8();
        static const bool pf_woa_pq =
            !std::getenv("DSGB10_PF_WOA_PQ") || std::atoi(std::getenv("DSGB10_PF_WOA_PQ")) != 0;
        const bool attn_fp8 = !plan.legacy_wo && pf_woa_fp8 && pf_woa_pq && n >= 256;
        uint8_t* const oq_all = reinterpret_cast<uint8_t*>(p.o);
        const size_t oq_all_sz = ((size_t)kRanks * n * kQ + 255) & ~size_t(255);
        uint8_t* const os_all = oq_all + oq_all_sz;
        dsk::sparse_attn_p64(U(p.q), (size_t)n * kQ, p.pos + r0, n, tab, win, ckv, tk_r0, kmax, g.sink, U(p.o), st, 0,
                             attn_fp8 ? oq_all : nullptr, attn_fp8 ? os_all : nullptr);
        if (prof) pev_rec(3, st);
        if (local_toa_wo) {
          if (n != Q || attn_fp8) die("prefill: local_toa_wo invariant violated (n=%d Q=%d fp8=%d)", n, Q, (int)attn_fp8);
          constexpr size_t rb = (size_t)kQ * sizeof(bf16);  // 16384 B/row on TP=4, 8192 B/row on TP=8
          const comm::A2aSeg seg{p.o, rb, p.q, rb, rb};
          rs_join(p, st);
          comm::alltoall_rows(ch, &seg, 1, Q, st, kRsBlocks);
          dsk::gemm_woa_p(p.q, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
          local_wob_rs_p(L, M, false, prof);
          return;
        }
        if (!plan.legacy_wo) {
          if (plan.grouped_pq) {
            for (int k = 0; k < plan.k0; ++k) {
              dsk::gemm_woa_fp8_pq_p(oq_all + (size_t)k * n * kQ, os_all + (size_t)k * n * (kQ / 32), n,
                                     g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, p.oq, p.os, st);
              const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                                     p.part + (size_t)k * Q * kDim, kDim};
              dsk::gemm_fp8_p(p.oq, p.os, n, &bseg, 1, kOPart, st);
            }
          } else {
            static const bool pf_sum4_fuse =
                !std::getenv("DSGB10_PF_SUM4_FUSE") || std::atoi(std::getenv("DSGB10_PF_SUM4_FUSE")) != 0;
            const bool fuse_s4 = pf_sum4_fuse && n >= 256;
            for (int k = 0; k < kRanks; ++k) {
              if (attn_fp8) {
                dsk::gemm_woa_fp8_pq_p(oq_all + (size_t)k * n * kQ, os_all + (size_t)k * n * (kQ / 32), n,
                                       g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, p.oq, p.os, st);
              } else if (pf_woa_fp8 && n >= 256) {
                dsk::gemm_woa_fp8_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK,
                                    kOGroupRows, p.oq, p.os, st);
              } else {
                dsk::gemm_woa_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK,
                                kOGroupRows, nullptr, p.oq, p.os, st);
              }
              if (fuse_s4 && k == kRanks - 1) {
                if (!plan.legacy_wob3) {
                  const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart,
                                         g.sob + (size_t)k * (kDim / 32) * (kOPart / 32), p.sub, kDim};
                  dsk::gemm_fp8_sum4_p(p.oq, p.os, n, bseg, kOPart, p.part, (size_t)Q * kDim, st);
                }
              } else {
                const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                                       p.part + (size_t)k * Q * kDim, kDim};
                dsk::gemm_fp8_p(p.oq, p.os, n, &bseg, 1, kOPart, st);
              }
            }
            if (!fuse_s4) dsk::sum4_bf16_p(p.part, (size_t)Q * kDim, (size_t)n * kDim, p.sub, st);
          }
          if (prof) pev_rec(4, st);
          if (!plan.ab)
            boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
        }
      } else {
        for (int k = 0; k < kRanks; ++k) {
          const dsk::Fp8Seg qseg{g.wqb + k * wqb_b, g.sqb + k * sqb_b, p.q, kQ};
          dsk::gemm_fp8_p(qq_loc, qs_loc, n, &qseg, 1, kQLora, st);
          dsk::sparse_attn_p(U(p.q), p.pos + r0, n, tab, win, ckv, tk_r0, kmax, g.sink + (size_t)k * kHeads, U(p.o), st,
                             0);
          dsk::gemm_woa_p(p.o, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os,
                          st);
          const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                                 p.part + (size_t)k * Q * kDim, kDim};
          dsk::gemm_fp8_p(p.oq, p.os, n, &bseg, 1, kOPart, st);
        }
        dsk::sum4_bf16_p(p.part, (size_t)Q * kDim, (size_t)n * kDim, p.sub, st);
        if (prof) pev_rec(4, st);
        if (!plan.ab)
          boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
      }
    }
    rs_join(p, st);
    return;
  }
  if (!pack_qkv) {
    attn::q_norm(U(p.qa), U(w.q_norm), U(p.qr), M, st);
    dsk::act_quant(p.qr, M, kQLora, p.qq, p.qs, st);
  }
  const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.q, kQ};
  dsk::gemm_fp8_p(p.qq, p.qs, M, &qseg, 1, kQLora, st);
  if (do_idx_prep) index_prep_p(L, M, fuse_wpf);
  rs_join(p, st);
  if (idx_src(L)) index_p(L, a, M, do_idx_prep, fuse_wpf);
  // attention over the window and the selected compressed entries
  const int kmax = L < 2 ? 0 : kIdxTopk;
  const int* tk = L < 2 ? nullptr : p.topk[idx_slot(index_source(L))];
  const attn::Compressed ckv = L < 2 ? attn::Compressed{nullptr, nullptr, 0} : kvs[kv_slot(kv_source(L))].compressed();
  dsk::sparse_attn_p(U(p.q), p.pos, M, tab, win, ckv, tk, kmax, w.sink, U(p.o), st, std::max(win_lo, 0));
  // Overlap ring writeback + snapshot copies on p.cs with gemm_woa_p on st; alltoall_rows follows on p.cs.
  cs_after(p, st, 0);
  ring_copy(L, std::max(base, a + M - attn::kRing), a + M, base, false, p.cs);
  for (const auto& sn : snaps) {
    const size_t off = (size_t)(sn.first - kSnapRows - base);
    CUDA_CHECK(cudaMemcpyAsync(snap_kv(sn.second, L), p.lin_kv + off * kHead, kSnapKv, cudaMemcpyDeviceToDevice, p.cs));
    CUDA_CHECK(cudaMemcpyAsync(snap_sc(sn.second, L), p.lin_sc + off * (kHead / 32), kSnapSc, cudaMemcpyDeviceToDevice, p.cs));
  }
  // output projections: wo_a on every row (this rank's heads); then wo_b on this rank's rows with every
  // rank's slice of it, whose inputs (every rank's wo_a outputs for these rows) an all-to-all brings on
  // the comm stream while this rank's own slice computes. The bf16 partials, added in rank order, are
  // the sums a reduce-scatter of every row's partials gives, for a fifth of its traffic. Then the
  // boundary on this rank's rows: mid and the FFN's input
  dsk::gemm_woa_p(p.o, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
  {
    const bool has_wp = has_wave_probe(opt.wave_probe, L);
    const PfWoPlan non_toa_plan = resolve_pf_wo_plan(p.toa, L, win_lo, M, Q, n, ch.cap, p.cap, has_wp, false);
    const int wob_lim = pf_local_wob256() ? 256 : 128;
    if (pf_local_wob() && M >= 1 && M <= wob_lim && !non_toa_plan.ab && !has_wp) {
      local_wob_rs_p(L, M, true, false);
      return;
    }
  }
  cs_after(p, st, 1);
  const comm::A2aSeg oa[2] = {{p.oq, kOPart, p.oqa, kOPart, kOPart},
                              {p.os, kOPart / 32, p.osa, kOPart / 32, kOPart / 32}};
  comm::alltoall_rows(ch, oa, 2, Q, p.cs, kRsBlocks);
  auto wob = [&](int k, const uint8_t* xq, const uint8_t* xs) {
    const dsk::Fp8Seg seg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                          p.part + (size_t)k * Q * kDim, kDim};
    dsk::gemm_fp8_p(xq, xs, n, &seg, 1, kOPart, st);
  };
  if (n > 0) wob(rank, p.oq + (size_t)r0 * kOPart, p.os + (size_t)r0 * (kOPart / 32));
  rs_join(p, st);
  if (n > 0) {
    for (int k = 0; k < kRanks; ++k)
      if (k != rank) wob(k, p.oqa + (size_t)k * Q * kOPart, p.osa + (size_t)k * Q * (kOPart / 32));
    dsk::sum4_bf16_p(p.part, (size_t)Q * kDim, (size_t)n * kDim, p.sub, st);
    if (!resolve_pf_wo_plan(p.toa, L, win_lo, M, Q, n, ch.cap, p.cap, has_wave_probe(opt.wave_probe, L), false).ab)
      boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
  }
}

void Model::Impl::attention_p_pack(int L, const int* slots, const int* lens, int nseg) {
  NVTX_RANGE("attn_pack L%02d", L);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const PLayer& g = p.pl[L];
  int offs[Model::kMaxPackSegs], units[Model::kMaxPackSegs];
  int M = 0;
  for (int i = 0; i < nseg; ++i) {
    offs[i] = M;
    M += lens[i];
    units[i] = unit_of[slots[i]];
  }
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const int ncomp = kv_src(L) ? (ratio_of(L) > 1 ? 2 : 1) : 0;
  const float2* tab = L < 2 ? rope_plain : rope_yarn;
  static const bool pf_attn64 =
      !std::getenv("DSGB10_PF_ATTN64") || std::atoi(std::getenv("DSGB10_PF_ATTN64")) != 0;
  const bool pack_toa = model::pf_pair127() && p.toa && L < 20 && lens[0] >= 64 &&
                        pf_attn64 && Q * kRanks <= p.cap;
  const bool pack_toa_a2a = pack_toa && model::pf_toa_a2a() && pf_toa_xpose() && M <= 512 &&
                            !has_wave_probe(opt.wave_probe, L);
  if (n > 0) {
    const dsk::Fp8Seg seg[2] = {{g.wqa, g.sqa, p.qa + (size_t)r0 * kQLora, kQLora},
                                {g.wkv, g.skv, p.kvx + (size_t)r0 * kHead, kHead}};
    dsk::gemm_fp8_p(p.yq + (size_t)r0 * kDim, p.ys + (size_t)r0 * (kDim / 32), n, seg, 2, kDim, st);
    if (pack_toa_a2a) {
      attn::q_norm(U(p.qa + (size_t)r0 * kQLora), U(w.q_norm), U(p.qr), n, st);
      dsk::act_quant(p.qr, n, kQLora, p.qq + (size_t)r0 * kQLora, p.qs + (size_t)r0 * (kQLora / 32), st);
    }
    if (ncomp) {
      dsk::gemm_bf16_p(p.y, n, g.ckv, kHead, kDim, p.ckvf + (size_t)r0 * kHead, st);
      if (ncomp > 1) dsk::gemm_bf16_p(p.y, n, g.cgate, kHead, kDim, p.cscf + (size_t)r0 * kHead, st);
      else ops::round_bf16(p.ckvf + (size_t)r0 * kHead, (size_t)n * kHead, st);
    }
  }
  comm::AgSeg ag[comm::kMaxAgSegs];
  int nag = 0;
  if (pack_toa_a2a) {
    ag[nag++] = {p.qq + (size_t)r0 * kQLora, p.qq, (size_t)Q * kQLora};
    ag[nag++] = {p.qs + (size_t)r0 * (kQLora / 32), p.qs, (size_t)Q * (kQLora / 32)};
  } else if (!pack_toa) {
    ag[nag++] = {p.qa + (size_t)r0 * kQLora, p.qa, (size_t)Q * kQLora * 2};
  }
  ag[nag++] = {p.kvx + (size_t)r0 * kHead, p.kvx, (size_t)Q * kHead * 2};
  if (ncomp) {
    ag[nag++] = {p.ckvf + (size_t)r0 * kHead, p.ckvf, (size_t)Q * kHead * 4};
    if (ncomp > 1) ag[nag++] = {p.cscf + (size_t)r0 * kHead, p.cscf, (size_t)Q * kHead * 4};
  }
  comm::allgather_multi(ch, ag, nag, st);
  attn::Window wins[Model::kMaxPackSegs];
  for (int i = 0; i < nseg; ++i)
    wins[i] = {p.lin_kv + (size_t)offs[i] * kHead, p.lin_sc + (size_t)offs[i] * (kHead / 32), -1, 0};
  cs_after(p, st, 0);
  for (int i = 0; i < nseg; ++i)
    attn::kv_write(U(p.kvx) + (size_t)offs[i] * kHead, U(w.kv_norm), p.pos + offs[i], tab, wins[i], nullptr, lens[i],
                   p.cs);
  if (ncomp) {
    const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
    for (int i = 0; i < nseg; ++i) {
      const KvSrc ki = slot_kv(slots[i], kv_slot(L));
      dsk::compressor_emit_p(p.ckvf + (size_t)offs[i] * kHead, p.cscf + (size_t)offs[i] * kHead, p.pos + offs[i],
                             lens[i], cw, attn::CompressorCarry{ki.carry_kv, ki.carry_sc}, rope_yarn, ki.compressed(),
                             ki.keys(), p.cs);
    }
  }
  if (pack_toa_a2a) {
    // Overlap 1x local w.wqb + alltoall_rows on st with kv_write + compressor_emit_p on p.cs!
    const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.o, kQ};
    dsk::gemm_fp8_p(p.qq, p.qs, M, &qseg, 1, kQLora, st);
    constexpr size_t rb = (size_t)kQ * sizeof(bf16);
    const comm::A2aSeg q_a2a{p.o, rb, p.q, rb, rb};
    comm::alltoall_rows(ch, &q_a2a, 1, Q, st, kRsBlocks);
    rs_join(p, st);
    if (idx_src(L)) {
      k_pair_idx_fill<<<M, 128, 0, st>>>(p.pos, M, ratio_of(L), p.topk[idx_slot(L)]);
      CUDA_CHECK(cudaGetLastError());
    }
    cs_after(p, st, 0);
    for (int i = 0; i < nseg; ++i)
      ring_copy(L, 0, lens[i], 0, false, p.cs, ring_kv0[L] + units[i] * kRingKvBytes,
                ring_sc0[L] + units[i] * kRingScBytes, offs[i]);
    if (n > 0) {
      const int kmax = L < 2 ? 0 : kIdxTopk;
      const int* tk = L < 2 ? nullptr : p.topk[idx_slot(index_source(L))];
      for (int i = 0; i < nseg; ++i) {
        const int lo = std::max(r0, offs[i]);
        const int hi = std::min(r0 + n, offs[i] + lens[i]);
        if (hi <= lo) continue;
        const int loc = lo - r0, cnt = hi - lo;
        const attn::Compressed ckvi =
            L < 2 ? attn::Compressed{nullptr, nullptr, 0} : slot_kv(slots[i], kv_slot(kv_source(L))).compressed();
        dsk::sparse_attn_p64(U(p.q) + (size_t)loc * kQ, (size_t)Q * kQ, p.pos + lo, cnt, tab, wins[i], ckvi,
                             tk ? tk + (size_t)lo * kIdxTopk : nullptr, kmax, g.sink, U(p.o) + (size_t)loc * kQ, st, 0,
                             nullptr, nullptr);
      }
    }
    rs_join(p, st);
    const comm::A2aSeg o_a2a{p.o, rb, p.q, rb, rb};
    comm::alltoall_rows(ch, &o_a2a, 1, Q, st, kRsBlocks);
    dsk::gemm_woa_p(p.q, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
    local_wob_rs_p(L, M, false, false);
    return;
  }
  if (pack_toa) {
    // Exact TOA-matched fallback path when tp8_pf_toa_a2a is disabled: bit-identical to solo TOA attention_p.
    if (n > 0) {
      attn::q_norm(U(p.qa + (size_t)r0 * kQLora), U(w.q_norm), U(p.qr), n, st);
      dsk::act_quant(p.qr, n, kQLora, p.qq + (size_t)r0 * kQLora, p.qs + (size_t)r0 * (kQLora / 32), st);
      const size_t wqb_b = (size_t)kQ * kQLora, sqb_b = (size_t)(kQ / 32) * (kQLora / 32);
      const uint8_t* const qq_loc = p.qq + (size_t)r0 * kQLora;
      const uint8_t* const qs_loc = p.qs + (size_t)r0 * (kQLora / 32);
      for (int k = 0; k < kRanks; ++k) {
        const dsk::Fp8Seg qseg{g.wqb + k * wqb_b, g.sqb + k * sqb_b, p.q + (size_t)k * n * kQ, kQ};
        dsk::gemm_fp8_p(qq_loc, qs_loc, n, &qseg, 1, kQLora, st);
      }
    }
    rs_join(p, st);
    if (idx_src(L)) {
      k_pair_idx_fill<<<M, 128, 0, st>>>(p.pos, M, ratio_of(L), p.topk[idx_slot(L)]);
      CUDA_CHECK(cudaGetLastError());
    }
    cs_after(p, st, 0);
    for (int i = 0; i < nseg; ++i)
      ring_copy(L, 0, lens[i], 0, false, p.cs, ring_kv0[L] + units[i] * kRingKvBytes,
                ring_sc0[L] + units[i] * kRingScBytes, offs[i]);
    if (n > 0) {
      const int kmax = L < 2 ? 0 : kIdxTopk;
      const int* tk = L < 2 ? nullptr : p.topk[idx_slot(index_source(L))];
      for (int i = 0; i < nseg; ++i) {
        const int lo = std::max(r0, offs[i]);
        const int hi = std::min(r0 + n, offs[i] + lens[i]);
        if (hi <= lo) continue;
        const int loc = lo - r0, cnt = hi - lo;
        const attn::Compressed ckvi =
            L < 2 ? attn::Compressed{nullptr, nullptr, 0} : slot_kv(slots[i], kv_slot(kv_source(L))).compressed();
        dsk::sparse_attn_p64(U(p.q) + (size_t)loc * kQ, (size_t)n * kQ, p.pos + lo, cnt, tab, wins[i], ckvi,
                             tk ? tk + (size_t)lo * kIdxTopk : nullptr, kmax, g.sink, U(p.o) + (size_t)loc * kQ, st, 0,
                             nullptr, nullptr);
      }
      const size_t woa_b = (size_t)kOPart * kWoaK, soa_b = (size_t)(kOPart / 32) * (kWoaK / 32);
      for (int k = 0; k < kRanks; ++k) {
        dsk::gemm_woa_p(p.o + (size_t)k * n * kQ, n, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows,
                        nullptr, p.oq, p.os, st);
        const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                               p.part + (size_t)k * Q * kDim, kDim};
        dsk::gemm_fp8_p(p.oq, p.os, n, &bseg, 1, kOPart, st);
      }
      dsk::sum4_bf16_p(p.part, (size_t)Q * kDim, (size_t)n * kDim, p.sub, st);
      boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
    }
    rs_join(p, st);
    return;
  }
  attn::q_norm(U(p.qa), U(w.q_norm), U(p.qr), M, st);
  dsk::act_quant(p.qr, M, kQLora, p.qq, p.qs, st);
  const dsk::Fp8Seg qseg{w.wqb, w.sqb, p.q, kQ};
  dsk::gemm_fp8_p(p.qq, p.qs, M, &qseg, 1, kQLora, st);
  rs_join(p, st);
  if (idx_src(L)) {
    k_pair_idx_fill<<<M, 128, 0, st>>>(p.pos, M, ratio_of(L), p.topk[idx_slot(L)]);
    CUDA_CHECK(cudaGetLastError());
  }
  const int kmax = L < 2 ? 0 : kIdxTopk;
  const int* tk = L < 2 ? nullptr : p.topk[idx_slot(index_source(L))];
  for (int i = 0; i < nseg; ++i) {
    const attn::Compressed ckvi =
        L < 2 ? attn::Compressed{nullptr, nullptr, 0} : slot_kv(slots[i], kv_slot(kv_source(L))).compressed();
    dsk::sparse_attn_p(U(p.q) + (size_t)offs[i] * kQ, p.pos + offs[i], lens[i], tab, wins[i], ckvi,
                       tk ? tk + (size_t)offs[i] * kIdxTopk : nullptr, kmax, w.sink, U(p.o) + (size_t)offs[i] * kQ, st,
                       0);
  }
  cs_after(p, st, 0);
  for (int i = 0; i < nseg; ++i)
    ring_copy(L, 0, lens[i], 0, false, p.cs, ring_kv0[L] + units[i] * kRingKvBytes,
              ring_sc0[L] + units[i] * kRingScBytes, offs[i]);
  dsk::gemm_woa_p(p.o, M, w.woa, w.soa, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os, st);
  {
    const bool has_wp = has_wave_probe(opt.wave_probe, L);
    const PfWoPlan pair_plan = resolve_pf_wo_plan(p.toa, L, -1, M, Q, n, ch.cap, p.cap, has_wp, true);
    const int wob_lim = model::pf_pack4()
                            ? 512
                            : ((pf_local_wob256() || model::pf_pair127()) ? 256 : 128);
    if (pf_local_wob() && M >= 1 && M <= wob_lim && !pair_plan.ab && !has_wp) {
      local_wob_rs_p(L, M, true, false);
      return;
    }
  }
  cs_after(p, st, 1);
  const comm::A2aSeg oa[2] = {{p.oq, kOPart, p.oqa, kOPart, kOPart},
                              {p.os, kOPart / 32, p.osa, kOPart / 32, kOPart / 32}};
  comm::alltoall_rows(ch, oa, 2, Q, p.cs, kRsBlocks);
  auto wob = [&](int k, const uint8_t* xq, const uint8_t* xs) {
    const dsk::Fp8Seg seg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                          p.part + (size_t)k * Q * kDim, kDim};
    dsk::gemm_fp8_p(xq, xs, n, &seg, 1, kOPart, st);
  };
  if (n > 0) wob(rank, p.oq + (size_t)r0 * kOPart, p.os + (size_t)r0 * (kOPart / 32));
  rs_join(p, st);
  if (n > 0) {
    for (int k = 0; k < kRanks; ++k)
      if (k != rank) wob(k, p.oqa + (size_t)k * Q * kOPart, p.osa + (size_t)k * Q * (kOPart / 32));
    dsk::sum4_bf16_p(p.part, (size_t)Q * kDim, (size_t)n * kDim, p.sub, st);
    if (!resolve_pf_wo_plan(p.toa, L, -1, M, Q, n, ch.cap, p.cap, has_wave_probe(opt.wave_probe, L), true).ab)
      boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
  }
}

// ---- FFN ---------------------------------------------------------------------------------------------

// On entry y / yq / ys hold this rank's rows' normed input and f_post / f_comb their mixes.
// DSGB10_PF_RSB=CB[,RB[,AB]] (unset: kCombRsBlocks, kRsBlocks, kRsBlocks)
static const int* pf_rsb() {
  static int b[4] = {0, kCombRsBlocks, kRsBlocks, kRsBlocks};
  if (!b[0]) {
    if (const char* e = std::getenv("DSGB10_PF_RSB")) {
      std::sscanf(e, "%d,%d,%d", &b[1], &b[2], &b[3]);
      for (int i = 1; i < 4; ++i) b[i] = b[i] < 1 ? 1 : b[i] > 48 ? 48 : b[i];
      std::fprintf(stderr, "pf: combine-rs blocks %d, reduce-scatter blocks %d, all-to-all blocks %d\n", b[1], b[2], b[3]);
    }
    b[0] = 1;
  }
  return b;
}

void Model::Impl::local_wob_rs_p(int L, int M, bool do_rs_join, bool prof) {
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const int Q = p.rq, n = p.n;
  const dsk::Fp8Seg bseg{w.wob, w.sob, p.part, kDim};
  dsk::gemm_fp8_p(p.oq, p.os, M, &bseg, 1, kOPart, st);
  if (M < kRanks * Q) {
    CUDA_CHECK(cudaMemsetAsync(p.part + (size_t)M * kDim, 0,
                               (size_t)(kRanks * Q - M) * kDim * sizeof(bf16), st));
  }
  if (do_rs_join) rs_join(p, st);
  comm::reduce_scatter_rows_bf16(ch, p.part, kDim, p.sub, kDim, Q, kDim, st, kRsBlocks);
  if (prof) pev_rec(4, st);
  if (n > 0)
    boundary_p(n, p.sub, p.x, p.a_post, p.a_comb, p.a_pre, p.mid, L, 1, p.pm, p.f_post, p.f_comb);
}

bool Model::Impl::ffn_p(int L, int M, const int* bos_rows, int n_bos, bool allow_pre_engram, const int* term_rows,
                        int term_n) {
  NVTX_RANGE("ffn L%02d", L);
  if (term_n == 0 && L == kLayers - 1 && pf_skip39() && feat_dir().empty() &&
      !has_wave_probe(opt.wave_probe, L)) {
    const char* rd = std::getenv("DSGB10_ROUTE_DUMP");
    if (!(rd && *rd)) return false;
  }
  const bool prof = pf_prof_on(rank, L, M);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  dsk::MoePCfg mc;
  mc.dmr = dsk::moe_down_p24a_dmr_can(ch, M, Q, &mc.hq_perm);
  const PfWoPlan plan = resolve_pf_wo_plan(p.toa, L, -1, M, Q, n, ch.cap, p.cap, has_wave_probe(opt.wave_probe, L),
                                           n_bos > 0);
  bool do_last39 = false;
  const int max_last39_n = model::pf_pack4() ? Model::kMaxPackSegs : 2;
  const int max_last39_m = model::pf_pack4() ? 512 : 256;
  if (pf_last39() && L == kLayers - 1 && term_rows && term_n >= 1 && term_n <= max_last39_n &&
      M > term_n && M <= max_last39_m && !plan.ab && !mc.dmr && feat_dir().empty() &&
      !has_wave_probe(opt.wave_probe, L) && dsk::moe_prefill_fuses(M) && dsk::moe_prefill_fuses(term_n) &&
      term_n <= Q) {
    static const int pf_sm_chk = std::getenv("DSGB10_PF_SMALL") ? std::atoi(std::getenv("DSGB10_PF_SMALL")) : 1;
    const char* rd = std::getenv("DSGB10_ROUTE_DUMP");
    do_last39 = (pf_sm_chk != 0) && !(rd && *rd);
  }
  if (plan.ab) {
    const int Qh = Q / 2, Mh = kRanks * Qh;
    auto run_abnd_gate = [&](int h) {
      const int off = h * Qh;
      const int nh = std::max(0, std::min(Qh, n - off));
      const size_t ag_base = (size_t)h * Mh + (size_t)rank * Qh;
      if (nh > 0) {
        dsk::HcBoundary b;
        b.sub = U(p.sub + (size_t)off * kDim);
        b.res = U(p.x + (size_t)off * kHcDim);
        b.post = p.a_post + (size_t)off * 4;
        b.comb = p.a_comb + (size_t)off * 16;
        b.pre = p.a_pre + (size_t)off * 4;
        b.y = U(p.mid + (size_t)off * kHcDim);
        b.fn_parts = w.p_hcfn[1];
        b.scale = w.hc_scale[1];
        b.base = w.hc_base[1];
        b.norm_w = U(w.ffn_norm);
        b.x_out = U(p.y + (size_t)off * kDim);
        b.xq = p.yq + ag_base * kDim;
        b.xs = p.ys + ag_base * (kDim / 32);
        b.pre_out = p.pm + (size_t)off * 4;
        b.post_out = p.f_post + (size_t)off * 4;
        b.comb_out = p.f_comb + (size_t)off * 16;
        dsk::hc_boundary_p(b, nh, st);
        dsk::gemm_bf16_p(p.y + (size_t)off * kDim, nh, w.gate, kExperts, kDim, p.gl + (size_t)off * kExperts, st);
        int* ridx_h = p.ridx + (size_t)h * Mh * kTopK;
        float* rwts_h = p.rwts + (size_t)h * Mh * kTopK;
        const float* gb = w.gate_bias_non_bos ? w.gate_bias_non_bos : w.gate_bias;
        const float* gb_vl = w.gate_bias_vl_non_bos ? w.gate_bias_vl_non_bos : w.gate_bias_vl;
        dsk::router_topk(p.gl + (size_t)off * kExperts, gb, nh, kExperts, ridx_h + (size_t)rank * Qh * kTopK,
                         rwts_h + (size_t)rank * Qh * kTopK, kRouteScale, st);
        if (w.gate_bias_non_bos && p.a_cur + r0 + off == 0)
          dsk::router_topk(p.gl + (size_t)off * kExperts, w.gate_bias, 1, kExperts, ridx_h + (size_t)rank * Qh * kTopK,
                           rwts_h + (size_t)rank * Qh * kTopK, kRouteScale, st);
        if (w.gate_bias_non_bos && bos_rows && n_bos > 0) {
          for (int bi = 0; bi < n_bos; ++bi) {
            const int b = bos_rows[bi];
            if (b > 0 && b >= r0 + off && b < r0 + off + nh) {
              const int j = b - (r0 + off);
              dsk::router_topk(p.gl + (size_t)(off + j) * kExperts, w.gate_bias, 1, kExperts,
                               ridx_h + (size_t)(rank * Qh + j) * kTopK, rwts_h + (size_t)(rank * Qh + j) * kTopK,
                               kRouteScale, st);
            }
          }
        }
        if (!img_span.empty() && gb_vl)
          img_runs(p.a_cur + r0 + off, nh, [&](size_t, int i0, int i1) {
            dsk::router_topk(p.gl + (size_t)(off + i0) * kExperts, gb_vl, i1 - i0, kExperts,
                             ridx_h + (size_t)(rank * Qh + i0) * kTopK, rwts_h + (size_t)(rank * Qh + i0) * kTopK,
                             kRouteScale, st);
          });
      }
      if (nh < Qh) {
        const size_t pad = (size_t)(Qh - nh), p_row = ag_base + (size_t)nh;
        CUDA_CHECK(cudaMemsetAsync(p.yq + p_row * kDim, 0, pad * kDim, st));
        CUDA_CHECK(cudaMemsetAsync(p.ys + p_row * (kDim / 32), 0x7f, pad * (kDim / 32), st));
        CUDA_CHECK(cudaMemsetAsync(p.ridx + p_row * kTopK, 0, pad * kTopK * sizeof(int), st));
        CUDA_CHECK(cudaMemsetAsync(p.rwts + p_row * kTopK, 0, pad * kTopK * sizeof(float), st));
      }
    };
    auto launch_ag = [&](int h) {
      const size_t base_row = (size_t)h * Mh;
      const size_t my_row = base_row + (size_t)rank * Qh;
      const comm::AgSeg ag[4] = {
          {p.yq + my_row * kDim, p.yq + base_row * kDim, (size_t)Qh * kDim},
          {p.ys + my_row * (kDim / 32), p.ys + base_row * (kDim / 32), (size_t)Qh * (kDim / 32)},
          {p.ridx + my_row * kTopK, p.ridx + base_row * kTopK, (size_t)Qh * kTopK * 4},
          {p.rwts + my_row * kTopK, p.rwts + base_row * kTopK, (size_t)Qh * kTopK * 4},
      };
      comm::allgather_multi(ch, ag, 4, p.cs, 8);
    };
    // 1. Half A (deferred WO_A+WO_B+sum4 if grouped_pq/legacy_wo, or WO_B+sum4 if legacy_wob3) + boundary + router
    //    on st, then launch ag(A) on p.cs while Half B runs on st — completely hiding AG-A!
    auto run_wo_grouped_pq_half = [&](int h) {
      const PLayer& g = p.pl[L];
      const int off = h * Qh;
      const int nh = std::max(0, std::min(Qh, n - off));
      if (nh <= 0) return;
      const uint8_t* const oq_all = reinterpret_cast<const uint8_t*>(p.o);
      const size_t oq_all_sz = ((size_t)kRanks * n * kQ + 255) & ~size_t(255);
      const uint8_t* const os_all = oq_all + oq_all_sz;
      const int nslices = kRanks - plan.k0;
      dsk::gemm_woa_fp8_pq_grouped_p(oq_all, os_all, n, off, nh, g.woa, g.soa, kOPart, kWoaK, kOGroupRows,
                                     plan.k0, nslices, p.oq, p.os, st);
      for (int k = plan.k0; k < kRanks - 1; ++k) {
        const size_t oq_base = (size_t)k * n + off;
        const size_t part_base = (size_t)k * Q + off;
        const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                               p.part + part_base * kDim, kDim};
        dsk::gemm_fp8_p(p.oq + oq_base * kOPart, p.os + oq_base * (kOPart / 32), nh, &bseg, 1, kOPart, st);
      }
      constexpr int kl = kRanks - 1;
      const size_t last_oq_base = (size_t)kl * n + off;
      const dsk::Fp8Seg bseg{g.wob + (size_t)kl * kDim * kOPart, g.sob + (size_t)kl * (kDim / 32) * (kOPart / 32),
                             p.sub + (size_t)off * kDim, kDim};
      dsk::gemm_fp8_sum4_p(p.oq + last_oq_base * kOPart, p.os + last_oq_base * (kOPart / 32), nh, bseg, kOPart,
                           p.part + (size_t)off * kDim, (size_t)Q * kDim, st);
    };
    auto run_wo_half = [&](int h) {
      const PLayer& g = p.pl[L];
      const int off = h * Qh;
      const size_t woa_b = (size_t)kOPart * kWoaK, soa_b = (size_t)(kOPart / 32) * (kWoaK / 32);
      const bool pf_woa_fp8 = model::pf_woa_fp8();
      for (int k = 0; k < kRanks; ++k) {
        const bf16* ok = p.o + ((size_t)k * n + off) * kQ;
        if (pf_woa_fp8 && Qh >= 256)
          dsk::gemm_woa_fp8_p(ok, Qh, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, p.oq, p.os, st);
        else
          dsk::gemm_woa_p(ok, Qh, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os,
                          st);
        const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                               p.part + (size_t)k * Qh * kDim, kDim};
        dsk::gemm_fp8_p(p.oq, p.os, Qh, &bseg, 1, kOPart, st);
      }
      dsk::sum4_bf16_p(p.part, (size_t)Qh * kDim, (size_t)Qh * kDim, p.sub + (size_t)off * kDim, st);
    };
    auto run_wob3_half = [&](int h) {
      const PLayer& g = p.pl[L];
      const int off = h * Qh;
      constexpr int k = kRanks - 1;
      const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                             p.sub + (size_t)off * kDim, kDim};
      dsk::gemm_fp8_sum4_p(p.oq + (size_t)off * kOPart, p.os + (size_t)off * (kOPart / 32), Qh, bseg, kOPart,
                           p.part + (size_t)off * kDim, (size_t)Q * kDim, st);
    };
    if (plan.grouped_pq) run_wo_grouped_pq_half(0);
    else if (plan.legacy_wo) run_wo_half(0);
    else if (plan.legacy_wob3) run_wob3_half(0);
    run_abnd_gate(0);
    if (prof && (plan.legacy_wo || plan.grouped_pq)) pev_rec(4, st);
    cs_after(p, st, 0);
    launch_ag(0);
    if (plan.grouped_pq) run_wo_grouped_pq_half(1);
    else if (plan.legacy_wo) run_wo_half(1);
    else if (plan.legacy_wob3) run_wob3_half(1);
    run_abnd_gate(1);
    if (prof) pev_rec(5, st);
    // 2. Wait for ag(A), immediately launch ag(B) on p.cs while Half A shared expert runs on st!
    rs_join(p, st);
    if (prof) pev_rec(6, st);
    cs_after(p, st, 1);
    launch_ag(1);
    dsk::moe_shared_slice(p.yq, p.ys, M, Mh, 0, kExperts, w.moe, p.moe_ws, st);
    rs_join(p, st);  // ag(B) done; p.cs now free for sh(B) overlapped with FULL-M bkt+up!
    if (prof) pev_rec(7, st);
    // 3. Launch sh(B) on p.cs overlapped with FULL-M bkt+up on st (zero up split!)
    cs_after(p, st, 2);
    dsk::moe_shared_slice(p.yq, p.ys, M, M - Mh, Mh, kExperts, w.moe, p.moe_ws, p.cs);
    mc.phases = 1 | 4;
    mc.side = nullptr;
    dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, st, mc);
    rs_join(p, st);  // sh(B) finished long ago during up(M)!
    if (prof) pev_rec(8, st);
    // 4. ONE single FULL-M 1-launch Direct-MR W2 + RS with 4-op ab_remap!
    if (!dsk::moe_down_p24a_dmr(ch, p.moe_ws, M, kExperts, Q, w.moe, p.sub, kDim, st, p.cs, pf_rsb()[1], true,
                                mc.hq_perm))
      die("ab_ffn: dmr(M) unexpectedly declined");
    if (prof) pev_rec(9, st);
    const bool next_is_engram = L + 1 < kLayers && engram_layer(L + 1) && store;
    if (allow_pre_engram && next_is_engram) {
      const int ne = engram_index(L + 1);
      ops::wait_seq(&p.e_done[2 * p.e_last + ne], &p.e_wait[2 * p.e_last + ne], p.cs);
      comm::allgather(ch, p.e_send[p.e_last][ne], p.e_gath, p.e_seg[p.e_last][ne], p.cs);
      p.e_ag_prepped = L + 1;
    }
    const int nL = L + 1 < kLayers && !next_is_engram ? L + 1 : -1;
    boundary_p(n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, L + 1 < kLayers ? p.x : nullptr, nL, 0, p.a_pre, p.a_post,
               p.a_comb);
    if (prof) {
      pev_rec(10, st);
      CUDA_CHECK(cudaEventSynchronize(g_pev[10]));
      auto dt = [&](int a, int b) { float ms = 0; cudaEventElapsedTime(&ms, g_pev[a], g_pev[b]); return ms; };
      std::fprintf(stderr,
                   "pf_prof_ab L%02d M=%d: qkv+ag+idx=%.2f wqb=%.2f attn64=%.2f woa+wob+sum4=%.2f abnd_ab=%.2f "
                   "agA_exp=%.2f shA_agB=%.2f up_shB=%.2f dmr=%.2f fbnd=%.2f TOTAL=%.2f ms\n",
                   L, M, dt(0, 1), dt(1, 2), dt(2, 3), dt(3, 4), dt(4, 5), dt(5, 6), dt(6, 7), dt(7, 8), dt(8, 9),
                   dt(9, 10), dt(0, 10));
    }
    return false;
  }
  // Overlap the 99% payload all-gather (yq, ys, ready on entry) on p.cs with gate + router_topk on st,
  // or for TP=8 small-M (M < 64) run gate+router first and merge ag_y+ag_r into one 4-segment collective.
  if (prof) pev_rec(5, st);
  static const bool pf_sh_ov =
      std::getenv("DSGB10_PF_SH_OVERLAP") && std::atoi(std::getenv("DSGB10_PF_SH_OVERLAP")) != 0;
  const bool merge_ag_yr = (model::pf_small_opt() && M < 64);
  const bool run_sh_ov = pf_sh_ov && !do_last39 && !merge_ag_yr;
  if (!merge_ag_yr) {
    cs_after(p, st, 0);
    const comm::AgSeg ag_y[2] = {{p.yq + (size_t)r0 * kDim, p.yq, (size_t)Q * kDim},
                                 {p.ys + (size_t)r0 * (kDim / 32), p.ys, (size_t)Q * (kDim / 32)}};
    comm::allgather_multi(ch, ag_y, 2, p.cs, kRsBlocks);
  }
  if (n > 0) {
    dsk::gemm_bf16_p(p.y, n, w.gate, kExperts, kDim, p.gl, st);
    const float* gb = w.gate_bias_non_bos ? w.gate_bias_non_bos : w.gate_bias;
    const float* gb_vl = w.gate_bias_vl_non_bos ? w.gate_bias_vl_non_bos : w.gate_bias_vl;
    dsk::router_topk(p.gl, gb, n, kExperts, p.ridx + (size_t)r0 * kTopK, p.rwts + (size_t)r0 * kTopK,
                     kRouteScale, st);
    if (w.gate_bias_non_bos && p.a_cur + r0 == 0)
      dsk::router_topk(p.gl, w.gate_bias, 1, kExperts, p.ridx + (size_t)r0 * kTopK, p.rwts + (size_t)r0 * kTopK,
                       kRouteScale, st);
    if (w.gate_bias_non_bos && bos_rows && n_bos > 0) {
      for (int bi = 0; bi < n_bos; ++bi) {
        const int b = bos_rows[bi];
        if (b > 0 && b >= r0 && b < r0 + n)
          dsk::router_topk(p.gl + (size_t)(b - r0) * kExperts, w.gate_bias, 1, kExperts,
                           p.ridx + (size_t)b * kTopK, p.rwts + (size_t)b * kTopK, kRouteScale, st);
      }
    }
    if (!img_span.empty() && gb_vl)  // vision: image-span rows route with the VL bias (model.py Gate)
      img_runs(p.a_cur + r0, n, [&](size_t, int i0, int i1) {
        dsk::router_topk(p.gl + (size_t)i0 * kExperts, gb_vl, i1 - i0, kExperts,
                         p.ridx + (size_t)(r0 + i0) * kTopK, p.rwts + (size_t)(r0 + i0) * kTopK, kRouteScale, st);
      });
  }
  if (merge_ag_yr) {
    const comm::AgSeg ag_yr[4] = {{p.yq + (size_t)r0 * kDim, p.yq, (size_t)Q * kDim},
                                  {p.ys + (size_t)r0 * (kDim / 32), p.ys, (size_t)Q * (kDim / 32)},
                                  {p.ridx + (size_t)r0 * kTopK, p.ridx, (size_t)Q * kTopK * 4},
                                  {p.rwts + (size_t)r0 * kTopK, p.rwts, (size_t)Q * kTopK * 4}};
    comm::allgather_multi(ch, ag_yr, 4, st, kRsBlocks);
  } else {
    rs_join(p, st);
    if (run_sh_ov) {
      // Launch shared expert on p.cs right after ag_y finishes (needs only p.yq/p.ys), overlapping ag_r + bucketing + routed up!
      mc.phases = 2;
      dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, p.cs, mc);
    }
    // gather the small router outputs (ridx, rwts)
    const comm::AgSeg ag_r[2] = {{p.ridx + (size_t)r0 * kTopK, p.ridx, (size_t)Q * kTopK * 4},
                                 {p.rwts + (size_t)r0 * kTopK, p.rwts, (size_t)Q * kTopK * 4}};
    comm::allgather_multi(ch, ag_r, 2, st);
  }
  if (prof) pev_rec(6, st);
#ifdef DSGB10_NVTX
  if (route_dump_dir() && rank == 0) dump_routes(p, L, M, st);
#endif
  if (do_last39) {
    // Bet 1C: terminal layer-39 compaction — run MoE + exact FP32 allreduce + terminal collapse ONLY on selected rows.
    for (int j = 0; j < term_n; ++j) {
      const int g = term_rows[j];
      if (g < j || g >= M || (j > 0 && g <= term_rows[j - 1]))
        die("prefill: bad last39 selected row %d at j=%d (M=%d)", g, j, M);
      if (g == j) continue;
      CUDA_CHECK(cudaMemcpyAsync(p.yq + (size_t)j * kDim, p.yq + (size_t)g * kDim, kDim, cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(p.ys + (size_t)j * (kDim / 32), p.ys + (size_t)g * (kDim / 32), kDim / 32,
                                 cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(p.ridx + (size_t)j * kTopK, p.ridx + (size_t)g * kTopK, (size_t)kTopK * sizeof(int),
                                 cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(p.rwts + (size_t)j * kTopK, p.rwts + (size_t)g * kTopK, (size_t)kTopK * sizeof(float),
                                 cudaMemcpyDeviceToDevice, st));
    }
    dsk::MoePCfg cmc{};
    dsk::moe_prefill(p.yq, p.ys, term_n, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, st, cmc);
    comm::allreduce_f32(ch, p.ymoe, p.ysum, (size_t)term_n * kDim, st);
    ops::f32_to_bf16(p.ysum, p.sub, term_n * kDim, st);
    for (int j = 0; j < term_n; ++j) {
      const int g = term_rows[j];
      const int owner = g / Q, loc = g % Q;
      if (rank == owner) {
        dsk::HcBoundary b{};
        b.sub = U(p.sub + (size_t)j * kDim);
        b.res = U(p.mid + (size_t)loc * kHcDim);
        b.post = p.f_post + (size_t)loc * 4;
        b.comb = p.f_comb + (size_t)loc * 16;
        b.pre = p.pm + (size_t)loc * 4;
        b.x_out = U(p.yraw + (size_t)loc * kDim);
        dsk::hc_boundary_p(b, 1, st);
      }
    }
    return true;
  }
  // the MoE (bucketing, shared expert overlapped on p.cs, up), then down in column groups. Each group's combine and its
  // reduce-scatter by rows (fp32 sums in rank order, rounded to bf16) run as one kernel on the comm
  // stream under the next group's down; for chunks whose combine runs inside the down kernel
  // (moe_prefill_fuses), each group's fp32 outputs are reduce-scattered instead
  if (run_sh_ov) {
    mc.phases = 1 | 4;
    mc.side = nullptr;
    dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, st, mc);
    rs_join(p, st);
  } else {
    mc.phases = 1 | 2 | 4;
    mc.side = p.cs;
    dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, p.ymoe, st, mc);
    mc.side = nullptr;
  }
  if (prof) pev_rec(7, st);
  const bool dmr = mc.dmr &&
      dsk::moe_down_p24a_dmr(ch, p.moe_ws, M, kExperts, Q, w.moe, p.sub, kDim, st, p.cs, pf_rsb()[1], false, mc.hq_perm);
  if (mc.hq_perm && !dmr) die("ffn_p: dmr unexpectedly declined after permuted HQ");
  float *p24_ymoe = nullptr, *p24_ysum = nullptr;
  // Standalone TP8 consumes ordinary HQ and emits full FP32 rows. Retain
  // the same ordered RS and final BF16 conversion as the fused path.
  const bool p24a = !dmr && (kRanks == 4 || !mc.hq_perm) &&
                    dsk::moe_p24a_out_ptrs(p.moe_ws, M, kExperts, Q, &p24_ymoe, &p24_ysum);
  const bool fuses = !dmr && (dsk::moe_prefill_fuses(M) || p24a);
  float* const ymoe_use = p24a ? p24_ymoe : p.ymoe;
  float* const ysum_use = p24a ? p24_ysum : p.ysum;
  if (p24a && M < kRanks * Q)
    CUDA_CHECK(cudaMemsetAsync(ymoe_use + (size_t)M * kDim, 0, (size_t)(kRanks * Q - M) * kDim * 4, st));
  static const int pf_sm = std::getenv("DSGB10_PF_SMALL") ? std::atoi(std::getenv("DSGB10_PF_SMALL")) : 1;
  static const int pf_cgroups = [] {
    int g = std::getenv("DSGB10_PF_CGROUPS") ? std::atoi(std::getenv("DSGB10_PF_CGROUPS")) : kColGroups;
    if (g < 1 || kDim % g != 0 || (kDim / g) % 128 != 0) g = kColGroups;
    return g;
  }();
  bool rs_fused_bf16 = false;
  if (dmr) {
    // Already completed Direct-MR banded W2 + RS directly into BF16 p.sub!
  } else if (pf_sm && fuses && !p24a && M <= 256) {
    mc.phases = 8 | 16, mc.col0 = 0, mc.cols = kDim;
    dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, ymoe_use, st, mc);
    if (model::pf_small_opt()) {
      comm::reduce_scatter_rows_f32_bf16(ch, ymoe_use, kDim, p.sub, kDim, Q, kDim, st, kCombRsBlocks, n);
      rs_fused_bf16 = true;
    } else {
      comm::reduce_scatter_rows_f32(ch, ymoe_use, kDim, ysum_use, kDim, Q, kDim, st, kCombRsBlocks);
    }
  } else {
    const int ng = (p24a && (kDim / pf_cgroups) % 256 != 0) ? kColGroups : pf_cgroups;
    const int gcols = kDim / ng;
    for (int c = 0; c < ng; ++c) {
      mc.phases = fuses ? 8 | 16 : 8, mc.col0 = c * gcols, mc.cols = gcols;
      dsk::moe_prefill(p.yq, p.ys, M, p.ridx, p.rwts, kExperts, w.moe, p.moe_ws, ymoe_use, st, mc);
      cs_after(p, st, c % kColGroups);
      if (fuses)
        comm::reduce_scatter_rows_f32(ch, ymoe_use + mc.col0, kDim, ysum_use + mc.col0, kDim, Q, gcols, p.cs,
                                      pf_rsb()[2]);
      else
        dsk::moe_combine_rs(ch, p.moe_ws, M, kExperts, Q, mc.col0, gcols, p.sub, kDim, p.cs, pf_rsb()[1]);
    }
    rs_join(p, st);
  }
  if (prof) pev_rec(8, st);
  if (n == 0) return false;
  if (fuses && !rs_fused_bf16) ops::f32_to_bf16(ysum_use, p.sub, n * kDim, st);
  // the boundary: x and the next layer's attention input, unless Engram changes x first; after the last
  // layer only the head's collapse
  const int nL = L + 1 < kLayers && !(engram_layer(L + 1) && store) ? L + 1 : -1;
  boundary_p(n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, L + 1 < kLayers ? p.x : nullptr, nL, 0, p.a_pre, p.a_post,
             p.a_comb);
  if (prof) {
    pev_rec(9, st);
    CUDA_CHECK(cudaEventSynchronize(g_pev[9]));
    auto dt = [&](int a, int b) { float ms = 0; cudaEventElapsedTime(&ms, g_pev[a], g_pev[b]); return ms; };
    std::fprintf(stderr,
                 "pf_prof L%02d M=%d: qkv+ag+idx=%.2f wqb=%.2f attn64=%.2f woa+wob+sum4=%.2f abnd=%.2f "
                 "ffn_ag=%.2f sh+bkt+up=%.2f down+rs=%.2f fbnd=%.2f TOTAL=%.2f ms\n",
                 L, M, dt(0, 1), dt(1, 2), dt(2, 3), dt(3, 4), dt(4, 5), dt(5, 6), dt(6, 7), dt(7, 8), dt(8, 9), dt(0, 9));
  }
  return false;
}

// Front half of AB_FFN (deferred WO + abnd + gate + Half-A/B allgathers into p.yq/p.ys/p.ridx/p.rwts),
// used by prefill_paired so C0 and C1 both prepare their FFN inputs before one joint 2-chunk W1/W3.
// When leave_ag1_async is true (C0 on non-index/non-engram layers), ag(B0) stays in flight on p.cs while
// C1's QKV prep + local wq_b run on st. When sh0_yq != nullptr (C1), C0's shared expert runs on st while
// ag(B1) runs on p.cs, hiding 100% of ag(B1) with zero SM preemption!
void Model::Impl::ffn_front_ab_p(int L, int M, bool leave_ag1_async, const uint8_t* sh0_yq, const uint8_t* sh0_ys,
                                 int sh0_M0, int sh0_M1) {
  NVTX_RANGE("ffn_front L%02d", L);
  Prefill& p = *pf;
  const LayerW& w = lw[L];
  const int Q = p.rq, r0 = p.r0, n = p.n;
  const PfWoPlan plan = resolve_pf_wo_plan(p.toa, L, -1, M, Q, n, ch.cap, p.cap, false, false);
  if (!plan.ab) die("ffn_front_ab_p: plan.ab unexpectedly false at L=%d M=%d Q=%d", L, M, Q);
  const int Qh = Q / 2, Mh = kRanks * Qh;
  auto run_abnd_gate = [&](int h) {
    const int off = h * Qh;
    const int nh = std::max(0, std::min(Qh, n - off));
    const size_t ag_base = (size_t)h * Mh + (size_t)rank * Qh;
    if (nh > 0) {
      dsk::HcBoundary b;
      b.sub = U(p.sub + (size_t)off * kDim);
      b.res = U(p.x + (size_t)off * kHcDim);
      b.post = p.a_post + (size_t)off * 4;
      b.comb = p.a_comb + (size_t)off * 16;
      b.pre = p.a_pre + (size_t)off * 4;
      b.y = U(p.mid + (size_t)off * kHcDim);
      b.fn_parts = w.p_hcfn[1];
      b.scale = w.hc_scale[1];
      b.base = w.hc_base[1];
      b.norm_w = U(w.ffn_norm);
      b.x_out = U(p.y + (size_t)off * kDim);
      b.xq = p.yq + ag_base * kDim;
      b.xs = p.ys + ag_base * (kDim / 32);
      b.pre_out = p.pm + (size_t)off * 4;
      b.post_out = p.f_post + (size_t)off * 4;
      b.comb_out = p.f_comb + (size_t)off * 16;
      dsk::hc_boundary_p(b, nh, st);
      dsk::gemm_bf16_p(p.y + (size_t)off * kDim, nh, w.gate, kExperts, kDim, p.gl + (size_t)off * kExperts, st);
      int* ridx_h = p.ridx + (size_t)h * Mh * kTopK;
      float* rwts_h = p.rwts + (size_t)h * Mh * kTopK;
      const float* gb = w.gate_bias_non_bos ? w.gate_bias_non_bos : w.gate_bias;
      dsk::router_topk(p.gl + (size_t)off * kExperts, gb, nh, kExperts, ridx_h + (size_t)rank * Qh * kTopK,
                       rwts_h + (size_t)rank * Qh * kTopK, kRouteScale, st);
      if (w.gate_bias_non_bos && p.a_cur + r0 + off == 0)
        dsk::router_topk(p.gl + (size_t)off * kExperts, w.gate_bias, 1, kExperts, ridx_h + (size_t)rank * Qh * kTopK,
                         rwts_h + (size_t)rank * Qh * kTopK, kRouteScale, st);
    }
    if (nh < Qh) {
      const size_t pad = (size_t)(Qh - nh), p_row = ag_base + (size_t)nh;
      CUDA_CHECK(cudaMemsetAsync(p.yq + p_row * kDim, 0, pad * kDim, st));
      CUDA_CHECK(cudaMemsetAsync(p.ys + p_row * (kDim / 32), 0x7f, pad * (kDim / 32), st));
      CUDA_CHECK(cudaMemsetAsync(p.ridx + p_row * kTopK, 0, pad * kTopK * sizeof(int), st));
      CUDA_CHECK(cudaMemsetAsync(p.rwts + p_row * kTopK, 0, pad * kTopK * sizeof(float), st));
    }
  };
  auto launch_ag = [&](int h) {
    const size_t base_row = (size_t)h * Mh;
    const size_t my_row = base_row + (size_t)rank * Qh;
    const comm::AgSeg ag[4] = {
        {p.yq + my_row * kDim, p.yq + base_row * kDim, (size_t)Qh * kDim},
        {p.ys + my_row * (kDim / 32), p.ys + base_row * (kDim / 32), (size_t)Qh * (kDim / 32)},
        {p.ridx + my_row * kTopK, p.ridx + base_row * kTopK, (size_t)Qh * kTopK * 4},
        {p.rwts + my_row * kTopK, p.rwts + base_row * kTopK, (size_t)Qh * kTopK * 4},
    };
    comm::allgather_multi(ch, ag, 4, p.cs, 8);
  };
  auto run_wo_grouped_pq_half = [&](int h) {
    const PLayer& g = p.pl[L];
    const int off = h * Qh;
    const int nh = std::max(0, std::min(Qh, n - off));
    if (nh <= 0) return;
    const uint8_t* const oq_all = reinterpret_cast<const uint8_t*>(p.o);
    const size_t oq_all_sz = ((size_t)kRanks * n * kQ + 255) & ~size_t(255);
    const uint8_t* const os_all = oq_all + oq_all_sz;
    const int nslices = kRanks - plan.k0;
    dsk::gemm_woa_fp8_pq_grouped_p(oq_all, os_all, n, off, nh, g.woa, g.soa, kOPart, kWoaK, kOGroupRows,
                                   plan.k0, nslices, p.oq, p.os, st);
    for (int k = plan.k0; k < kRanks - 1; ++k) {
      const size_t oq_base = (size_t)k * n + off;
      const size_t part_base = (size_t)k * Q + off;
      const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                             p.part + part_base * kDim, kDim};
      dsk::gemm_fp8_p(p.oq + oq_base * kOPart, p.os + oq_base * (kOPart / 32), nh, &bseg, 1, kOPart, st);
    }
    constexpr int kl = kRanks - 1;
    const size_t last_oq_base = (size_t)kl * n + off;
    const dsk::Fp8Seg bseg{g.wob + (size_t)kl * kDim * kOPart, g.sob + (size_t)kl * (kDim / 32) * (kOPart / 32),
                           p.sub + (size_t)off * kDim, kDim};
    dsk::gemm_fp8_sum4_p(p.oq + last_oq_base * kOPart, p.os + last_oq_base * (kOPart / 32), nh, bseg, kOPart,
                         p.part + (size_t)off * kDim, (size_t)Q * kDim, st);
  };
  auto run_wo_half = [&](int h) {
    const PLayer& g = p.pl[L];
    const int off = h * Qh;
    const size_t woa_b = (size_t)kOPart * kWoaK, soa_b = (size_t)(kOPart / 32) * (kWoaK / 32);
    const bool pf_woa_fp8 = model::pf_woa_fp8();
    for (int k = 0; k < kRanks; ++k) {
      const bf16* ok = p.o + ((size_t)k * n + off) * kQ;
      if (pf_woa_fp8 && Qh >= 256)
        dsk::gemm_woa_fp8_p(ok, Qh, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, p.oq, p.os, st);
      else
        dsk::gemm_woa_p(ok, Qh, g.woa + k * woa_b, g.soa + k * soa_b, kOPart, kWoaK, kOGroupRows, nullptr, p.oq, p.os,
                        st);
      const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                             p.part + (size_t)k * Qh * kDim, kDim};
      dsk::gemm_fp8_p(p.oq, p.os, Qh, &bseg, 1, kOPart, st);
    }
    dsk::sum4_bf16_p(p.part, (size_t)Qh * kDim, (size_t)Qh * kDim, p.sub + (size_t)off * kDim, st);
  };
  auto run_wob3_half = [&](int h) {
    const PLayer& g = p.pl[L];
    const int off = h * Qh;
    constexpr int k = kRanks - 1;
    const dsk::Fp8Seg bseg{g.wob + (size_t)k * kDim * kOPart, g.sob + (size_t)k * (kDim / 32) * (kOPart / 32),
                           p.sub + (size_t)off * kDim, kDim};
    dsk::gemm_fp8_sum4_p(p.oq + (size_t)off * kOPart, p.os + (size_t)off * (kOPart / 32), Qh, bseg, kOPart,
                         p.part + (size_t)off * kDim, (size_t)Q * kDim, st);
  };
  if (plan.grouped_pq) run_wo_grouped_pq_half(0);
  else if (plan.legacy_wo) run_wo_half(0);
  else if (plan.legacy_wob3) run_wob3_half(0);
  run_abnd_gate(0);
  cs_after(p, st, 0);
  launch_ag(0);
  if (plan.grouped_pq) run_wo_grouped_pq_half(1);
  else if (plan.legacy_wo) run_wo_half(1);
  else if (plan.legacy_wob3) run_wob3_half(1);
  run_abnd_gate(1);
  rs_join(p, st);
  cs_after(p, st, 1);
  launch_ag(1);
  if (sh0_yq) dsk::moe_prefill_paired_shared_part(sh0_yq, sh0_ys, sh0_M0, sh0_M1, 2, kExperts, w.moe, p.moe_ws, st);
  if (!leave_ag1_async) rs_join(p, st);
}

// ---- CED -------------------------------------------------------------------------------------------

// Rows [i, i + cnt) of this rank's rows to (or from) consecutive records starting at rec.
static void ced_copy(Prefill& p, uint8_t* rec, int i, int cnt, bool to_rec, cudaStream_t st) {
  const struct {
    uint8_t* buf;
    size_t off, row;
  } f[7] = {{reinterpret_cast<uint8_t*>(p.x + (size_t)i * kHcDim), kCedX, (size_t)kHcDim * 2},
            {reinterpret_cast<uint8_t*>(p.y + (size_t)i * kDim), kCedY, (size_t)kDim * 2},
            {p.yq + (size_t)(p.r0 + i) * kDim, kCedYq, (size_t)kDim},
            {p.ys + (size_t)(p.r0 + i) * (kDim / 32), kCedYs, (size_t)kDim / 32},
            {reinterpret_cast<uint8_t*>(p.a_pre + (size_t)i * kHc), kCedPre, (size_t)kHc * 4},
            {reinterpret_cast<uint8_t*>(p.a_post + (size_t)i * kHc), kCedPost, (size_t)kHc * 4},
            {reinterpret_cast<uint8_t*>(p.a_comb + (size_t)i * kHc * kHc), kCedComb, (size_t)kHc * kHc * 4}};
  for (const auto& e : f) {
    if (to_rec)
      CUDA_CHECK(cudaMemcpy2DAsync(rec + e.off, kCedRow, e.buf, e.row, e.row, cnt, cudaMemcpyDeviceToDevice, st));
    else
      CUDA_CHECK(cudaMemcpy2DAsync(e.buf, e.row, rec + e.off, kCedRow, e.row, cnt, cudaMemcpyDeviceToDevice, st));
  }
}

// Layer 20's compressor for every row of an encoder chunk: on entry y holds this rank's rows' layer-20
// input (the boundary after layer 19), as the exact path's layer 20 has it.
void Model::Impl::ced_project(int a, int M) {
  NVTX_RANGE("ced_project");
  Prefill& p = *pf;
  constexpr int L = 20;
  const LayerW& w = lw[L];
  const KvSrc& k = kvs[kv_slot(L)];
  const attn::CompressorWeights cw{ratio_of(L), nullptr, nullptr, U(w.c_norm), U(w.c_wk), U(w.c_knorm)};
  const bool local_emit = model::pf_local_pair() && (a & 3) == 0 && M >= 64 && (a + kRanks * p.rq) <= k.cap;
  if (p.n > 0) {
    dsk::gemm_bf16_p(p.y, p.n, p.pl[L].ckv, kHead, kDim, p.ckvf + (size_t)p.r0 * kHead, st);
    ops::round_bf16(p.ckvf + (size_t)p.r0 * kHead, (size_t)p.n * kHead, st);  // ratio 1: model.py projects in bf16
    if (local_emit)
      dsk::compressor_emit_p(p.ckvf + (size_t)p.r0 * kHead, p.cscf, p.pos + p.r0, p.n, cw,
                             attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn, k.compressed(), k.keys(), st,
                             false);
  }
  if (local_emit) {
    const attn::Compressed ckv = k.compressed();
    const attn::IndexKeys ik = k.keys();
    const size_t j0 = (size_t)a, jr = (size_t)p.r0, jq = (size_t)p.rq;
    const comm::AgSeg ag[4] = {{ckv.kv + (j0 + jr) * 256, ckv.kv + j0 * 256, jq * 256},
                               {ckv.sc + (j0 + jr) * 32, ckv.sc + j0 * 32, jq * 32},
                               {ik.k + (j0 + jr) * 64, ik.k + j0 * 64, jq * 64},
                               {ik.sc + (j0 + jr) * 4, ik.sc + j0 * 4, jq * 4}};
    comm::allgather_multi(ch, ag, 4, st);
    return;
  }
  const comm::AgSeg ag{p.ckvf + (size_t)p.r0 * kHead, p.ckvf, (size_t)p.rq * kHead * 4};
  comm::allgather_multi(ch, &ag, 1, st);
  dsk::compressor_emit_p(p.ckvf, p.cscf, p.pos, M, cw, attn::CompressorCarry{k.carry_kv, k.carry_sc}, rope_yarn,
                         k.compressed(), k.keys(), st);
}

// After an encoder chunk [a, a + M): the layer-20 input of its last kReplay positions (this rank's rows
// of them) into their slots.
void Model::Impl::ced_keep(int a, int M) {
  NVTX_RANGE("ced_keep");
  Prefill& p = *pf;
  const int lo = std::max(a, a + M - kReplay);
  for (int q = lo; q < a + M; ++q) p.ced_pos[q % kReplay] = q, p.ced_src[q % kReplay] = (q - a) / p.rq;
  for (int i = std::max(0, lo - a - p.r0); i < p.n;) {
    const int slot = (a + p.r0 + i) % kReplay, cnt = std::min(p.n - i, kReplay - slot);
    ced_copy(p, p.ced_rows + (size_t)slot * kCedRow, i, cnt, true, st);
    i += cnt;
  }
}

// Gather the kReplay=128 encoder records for [s, P) into this rank's local replay rows [0, p.n).
// Use destination-specific comm::alltoall_rows (kRanks x less traffic than full allgather).
void Model::Impl::ced_gather_replay(int s, int P) {
  Prefill& p = *pf;
  const int M = kReplay;
  for (int q = s; q < P; ++q)
    if (p.ced_pos[q % kReplay] != q) die("model: CED replay of [%d, %d) without the encoder's position %d", s, P, q);
  p.rq = q_rows(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
  p.a_cur = s;
  if (pf_ced_a2a() && p.rq * kRanks == kReplay) {
    // p.ced_gath holds kRanks * kReplay * kCedRow bytes; split into two disjoint kReplay-row stages.
    uint8_t* send_stage = p.ced_gath;
    uint8_t* recv_stage = p.ced_gath + (size_t)kReplay * kCedRow;
    CUDA_CHECK(cudaMemsetAsync(send_stage, 0, (size_t)kReplay * kCedRow, st));
    for (int idx = 0; idx < kReplay;) {
      const int cslot = (s + idx) % kReplay;
      if (p.ced_src[cslot] != rank) {
        ++idx;
        continue;
      }
      int cnt = 1;
      while (idx + cnt < kReplay && cslot + cnt < kReplay && p.ced_src[cslot + cnt] == rank) ++cnt;
      CUDA_CHECK(cudaMemcpyAsync(send_stage + (size_t)idx * kCedRow, p.ced_rows + (size_t)cslot * kCedRow,
                                 (size_t)cnt * kCedRow, cudaMemcpyDeviceToDevice, st));
      idx += cnt;
    }
    const comm::A2aSeg seg{send_stage, kCedRow, recv_stage, kCedRow, kCedRow};
    comm::alltoall_rows(ch, &seg, 1, p.rq, st);
    for (int i = 0; i < p.n;) {
      const int cslot = (s + p.r0 + i) % kReplay, src = p.ced_src[cslot];
      int cnt = 1;
      while (i + cnt < p.n && p.ced_src[(s + p.r0 + i + cnt) % kReplay] == src) ++cnt;
      ced_copy(p, recv_stage + ((size_t)src * p.rq + i) * kCedRow, i, cnt, false, st);
      i += cnt;
    }
    ops::iota(p.pos, s, M, st);
    return;
  }
  comm::allgather(ch, p.ced_rows, p.ced_gath, (size_t)kReplay * kCedRow, st);
  for (int i = 0; i < p.n;) {  // runs of consecutive slots from one rank
    const int slot = (s + p.r0 + i) % kReplay, src = p.ced_src[slot];
    int cnt = 1;
    while (i + cnt < p.n && slot + cnt < kReplay && p.ced_src[slot + cnt] == src) ++cnt;
    ced_copy(p, p.ced_gath + ((size_t)src * kReplay + slot) * kCedRow, i, cnt, false, st);
    i += cnt;
  }
  ops::iota(p.pos, s, M, st);
}

// The decoder replay: layers 20-39 over [P - 128, P) as a chunk of 128 rows (this rank's rows from the
// records of the ranks that ran them), the window truncated at P - 128, the decoder rings rewritten.
bool Model::Impl::ced_replay(int P, const std::vector<std::pair<int, uint8_t*>>& snaps) {
  NVTX_RANGE("replay P=%d", P);
  const int s = P - kReplay, M = kReplay;
#ifdef DSGB10_NVTX
  g_dump_a = s;
#endif
  ced_gather_replay(s, P);
  bool last39 = false;
  for (int L = 20; L < kLayers; ++L) {
    NVTX_RANGE("rep L%02d", L);
    // here x holds this rank's replay rows' layer-L input (DSpark's hidden-state hook, a = s, M = 128)
    if (spec) spec_prefill_hidden(L, s, M, {});  // DSpark: main_hidden of the replay's rows
    attention_p(L, s, M, snaps, s);
    if (L == kLayers - 1) {
      const int tr = M - 1;
      last39 = ffn_p(L, M, nullptr, 0, true, &tr, 1);
    } else {
      ffn_p(L, M);
    }
  }
  return last39;
}

static int paired_split_m0(int M, int cap) {
  if (M == 2 * cap) return cap;
  int m0 = ((M / 2) / 64) * 64;
  if (m0 > cap) m0 = (cap / 64) * 64;
  if (m0 < 4096) m0 = 4096;
  if (M - m0 > cap) m0 = ((M - cap + 63) / 64) * 64;
  return m0;
}

uint64_t Model::Impl::prefill_paired(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snap_pos) {
  NVTX_RANGE("chunk_paired a=%d M=%d%s", a, M, sp ? " sample" : "");
  Prefill& p = *pf;
  const int M0 = paired_split_m0(M, p.cap), M1 = M - M0;
  const int a0 = a, a1 = a + M0;
  const int Q0 = q_rows(M0), Q1 = q_rows(M1);
  const int r0_0 = rank * Q0, n0 = std::max(0, std::min(Q0, M0 - r0_0));
  const int r0_1 = rank * Q1, n1 = std::max(0, std::min(Q1, M1 - r0_1));
  bool hq_perm0 = false, hq_perm1 = false;
  const bool dmr0 = dsk::moe_down_p24a_dmr_can(ch, M0, Q0, &hq_perm0);
  const bool dmr1 = dsk::moe_down_p24a_dmr_can(ch, M1, Q1, &hq_perm1);
  const bool can_pair =
      p.paired && p.toa && img_span.empty() && opt.wave_probe == 0 && M0 >= 4096 && M1 >= 4096 && M0 <= p.cap &&
      M1 <= p.cap && (M0 % 64 == 0) && dmr0 && dmr1 && (hq_perm0 == hq_perm1) &&
      dsk::moe_prefill_paired_fits(p.cap, M0, M1, kExperts) &&
      resolve_pf_wo_plan(p.toa, 0, -1, M0, Q0, n0, ch.cap, p.cap, false, false).ab &&
      resolve_pf_wo_plan(p.toa, 0, -1, M1, Q1, n1, ch.cap, p.cap, false, false).ab;
  if (!can_pair) {
    // Clean fallback: run as two sequential single chunks (0-ULP identical).
    std::vector<int> s0, s1;
    for (int s : snap_pos) (s <= a1 ? s0 : s1).push_back(s);
    prefill(a0, M0, nullptr, handle, s0, true, 0, 0);
    return prefill(a1, M1, sp, handle, s1, true, 0, 0);
  }
  if (M < 1 || M > 2 * p.cap || a < 0 || a + M > slot_ctx_[cur_slot])
    die("model: bad paired prefill [%d, +%d) in slot %d", a, M, cur_slot);
  if ((int)hist.size() < a + M) die("model: paired prefill [%d, %d) with %zu tokens", a, a + M, hist.size());
  if (sp && a + M < kReplay) die("model: paired CED prefill ending at %d", a + M);
  drain();
  kv_ensure(cur_slot, a1 + kRanks * Q1);  // the all-gathers write whole parts per rank
  dsk::prefill_tune_poll();
  if (p.sl_active) die("model: paired prefill while slice active");

  // Engram lookups: reuse prefetched C0 if present, submit C1 to the other set.
  int set0 = -1;
  for (int k = 0; k < 2; ++k)
    if (p.e_pos0[k] == a0 && p.e_n[k] == M0) set0 = k;
  if (set0 < 0) {
    set0 = 1 - p.e_last;
    prefill_engram(a0, M0, set0);
  }
  const int set1 = 1 - set0;
  prefill_engram(a1, M1, set1);
  p.e_last = set1;

  std::vector<int> sp0, sp1;
  std::vector<std::pair<int, uint8_t*>> snaps0, snaps1;
  for (int s : snap_pos) {
    if (s <= a || s > a + M || s < kSnapRows) die("model: snapshot at %d outside (%d, %d]", s, a, a + M);
    uint8_t* b = state_snap_buf(handle, s);
    if (s <= a1) {
      sp0.push_back(s);
      if (b) snaps0.emplace_back(s, b);
    } else {
      sp1.push_back(s);
      if (b) snaps1.emplace_back(s, b);
    }
  }
  const SwaGather swa0 = p.swa_boundary ? SwaGather::plan(a0, M0, Q0, sp0, pf_ab_ragged(), pf_swa_cover()) : SwaGather{};
  const SwaGather swa1 = p.swa_boundary ? SwaGather::plan(a1, M1, Q1, sp1, pf_ab_ragged(), pf_swa_cover()) : SwaGather{};

  const int slot = sp ? (int)(n_steps % ops::kOutSlots) : -1;
  if (slot >= 0) CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[0], st));

  // Save base C0 pointers so we can cleanly switch Prefill view between C0 and C1.
  bf16 *const x0 = p.x, *const mid0 = p.mid, *const y0 = p.y;
  float *const ap0 = p.a_pre, *const apo0 = p.a_post, *const ac0 = p.a_comb;
  float *const pm0 = p.pm, *const fp0 = p.f_post, *const fc0 = p.f_comb;
  uint8_t *const yq0 = p.yq, *const ys0 = p.ys;
  int* const ridx0 = p.ridx;
  float* const rwts0 = p.rwts;
  int* tk0[kIdxSlots];
  for (int i = 0; i < kIdxSlots; ++i) tk0[i] = p.topk[i];

  auto use_half = [&](int c) {
    if (c == 0) {
      p.x = x0; p.mid = mid0; p.y = y0;
      p.a_pre = ap0; p.a_post = apo0; p.a_comb = ac0;
      p.pm = pm0; p.f_post = fp0; p.f_comb = fc0;
      p.yq = yq0; p.ys = ys0; p.ridx = ridx0; p.rwts = rwts0;
      for (int i = 0; i < kIdxSlots; ++i) p.topk[i] = tk0[i];
      p.rq = Q0; p.r0 = r0_0; p.n = n0; p.a_cur = a0; p.swa = swa0;
    } else {
      p.x = p.p2_x; p.mid = p.p2_mid; p.y = p.p2_y;
      p.a_pre = p.p2_a_pre; p.a_post = p.p2_a_post; p.a_comb = p.p2_a_comb;
      p.pm = p.p2_pm; p.f_post = p.p2_f_post; p.f_comb = p.p2_f_comb;
      p.yq = yq0 + (size_t)M0 * kDim;
      p.ys = ys0 + (size_t)M0 * (kDim / 32);
      p.ridx = ridx0 + (size_t)M0 * kTopK;
      p.rwts = rwts0 + (size_t)M0 * kTopK;
      for (int i = 0; i < kIdxSlots; ++i) p.topk[i] = p.p2_topk;
      p.rq = Q1; p.r0 = r0_1; p.n = n1; p.a_cur = a1; p.swa = swa1;
    }
  };

  // Embed C0 into p.x0/p.pm0 and C1 into p.p2_x/p.p2_pm (disjoint halves of pinned p.tok_h!).
  use_half(0);
  std::memcpy(p.tok_h, hist.data() + a0, (size_t)M0 * 4);
  CUDA_CHECK(cudaMemcpyAsync(p.tok, p.tok_h, (size_t)M0 * 4, cudaMemcpyHostToDevice, st));
  if (n0 > 0) ops::embed(embed, p.tok + r0_0, n0, p.x, p.pm, st);
  use_half(1);
  std::memcpy(p.tok_h + M0, hist.data() + a1, (size_t)M1 * 4);
  CUDA_CHECK(cudaMemcpyAsync(p.tok, p.tok_h + M0, (size_t)M1 * 4, cudaMemcpyHostToDevice, st));
  if (n1 > 0) ops::embed(embed, p.tok + r0_1, n1, p.x, p.pm, st);
  if (a0 != p.ced_end) std::fill(p.ced_pos, p.ced_pos + kReplay, -1);
  p.ced_end = a + M;

  for (int L = 0; L < 20; ++L) {
    NVTX_RANGE("enc_pair L%02d", L);
    const bool prof = pf_prof_on(rank, L, M0);
    if (prof) pev_rec(6, st);
    const bool is_eng = engram_layer(L) && store;
    const bool fresh = (L == 0) || is_eng;
    static const bool pf_wqb_ov = !std::getenv("DSGB10_PF_WQB_OV") || std::atoi(std::getenv("DSGB10_PF_WQB_OV")) != 0;
    static const bool pf_attn64 = !std::getenv("DSGB10_PF_ATTN64") || std::atoi(std::getenv("DSGB10_PF_ATTN64")) != 0;
    static const bool pf_async_ag0 =
        !std::getenv("DSGB10_PF_PAIRED_ASYNC_AG0") || std::atoi(std::getenv("DSGB10_PF_PAIRED_ASYNC_AG0")) != 0;
    const bool async_ag0 = pf_async_ag0 && !is_eng && !idx_src(L) && p.toa && pf_wqb_ov && pf_attn64 && (Q1 * kRanks <= p.cap);
    // ---- C0: Engram + Attention + AB_FFN front (wo + abnd + gate + ag; ag(B0) overlaps C1 QKV/wqb!) ----
    use_half(0);
    ops::iota(p.pos, a0, M0, st);
    if (is_eng) engram_apply_p(L, M0, set0, set1);
    if (fresh && p.n > 0)
      boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
    attention_p(L, a0, M0, snaps0);
    ffn_front_ab_p(L, M0, async_ag0);
    if (prof) pev_rec(7, st);
    // ---- C1: Engram + Attention + AB_FFN front (wo + abnd + gate + ag; sh(C0) hides ag(B1)!) ----
    use_half(1);
    ops::iota(p.pos, a1, M1, st);
    if (is_eng) engram_apply_p(L, M1, set1);
    if (fresh && p.n > 0)
      boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
    attention_p(L, a1, M1, snaps1);
    ffn_front_ab_p(L, M1, false, yq0, ys0, M0, M1);
    if (prof) pev_rec(8, st);
    // ---- Joint (M0 + M1) W1/W3 (single 1.132 GB weight read!) + sh_w2(C0) + sh(C1) (+ C0 Engram pre-AG) on p.cs ----
    const LayerW& w = lw[L];
    const bool next_is_engram = L + 1 < kLayers && engram_layer(L + 1) && store;
    const int nL = L + 1 < kLayers && !next_is_engram ? L + 1 : -1;
    // Overlap sh_w2(C0) + sh(C1) (~3.4 ms) (+ C0 Engram wait/AG on L00/L13) on p.cs behind up2x on st!
    // Issue RDMA Engram pre-AG BEFORE sh_w2+sh1 on p.cs so the network transfer runs concurrently
    // with 48-SM up2x instead of queueing behind GPU-contended shared-expert GEMMs.
    cs_after(p, st, 0);
    if (model::v18_on()) {
      if (next_is_engram) {
        const int ne = engram_index(L + 1);
        ops::wait_seq(&p.e_done[2 * set0 + ne], &p.e_wait[2 * set0 + ne], p.cs);
        comm::allgather(ch, p.e_send[set0][ne], p.e_gath, p.e_seg[set0][ne], p.cs);
        p.e_ag_prepped = L + 1;
      }
      dsk::moe_prefill_paired_shared_part(yq0, ys0, M0, M1, 3, kExperts, w.moe, p.moe_ws, p.cs);
    } else {
      dsk::moe_prefill_paired_shared_part(yq0, ys0, M0, M1, 3, kExperts, w.moe, p.moe_ws, p.cs);
      if (next_is_engram) {
        const int ne = engram_index(L + 1);
        ops::wait_seq(&p.e_done[2 * set0 + ne], &p.e_wait[2 * set0 + ne], p.cs);
        comm::allgather(ch, p.e_send[set0][ne], p.e_gath, p.e_seg[set0][ne], p.cs);
        p.e_ag_prepped = L + 1;
      }
    }
    dsk::moe_prefill_paired_up(yq0, ys0, M0, M1, ridx0, rwts0, kExperts, w.moe, p.moe_ws, st, nullptr, hq_perm0,
                               true, true);
    rs_join(p, st);
    if (prof) pev_rec(9, st);
    // ---- Separate L2-hot Direct-MR W2 + RS + FFN boundary for C0, then C1 ----
    use_half(0);
    if (!dsk::moe_down_p24a_dmr_paired(ch, p.moe_ws, M0, M1, 0, kExperts, Q0, w.moe, p.sub, kDim, st, p.cs, pf_rsb()[1],
                                       true, hq_perm0))
      die("prefill_paired: dmr(C0) declined");
    boundary_p(p.n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, p.x, nL, 0, p.a_pre, p.a_post, p.a_comb);
    if (prof) pev_rec(10, st);
    use_half(1);
    if (!dsk::moe_down_p24a_dmr_paired(ch, p.moe_ws, M0, M1, 1, kExperts, Q1, w.moe, p.sub, kDim, st, p.cs, pf_rsb()[1],
                                       true, hq_perm1))
      die("prefill_paired: dmr(C1) declined");
    boundary_p(p.n, p.sub, p.mid, p.f_post, p.f_comb, p.pm, p.x, nL, 0, p.a_pre, p.a_post, p.a_comb);
    if (prof) {
      pev_rec(11, st);
      CUDA_CHECK(cudaEventSynchronize(g_pev[11]));
      auto dt = [&](int i, int j) { float ms = 0; cudaEventElapsedTime(&ms, g_pev[i], g_pev[j]); return ms; };
      std::fprintf(stderr, "pf_prof_paired L%02d M=%d+%d: c0_att=%.2f c1_att+sh0=%.2f sh1+up2x=%.2f dmr0+fb=%.2f dmr1+fb=%.2f TOTAL=%.2f ms (%.2f/half)\n",
                   L, M0, M1, dt(6, 7), dt(7, 8), dt(8, 9), dt(9, 10), dt(10, 11), dt(6, 11), dt(6, 11) * 0.5f);
    }
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[1], st));
  p.e_pos0[0] = p.e_pos0[1] = -1;

  // Layer-20 compressor & CED keep for C0 then C1 in exact causal order.
  use_half(0);
  ops::iota(p.pos, a0, M0, st);
  ced_project(a0, M0);
  ced_keep(a0, M0);
  use_half(1);
  ops::iota(p.pos, a1, M1, st);
  ced_project(a1, M1);
  ced_keep(a1, M1);
  use_half(0);  // restore base pointers before replay / exit

  bool last39 = false;
  if (sp) {
    std::vector<std::pair<int, uint8_t*>> at_end;
    for (const auto& sn : snaps1)
      if (sn.first == a + M) at_end.push_back(sn);
    last39 = ced_replay(a + M, at_end);
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[2], st));
  uint64_t n = ~0ull;
  if (sp) {
    NVTX_RANGE("head");
    const int Mh = kReplay;
    const int owner = (Mh - 1) / p.rq, loc = (Mh - 1) % p.rq;
    const bf16* send_row = (rank == owner) ? (p.yraw + (size_t)loc * kDim)
                                           : (last39 ? p.sub : p.yraw + (size_t)std::max(p.n - 1, 0) * kDim);
    comm::allgather(ch, send_row, p.gath, (size_t)kDim * 2, st);
    const bf16* last = reinterpret_cast<const bf16*>(p.gath) + (size_t)owner * kDim;
    n = n_steps;
    if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
    const int32_t t = hist[a + M - 1] < 0 ? 129264 : hist[a + M - 1];
    next_in(n, 1, a + M - 1, &t, *sp);
    ops::step_in(in_h, in_ctr, fb, in_d, st);
    if (head_coded) dsk::gemv_bf16x_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    else dsk::gemv_bf16_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    run_sample_eager(kDecodeRows);
    n_steps = n + 1;
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[3], st));
  if (spec) spec_prefill_accept(a, M, handle, snap_pos, true, sp);
  if (slot >= 0) CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[4], st));
  return n;
}

// ---- a chunk ---------------------------------------------------------------------------------------

uint64_t Model::Impl::prefill(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snap_pos,
                              bool ced, int lbeg, int lend) {
  NVTX_RANGE("chunk a=%d M=%d%s%s L=[%d,%d)", a, M, ced ? " ced" : "", sp ? " sample" : "", lbeg, lend);
  if (!bound) die("model: prefill before bind");
  dsk::l2pf_tune_poll();  // DSGB10_L2PF=@FILE
  prefill_alloc();
  Prefill& p = *pf;
  if (M > p.cap && M <= 2 * p.cap && p.paired && ced && lbeg == 0 && lend == 0)
    return prefill_paired(a, M, sp, handle, snap_pos);
  if (M < 1 || M > p.cap || a < 0 || a + M > slot_ctx_[cur_slot]) die("model: bad prefill [%d, +%d) in slot %d", a, M, cur_slot);
  if ((int)hist.size() < a + M) die("model: prefill [%d, %d) with %zu tokens", a, a + M, hist.size());
  if (opt.first_layer != 0 || opt.n_layers != kLayers) die("model: prefill runs the whole model");
  if (ced && sp && a + M < kReplay) die("model: CED prefill ending at %d (the replay needs %d positions)", a + M, kReplay);
  const int L_max = ced ? 20 : kLayers;
  const bool sliced = (lbeg != 0 || lend != 0);
  const int l0 = sliced ? lbeg : 0;
  const int l1 = sliced ? lend : L_max;
  if (l0 < 0 || l0 >= l1 || l1 > L_max) die("model: bad prefill slice [%d, %d) (max %d)", l0, l1, L_max);
  const bool first_slice = (l0 == 0);
  const bool last_slice = (l1 == L_max);
  if (!last_slice && sp) die("model: prefill intermediate slice [%d, %d) cannot sample", l0, l1);
  drain();  // the decode buffers and the Engram sets are free; earlier steps' state is in place
  const int Q_eff = model::pf_small_opt() ? q_rows_small(M) : q_rows(M);
  kv_ensure(cur_slot, a + kRanks * Q_eff);  // the all-gathers write whole parts per rank
  dsk::prefill_tune_poll();  // DSGB10_PF_TUNE=@FILE
  int set = -1;
  std::vector<std::pair<int, uint8_t*>> snaps;
  if (first_slice) {
    if (p.sl_active) die("model: prefill start [%d, +%d) while slice active (slot=%d next_L=%d)", a, M, p.sl_slot, p.sl_next_L);
    // this chunk's Engram lookups, unless prefill_lookup() started them
    for (int k = 0; k < 2; ++k)
      if (p.e_pos0[k] == a && p.e_n[k] == M) set = k;
    if (set < 0) {  // after the drain either set is free on the device
      set = 1 - p.e_last;
      prefill_engram(a, M, set);
    }
    p.e_last = set;
    for (int s : snap_pos) {
      if (s <= a || s > a + M || s < kSnapRows) die("model: snapshot at %d outside (%d, %d]", s, a, a + M);
      if (uint8_t* b = state_snap_buf(handle, s)) snaps.emplace_back(s, b);  // none: the store had no room
    }
    p.rq = Q_eff, p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
    // Use the common command, never the rank-local subset with allocated buffers.
    if (p.swa_boundary) p.swa = SwaGather::plan(a, M, p.rq, snap_pos, pf_ab_ragged(), pf_swa_cover());
    if (!last_slice) {
      p.sl_active = true;
      p.sl_ced = ced;
      p.sl_replay = false;
      p.sl_slot = cur_slot;
      p.sl_handle = handle;
      p.sl_a = a;
      p.sl_M = M;
      p.sl_next_L = l1;
      p.sl_set = set;
      p.sl_snaps = snaps;
    }
  } else {
    if (!p.sl_active || p.sl_replay || p.sl_pair || p.sl_ced != ced || p.sl_slot != cur_slot || p.sl_handle != handle ||
        p.sl_a != a || p.sl_M != M || p.sl_next_L != l0) {
      die("model: prefill resume mismatch active=%d rep=%d ced=%d/%d slot=%d/%d h=%d/%d a=%d/%d M=%d/%d L=%d/%d",
          (int)p.sl_active, (int)p.sl_replay, (int)p.sl_ced, (int)ced, p.sl_slot, cur_slot, p.sl_handle, handle,
          p.sl_a, a, p.sl_M, M, p.sl_next_L, l0);
    }
    set = p.sl_set;
    snaps = p.sl_snaps;
    p.rq = Q_eff, p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
    p.a_cur = a;
    p.sl_next_L = l1;
  }
  const int slot = (last_slice && sp) ? (int)(n_steps % ops::kOutSlots) : -1;
  if (slot >= 0) CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[0], st));
  if (first_slice) {
    std::memcpy(p.tok_h, hist.data() + a, (size_t)M * 4);
    p.a_cur = a;
    if (!img_span.empty())  // vision: the spans' ids are -1 in the history (Engram); embed a real id, then the rows
      for (int i = 0; i < M; ++i)
        if (p.tok_h[i] < 0) p.tok_h[i] = 129264;
    CUDA_CHECK(cudaMemcpyAsync(p.tok, p.tok_h, (size_t)M * 4, cudaMemcpyHostToDevice, st));
    ops::iota(p.pos, a, M, st);
    if (p.n > 0) ops::embed(embed, p.tok + p.r0, p.n, p.x, p.pm, st);
    if (!img_span.empty() && p.n > 0)
      img_runs(a + p.r0, p.n, [&](size_t k, int i0, int i1) {
        const size_t row = img_row0[k] + (size_t)(a + p.r0 + i0 - img_span[k].first);
        ops::inject_rows(reinterpret_cast<const bf16*>(img_rows) + row * kDim, i1 - i0, p.x + (size_t)i0 * kHcDim, st);
      });
    if (ced && a != p.ced_end) std::fill(p.ced_pos, p.ced_pos + kReplay, -1);  // a new run of positions
    p.ced_end = ced ? a + M : -1;
  }
#ifdef DSGB10_NVTX
  g_dump_a = a;
#endif
  bool last39 = false;
  for (int L = l0; L < l1; ++L) {
    NVTX_RANGE("%s L%02d", ced ? "enc" : "ex", L);
    bool fresh = L == 0;
    if (engram_layer(L) && store) {
      engram_apply_p(L, M, set);
      fresh = true;
    }
    if (fresh && p.n > 0)
      boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
    if (spec) spec_prefill_hidden(L, a, M, snap_pos);  // DSpark: main_hidden of the rows its windows take
    if (!ced && L >= 37 && !feat_dir().empty()) feat_hidden(p, L, st);  // drafter2: feature dump
    attention_p(L, a, M, snaps);
    if (has_wave_probe(opt.wave_probe, L) && a == opt.wave_probe_at) wave_probe(L, a, M);
    if (L == kLayers - 1) {
      if (sp) {
        const int tr = M - 1;
        last39 = ffn_p(L, M, nullptr, 0, false, &tr, 1);
      } else {
        ffn_p(L, M, nullptr, 0, false, nullptr, 0);
      }
    } else {
      ffn_p(L, M, nullptr, 0, L + 1 < l1);
    }
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[1], st));
  if (!last_slice) {
    if (p.e_ag_prepped >= 0) die("model: prefill yielded at L=%d with pending engram allgather for L=%d", l1, p.e_ag_prepped);
    CUDA_CHECK(cudaEventRecord(p.ev_cs, p.cs));
    CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_cs, 0));
    CUDA_CHECK(cudaEventRecord(ev_pf[2], st));
    CUDA_CHECK(cudaEventRecord(ev_pf[3], st));
    CUDA_CHECK(cudaEventRecord(ev_pf[4], st));
    return ~0ull;
  }
  p.sl_active = false;
  p.sl_snaps.clear();
  p.e_pos0[set] = -1;  // used
  if (!ced && !feat_dir().empty()) feat_write(p, ch, a, M, rank, hist.data() + a, st);  // drafter2: feature dump
  if (ced) {
    ced_project(a, M);
    ced_keep(a, M);
    if (sp) {  // the replay; of the snapshots only one at its end covers the decoder layers
      std::vector<std::pair<int, uint8_t*>> at_end;
      for (const auto& sn : snaps)
        if (sn.first == a + M) at_end.push_back(sn);
      last39 = ced_replay(a + M, at_end);
    }
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[2], st));
  const int Mh = ced ? kReplay : M;  // the rows of the pass the head reads
  uint64_t n = ~0ull;
  if (sp) {  // the last row through the head and the sampling, as a step of one row
    NVTX_RANGE("head");
    // the last row's collapsed stream, from the rank that owns it
    const int owner = (Mh - 1) / p.rq, loc = (Mh - 1) % p.rq;
    const bf16* send_row = (rank == owner) ? (p.yraw + (size_t)loc * kDim)
                                           : (last39 ? p.sub : p.yraw + (size_t)std::max(p.n - 1, 0) * kDim);
    comm::allgather(ch, send_row, p.gath, (size_t)kDim * 2, st);
    const bf16* last = reinterpret_cast<const bf16*>(p.gath) + (size_t)owner * kDim;
    n = n_steps;
    if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
    const int32_t t = hist[a + M - 1] < 0 ? 129264 : hist[a + M - 1];  // vision: -1 marks an image position
    next_in(n, 1, a + M - 1, &t, *sp);
    ops::step_in(in_h, in_ctr, fb, in_d, st);
    if (head_coded) dsk::gemv_bf16x_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    else dsk::gemv_bf16_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    run_sample_eager(kDecodeRows);
    n_steps = n + 1;
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[3], st));
  if (spec) spec_prefill_accept(a, M, handle, snap_pos, ced, sp);  // into the draft module's windows
  if (slot >= 0) CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[4], st));
  return n;
}

void Model::Impl::prefill_pack(const Model::PackSeg* segs, int nseg, int lbeg, int lend, uint64_t* outs,
                               int* out_rows) {
  static_assert(Model::kMaxPackSegs <= ops::kInSlots && Model::kMaxPackSegs <= ops::kOutSlots,
                "kMaxPackSegs must fit in step ring");
  if (nseg < 2 || nseg > Model::kMaxPackSegs) die("model: prefill_pack bad nseg=%d", nseg);
  if (outs)
    for (int i = 0; i < nseg; ++i) outs[i] = ~0ull;
  if (!bound) die("model: prefill_pack before bind");
  const int max_nseg = model::pf_pack4() ? Model::kMaxPackSegs : 2;
  if (nseg > max_nseg) die("model: prefill_pack nseg=%d exceeds max=%d", nseg, max_nseg);
  dsk::l2pf_tune_poll();
  prefill_alloc();
  Prefill& p = *pf;
  const int max_seg = model::pf_pair127() ? 127 : 63;
  int slots[Model::kMaxPackSegs], lens[Model::kMaxPackSegs], handles[Model::kMaxPackSegs];
  int units[Model::kMaxPackSegs], offs[Model::kMaxPackSegs];
  const Sampling* sps[Model::kMaxPackSegs];
  int M = 0;
  for (int i = 0; i < nseg; ++i) {
    slots[i] = segs[i].slot;
    lens[i] = segs[i].rows;
    handles[i] = segs[i].handle;
    sps[i] = segs[i].sp;
    if (slots[i] < 0 || slots[i] >= nslots) die("model: prefill_pack bad slot %d", slots[i]);
    if (lens[i] < 9 || lens[i] > max_seg || lens[i] > slot_ctx_[slots[i]])
      die("model: prefill_pack bad length %d for seg %d", lens[i], i);
    if ((lens[i] >= 64) != (lens[0] >= 64))
      die("model: prefill_pack mixed TOA buckets (%d vs %d)", lens[0], lens[i]);
    units[i] = unit_of[slots[i]];
    for (int j = 0; j < i; ++j) {
      if (slots[i] == slots[j]) die("model: prefill_pack duplicate slot %d", slots[i]);
      if (handles[i] >= 0 && handles[j] >= 0 && handles[i] == handles[j])
        die("model: prefill_pack duplicate handle %d", handles[i]);
      if (units[i] == units[j]) die("model: prefill_pack shared unit %d", units[i]);
    }
    if ((int)hist_of(units[i]).size() < lens[i]) die("model: prefill_pack history too short for seg %d", i);
    offs[i] = M;
    M += lens[i];
  }
  if (M > p.cap) die("model: prefill_pack total M=%d > cap=%d", M, p.cap);
  const bool sliced = (lbeg != 0 || lend != 0);
  const int l0 = sliced ? lbeg : 0;
  const int l1 = sliced ? lend : kLayers;
  if (l0 < 0 || l0 >= l1 || l1 > kLayers) die("model: prefill_pack bad slice [%d, %d)", l0, l1);
  const bool first_slice = (l0 == 0);
  const bool last_slice = (l1 == kLayers);
  if (nseg > 2 && (!first_slice || !last_slice)) die("model: prefill_pack nseg=%d must be unsliced", nseg);
  if (!last_slice)
    for (int i = 0; i < nseg; ++i)
      if (sps[i]) die("model: prefill_pack intermediate slice cannot sample");
  drain();
  for (int i = 0; i < nseg; ++i) kv_ensure(slots[i], lens[i]);
  dsk::prefill_tune_poll();
  int set = -1;
  if (first_slice) {
    if (p.sl_active) die("model: prefill_pack start while slice active");
    set = 1 - p.e_last;
    prefill_engram_pack(units, lens, nseg, set);
    p.e_last = set;
    p.rq = q_rows(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
    if (!last_slice) {
      p.sl_active = true;
      p.sl_pair = true;
      p.sl_ced = false;
      p.sl_replay = false;
      p.sl_slot = slots[0], p.sl_slot2 = slots[1];
      p.sl_handle = handles[0], p.sl_handle2 = handles[1];
      p.sl_a = 0, p.sl_M = M, p.sl_M1 = lens[0], p.sl_M2 = lens[1];
      p.sl_next_L = l1;
      p.sl_set = set;
    }
    for (int i = 0; i < nseg; ++i)
      std::memcpy(p.tok_h + offs[i], hist_of(units[i]).data(), (size_t)lens[i] * 4);
    p.a_cur = 0;
    CUDA_CHECK(cudaMemcpyAsync(p.tok, p.tok_h, (size_t)M * 4, cudaMemcpyHostToDevice, st));
    for (int i = 0; i < nseg; ++i) ops::iota(p.pos + offs[i], 0, lens[i], st);
    if (p.n > 0) ops::embed(embed, p.tok + p.r0, p.n, p.x, p.pm, st);
    p.ced_end = -1;
  } else {
    if (!p.sl_active || !p.sl_pair || p.sl_slot != slots[0] || p.sl_slot2 != slots[1] || p.sl_handle != handles[0] ||
        p.sl_handle2 != handles[1] || p.sl_M1 != lens[0] || p.sl_M2 != lens[1] || p.sl_next_L != l0)
      die("model: prefill_pack resume mismatch");
    set = p.sl_set;
    p.rq = q_rows(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
    p.a_cur = 0;
    p.sl_next_L = l1;
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[0], st));
  bool last39 = false;
  for (int L = l0; L < l1; ++L) {
    bool fresh = (L == 0);
    if (engram_layer(L) && store) {
      engram_apply_p(L, M, set);
      fresh = true;
    }
    if (fresh && p.n > 0)
      boundary_p(p.n, nullptr, p.x, nullptr, nullptr, p.pm, nullptr, L, 0, p.a_pre, p.a_post, p.a_comb);
    if (spec) spec_prefill_hidden_pack(L, lens, nseg);
    attention_p_pack(L, slots, lens, nseg);
    if (L == kLayers - 1) {
      int tr[Model::kMaxPackSegs], tn = 0;
      for (int i = 0; i < nseg; ++i)
        if (sps[i]) tr[tn++] = offs[i] + lens[i] - 1;
      last39 = ffn_p(L, M, offs, nseg, true, tn ? tr : nullptr, tn);
    } else {
      ffn_p(L, M, offs, nseg);
    }
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[1], st));
  if (!last_slice) {
    if (p.e_ag_prepped >= 0) die("model: prefill_pack yielded with pending engram allgather");
    CUDA_CHECK(cudaEventRecord(p.ev_cs, p.cs));
    CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_cs, 0));
    for (int i = 2; i <= 4; ++i) CUDA_CHECK(cudaEventRecord(ev_pf[i], st));
    return;
  }
  p.sl_active = false;
  p.sl_pair = false;
  p.e_pos0[set] = -1;
  CUDA_CHECK(cudaEventRecord(ev_pf[2], st));
  if (out_rows)
    for (int seg = 0; seg < nseg; ++seg) out_rows[seg] = 0;
  int active_segs[Model::kMaxPackSegs], m_head = 0;
  for (int seg = 0; seg < nseg; ++seg)
    if (sps[seg]) active_segs[m_head++] = seg;
  if (model::pf_pack_head() && m_head >= 2 && p.Q >= m_head) {
    if (outs && !out_rows) die("model: prefill_pack batched head requires out_rows when outs is non-null");
    comm::AgSeg ag[Model::kMaxPackSegs];
    int owners[Model::kMaxPackSegs];
    for (int j = 0; j < m_head; ++j) {
      const int seg = active_segs[j];
      const int g_last = offs[seg] + lens[seg] - 1;
      const int owner = g_last / p.rq, loc = g_last % p.rq;
      owners[j] = owner;
      const bf16* send_row = (rank == owner) ? (p.yraw + (size_t)loc * kDim) : (last39 ? p.sub : p.yraw);
      ag[j] = {send_row, reinterpret_cast<bf16*>(p.gath) + (size_t)j * kRanks * kDim, (size_t)kDim * 2};
    }
    comm::allgather_multi(ch, ag, m_head, st);
    for (int j = 0; j < m_head; ++j) {
      const bf16* src = reinterpret_cast<const bf16*>(p.gath) + ((size_t)j * kRanks + owners[j]) * kDim;
      CUDA_CHECK(cudaMemcpyAsync(p.y + (size_t)j * kDim, src, (size_t)kDim * 2, cudaMemcpyDeviceToDevice, st));
    }
    const uint64_t n = n_steps;
    if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
    int hpos[Model::kMaxPackSegs], hunits[Model::kMaxPackSegs], hslots[Model::kMaxPackSegs];
    int32_t htoks[Model::kMaxPackSegs];
    const Sampling* hsps[Model::kMaxPackSegs];
    for (int r = 0; r < m_head; ++r) {
      const int seg = active_segs[r];
      const auto& hh = hist_of(units[seg]);
      htoks[r] = hh[lens[seg] - 1] < 0 ? 129264 : hh[lens[seg] - 1];
      hpos[r] = lens[seg] - 1;
      hunits[r] = units[seg];
      hslots[r] = slots[seg];
      hsps[r] = sps[seg];
    }
    next_in_pack(n, m_head, hpos, htoks, hunits, hslots, hsps);
    ops::step_in(in_h, in_ctr, fb, in_d, st);
    if (head_coded) dsk::gemv_bf16x_norm(p.y, norm_w, kNormEps, m_head, head, kVocabPart, kDim, logits, nullptr, chead, st);
    else dsk::gemv_bf16_norm(p.y, norm_w, kNormEps, m_head, head, kVocabPart, kDim, logits, nullptr, chead, st);
    run_sample_eager(kDecodeRows);
    n_steps = n + 1;
    for (int j = 0; j < m_head; ++j) {
      const int seg = active_segs[j];
      if (outs) outs[seg] = n;
      if (out_rows) out_rows[seg] = j;
    }
  } else {
    for (int seg = 0; seg < nseg; ++seg) {
      if (!sps[seg]) continue;
      const int g_last = offs[seg] + lens[seg] - 1;
      const int owner = g_last / p.rq, loc = g_last % p.rq;
      const bf16* send_row = (rank == owner) ? (p.yraw + (size_t)loc * kDim) : (last39 ? p.sub : p.yraw);
      comm::allgather(ch, send_row, p.gath, (size_t)kDim * 2, st);
      const bf16* last = reinterpret_cast<const bf16*>(p.gath) + (size_t)owner * kDim;
      const uint64_t n = n_steps;
      if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
      const auto& hh = hist_of(units[seg]);
      const int32_t t = hh[lens[seg] - 1] < 0 ? 129264 : hh[lens[seg] - 1];
      next_in(n, 1, lens[seg] - 1, &t, *sps[seg]);
      ops::step_in(in_h, in_ctr, fb, in_d, st);
      if (head_coded) dsk::gemv_bf16x_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
      else dsk::gemv_bf16_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
      run_sample_eager(kDecodeRows);
      n_steps = n + 1;
      if (outs) outs[seg] = n;
      if (out_rows) out_rows[seg] = 0;
    }
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[3], st));
  if (spec) spec_prefill_accept_pack(units, lens, nseg);
  CUDA_CHECK(cudaEventRecord(ev_pf[4], st));
}

void Model::Impl::prefill_pair(int s0, int M0, int h0, const Sampling* sp0, int s1, int M1, int h1,
                               const Sampling* sp1, int lbeg, int lend, uint64_t* out0, uint64_t* out1,
                               int* out_row0, int* out_row1) {
  const Model::PackSeg segs[2] = {{s0, M0, h0, sp0}, {s1, M1, h1, sp1}};
  uint64_t outs[2] = {~0ull, ~0ull};
  int rows[2] = {0, 0};
  prefill_pack(segs, 2, lbeg, lend, outs, (out_row0 || out_row1) ? rows : nullptr);
  if (out0) *out0 = outs[0];
  if (out1) *out1 = outs[1];
  if (out_row0) *out_row0 = rows[0];
  if (out_row1) *out_row1 = rows[1];
}

uint64_t Model::Impl::prefill_ced_replay(int P, const Sampling& sp, int handle, const std::vector<int>& snap_pos,
                                         int lbeg, int lend) {
  NVTX_RANGE("ced_replay_only P=%d L=[%d,%d)", P, lbeg, lend);
  if (!bound) die("model: prefill_ced_replay before bind");
  dsk::l2pf_tune_poll();
  prefill_alloc();
  Prefill& p = *pf;
  if (P < kReplay || P > slot_ctx_[cur_slot]) die("model: bad ced_replay P=%d in slot %d", P, cur_slot);
  if ((int)hist.size() < P) die("model: ced_replay P=%d with %zu tokens", P, hist.size());
  if (opt.first_layer != 0 || opt.n_layers != kLayers) die("model: ced_replay runs the whole model");
  if (p.ced_end != P) die("model: ced_replay P=%d without matching ced_end=%d", P, p.ced_end);
  const bool sliced = (lbeg != 0 || lend != 0);
  const int l0 = sliced ? lbeg : 20;
  const int l1 = sliced ? lend : kLayers;
  if (l0 < 20 || l0 >= l1 || l1 > kLayers) die("model: bad ced_replay slice [%d, %d)", l0, l1);
  const bool first_slice = (l0 == 20);
  const bool last_slice = (l1 == kLayers);
  drain();
  std::vector<std::pair<int, uint8_t*>> at_end;
  const int s = P - kReplay, M = kReplay;
  if (first_slice) {
    if (p.sl_active) die("model: ced_replay start P=%d while slice active (slot=%d next_L=%d)", P, p.sl_slot, p.sl_next_L);
    for (int sn : snap_pos) {
      if (sn != P) die("model: ced_replay snapshot at %d != %d", sn, P);
      // Look up existing snapshot allocated during the encoder phase (never allocate a half-filled one).
      if (uint8_t* b = state_snap_find(handle, sn)) at_end.emplace_back(sn, b);
    }
    if (!last_slice) {
      p.sl_active = true;
      p.sl_ced = true;
      p.sl_replay = true;
      p.sl_slot = cur_slot;
      p.sl_handle = handle;
      p.sl_a = P;
      p.sl_M = kReplay;
      p.sl_next_L = l1;
      p.sl_set = -1;
      p.sl_snaps = at_end;
    }
  } else {
    if (!p.sl_active || !p.sl_replay || p.sl_slot != cur_slot || p.sl_handle != handle || p.sl_a != P ||
        p.sl_next_L != l0) {
      die("model: ced_replay resume mismatch active=%d rep=%d slot=%d/%d h=%d/%d P=%d/%d L=%d/%d",
          (int)p.sl_active, (int)p.sl_replay, p.sl_slot, cur_slot, p.sl_handle, handle, p.sl_a, P, p.sl_next_L, l0);
    }
    at_end = p.sl_snaps;
    p.rq = q_rows(M), p.r0 = rank * p.rq, p.n = std::max(0, std::min(p.rq, M - p.r0));
    p.a_cur = s;
    p.sl_next_L = l1;
  }
  const int slot = last_slice ? (int)(n_steps % ops::kOutSlots) : -1;
  if (slot >= 0) CUDA_CHECK(cudaEventRecord(ev_beg[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[0], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[1], st));
  if (first_slice) {
#ifdef DSGB10_NVTX
    g_dump_a = s;
#endif
    ced_gather_replay(s, P);
  }
  bool last39 = false;
  for (int L = l0; L < l1; ++L) {
    NVTX_RANGE("rep L%02d", L);
    if (spec) spec_prefill_hidden(L, s, M, {});  // DSpark: main_hidden of the replay's rows
    attention_p(L, s, M, at_end, s);
    if (L == kLayers - 1) {
      const int tr = M - 1;
      last39 = ffn_p(L, M, nullptr, 0, false, &tr, 1);
    } else {
      ffn_p(L, M, nullptr, 0, L + 1 < l1);
    }
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[2], st));
  if (!last_slice) {
    CUDA_CHECK(cudaEventRecord(p.ev_cs, p.cs));
    CUDA_CHECK(cudaStreamWaitEvent(st, p.ev_cs, 0));
    CUDA_CHECK(cudaEventRecord(ev_pf[3], st));
    CUDA_CHECK(cudaEventRecord(ev_pf[4], st));
    return ~0ull;
  }
  p.sl_active = false;
  p.sl_snaps.clear();
  const int Mh = kReplay;
  uint64_t n = n_steps;
  if (n >= (uint64_t)ops::kInSlots) wait_done(n - ops::kInSlots);
  {
    NVTX_RANGE("head");
    const int owner = (Mh - 1) / p.rq, loc = (Mh - 1) % p.rq;
    const bf16* send_row = (rank == owner) ? (p.yraw + (size_t)loc * kDim)
                                           : (last39 ? p.sub : p.yraw + (size_t)std::max(p.n - 1, 0) * kDim);
    comm::allgather(ch, send_row, p.gath, (size_t)kDim * 2, st);
    const bf16* last = reinterpret_cast<const bf16*>(p.gath) + (size_t)owner * kDim;
    const int32_t t = hist[P - 1] < 0 ? 129264 : hist[P - 1];
    next_in(n, 1, P - 1, &t, sp);
    ops::step_in(in_h, in_ctr, fb, in_d, st);
    if (head_coded) dsk::gemv_bf16x_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    else dsk::gemv_bf16_norm(last, norm_w, kNormEps, 1, head, kVocabPart, kDim, logits, nullptr, chead, st);
    run_sample_eager(kDecodeRows);
    n_steps = n + 1;
  }
  CUDA_CHECK(cudaEventRecord(ev_pf[3], st));
  if (spec) spec_prefill_accept(P - kReplay, kReplay, handle, snap_pos, true, true);
  if (slot >= 0) CUDA_CHECK(cudaEventRecord(ev_end[slot], st));
  CUDA_CHECK(cudaEventRecord(ev_pf[4], st));
  return n;
}

// ---- Model -----------------------------------------------------------------------------------------

void Model::set_tokens(int pos0, int n, const int32_t* tokens) {
  auto& h = d_->hist;
  if (pos0 < 0 || n < 0) die("model: set_tokens(%d, %d)", pos0, n);
  h.resize(pos0 + n);
  std::copy(tokens, tokens + n, h.begin() + pos0);
}

size_t Model::prefill_init(comm::Ring& ring) {
  d_->prefill_alloc(&ring);
  size_t free = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free, &total));
  return free;
}

int Model::prefill_paired_rows() const {
  return (d_->pf && d_->pf->paired) ? 2 * d_->pf->cap : d_->opt.prefill_rows;
}

void Model::prefill_lookup(int a, int M) {
  d_->prefill_alloc();
  Prefill& p = *d_->pf;
  // Paired mode uses both Engram sets (C0 and C1) for the chunk currently in flight on GPU;
  // pre-populating the next chunk here would overwrite set0 before L01/L14 finish reading it.
  if (p.paired) return;
  // not the set of the chunk in flight; the other one's chunk has finished (prefill() drains first)
  d_->prefill_engram(a, std::min(M, p.cap), 1 - p.e_last);
}

void Model::prefill_fresh() {
  if (!d_->pf) return;
  Prefill& p = *d_->pf;
  // a set whose lookups still run is waited for before its buffers are used again (prefill_engram)
  p.e_pos0[0] = p.e_pos0[1] = -1;
  p.ced_end = -1;
}

uint64_t Model::prefill(int a, int M, const Sampling* sp, int handle, const std::vector<int>& snaps, bool ced,
                        int lbeg, int lend) {
  return d_->prefill(a, M, sp, handle, snaps, ced, lbeg, lend);
}

void Model::prefill_pair(int slot0, int M0, int handle0, const Sampling* sp0, int slot1, int M1, int handle1,
                         const Sampling* sp1, int lbeg, int lend, uint64_t* out0, uint64_t* out1,
                         int* out_row0, int* out_row1) {
  d_->prefill_pair(slot0, M0, handle0, sp0, slot1, M1, handle1, sp1, lbeg, lend, out0, out1, out_row0, out_row1);
}

void Model::prefill_pack(const PackSeg* segs, int nseg, int lbeg, int lend, uint64_t* outs, int* out_rows) {
  d_->prefill_pack(segs, nseg, lbeg, lend, outs, out_rows);
}

uint64_t Model::prefill_ced_replay(int P, const Sampling& sp, int handle, const std::vector<int>& snaps,
                                   int lbeg, int lend) {
  return d_->prefill_ced_replay(P, sp, handle, snaps, lbeg, lend);
}

}  // namespace model
