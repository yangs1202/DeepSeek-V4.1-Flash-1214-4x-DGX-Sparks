#pragma once
// Resolved v18 runtime optimization flags (single source of truth across kernels, dspark, model, server).
// Rank-generic prefill/TTFT/DMR/decode paths apply on both TP=4 and TP=8; TP=8-only paths
// (cost tables, m16, unfuse_2k, moe9_m1, dmr_ef5) are gated by kRanks == 8. All paths are 100% strictly lossless.
// DSGB10_V18=0 disables every v18 path while preserving all P0 exact sampling and safety guarantees.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "model/config.h"
#include "model/v17_flags.h"

namespace model {

inline bool v18_on() {
  static const bool on = [] {
    const char* v = std::getenv("DSGB10_V18");
    return !v || !*v || std::atoi(v) != 0;
  }();
  return on;
}

inline bool v18_knob(const char* name, bool def_when_v18) {
  if (!v18_on()) return false;
  const char* v = std::getenv(name);
  if (!v || !*v) return def_when_v18;
  return std::atoi(v) != 0;
}

inline bool tp8_v18_on() {
  static const bool on = [] {
    if constexpr (kRanks != 8) return false;
    return v18_on();
  }();
  return on;
}

inline bool tp8_v18_knob(const char* name, bool def_when_v18) {
  if constexpr (kRanks != 8) return false;
  if (!tp8_v18_on()) return false;
  const char* v = std::getenv(name);
  if (!v || !*v) return def_when_v18;
  return std::atoi(v) != 0;
}

// Shared parsers used identically by kernels/moe.cu dispatch, server/main.cpp, and v18_flags.h.
inline bool tp8_down_rg32_on() {
  static const bool on = [] {
    const char* v = std::getenv("DSGB10_DOWN_RG32");
    return !v || std::atoi(v) != 0;
  }();
  return on;
}

inline int tp8_down_geom_wide() {
  static const int wide = [] {
    int w = 1, r16 = 1, sm = 1;
    if (const char* v = std::getenv("DSGB10_DOWN_GEOM")) {
      if (*v) std::sscanf(v, "%d,%d,%d", &w, &r16, &sm);
    }
    return w;
  }();
  return wide;
}

inline bool tp8_wide_exact_moe_rows() {
  static const bool on = [] {
    const char* wx = std::getenv("DSGB10_WIDE_EXACT");
    const int wxi = wx ? std::atoi(wx) : 0;
    const char* be = std::getenv("DSGB10_BATCH_EXACT");
    const bool batch_ex = !be || std::atoi(be) != 0;
    const char* es = std::getenv("DSGB10_EXACT_SOLO");
    const int esi = (es ? std::atoi(es) : 0) & ((1 << 8) - 1);  // ops::kNumWideBuckets == 8
    const int eff_wx = (!batch_ex && esi != 0) ? 0 : wxi;
    return (eff_wx & 72) == 72;  // bits 8 (MoE) + 64 (row-group moe_rows)
  }();
  return on;
}

// Runtime GPU capability bits published by dsk::moe_init() (header-only so host-only unit tests link cleanly).
//   bit 0: Target 6-slot register-shared compact64 qualified (smem + occupancy >= 1)
//   bit 1: DraftTop3 4-slot stored-shared compact64 qualified
//   bit 2: DraftTop3 3-slot register-shared compact64 qualified
//   bit 3: moe_init() has run on a CUDA device
inline std::atomic<uint32_t>& tp8_v18_cap_bits() {
  static std::atomic<uint32_t> bits{0u};
  return bits;
}

inline void tp8_v18_publish_moe_caps(bool target64_ok, bool draft64_4slot_ok, bool draft64_3slot_ok) {
  uint32_t b = (1u << 3);
  if (target64_ok) b |= (1u << 0);
  if (draft64_4slot_ok) b |= (1u << 1);
  if (draft64_3slot_ok) b |= (1u << 2);
  tp8_v18_cap_bits().store(b, std::memory_order_release);
}

// Bet 1A: Non-TOA & paired local WO_B + ordered BF16 reduce-scatter (M <= 128; 129..256 via WOB256).
inline bool tp8_pf_local_wob() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_PF_LOCAL_WOB", true);
  return on;
}

inline bool tp8_pf_local_wob256() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_PF_LOCAL_WOB256", false);
  return on;
}

inline bool pf_local_wob() {
  if constexpr (kRanks == 8) return tp8_pf_local_wob();
  static const bool on = v18_knob("DSGB10_PF_LOCAL_WOB", true);
  return on;
}

inline bool pf_local_wob256() {
  if constexpr (kRanks == 8) return tp8_pf_local_wob256();
  static const bool on = v18_knob("DSGB10_PF_LOCAL_WOB256", false);
  return on;
}

// Bet 1B: Exact TOA BF16 output transpose (p.o -> p.q) + local WO_A/WO_B + BF16 RS (M == 64 || M == 128).
inline bool tp8_pf_toa_xpose() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_PF_TOA_XPOSE", true);
  return on;
}

inline bool pf_toa_xpose() {
  if constexpr (kRanks == 8) return tp8_pf_toa_xpose();
  static const bool on = v18_knob("DSGB10_PF_TOA_XPOSE", true);
  return on;
}

// Bet 1C: Terminal layer-39 FFN selected-row compaction (1-2 rows, M <= 256) and zero-row elimination (sp == nullptr).
inline bool tp8_pf_last39() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_PF_LAST39", true);
  return on;
}

inline bool tp8_pf_skip39() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_PF_SKIP39", true);
  return on;
}

inline bool pf_last39() {
  if constexpr (kRanks == 8) return tp8_pf_last39();
  static const bool on = v18_knob("DSGB10_PF_LAST39", true);
  return on;
}

inline bool pf_skip39() {
  if constexpr (kRanks == 8) return tp8_pf_skip39();
  static const bool on = v18_knob("DSGB10_PF_SKIP39", true);
  return on;
}

// Bet 2: Single-wave compact64 MoE W2 (Target 6-slot register-shared + DraftTop3 4-slot / 3-slot).
inline bool tp8_down_rg64_req() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_DOWN_RG64", true);
  return on;
}

inline bool tp8_draft_rg64_req() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_DRAFT_RG64", true);
  return on;
}

inline bool tp8_draft_rg64_reg_req() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_DRAFT_RG64_REG", true);
  return on;
}

// Rank-generic compact64 W2 switches (TP=8 uses DSGB10_TP8_*; TP=4 uses DSGB10_TP4_*).
inline bool down_rg64_req() {
  if constexpr (kRanks == 8) return tp8_down_rg64_req();
  static const bool on = v18_knob("DSGB10_TP4_DOWN_RG64", true);
  return on;
}

inline bool draft_rg64_req() {
  if constexpr (kRanks == 8) return tp8_draft_rg64_req();
  static const bool on = v18_knob("DSGB10_TP4_DRAFT_RG64", true);
  return on;
}

inline bool draft_rg64_reg_req() {
  if constexpr (kRanks == 8) return tp8_draft_rg64_reg_req();
  static const bool on = v18_knob("DSGB10_TP4_DRAFT_RG64_REG", true);
  return on;
}

// TP=4 small-expert prefill MoE (16-row tiles + low-smem m16 up/down kernels for M<=512, 0-bit exact).
inline bool tp4_pf_m16() {
  if constexpr (kRanks != 4) return false;
  static const bool on = v18_knob("DSGB10_TP4_PF_M16", true);
  return on;
}

// Ragged AB_FFN (pad communication layout to kRanks*Q for M>=4096 when kRanks*Q-M < Q/2, semantic M unchanged).
inline bool pf_ab_ragged() {
  static const bool on = v18_knob("DSGB10_PF_AB_RAGGED", true);
  return on;
}

// Effective (GPU-qualified) Bet 2 capabilities matching kernels/moe.cu dispatch predicates exactly.
// Never frozen before moe_init() publishes caps.
inline bool down_rg64_eff() {
  if (!down_rg64_req() || !tp8_down_rg32_on() || tp8_down_geom_wide() != 1) return false;
  return (tp8_v18_cap_bits().load(std::memory_order_acquire) & (1u << 0)) != 0u;
}

inline bool draft_rg64_reg_eff() {
  if (!draft_rg64_req() || !draft_rg64_reg_req() || !tp8_down_rg32_on()) return false;
  return (tp8_v18_cap_bits().load(std::memory_order_acquire) & (1u << 2)) != 0u;
}

inline bool draft_rg64_eff() {
  if (!draft_rg64_req() || !tp8_down_rg32_on()) return false;
  const uint32_t caps = tp8_v18_cap_bits().load(std::memory_order_acquire);
  if (draft_rg64_reg_req()) return (caps & (1u << 2)) != 0u || (caps & (1u << 1)) != 0u;
  return (caps & (1u << 1)) != 0u;
}

inline bool tp8_down_rg64_eff() { return kRanks == 8 && down_rg64_eff(); }
inline bool tp8_draft_rg64_reg_eff() { return kRanks == 8 && draft_rg64_reg_eff(); }
inline bool tp8_draft_rg64_eff() { return kRanks == 8 && draft_rg64_eff(); }

// Bet 2C: Post-measurement Rb=64 cost table refit (resolved dynamically from effective compact64 capability
// AND normal wide-body moe_rows dispatch, so non-compact wide bodies retain v17 pricing).
inline bool tp8_cost_v18_req() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_COST_V18", true);
  return on;
}

inline bool tp8_cost_v18() {
  if constexpr (kRanks != 8) return false;
  if (!tp8_cost_v18_req() || !tp8_cost_v17()) return false;
  if (!tp8_wide_exact_moe_rows()) return false;
  return tp8_down_rg64_eff();
}

// Bet 3: Direct-MR accumulator lifetime & cache hints (DMR B==1).
inline bool tp8_dmr_discard() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_DMR_DISCARD", true);
  return on;
}

inline bool pf_dmr_discard() {
  if constexpr (kRanks == 8) return tp8_dmr_discard();
  static const bool on = v18_knob("DSGB10_PF_DMR_DISCARD", true);
  return on;
}

inline bool tp8_dmr_ef5() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_DMR_EF5", false);
  return on;
}

// The regular batch graph can also run a 64-row body. Tune only the exact solo copy body.
inline bool exact64_mt2_enabled() {
  static const bool on = [] {
    if (kRanks != 4 || !v18_on()) return false;
    const char* v = std::getenv("DSGB10_EXACT64_MT2");
    return v && v[0] == '1' && v[1] == '\0';
  }();
  return on;
}

inline bool exact64_mt2(bool exact_solo_body, int rows) {
  return exact_solo_body && rows == 64 && exact64_mt2_enabled();
}

// TP=8 small-expert prefill MoE (16-row tiles + low-smem m16 up/down kernels for M<=128, 0-bit exact).
inline bool tp8_pf_m16() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_PF_M16", true);
  return on;
}

// TP=8 v19 live-calibrated S=1..2 step-cost refit (refits S=1 R=2..8 and S=2 R=2..10 to measured live times).
// Respects DSGB10_TP8_COST_V17=0 and DSGB10_TP8_COST_V18=0 rollbacks.
inline bool tp8_cost_v19() {
  static const bool on = [] {
    if (!tp8_cost_v17()) return false;
    const char* v18c = std::getenv("DSGB10_TP8_COST_V18");
    if (v18c && *v18c && std::atoi(v18c) == 0) return false;
    return tp8_v18_knob("DSGB10_TP8_COST_V19", true);
  }();
  return on;
}

// v20: ungate AB_FFN + grouped_pq down to M>=2048 (active above moe_prefill_fuses cutoff, Qh>=128, n>=256).
inline bool tp8_pf_ab_2k() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_PF_AB_2K", true);
  return on;
}

inline bool pf_ab_2k() {
  if constexpr (kRanks == 8) return tp8_pf_ab_2k();
  static const bool on = v18_knob("DSGB10_PF_AB_2K", true);
  return on;
}

// TP=8 v20: Phase 1C causal forced-R calibrated S=1..4 step-cost table (respects V17/V18/V19 rollbacks).
inline bool tp8_cost_v20() {
  static const bool on = [] {
    if (!tp8_cost_v19()) return false;
    return tp8_v18_knob("DSGB10_TP8_COST_V20", true);
  }();
  return on;
}

// v20: DERISKED v2 refitted kGumbelMlpP95Tp8 (T>=0.8, top_p<1, f[8]=p_1; rank-generic model acceptance distribution).
inline bool tp8_gumbel_v20() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_GUMBEL_V20", true);
  return on;
}

inline bool gumbel_v20() {
  if constexpr (kRanks == 8) return tp8_gumbel_v20();
  static const bool on = v18_knob("DSGB10_GUMBEL_V20", true);
  return on;
}

// v21 Bet B: burst drain + cold/active packed short prefill up to M_i <= 127 (M0+M1 <= 254, local_wob_rs_p <= 256).
inline bool tp8_pf_pair127() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_PF_PAIR127", true);
  return on;
}

inline bool pf_pair127() {
  if constexpr (kRanks == 8) return tp8_pf_pair127();
  static const bool on = v18_knob("DSGB10_PF_PAIR127", true);
  return on;
}

// TP=8 v21 Bet C: align moe_prefill_fuses(M) TP=8 cutoff from M<=3640 down to M<2048 so DMR + AB_2K + UP96/LDSM_A activate.
inline bool tp8_pf_unfuse_2k() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_PF_UNFUSE_2K", true);
  return on;
}

// TP=8 v21 Bet A3: enable up_jobs=9 (skipping zero-padded cols 288..319) at M=1 as well as M>=2.
inline bool tp8_moe9_m1() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_MOE9_M1", true);
  return on;
}

// v22 Bet 1A: exact TOA alltoall_rows (1x local wqb + alltoall + sparse_attn_p64 + alltoall + 1x woa/wob)
// for M in [64, 512] across both solo attention_p and packed attention_p_pack (0-bit exact, kRanks-x less L<20 weight DRAM).
inline bool tp8_pf_toa_a2a() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_PF_TOA_A2A", true);
  return on;
}

inline bool pf_toa_a2a() {
  if constexpr (kRanks == 8) return tp8_pf_toa_a2a();
  static const bool on = v18_knob("DSGB10_PF_TOA_A2A", true);
  return on;
}

// v22 Bet 1C: 4-way cold idle prefill pack (N <= 4, M_i <= 127, same TOA bucket, sum M_i <= 508, pre-drain emit).
inline bool tp8_pf_pack4() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_PF_PACK4", true);
  return on;
}

inline bool pf_pack4() {
  if constexpr (kRanks == 8) return tp8_pf_pack4();
  static const bool on = v18_knob("DSGB10_PF_PACK4", true);
  return on;
}

// v22 Bet 4: exact unfused rmsnorm (fused thread-count reduction order) + gemv for wqb & gate at R = 5..8.
inline bool tp8_unfused_r5() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_UNFUSED_R5", true);
  return on;
}

inline bool unfused_r5() {
  if constexpr (kRanks == 8) return tp8_unfused_r5();
  static const bool on = v18_knob("DSGB10_UNFUSED_R5", true);
  return on;
}

// TP=8 v23 Bet 1: post-v22 causal forced-R calibrated S=1..4 step-cost table (accounts for UNFUSED_R5 R=5..8 drop
// and R=8->9 cliff; respects V17/V18/V19/V20/UNFUSED_R5 rollbacks).
inline bool tp8_cost_v23() {
  static const bool on = [] {
    if (!tp8_cost_v20() || !tp8_unfused_r5()) return false;
    return tp8_v18_knob("DSGB10_TP8_COST_V23", true);
  }();
  return on;
}

// v23 Bet 3A: phase-batched spec_prefill_accept / spec_prefill_accept_pack (exact 8-row GEMV kernels,
// collapses 32..88 RDMA all_gathers -> 2 per chunk while keeping DSpark KV 0-bit identical).
inline bool tp8_pf_accept_batch() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_PF_ACCEPT_BATCH", true);
  return on;
}

inline bool pf_accept_batch() {
  if constexpr (kRanks == 8) return tp8_pf_accept_batch();
  static const bool on = v18_knob("DSGB10_PF_ACCEPT_BATCH", true);
  return on;
}

// v23 Bet 3B: batched prefill_pack terminal head (1 allgather_multi + 1 m_head-row gemv_bf16x_norm +
// 1 m_head-row sample instead of nseg serial 105 MB head reads; 0-bit identical).
inline bool tp8_pf_pack_head() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_PF_PACK_HEAD", true);
  return on;
}

inline bool pf_pack_head() {
  if constexpr (kRanks == 8) return tp8_pf_pack_head();
  static const bool on = v18_knob("DSGB10_PF_PACK_HEAD", true);
  return on;
}

// v24 Bet 1: small-M prefill cleanup (2-aligned q_rows_small for M<64 with contiguous spec_prefill_accept
// group coalescing, merged FFN ag_y+ag_r for M<64, and fused reduce_scatter_rows_f32_bf16 for M<=256;
// 100% 0-bit identical).
inline bool tp8_pf_small_opt() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_PF_SMALL_OPT", true);
  return on;
}

inline bool pf_small_opt() {
  if constexpr (kRanks == 8) return tp8_pf_small_opt();
  static const bool on = v18_knob("DSGB10_PF_SMALL_OPT", true);
  return on;
}

// Reserve switches (default off unless calibrated / promoted).
inline bool tp8_pair_cost_v18() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_PAIR_COST", false);
  return on;
}

inline bool tp8_ar_wide_v18() {
  static const bool on = tp8_v18_knob("DSGB10_TP8_AR_WIDE_V18", false);
  return on;
}

// Packed into RankConfig::v18_flags (must agree identically across all ranks at startup).
inline uint32_t v18_config_flags() {
  uint32_t f = 0;
  if (v18_on()) f |= (1u << 0);
  if (pf_local_wob()) f |= (1u << 1);
  if (pf_local_wob256()) f |= (1u << 2);
  if (pf_toa_xpose()) f |= (1u << 3);
  if (pf_last39()) f |= (1u << 4);
  if (pf_skip39()) f |= (1u << 5);
  if (down_rg64_eff()) f |= (1u << 6);
  if (draft_rg64_eff()) f |= (1u << 7);
  if (draft_rg64_reg_eff()) f |= (1u << 8);
  if (tp8_cost_v18()) f |= (1u << 9);
  if (pf_dmr_discard()) f |= (1u << 10);
  if (tp8_dmr_ef5()) f |= (1u << 11);
  if (pf_small_opt()) f |= (1u << 12);
  if (tp8_pair_cost_v18()) f |= (1u << 13);
  if (tp8_ar_wide_v18()) f |= (1u << 14);
  if (tp8_cost_v23()) f |= (1u << 15);
  if (tp8_pf_m16()) f |= (1u << 16);
  // bit 17 reserved (0; TOP8 nucleus switcher reverted after live benchmark)
  const char* mpkt = std::getenv("DSGB10_MARKOV_PKT");
  if (mpkt && std::atoi(mpkt) != 0) f |= (1u << 18);
  if (tp8_cost_v19()) f |= (1u << 19);
  f |= (1u << 20);  // v19 build marker: unconditional prefill p_vote collective agreement
  if (pf_ab_2k()) f |= (1u << 21);
  if (pf_pack_head()) f |= (1u << 22);
  if (tp8_cost_v20()) f |= (1u << 23);
  if (gumbel_v20()) f |= (1u << 24);
  if (pf_pair127()) f |= (1u << 25);
  if (tp8_pf_unfuse_2k()) f |= (1u << 26);
  if (tp8_moe9_m1()) f |= (1u << 27);
  if (pf_toa_a2a()) f |= (1u << 28);
  if (pf_accept_batch()) f |= (1u << 29);
  if (pf_pack4()) f |= (1u << 30);
  if (unfused_r5()) f |= (1u << 31);
  return f;
}

// v1.10's cudaMemcpyBatchAsync for the sessions' state (state.cu); 0: one cudaMemcpyAsync per range, as before it.
inline bool state_batch_copy() {
  static const bool on = [] {
    const char* v = std::getenv("DSGB10_STATE_BATCH_COPY");
    const bool off = v && v[0] == '0' && v[1] == '\0';
    if (off) std::fprintf(stderr, "state: DSGB10_STATE_BATCH_COPY=0: one copy per range\n");
    return !off;
  }();
  return on;
}

// Packed into RankConfig::fork_flags (this fork's own switches; must agree across ranks like v18_flags, whose
// 32 bits upstream uses up). Bit 0: DSGB10_EXACT64_MT2. Bits 1..5: DSGB10_PF_NEST rows / 128.
// Bit 6: DSGB10_STATE_BATCH_COPY=0.
inline uint32_t fork_config_flags(int nest_rows) {
  return uint32_t(exact64_mt2_enabled()) | (uint32_t(nest_rows / 128) << 1) | (uint32_t(!state_batch_copy()) << 6);
}

}  // namespace model
