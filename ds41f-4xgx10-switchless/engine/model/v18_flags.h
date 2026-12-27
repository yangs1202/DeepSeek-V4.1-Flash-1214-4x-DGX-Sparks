#pragma once
// Resolved v18 runtime optimization flags (single source of truth across kernels, dspark, model, server).
// Rank-generic prefill/TTFT/DMR paths (bits 0..5, 10) apply on both TP=4 and TP=8; TP=8-only paths
// (bits 6..9, 11, 13, 14) are gated by kRanks == 8. All paths are 100% strictly lossless (0-bit exact).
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

// TP=4 ragged AB_FFN (pad communication layout to 4*Q for M>=4096 when 4*Q-M < Q/2, semantic M unchanged).
inline bool pf_ab_ragged() {
  if constexpr (kRanks != 4) return false;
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
  if (exact64_mt2_enabled()) f |= (1u << 16);
  // bit 12 reserved (0; HQ_EF cp.async L2::cache_hint rejected on sm_121a)
  if (tp8_pair_cost_v18()) f |= (1u << 13);
  if (tp8_ar_wide_v18()) f |= (1u << 14);
  return f;
}

}  // namespace model
