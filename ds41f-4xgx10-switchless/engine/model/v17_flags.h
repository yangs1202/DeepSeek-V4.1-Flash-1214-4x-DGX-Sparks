#pragma once
// Resolved v17 TP=8 runtime optimization flags (single source of truth across weights, kernels, dspark, model, server).
// P0 exact sampling recovery, boundary certification, k_cert_mask race fix, and fail-closed guards are PERMANENT
// on both TP=4 and TP=8 and are unaffected by DSGB10_V17=0.
#include <cstdint>
#include <cstdlib>

#include "model/config.h"

namespace model {

inline bool tp8_v17_on() {
  static const bool on = [] {
    if constexpr (kRanks != 8) return false;
    const char* v = std::getenv("DSGB10_V17");
    return !v || !*v || std::atoi(v) != 0;
  }();
  return on;
}

inline bool tp8_v17_knob(const char* name, bool def_when_v17) {
  if constexpr (kRanks != 8) return false;
  if (!tp8_v17_on()) return false;
  const char* v = std::getenv(name);
  if (!v || !*v) return def_when_v17;
  return std::atoi(v) != 0;
}

// Bet 1: Unified in-place native-288 packed routed W2 (2,304 B/tile; saves 1.201 GiB/rank).
inline bool tp8_w2_pack288() {
  static const bool on = tp8_v17_knob("DSGB10_TP8_W2_PACK288", true);
  return on;
}

// Bet 2A: Small-M W1/W3 tail suppression (k_moe_up_p q==4, warp>=2).
inline bool tp8_pf_up9() {
  static const bool on = tp8_v17_knob("DSGB10_TP8_PF_UP9", true);
  return on;
}

// Bet 2B: CED replay destination-specific alltoall_rows (4x less traffic on TP=4, 8x less on TP=8).
inline bool tp8_ced_a2a() {
  static const bool on = tp8_v17_knob("DSGB10_TP8_CED_A2A", true);
  return on;
}

inline bool pf_ced_a2a() {
  if constexpr (kRanks == 8) return tp8_ced_a2a();
  static const bool on = [] {
    const char* v18 = std::getenv("DSGB10_V18");
    if (v18 && *v18 && std::atoi(v18) == 0) return false;
    const char* v = std::getenv("DSGB10_PF_CED_A2A");
    return !v || !*v || std::atoi(v) != 0;
  }();
  return on;
}

// Bet 3A: Compact ordered W2 reduction through M=56 (J=7, 46 CTAs = 1 wave, uint8_t sfl, non-aliased).
inline bool tp8_down_rg56() {
  static const bool on = tp8_v17_knob("DSGB10_TP8_DOWN_RG56", true);
  return on;
}

// Reserve: TP=8 pair_slice_upper_us refit (off unless calibrated).
inline bool tp8_pair_cost() {
  static const bool on = tp8_v17_knob("DSGB10_TP8_PAIR_COST", false);
  return on;
}

// Post-Bet 1+3A refitted kBatchCostUsTp8 table (defaults on only when TP=8 cost, compact56, and RG32 are active).
inline bool tp8_cost_v17() {
  static const bool on = [] {
    if constexpr (kRanks != 8) return false;
    const char* tc = std::getenv("DSGB10_TP8_COST");
    if (tc && *tc && std::atoi(tc) == 0) return false;
    const char* rg32 = std::getenv("DSGB10_DOWN_RG32");
    const bool rg32_on = !rg32 || !*rg32 || std::atoi(rg32) != 0;
    const char* geom = std::getenv("DSGB10_DOWN_GEOM");
    const bool default_geom = !geom || !*geom;
    return tp8_v17_knob("DSGB10_TP8_COST_V17", tp8_down_rg56() && rg32_on && default_geom);
  }();
  return on;
}

// Compile-time CUDA toolkit / architecture build identity for the verified sm_121a nonpositive binary32
// expf envelope (exhaustively verified over all 2,139,095,041 inputs on sm_121a for CUDA 13.0 and CUDA 13.5:
// eps=2^-20, eta=2^-126; CUDA 13.5 max_rel=1.525e-7, max_abs_sub=1.963e-45, 0 failures).
#if defined(CUDART_VERSION)
inline constexpr uint32_t kVerifiedExpfToolkit = (CUDART_VERSION == 13000 || CUDART_VERSION == 13050) ? 1u : 0u;
#else
inline constexpr uint32_t kVerifiedExpfToolkit = 1u;  // host-only TU linked into verified CUDA 13.0/13.5 sm_121a build
#endif

// Packed into RankConfig::v17_flags (must agree identically across all ranks at startup).
//   bits  0,1,3 : effective TP=8 v17 kernel switches (0 on TP=4)
//   bit   2     : effective CED replay A2A switch (rank-generic: TP=4 and TP=8)
//   bit   4     : reserved (0; pair cost not promoted)
//   bit   5     : effective TP=8 cost_v17 switch (wired into batch_cost.h)
//   bit   6     : effective TP=8 v17 master switch
//   bit   7     : verified sm_121a CUDA 13.0 nonpositive binary32 expf envelope (eps=2^-20, eta=2^-126)
//   bits  8..15 : exact sampler contract version (2: centered Gumbel + 190-bit integer recovery)
//   bits 16..23 : arithmetic certificate implementation ID (encodes toolkit & rank geometry)
//   bits 24..31 : reserved (0)
inline uint32_t v17_config_flags() {
  uint32_t f = 0;
  if (tp8_w2_pack288()) f |= (1u << 0);
  if (tp8_pf_up9()) f |= (1u << 1);
  if (pf_ced_a2a()) f |= (1u << 2);
  if (tp8_down_rg56()) f |= (1u << 3);
  if (tp8_cost_v17()) f |= (1u << 5);
  if (tp8_v17_on()) f |= (1u << 6);
  if (kVerifiedExpfToolkit) f |= (1u << 7);
  f |= (2u << 8);  // exact sampler contract v2 (centered Gumbel + domain guard + exact 190-bit)
  const uint32_t cert_id = ((kRanks == 8 ? 0x18u : 0x14u) ^ (kVerifiedExpfToolkit ? 0x01u : 0x00u)) & 0xffu;
  f |= (cert_id << 16);
  return f;
}

}  // namespace model
