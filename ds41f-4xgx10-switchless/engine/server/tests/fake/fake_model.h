// A stand-in for the model (no GPU, no weights) behind server/serve.cpp and server/cmd.cpp, which run
// unchanged. The token after a position is a hash of every token up to it, carried from row to row through the
// fake KV, so a chunk, a snapshot, a fork or a step that starts from the wrong state changes the text. Window
// rings, CED's kept positions, prefill slices, the side buffers and the step ring are checked as prefill.cu,
// state.cu and spec.cu use them; a broken rule ends the process.
#pragma once
#include <atomic>
#include <cstdint>

namespace fake {

inline uint64_t mix(uint64_t h, uint64_t v) {
  h = (h ^ v) * 0x9E3779B97F4A7C15ull;
  return h ^ (h >> 29);
}
// the sample at the row whose prefix hashes to h
inline int32_t token_of(uint64_t h, float temperature, uint64_t seed) {
  return 100 + (int32_t)(mix(h, temperature > 0 ? seed + 1 : 0) % 100000);
}
inline float logprob_of(uint64_t h) { return -(float)(h % 4096) / 512.f; }

// What the ranks share: rank 0's control word and digest of every step, and the counts the test reads.
struct Shared {
  std::atomic<uint64_t> step[1 << 16];  // step n's (n + 1) << 32 | ctl
  std::atomic<uint64_t> digest[1 << 16];
  std::atomic<uint64_t> steps, packs[5], shared_heads, side_chunks, slices, replays, snaps, nested_max, follower_steps, sliced_pack_rows, sliced_packs;
};
extern Shared* g_shared;
extern int g_fd;  // the command channel: rank 0 writes, the follower reads

}  // namespace fake
