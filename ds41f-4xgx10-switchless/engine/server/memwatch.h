// This box's memory while its rank serves (docs/engine.md, "Memory on every box"). The front-end's guard
// (frontend/src/pressure.rs) reads rank 0's box only, so nothing watched a worker's: its log said nothing
// of its memory after the start, and nothing acted when it ran low. Every rank now watches its own.
// Host code alone, so that tests/memwatch_test.cpp needs no GPU: main.cpp owns the thread and the exit.
#pragma once
#include <cstdint>
#include <cstdio>

namespace memwatch {

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kLow = 3072 * kMiB;   // reported below this: the front-end's Protect level
constexpr uint64_t kClear = 512 * kMiB;  // and again this far above it: the front-end's hysteresis
constexpr int kHold = 2;                 // samples in a row under the floor before the rank leaves

// /proc/meminfo's MemAvailable (free pages and the page cache the kernel can reclaim), bytes; 0: not read
inline uint64_t available() {
  std::FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char line[256];
  unsigned long long kb = 0;
  while (std::fgets(line, sizeof line, f))
    if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) break;
  std::fclose(f);
  return (uint64_t)kb << 10;
}

enum class Say { kNothing, kLow, kClear, kLeave };

struct State {
  uint64_t floor = 0;  // bytes; 0: report, never leave
  uint64_t least = UINT64_MAX;
  bool low = false;
  int under = 0;

  // One sample of MemAvailable, in bytes. 0 is a read that failed, not an empty box: it changes nothing.
  Say step(uint64_t avail) {
    if (avail == 0) return Say::kNothing;
    if (avail < least) least = avail;
    under = avail < floor ? under + 1 : 0;
    if (floor && under >= kHold) return Say::kLeave;
    if (!low && avail < kLow) {
      low = true;
      return Say::kLow;
    }
    if (low && avail >= kLow + kClear) {
      low = false;
      return Say::kClear;
    }
    return Say::kNothing;
  }
};

}  // namespace memwatch
