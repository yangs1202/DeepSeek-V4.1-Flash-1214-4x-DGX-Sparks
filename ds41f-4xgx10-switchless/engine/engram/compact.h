#pragma once
#include <cstring>

#include "engram/engram.h"

namespace engram {

// Only identical raw windows can share a lookup. Keep the first positions
// separate because their look-back may extend outside this chunk.
inline int compact_ngrams(const int32_t* tokens, int n, std::vector<int>& rows) {
  rows.clear();
  if (n < 512) return n;
  size_t size = 1;
  while (size < size_t(n) * 2) size *= 2;
  std::vector<int> last(size, -1);
  rows.resize(n);
  int unique = 0;
  for (int i = 0; i < n; ++i) {
    if (i >= kMaxNgram - 1) {
      const int32_t* window = tokens + i - (kMaxNgram - 1);
      uint32_t h = 0;
      for (int j = 0; j < kMaxNgram; ++j) h = (h ^ uint32_t(window[j])) * 16777619u;
      int& prev = last[(h ^ (h >> 16)) & (size - 1)];
      if (prev >= 0 && !std::memcmp(window, tokens + prev - (kMaxNgram - 1), kMaxNgram * sizeof(*tokens))) {
        rows[i] = rows[prev];
        continue;
      }
      prev = i;  // collisions only forgo reuse
    }
    rows[i] = unique++;
  }
  if (int64_t(unique) * 100 > int64_t(n) * 85) {
    rows.clear();
    return n;
  }
  return unique;
}

// Hash the first occurrence at its original position, including pre-chunk history.
inline void hash_compact(const HashMap& map, const int32_t* history, int first, int n,
                         const std::vector<int>& rows, uint32_t* ids) {
  if (rows.empty()) {
    hash_positions(map, history, nullptr, first, n, ids);
    return;
  }
  int next = 0;
  for (int i = 0; i < n; ++i)
    if (rows[i] == next) {
      hash_positions(map, history, nullptr, first + i, 1, ids + size_t(next) * kLayers * kCols);
      ++next;
    }
}

// Expand in reverse: row i reads only from rows[i] <= i.
inline void expand_offsets(uint32_t* offsets, const std::vector<int>& rows) {
  for (size_t i = rows.size(); i-- > 0;)
    if (size_t(rows[i]) != i)
      std::memcpy(offsets + i * kCols, offsets + size_t(rows[i]) * kCols, kCols * sizeof(*offsets));
}

}  // namespace engram
