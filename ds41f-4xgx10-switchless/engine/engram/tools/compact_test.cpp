// CPU-only checks for the raw-token row map and in-place Engram offset expansion.
#include "engram/compact.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <numeric>
#include <vector>

int main() {
  using engram::kCols;
  engram::Request request;
  request.n_pos = 64;
  if (!request.decode_priority()) return 1;
  request.compacted_prefill = true;
  if (request.decode_priority()) return 1;
  request.compacted_prefill = false;
  request.n_pos = 65;
  if (request.decode_priority()) return 1;
  std::vector<int> rows;  // Reuse the same scratch across compact and unmodified chunks.
  auto test = [&](const char* name, const std::vector<int32_t>& tokens, bool compact) {
    const int n = (int)tokens.size();
    const int u = engram::compact_ngrams(tokens.data(), n, rows);
    auto check = [&](bool ok, const char* what, int i = -1) {
      if (ok) return;
      std::fprintf(stderr, "%s: %s (n=%d u=%d rows=%zu index=%d)\n", name, what, n, u, rows.size(), i);
      std::exit(1);
    };
    if (!compact) {
      check(u == n && rows.empty(), "expected unchanged chunk");
    } else {
      check(n >= 512 && u >= 4 && (n - u) * 100 >= n * 15 && (int)rows.size() == n, "invalid compaction");
      // A collision may leave two copies of a key. Only the reverse implication is required.
      std::vector<int> first;
      for (int i = 0; i < n; ++i) {
        const int r = rows[i];
        check(r >= 0 && r < u && r <= i && r <= (int)first.size(), "invalid row order", i);
        if (r == (int)first.size()) {
          first.push_back(i);
        } else {
          const int j = first[r];
          check(j >= 3 && std::equal(tokens.begin() + j - 3, tokens.begin() + j + 1, tokens.begin() + i - 3),
                "different raw 4-grams share a row", i);
        }
      }
      check((int)first.size() == u, "unused compact rows");
    }

    // Compute a separate reference before the compact prefix is overwritten. Guard both ends.
    std::vector<uint32_t> buffer((n + 2) * kCols, 0xdeadbeefu);
    uint32_t* offsets = buffer.data() + kCols;
    std::iota(offsets, offsets + u * kCols, 0x80000000u);
    auto expected = buffer;
    for (int i = 0; i < n; ++i) {
      const int r = rows.empty() ? i : rows[i];
      std::copy_n(offsets + r * kCols, kCols, expected.data() + (i + 1) * kCols);
    }
    engram::expand_offsets(offsets, rows);
    for (int i = 0; i < (int)buffer.size(); ++i)
      check(buffer[i] == expected[i], "offset or guard mismatch", i - kCols);
  };

  test("minimum", std::vector<int32_t>(512, 42), true);
  test("short", std::vector<int32_t>(511, 42), false);
  test("empty", {}, false);
  test("prefix only", {-1, 0, 1}, false);

  std::vector<int32_t> chunk(8192);
  for (int i = 0; i < (int)chunk.size(); ++i) chunk[i] = i % 1902;  // 1905 possible representatives including the prefix
  test("periodic", chunk, true);
  std::iota(chunk.begin(), chunk.end(), 0);
  test("unique", chunk, false);

  // Same final token, with differences in each preceding raw id, including the high bits.
  const int32_t pattern[] = {1, 2, 3, 9, -1, 2, 3, 9, -2, 2, 3, 9, 1, 65538, 3, 9, 1, 2, -1, 9, 1, 2, 3, -1};
  for (int i = 0; i < (int)chunk.size(); ++i) chunk[i] = pattern[i % std::size(pattern)];
  test("mixed histories", chunk, true);

  // A run of k identical tokens has k - 4 duplicate 4-grams. The rest are unique.
  chunk.resize(1000);
  std::iota(chunk.begin(), chunk.end(), 1);
  std::fill_n(chunk.begin(), 154, 0);
  test("15 percent", chunk, true);
  chunk[153] = 154;
  test("below 15 percent", chunk, false);
  return 0;
}
