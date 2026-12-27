"""Exercise SWA descriptor construction on hosts without CUDA headers."""
from pathlib import Path
import subprocess
import tempfile

ENGINE = Path(__file__).resolve().parents[2]


def section(file, start, end):
    text = (ENGINE / file).read_text()
    first = text.index(start)
    return text[first:text.index(end, first)]


def driver():
    return r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
constexpr int kRanks = DSGB10_RANKS, kHead = 512, kSnapRows = 128;
namespace attn { constexpr int kRing = 256, kWindow = 128; }
namespace comm {
""" + section("comm/collectives.h", "struct AgSeg {", "void allgather_multi(") + """
}
""" + section("model/prefill.h", "inline int q_rows(", "// CED (") + r"""
int main() {
  std::mt19937 rng(1214);
  std::vector<uint8_t> kv(16384 * kHead), sc(16384 * kHead / 32);
  if constexpr (kRanks == 4) {
    const std::vector<int> snaps = {1024, 2048, 3072, 4096, 5120, 6144, 7168};
    const int Q = q_rows(7124);
    assert(!SwaGather::plan(444, 7124, Q, snaps, true).count);
    const auto plan = SwaGather::plan(444, 7124, Q, snaps, true, true);
    for (int cap = 2; cap <= 10; cap += 2) {
      comm::AgSeg ag[10];
      const int n = plan.segments(ag, cap, kv.data(), sc.data(), 0, Q);
      assert(n == (cap == 2 ? 0 : cap));  // one span would cover Q, use the normal full gather
      int rows = n ? 0 : Q;
      for (int i = 0; i < n; i += 2) rows += ag[i].bytes / kHead;
      assert(rows == Q - 136 * (cap / 2 - 1));
    }
  }
  int reduced = 0;
  for (int it = 0; it < 1000; ++it) {
    const int a = rng() % 1024, M = 256 * kRanks + rng() % 12000, Q = q_rows(M);
    std::vector<int> snaps;
    for (int j = 0; j < it % 17; ++j) snaps.push_back(a + 1 + rng() % M);
    const auto base = SwaGather::plan(a, M, Q, snaps, true);
    const auto opt = SwaGather::plan(a, M, Q, snaps, true, true);
    if (M < kRanks * Q) assert(!SwaGather::plan(a, M, Q, snaps, false, true).count);
    for (int budget = 1; budget <= comm::kMaxAgSegs; ++budget) {
      comm::AgSeg ag[comm::kMaxAgSegs];
      const int b = base.segments(ag, budget, kv.data(), sc.data(), 0, Q);
      int original = b ? 0 : Q;
      for (int i = 0; i < b; i += 2) original += ag[i].bytes / kHead;
      const int rank = it % kRanks;
      const int n = opt.segments(ag, budget, kv.data(), sc.data(), rank * Q, Q);
      assert(n <= budget && n % 2 == 0);
      if (!n) {
        assert(original == Q);
        continue;
      }
      std::vector<bool> seen(Q);
      int rows = 0;
      for (int i = 0; i < n; i += 2) {
        const int lo = (static_cast<uint8_t*>(ag[i].out) - kv.data()) / kHead;
        const int len = ag[i].bytes / kHead;
        assert(lo >= 0 && len > 0 && lo + len <= Q);
        for (int j = 0; j < 2; ++j) {
          const auto& s = ag[i+j];
          auto* buf = j ? sc.data() : kv.data();
          const size_t width = j ? kHead / 32 : kHead;
          assert(s.in == buf + (rank * Q + lo) * width && s.out == buf + lo * width);
          assert(s.bytes == len * width && s.out_stride == Q * width);
        }
        for (int x = lo; x < lo + len; ++x) {
          assert(!seen[x]);
          seen[x] = true;
        }
        rows += len;
      }
      assert(rows <= original);
      reduced += rows < original;
      for (int r = 0; r < kRanks; ++r) {
        const int end = std::min(M, (r + 1) * Q);
        for (int x = end - attn::kRing; x < end; ++x) assert(seen[x % Q]);
      }
      for (int p : snaps)
        for (int x = std::max(0, p - a - kSnapRows); x < p - a; ++x) assert(seen[x % Q]);
    }
  }
  assert(kRanks == 4 ? reduced > 0 : reduced == 0);
  std::printf("TP%d: %d reduced transfers across 10000 cases\n", kRanks, reduced);
}
"""


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "swa"
        for ranks in (4, 8):
            subprocess.run(["g++", "-std=c++20", "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all",
                            f"-DDSGB10_RANKS={ranks}", "-x", "c++", "-", "-o", exe],
                           input=driver(), text=True, check=True)
            subprocess.run([exe], check=True)
