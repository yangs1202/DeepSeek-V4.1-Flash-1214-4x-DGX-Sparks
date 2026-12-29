"""Exercise the server's prefix comparison without CUDA or a running model."""
from pathlib import Path
import subprocess
import tempfile


ENGINE = Path(__file__).resolve().parents[2]


def driver():
    # Extract prefix helpers without pulling in the rest of the CUDA server.
    source = (ENGINE / 'server/serve.cpp').read_text()
    start = source.index('int lcp(')
    end = source.index('\n}', start) + 2
    clamp = source.index('  static int clamp_image_prefix(')
    clamp_end = source.index('\n  }', clamp) + 4
    fork = source.index('  uint64_t resident_fork(')
    fork_end = source.index('\n  }', fork) + 4
    return '''
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <map>
#include <set>
#include <vector>
#include "common/frontend_protocol.h"
''' + source[start:end] + '\n' + source[clamp:clamp_end] + r'''

struct Fixture {
  struct Entry {
    std::vector<int32_t> hist;
    int h, slot = -1;
    std::vector<int> img_spans;
  };
  std::map<uint64_t, Entry> sess_;
  std::set<uint64_t> flying_;
  struct Store {
    int kv_pool() const { return 0; }
    struct Info { bool on_disk; };
    Info state_info(int h) const { return {h == 4}; }
  } m_;
  bool fits(int, int need) const { return need <= 20000; }
  struct Plan { int q; };
  Plan choose(const Entry& s, bool live, int p, int n) const {
    assert(p < n);
    if (s.slot >= 0 && !live) return {0};
    return {std::min(p, s.h == 1 ? 8192 : 16384)};
  }
''' + source[fork:fork_end] + r'''
};

int main() {
  using Tokens = std::vector<int32_t>;
  Fixture f;
  Tokens text(20000, 1);
  f.sess_[2] = {text, 2, 0};
  f.sess_[3] = {text, 3, -1, {1}};
  f.sess_[4] = {text, 4};
  f.sess_[5] = {text, 5};
  f.flying_.insert(5);
  assert(f.resident_fork(text, {2}, 20000) == 0);
  assert(f.resident_fork(text, {}, 20001) == 0);
  assert(f.resident_fork(text, {}, 20000) == 2);
  f.flying_.insert(2);
  f.sess_[1] = {text, 1};
  assert(f.resident_fork(Tokens(8192, 1), {}, 8192) == 0);
  assert(f.resident_fork(Tokens(8193, 1), {}, 8193) == 1);
  f.sess_[6] = {text, 6};
  f.sess_[6].hist[17000] = 2;
  assert(f.resident_fork(text, {}, 20000) == 6);
  f.sess_[6].hist[8100] = 2;
  assert(f.resident_fork(text, {}, 20000) == 1);
  int cases = 0;
  auto check = [&](const Tokens& a, const Tokens& b) {
    const auto first = std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first;
    assert(lcp(a, b) == first - a.begin());
    ++cases;
  };

  // Every mismatch position and both orders of an exact, shorter prefix.
  for (int n = 0; n <= 257; ++n) {
    Tokens a(n);
    std::iota(a.begin(), a.end(), 0);
    Tokens b = a;
    check(a, b);
    for (int i = 0; i < n; ++i) {
      b[i] ^= 1u << (i % 32);
      check(a, b);
      b[i] = a[i];
    }
    b.push_back(-1);
    check(a, b);
    check(b, a);
  }

  Tokens a(1 << 20, 42), b = a;
  check(a, b);
  b.back() = -1;
  check(a, b);
  b[64] = 0;
  check(a, b);

  // Identical image tokens may only be reused for a complete, matching image.
  const std::vector<fe::ImageSpan> spans = {{63, 3, 17}};
  Tokens prompt(67, 0);
  std::fill_n(prompt.begin() + 63, 3, fe::kImageTokenId);
  const int full = lcp(prompt, prompt);
  assert(clamp_image_prefix(full, spans, spans) == 67);
  assert(clamp_image_prefix(full, spans, {{63, 3, 18}}) == 63);
  assert(clamp_image_prefix(full, {}, spans) == 63);
  Tokens partial(prompt.begin(), prompt.begin() + 65);
  assert(clamp_image_prefix(lcp(prompt, partial), spans, spans) == 63);
  partial.push_back(fe::kImageTokenId);
  assert(clamp_image_prefix(lcp(prompt, partial), spans, spans) == 66);
  std::printf("%d token comparisons and 5 image checks passed\n", cases);
}
'''


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / 'lcp_test'
        for flags in (['-O3'], ['-O1', '-fsanitize=address,undefined',
                                '-fno-sanitize-recover=all', '-no-pie']):
            subprocess.run(['g++', '-std=gnu++20', '-DDSGB10_RANKS=4', '-I', ENGINE,
                            *flags, '-x', 'c++', '-', '-o', exe],
                           input=driver(), text=True, check=True)
            subprocess.run([exe], check=True)
