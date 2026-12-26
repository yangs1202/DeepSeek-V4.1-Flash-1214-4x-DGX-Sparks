"""Exercise the server's prefix comparison without CUDA or a running model."""
from pathlib import Path
import subprocess
import tempfile


ENGINE = Path(__file__).resolve().parents[2]


def driver():
    # Extract the two functions without pulling in the rest of the CUDA server.
    source = (ENGINE / 'server/serve.cpp').read_text()
    start = source.index('int lcp(')
    end = source.index('\n}', start) + 2
    clamp = source.index('  static int clamp_image_prefix(')
    clamp_end = source.index('\n  }', clamp) + 4
    return '''
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>
#include "common/frontend_protocol.h"
''' + source[start:end] + '\n' + source[clamp:clamp_end] + r'''

int main() {
  using Tokens = std::vector<int32_t>;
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
