#include "server/copy.h"
#include <cassert>
#include <cstdio>

int main() {
  int32_t tokens[] = {42, 0, 99, 1};
  for (int rows : {-1, 0, 1, 5, INT32_MAX})
    assert(srv::copy_resume_rows(tokens, rows, 4, 100) == 1);
  for (int rows : {2, 3, 4}) {
    assert(srv::copy_resume_rows(tokens, rows, 4, 100) == rows);
    assert(srv::copy_resume_rows(tokens, rows, rows - 1, 100) == 1);
  }
  for (int invalid : {-1, 100}) {
    tokens[3] = invalid;
    assert(srv::copy_resume_rows(tokens, 4, 4, 100) == 1);
    assert(srv::copy_resume_rows(tokens, 3, 4, 100) == 3);
  }

  srv::CopySrc src;
  const int32_t resume[] = {42, 0, 99, 1};
  assert(src.resume_rows(resume, 4) == 4);
  src.src = 1;
  src.sp = 1;
  src.pred.c = {42, 0, 99, 1};
  assert(src.resume_rows(resume, 4) == 4);
  for (int i = 1; i < 4; ++i) {
    ++src.pred.c[i];
    assert(src.resume_rows(resume, 4) == i);
    assert(src.resume_rows(resume, i) == i);
    --src.pred.c[i];
  }
  src.pred.c = {42, 0, -1, 7};
  assert(src.resume_rows(resume, 4) == 4);
  src.pred.c.resize(2);
  assert(src.resume_rows(resume, 4) == 4);

  std::vector<int32_t> corpus = {-1, 1, 2, 3, 4, 7, 1, 2, 3, 4, 8, 1, 2, 3, 4, 9};
  srv::CopyIndex index;
  index.extend(corpus.data(), corpus.size());
  auto check = [&](const std::vector<int32_t>& tail, int below, int near, int expected, int length) {
    int matched;
    const int pos = index.find(corpus.data(), tail.data(), tail.size(), below, &matched, near);
    if (pos != expected || matched != length) {
      std::fprintf(stderr, "below=%d near=%d: got (%d, %d), expected (%d, %d)\n", below, near, pos, matched,
                   expected, length);
      std::exit(1);
    }
  };
  const std::vector<int32_t> gram = {1, 2, 3, 4};
  check(gram, 16, -1, 15, 4);
  check(gram, 16, 0, 5, 4);
  check(gram, 16, 6, 10, 4);
  check(gram, 16, 10, 10, 4);
  check(gram, 16, 16, 15, 4);
  check(gram, 14, 11, 10, 4);
  check(gram, 4, -1, -1, 0);
  check({7, 1, 2, 3, 4}, 16, 15, 10, 5);
  check({-1, 1, 2, 3, 4}, 16, 0, 5, 4);
  check({-1, 2, 3, 4}, 16, -1, -1, 0);

  corpus.assign(80, 1);
  index.clear();
  index.extend(corpus.data(), corpus.size());
  check(corpus, 80, -1, 79, srv::CopyIndex::kBack);
  check(corpus, 80, 65, 65, srv::CopyIndex::kBack);
  check(corpus, 80, 0, 64, srv::CopyIndex::kBack);
}
