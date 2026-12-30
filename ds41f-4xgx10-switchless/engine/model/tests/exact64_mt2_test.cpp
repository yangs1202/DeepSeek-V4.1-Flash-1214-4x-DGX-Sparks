#include "model/v18_flags.h"

#include <cassert>
#include <cstdlib>

int main(int argc, char** argv) {
  assert(argc == 2);
  const bool enabled = model::kRanks == 4 && std::atoi(argv[1]) == 1;
  // The fork's switches have a word of their own: upstream's v1.10 flags use every free bit of v18_flags.
  assert(bool(model::fork_config_flags(0) & 1u) == enabled);
  assert(!(model::v18_config_flags() & (1u << 16)) || model::kRanks == 8);
  const char* copy = std::getenv("DSGB10_STATE_BATCH_COPY");  // unset, 0 or 1 here
  const bool copy_off = copy && std::atoi(copy) == 0;
  assert(model::state_batch_copy() == !copy_off);
  assert(bool(model::fork_config_flags(0) >> 6 & 1u) == copy_off);
  uint32_t seen = 0;
  for (int nest = 0; nest <= 2048; nest += 128) {
    const uint32_t f = model::fork_config_flags(nest);
    assert(bool(f & 1u) == enabled && (f >> 1 & 31u) == uint32_t(nest / 128));
    assert(nest == 0 || f != seen);
    seen = f;
  }
  for (int rows = 1; rows <= model::kMaxRows; ++rows) {
    assert(!model::exact64_mt2(false, rows));
    assert(model::exact64_mt2(true, rows) == (enabled && rows == 64));
  }
}
