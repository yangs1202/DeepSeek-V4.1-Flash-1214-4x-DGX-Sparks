#include "model/v18_flags.h"

#include <cassert>
#include <cstdlib>

int main(int argc, char** argv) {
  assert(argc == 2);
  const bool enabled = model::kRanks == 4 && std::atoi(argv[1]) == 1;
  assert(bool(model::v18_config_flags() & (1u << 16)) == enabled);
  for (int rows = 1; rows <= model::kMaxRows; ++rows) {
    assert(!model::exact64_mt2(false, rows));
    assert(model::exact64_mt2(true, rows) == (enabled && rows == 64));
  }
}
