#include "model/vmm.h"

#include <dlfcn.h>

#include <algorithm>
#include <cstdlib>

#include "common/check.h"

namespace model::vmm {

const Api& api() {
  static const Api a = [] {
    Api c;
    const char* path = std::getenv("SPARK_ATTIC_LIBCUDA");
    c.lib = dlopen(path && *path ? path : "libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!c.lib) return c;
    c.gran = reinterpret_cast<Api::FnGran>(dlsym(c.lib, "cuMemGetAllocationGranularity"));
    c.import_fd = reinterpret_cast<Api::FnImport>(dlsym(c.lib, "cuMemImportFromShareableHandle"));
    c.create = reinterpret_cast<Api::FnCreate>(dlsym(c.lib, "cuMemCreate"));
    c.reserve = reinterpret_cast<Api::FnReserve>(dlsym(c.lib, "cuMemAddressReserve"));
    c.map = reinterpret_cast<Api::FnMap>(dlsym(c.lib, "cuMemMap"));
    c.set_access = reinterpret_cast<Api::FnSetAccess>(dlsym(c.lib, "cuMemSetAccess"));
    c.unmap = reinterpret_cast<Api::FnUnmap>(dlsym(c.lib, "cuMemUnmap"));
    c.addr_free = reinterpret_cast<Api::FnFree>(dlsym(c.lib, "cuMemAddressFree"));
    c.release = reinterpret_cast<Api::FnRelease>(dlsym(c.lib, "cuMemRelease"));
    c.err_name = reinterpret_cast<Api::FnErrName>(dlsym(c.lib, "cuGetErrorName"));
    return c;
  }();
  return a;
}

Growing::~Growing() {
  const Api& c = api();
  if (!va_ || !c.ok()) return;
  if (held_) c.unmap(va_, held_);
  for (const uint64_t h : handles_) c.release(h);
  c.addr_free(va_, size_);
}

uint8_t* Growing::reserve(size_t bytes, bool host) {
  const Api& c = api();
  if (!c.ok()) die("libcuda.so.1 has no virtual memory calls");
  if (va_) die("vmm: a buffer is reserved once");
  host_ = host, size_ = (bytes + kChunk - 1) / kChunk * kChunk;
  if (const int rc = c.reserve(&va_, size_, kChunk, 0, 0)) die("%s", c.err("cuMemAddressReserve", rc).c_str());
  return reinterpret_cast<uint8_t*>(va_);
}

void Growing::ensure(size_t bytes) {
  if (bytes <= held_) return;
  if (bytes > size_) die("vmm: %zu bytes of a buffer of %zu", bytes, size_);
  const Api& c = api();
  // a quarter more than before at least, so that slowly rising needs do not map a little every time
  const size_t want = std::min(size_, std::max(bytes, held_ + held_ / 4));
  const size_t more = (want + kChunk - 1) / kChunk * kChunk - held_;
  CuMemAllocProp prop{};
  prop.type = kCuMemAllocPinned;
  prop.requestedHandleTypes = kCuMemHandleNone;
  prop.location = {host_ ? kCuMemLocHostNuma : kCuMemLocDevice, 0};
  const CuMemAccessDesc acc[2] = {{{kCuMemLocDevice, 0}, kCuMemAccessRW}, {{kCuMemLocHostNuma, 0}, kCuMemAccessRW}};
  uint64_t h = 0;
  if (const int rc = c.create(&h, more, &prop, 0)) die("%s", c.err("cuMemCreate", rc).c_str());
  if (const int rc = c.map(va_ + held_, more, 0, h, 0)) die("%s", c.err("cuMemMap", rc).c_str());
  if (const int rc = c.set_access(va_ + held_, more, acc, host_ ? 2 : 1)) die("%s", c.err("cuMemSetAccess", rc).c_str());
  handles_.push_back(h);
  held_ += more;
}

}  // namespace model::vmm
