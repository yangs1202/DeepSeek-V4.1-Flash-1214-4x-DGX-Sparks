// CUDA's virtual memory calls, loaded from libcuda.so.1 (the engine links the runtime only): address
// ranges and the physical memory behind them are separate things, so a range can be backed bit by bit,
// and one piece of memory can be mapped at two addresses. attic.cpp (the session store's pool) and
// live_kv.cpp (the live KV) use them.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace model::vmm {

constexpr size_t kChunk = 2ull << 20;  // a piece of physical memory: the driver's granularity on GB10

constexpr int kCuMemAllocPinned = 1;
constexpr int kCuMemLocDevice = 1;
constexpr int kCuMemLocHostNuma = 3;
constexpr int kCuMemHandleNone = 0;
constexpr int kCuMemHandlePosixFd = 1;
constexpr int kCuMemAccessRW = 3;
constexpr int kCuMemGranMin = 0;

struct CuMemLocation {
  int type;
  int id;
};
struct CuMemAllocProp {
  int type;
  int requestedHandleTypes;
  CuMemLocation location;
  void* win32HandleMetaData;
  unsigned char allocFlags[8];
};
struct CuMemAccessDesc {
  CuMemLocation location;
  int flags;
};

struct Api {
  using FnGran = int (*)(size_t*, const CuMemAllocProp*, int);
  using FnImport = int (*)(uint64_t*, void*, int);
  using FnCreate = int (*)(uint64_t*, size_t, const CuMemAllocProp*, uint64_t);
  using FnReserve = int (*)(uint64_t*, size_t, size_t, uint64_t, uint64_t);
  using FnMap = int (*)(uint64_t, size_t, size_t, uint64_t, uint64_t);
  using FnSetAccess = int (*)(uint64_t, size_t, const CuMemAccessDesc*, size_t);
  using FnUnmap = int (*)(uint64_t, size_t);
  using FnFree = int (*)(uint64_t, size_t);
  using FnRelease = int (*)(uint64_t);
  using FnErrName = int (*)(int, const char**);

  void* lib = nullptr;
  FnGran gran = nullptr;
  FnImport import_fd = nullptr;
  FnCreate create = nullptr;
  FnReserve reserve = nullptr;
  FnMap map = nullptr;
  FnSetAccess set_access = nullptr;
  FnUnmap unmap = nullptr;
  FnFree addr_free = nullptr;
  FnRelease release = nullptr;
  FnErrName err_name = nullptr;

  bool ok() const { return lib && gran && import_fd && create && reserve && map && set_access && unmap && addr_free && release; }
  std::string err(const char* what, int rc) const {
    const char* name = nullptr;
    if (err_name) err_name(rc, &name);
    return std::string(what) + ": " + (name ? name : "CUDA_ERROR") + " (" + std::to_string(rc) + ")";
  }

  // bytes of device memory (a multiple of kChunk) with no address yet
  int create_device(uint64_t* handle, size_t bytes) const {
    CuMemAllocProp prop{};
    prop.type = kCuMemAllocPinned;
    prop.requestedHandleTypes = kCuMemHandleNone;
    prop.location = {kCuMemLocDevice, 0};
    return create(handle, bytes, &prop, 0);
  }
  // the GPU may read and write [va, va + bytes), all of it mapped
  int allow(uint64_t va, size_t bytes) const {
    CuMemAccessDesc acc{};
    acc.location = {kCuMemLocDevice, 0};
    acc.flags = kCuMemAccessRW;
    return set_access(va, bytes, &acc, 1);
  }
};

const Api& api();  // vmm.cpp (tests/live_kv_test.cpp has one of its own, without a GPU)

// A buffer sized for its worst case in addresses and for its use in memory: ensure(bytes) backs the start of
// it, before the work that uses them is queued. It never shrinks or moves, so work in flight is not disturbed.
class Growing {
 public:
  Growing() = default;
  ~Growing();
  Growing(const Growing&) = delete;
  Growing& operator=(const Growing&) = delete;
  // host: memory of the CPU's that the GPU reads in place, as the ring's (comm/ring.cpp HostRegion)
  uint8_t* reserve(size_t bytes, bool host);
  void ensure(size_t bytes);
  size_t held() const { return held_; }

 private:
  uint64_t va_ = 0;
  size_t size_ = 0, held_ = 0;
  bool host_ = false;
  std::vector<uint64_t> handles_;
};

}  // namespace model::vmm
