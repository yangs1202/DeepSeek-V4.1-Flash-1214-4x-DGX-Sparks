// Clean-room C++ client for bertholomus/spark-attic (atticd): borrows unused GB10 display
// carveout memory in 2 MiB slices over AF_UNIX SOCK_SEQPACKET + SCM_RIGHTS and maps it
// contiguously with ordinary CUDA VMM memory via libcuda.so.1.
// Fails closed on any missing daemon, key, active display, or driver error.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace model::attic {

constexpr size_t kSlice = 2ull << 20;  // 2 MiB granule

// Query atticd for the largest contiguous slice it can currently lend (rounded down to 2 MiB).
// Returns 0 if SPARK_ATTIC=0, daemon/key is unavailable, a display is active, or on any error.
size_t probe_largest(std::string* why = nullptr);

// RAII owner of a contiguous CUDA virtual-memory range backed by [0, attic_bytes) borrowed from
// atticd (none: attic_bytes = 0) and [attic_bytes, total_bytes) of ordinary CUDA physical memory
// (cuMemCreate), one handle per slice, which can be mapped at a second address too (slice()).
// Keeping the atticd socket open holds the lease until release()/destruction.
class Pool {
 public:
  Pool() = default;
  ~Pool();
  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;

  // Reserve total_bytes (rounded down to 2 MiB) with attic_bytes borrowed from atticd.
  // Returns true on success (base() and size() are valid); on any failure cleans up everything
  // and returns false, so that the caller can go on without atticd.
  bool reserve(size_t total_bytes, size_t attic_bytes, std::string* why = nullptr);
  void release();

  uint8_t* base() const { return reinterpret_cast<uint8_t*>(va_); }
  size_t size() const { return total_; }
  size_t attic_size() const { return attic_; }
  // the memory behind [off, off + kSlice), off a multiple of kSlice in [attic_size(), size())
  uint64_t slice(size_t off) const { return h_sys_.at((off - attic_) / kSlice); }

 private:
  bool borrow(size_t attic_bytes, std::string* why);
  int sock_ = -1;
  uint64_t va_ = 0;
  uint64_t h_attic_ = 0;
  std::vector<uint64_t> h_sys_;
  size_t total_ = 0;
  size_t attic_ = 0;
};

}  // namespace model::attic
