#include "model/live_kv.h"

#include <algorithm>
#include <climits>

#include "common/check.h"

namespace model::detail {

namespace {
const vmm::Api& cuda() {
  const vmm::Api& c = vmm::api();
  if (!c.ok()) die("live KV: libcuda.so.1 has no virtual memory calls");
  return c;
}
void check(const char* what, int rc) {
  if (rc) die("live KV: %s", cuda().err(what, rc).c_str());
}
}  // namespace

LiveKv::~LiveKv() {
  const vmm::Api& c = vmm::api();
  if (!c.ok()) return;
  for (size_t p = 0; p < planes_.size(); ++p) {
    for (const Slot& x : slots_)
      if (p < x.held.size() && !x.held[p].empty()) {
        c.unmap(at(p, x, 0), x.held[p].size() * kChunk);
        for (const Chunk& h : x.held[p])
          if (h.off == kOwn) c.release(h.handle);
      }
    c.addr_free(planes_[p].base, planes_[p].bytes);
  }
}

uint8_t* LiveKv::plane(size_t entry, int ratio, int step, int units) {
  Plane p;
  p.entry = entry, p.ratio = ratio, p.unit = (size_t)step * entry, p.bytes = p.unit * units;
  if (p.unit % kChunk) die("live KV: extents of %d entries of %zu bytes", step, entry);
  check("cuMemAddressReserve", cuda().reserve(&p.base, p.bytes, kChunk, 0, 0));
  planes_.push_back(p);
  return reinterpret_cast<uint8_t*>(p.base);
}

void LiveKv::slot(int s, int unit, int positions) {
  if ((int)slots_.size() <= s) slots_.resize(s + 1);
  slots_[s].unit = unit, slots_[s].positions = positions;
  slots_[s].held.resize(planes_.size());
}

size_t LiveKv::chunks(size_t p, const Slot& x, int positions) const {
  const Plane& q = planes_[p];
  const size_t entries = ((size_t)std::clamp(positions, 0, x.positions + kTail) + q.ratio - 1) / q.ratio;
  return (entries * q.entry + kChunk - 1) / kChunk;
}

size_t LiveKv::held(int s) const {
  size_t n = 0;
  for (const auto& h : slots_[s].held) n += h.size();
  return n;
}

size_t LiveKv::need(int s, int positions) const {
  size_t n = 0;
  for (size_t p = 0; p < planes_.size(); ++p) n += chunks(p, slots_[s], positions);
  return n;
}

size_t LiveKv::full_bytes() const {
  size_t n = 0;
  for (size_t s = 0; s < slots_.size(); ++s) n += need((int)s, slots_[s].positions);
  return n * kChunk;
}

void LiveKv::settle(Slot& x) const {
  size_t least = SIZE_MAX;
  for (size_t p = 0; p < planes_.size(); ++p)
    least = std::min(least, x.held[p].size() * kChunk / planes_[p].entry * planes_[p].ratio);
  x.covered = (int)std::min<size_t>(least, INT_MAX);
}

void LiveKv::map(uint64_t va, uint64_t handle) { check("cuMemMap", cuda().map(va, kChunk, 0, handle, 0)); }
void LiveKv::allow(uint64_t va, size_t bytes) { check("cuMemSetAccess", cuda().allow(va, bytes)); }
void LiveKv::unmap(uint64_t va, size_t bytes) { check("cuMemUnmap", cuda().unmap(va, bytes)); }

LiveKv::Chunk LiveKv::own_chunk() {
  Chunk c;
  check("cuMemCreate", cuda().create_device(&c.handle, kChunk));
  return c;
}

void LiveKv::free_own(const Chunk& c) { check("cuMemRelease", cuda().release(c.handle)); }

}  // namespace model::detail
