#include "weights/loader.h"

#include <cuda_runtime.h>

#include <atomic>
#include <thread>
#include <utility>

#include "model/config.h"
#include "model/v17_flags.h"
#include "weights/io.h"

namespace dsw {

WeightFile::WeightFile(const std::string& path, int rank, int world) : path_(path) {
  fd_ = open_or_die(path, O_RDONLY | O_DIRECT);
  uint64_t fsize = file_size_of(fd_);
  AlignedBuf hb(sizeof(Header));
  pread_all(fd_, hb.p, sizeof(Header), 0);
  std::memcpy(&header_, hb.p, sizeof(Header));
  const Header& h = header_;
  if (std::memcmp(h.magic, kMagic, 8) != 0) die("%s: not a dsw file", path.c_str());
  if (h.version < kMinVersion || h.version > kVersion || h.header_bytes != sizeof(Header) ||
      h.toc_entry_bytes != sizeof(TocEntry) || h.alignment != kAlign || h.file_bytes != fsize ||
      h.data_offset + h.data_bytes != fsize || h.data_offset % kAlign ||
      h.n_tensors * sizeof(TocEntry) > h.data_offset - h.toc_offset)
    die("%s: bad header (version %u, %llu bytes)", path.c_str(), h.version, (unsigned long long)fsize);
  if (world != kRanks || h.world != kRanks || h.rank >= h.world)
    die("%s: file rank %u of %u, expected a valid rank of %d", path.c_str(), h.rank, h.world, kRanks);
  if (rank >= 0) {
    const std::string why = rank_mismatch(h, uint32_t(rank), uint32_t(world));
    if (!why.empty()) die("%s: %s (a weight file serves only the rank it was cut for)", path.c_str(), why.c_str());
  }
  uint64_t toc_padded = h.data_offset - h.toc_offset;
  AlignedBuf tb(toc_padded);
  pread_all(fd_, tb.p, toc_padded, h.toc_offset);
  if (crc32c(tb.p, h.n_tensors * sizeof(TocEntry)) != h.toc_crc32c) die("%s: TOC CRC mismatch", path.c_str());
  auto* toc = reinterpret_cast<const TocEntry*>(tb.p);
  tensors_.resize(h.n_tensors);
  for (uint32_t i = 0; i < h.n_tensors; i++) {
    const TocEntry& e = toc[i];
    DeviceTensor& t = tensors_[i];
    t.name.assign(e.name, strnlen(e.name, sizeof e.name));
    t.dtype = DType(e.dtype);
    if (e.layout > uint32_t(Layout::L3) || (h.version < 2 && e.layout != 0)) die("%s: bad layout %u", e.name, e.layout);
    t.layout = Layout(e.layout);
    t.ndim = int(e.ndim);
    for (uint32_t d = 0; d < e.ndim && d < 4; d++) t.shape[d] = int64_t(e.shape[d]);
    t.bytes = e.bytes;
    t.file_offset = e.offset;
    t.offset = e.offset - h.data_offset;
    t.crc32c = e.crc32c;
    if (e.offset < h.data_offset || e.offset % kAlign || e.offset + e.bytes > fsize) die("%s: bad extent", e.name);
    if (!index_.emplace(t.name, i).second) die("%s: tensor %s twice", path.c_str(), e.name);
  }
}

WeightFile::~WeightFile() {
  if (arena_) cudaFree(arena_);
  for (void* g : group_)
    if (g) cudaFree(g);
  if (fd_ >= 0) ::close(fd_);
}

uint64_t WeightFile::drop(int group) {
  if (group < 1 || group >= kGroups) die("%s: no weight group %d", path_.c_str(), group);
  if (!group_[group]) return 0;
  for (DeviceTensor& t : tensors_)
    if (t.group == group) t.data = nullptr;
  CUDA_CHECK(cudaFree(std::exchange(group_[group], nullptr)));
  return std::exchange(group_bytes_[group], 0);
}

const DeviceTensor* WeightFile::find(const std::string& name) const {
  auto it = index_.find(name);
  return it == index_.end() ? nullptr : &tensors_[it->second];
}

const DeviceTensor& WeightFile::operator[](const std::string& name) const {
  const DeviceTensor* t = find(name);
  if (!t) die("%s: no tensor %s", path_.c_str(), name.c_str());
  if (!t->data) die("%s: tensor %s is not loaded", path_.c_str(), name.c_str());
  return *t;
}

ExpertPad expert_pad(const DeviceTensor& t, bool pack_w2_288) {
  if constexpr (model::kInterTile == model::kInterPart) return {};
  const bool shared = t.name.find(".ffn.shared_experts.w") != std::string::npos;
  if (!shared && t.name.find(".ffn.experts.w") == std::string::npos) return {};
  const bool down = t.name.find(".w2.") != std::string::npos;
  const bool scale = t.dtype == DType::F8_E8M0;
  const int axis = (shared ? 0 : 1) + int(down);
  const int block = down ? (scale ? 32 : shared ? 1 : 2) : (shared && scale ? 32 : 1);
  // W1/W3 contain complete 16-row tiles, so extend each expert as a unit.
  // For W2 extend each output row separately, including the scale rows.
  const size_t rows = (shared ? 1 : size_t(t.shape[0])) * (down ? model::kDim / (shared && scale ? 32 : 1) : 1);
  const size_t k_cols = down ? 1 : (scale ? (model::kDim / 32) : (shared ? model::kDim : (model::kDim / 2)));
  const size_t expected_width = (size_t)(model::kInterPart / block) * k_cols;
  if (t.ndim != (shared ? 2 : 3) || t.shape[axis] != model::kInterPart / block ||
      (down && t.layout != Layout::Natural) || !rows || expected_width == 0 ||
      rows > UINT64_MAX / expected_width || t.bytes != rows * expected_width)
    die("%s: incompatible expert geometry (bytes=%llu expected=%llu)", t.name.c_str(),
        (unsigned long long)t.bytes, (unsigned long long)(rows * expected_width));
  // Native-288 packed routed W2 keeps w2.weight at its natural 144 B/row without arena expansion
  // (w2.scale still pads 9 -> 10 B/row with 127).
  if (pack_w2_288 && !shared && down && !scale) return {};
  return {rows, expected_width, expected_width * model::kInterTile / model::kInterPart, axis};
}

LoadStats WeightFile::load(const LoadOptions& opt) {
  if (arena_) die("%s: already loaded", path_.c_str());
  const uint64_t chunk = align_up(opt.chunk);

  // Coalesce runs adjacent in both the file and the device arena. TP=8
  // reserves a gap for expansion after each selected expert tensor.
  struct Job {
    uint64_t file, arena, len;
    int group;
  };
  std::vector<Job> ext, jobs;
  std::vector<size_t> chosen;
  const bool pack288 = model::tp8_w2_pack288();
  uint64_t used[kGroups] = {}, reserved_all = 0, scratch_bytes = 0, read_bytes = 0;
  for (size_t i = 0; i < tensors_.size(); i++) {
    DeviceTensor& t = tensors_[i];
    if (opt.select && !opt.select(t)) continue;
    const uint64_t padded = align_up(t.bytes);
    const ExpertPad pad = opt.pad_experts ? expert_pad(t, pack288) : ExpertPad{};
    const size_t reserved = pad.rows ? align_up(pad.bytes()) : padded;
    if (opt.limit && reserved_all + reserved > opt.limit) break;
    if (pad.rows) scratch_bytes = std::max(scratch_bytes, t.bytes);
    t.group = opt.group ? opt.group(t) : 0;
    if (t.group < 0 || t.group >= kGroups) die("%s: %s: no weight group %d", path_.c_str(), t.name.c_str(), t.group);
    uint64_t& end = used[t.group];
    t.offset = end;
    chosen.push_back(i);
    if (!ext.empty() && ext.back().group == t.group && ext.back().file + ext.back().len == t.file_offset &&
        ext.back().arena + ext.back().len == end) ext.back().len += padded;
    else ext.push_back({t.file_offset, end, padded, t.group});
    end += reserved, reserved_all += reserved;
    read_bytes += padded;
  }
  if (!used[0]) die("%s: no tensor selected", path_.c_str());
  for (auto& x : ext)
    for (uint64_t o = 0; o < x.len; o += chunk)
      jobs.push_back({x.file + o, x.arena + o, std::min(chunk, x.len - o), x.group});
  CUDA_CHECK(cudaMalloc(&arena_, used[0]));
  arena_bytes_ = used[0];
  for (int g = 1; g < kGroups; ++g) {
    if (used[g]) CUDA_CHECK(cudaMalloc(&group_[g], used[g]));
    group_bytes_[g] = used[g];
  }
  const auto base = [&](int g) { return static_cast<uint8_t*>(g ? group_[g] : arena_); };

  double t0 = now_s();
  std::atomic<size_t> next{0};
  auto worker = [&]() {
    void* buf[2];
    cudaEvent_t ev[2];
    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    for (int b = 0; b < 2; b++) {
      CUDA_CHECK(cudaHostAlloc(&buf[b], chunk, cudaHostAllocDefault));
      CUDA_CHECK(cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming));
    }
    bool pending[2] = {false, false};
    int cur = 0;
    for (size_t k; (k = next.fetch_add(1)) < jobs.size();) {
      const Job& j = jobs[k];
      if (pending[cur]) CUDA_CHECK(cudaEventSynchronize(ev[cur]));
      pread_all(fd_, buf[cur], j.len, j.file);
      CUDA_CHECK(cudaMemcpyAsync(base(j.group) + j.arena, buf[cur], j.len, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaEventRecord(ev[cur], st));
      pending[cur] = true;
      cur ^= 1;
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    for (int b = 0; b < 2; b++) {
      CUDA_CHECK(cudaFreeHost(buf[b]));
      CUDA_CHECK(cudaEventDestroy(ev[b]));
    }
    CUDA_CHECK(cudaStreamDestroy(st));
  };
  std::vector<std::thread> pool;
  for (int t = 0; t < std::max(1, opt.threads); t++) pool.emplace_back(worker);
  for (auto& t : pool) t.join();

  LoadStats s;
  s.bytes = read_bytes;
  s.seconds = now_s() - t0;
  s.gbps = read_bytes / s.seconds / 1e9;
  for (size_t i : chosen) tensors_[i].data = base(tensors_[i].group) + tensors_[i].offset;

  if (opt.verify_crc) {
    double t1 = now_s();
    void* host;
    CUDA_CHECK(cudaHostAlloc(&host, chunk, cudaHostAllocDefault));
    for (auto& t : tensors_) {
      if (!t.data) continue;
      uint32_t crc = 0;
      for (uint64_t o = 0; o < t.bytes; o += chunk) {
        uint64_t n = std::min(chunk, t.bytes - o);
        CUDA_CHECK(cudaMemcpy(host, static_cast<uint8_t*>(t.data) + o, n, cudaMemcpyDeviceToHost));
        crc = crc32c(host, n, crc);
      }
      if (crc != t.crc32c) die("%s: %s CRC mismatch after load", path_.c_str(), t.name.c_str());
    }
    CUDA_CHECK(cudaFreeHost(host));
    s.verify_seconds = now_s() - t1;
  }
  if (scratch_bytes) {
    void* scratch;
    CUDA_CHECK(cudaMalloc(&scratch, scratch_bytes));
    for (size_t i : chosen) {
      DeviceTensor& t = tensors_[i];
      const ExpertPad pad = expert_pad(t, pack288);
      if (!pad.rows) continue;
      CUDA_CHECK(cudaMemcpy(scratch, t.data, t.bytes, cudaMemcpyDeviceToDevice));
      CUDA_CHECK(cudaMemset(t.data, t.dtype == DType::F8_E8M0 ? 127 : 0, pad.bytes()));
      CUDA_CHECK(cudaMemcpy2D(t.data, pad.pitch, scratch, pad.width, pad.width, pad.rows, cudaMemcpyDeviceToDevice));
      t.shape[pad.axis] = t.shape[pad.axis] * model::kInterTile / model::kInterPart;
      t.bytes = pad.bytes();
    }
    CUDA_CHECK(cudaFree(scratch));
  }
  return s;
}

}  // namespace dsw
