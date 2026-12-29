// What the live KV asks of the driver (live_kv.h, attic.h), on the GPU: a slice of the pool mapped at a second
// address holds the same bytes there; growing while the GPU runs disturbs nothing; and what it all costs.
//   kv_alias_test [pool GiB = 2]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "common/check.h"
#include "model/attic.h"
#include "model/live_kv.h"

using model::detail::LiveKv;

__global__ void fill(uint32_t* p, size_t n, uint32_t seed) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    p[i] = (uint32_t)i * 2654435761u ^ seed;
}
__global__ void differ(const uint32_t* p, size_t n, uint32_t seed, uint64_t* bad) {
  uint64_t b = 0;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    b += p[i] != ((uint32_t)i * 2654435761u ^ seed);
  if (b) atomicAdd((unsigned long long*)bad, b);
}
__global__ void spin(uint32_t* p, size_t n, int rounds) {  // a long kernel over memory of its own
  for (int r = 0; r < rounds; ++r)
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] += r;
}

static double ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
  const size_t bytes = (size_t)((argc > 1 ? std::atof(argv[1]) : 2.0) * 1073741824.0);
  cudaStream_t st;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  uint64_t* bad;
  CUDA_CHECK(cudaMalloc(&bad, sizeof *bad));
  CUDA_CHECK(cudaMemset(bad, 0, sizeof *bad));
  double t = ms();
  model::attic::Pool pool;
  std::string why;
  if (!pool.reserve(bytes, 0, &why)) die("pool: %s", why.c_str());
  std::printf("pool of %.2f GiB in %zu slices: %.1f ms\n", pool.size() / 1073741824.0, pool.size() / LiveKv::kChunk, ms() - t);

  LiveKv kv;
  constexpr int kCtx = 1 << 20;
  const int step = LiveKv::step(kCtx + 64);
  uint32_t* ckv = reinterpret_cast<uint32_t*>(kv.plane(256, 1, step, 2));
  kv.slot(0, 0, kCtx), kv.slot(1, 1, kCtx);
  size_t next = pool.size();
  std::vector<size_t> offs;
  const auto take = [&]() -> LiveKv::Chunk {
    next -= LiveKv::kChunk;
    offs.push_back(next);
    return {pool.slice(next), next};
  };
  const auto zero = [&](uint64_t va, size_t n) { CUDA_CHECK(cudaMemsetAsync(reinterpret_cast<void*>(va), 0, n, st)); };

  // written at the live address, read at the pool's, chunk by chunk; then the other way round
  const size_t words = LiveKv::kChunk / 4;
  kv.grow(0, 5 * 8192, take, zero);
  if (offs.size() != 5) die("%zu chunks for 5 * 8192 entries of 256 bytes", offs.size());
  fill<<<64, 1024, 0, st>>>(ckv, 5 * words, 7u);
  std::vector<uint32_t> a(5 * words), b(5 * words);
  for (int i = 0; i < 5; ++i)
    CUDA_CHECK(cudaMemcpyAsync(b.data() + i * words, pool.base() + offs[i], LiveKv::kChunk, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaMemcpyAsync(a.data(), ckv, 5 * LiveKv::kChunk, cudaMemcpyDeviceToHost, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
  size_t wrong = 0;
  for (size_t i = 0; i < a.size(); ++i) wrong += a[i] != b[i] || a[i] != ((uint32_t)i * 2654435761u ^ 7u);
  for (int i = 0; i < 5; ++i) CUDA_CHECK(cudaMemcpyAsync(pool.base() + offs[i], b.data() + i * words, LiveKv::kChunk, cudaMemcpyHostToDevice, st));
  differ<<<64, 1024, 0, st>>>(ckv, 5 * words, 7u, bad);

  // grown in steps while a long kernel runs on the same stream and another reads what is there
  uint32_t* own;
  constexpr size_t kOwnWords = 64 << 20;
  CUDA_CHECK(cudaMalloc(&own, kOwnWords * 4));
  cudaStream_t s2;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
  double worst = 0, sum = 0;
  int grown = 0;
  for (int to = 6 * 8192; to <= 60 * 8192; to += 8192, ++grown) {
    spin<<<128, 1024, 0, s2>>>(own, kOwnWords, 40);
    differ<<<64, 1024, 0, st>>>(ckv, 5 * words, 7u, bad);
    const double t0 = ms();
    kv.grow(0, to, take, zero);
    const double d = ms() - t0;
    worst = std::max(worst, d), sum += d;
  }
  const double t1 = ms();
  CUDA_CHECK(cudaStreamSynchronize(s2));
  std::printf("a chunk grown while the GPU runs: %.3f ms on average, %.3f at worst (%.1f ms of kernels still queued then)\n",
              sum / grown, worst, ms() - t1);
  fill<<<64, 1024, 0, st>>>(ckv, 60 * words, 9u);
  differ<<<64, 1024, 0, st>>>(ckv, 60 * words, 9u, bad);
  CUDA_CHECK(cudaStreamSynchronize(st));

  // back to one chunk, and up again
  t = ms();
  kv.shrink(0, 8192, [](const LiveKv::Chunk&) {});
  std::printf("59 chunks back: %.3f ms\n", ms() - t);
  differ<<<64, 1024, 0, st>>>(ckv, words, 9u, bad);
  t = ms();
  kv.grow(0, 60 * 8192, take, zero);
  std::printf("59 chunks at once: %.3f ms\n", ms() - t);
  CUDA_CHECK(cudaStreamSynchronize(st));
  uint64_t n = 0;
  CUDA_CHECK(cudaMemcpy(&n, bad, sizeof n, cudaMemcpyDeviceToHost));
  std::printf(wrong || n ? "FAILED: %zu and %llu words differ\n" : "ok\n", wrong, (unsigned long long)n);
  return wrong || n;
}
