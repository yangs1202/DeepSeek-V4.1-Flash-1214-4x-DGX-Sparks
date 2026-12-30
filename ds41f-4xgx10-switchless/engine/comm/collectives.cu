// Standalone collectives on the ring (collectives.h), built from the ring_dev.cuh halves.
#include <algorithm>

#include "comm/collectives.h"
#include "comm/ring_dev.cuh"
#include "common/check.h"

namespace comm {
namespace {

// A reduce-scatter needs a whole 16-byte vector per rank, including its final piece.
constexpr uint32_t kScatterAlign = 16 * kRanks;
constexpr int kThreads = 1024;  // one 16-byte chunk per thread up to 16 KiB in a single block

// Adapted from knapcio/ds41-fast v0.9.0 (MIT), ds41_ring_copy_vec16_wide.
// Select at launch (also during graph capture). Neither path changes the wire protocol.
bool wide_copy() {
  static const bool enabled = [] {
    const char* v = std::getenv("DSGB10_RING_WIDE_COPY");
    return !v || !*v || std::atoi(v) != 0;
  }();
  return enabled;
}

// Preserve the grid-stride owner of every word, including in a short last piece.
template <bool Wide>
__device__ __forceinline__ void stage_vectors(uint4* dst, const uint4* in, uint32_t n, uint32_t t, uint32_t stride) {
  if constexpr (Wide) {
    for (; t + 3 * stride < n; t += 4 * stride) {
      uint4 v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = in[t + i * stride];
#pragma unroll
      for (int i = 0; i < 4; ++i) dst[t + i * stride] = v[i];
    }
  }
  for (; t < n; t += stride) dst[t] = in[t];
}

// A small gather often has just one vector per thread per rank. Issue independent
// cache-volatile reads across ranks after wait_all, then store in the same rank layout.
// The rounded fp32 -> bf16 gather retains its original 8-byte units.
template <class Vec>
__device__ __forceinline__ void gather_word(const DevChannel& ch, uint64_t s, uint32_t i, Vec* dst, size_t pitch) {
  // Limit live vectors on TP=8 to avoid spilling in the 1024-thread bulk all-reduce.
  constexpr int width = 4;
  static_assert(kRanks % width == 0);
#pragma unroll 1
  for (int base = 0; base < kRanks; base += width) {
    Vec v[width];
#pragma unroll
    for (int k = 0; k < width; ++k) v[k] = __ldcv(reinterpret_cast<const Vec*>(src(ch, s, base + k)) + i);
#pragma unroll
    for (int k = 0; k < width; ++k) dst[(base + k) * pitch] = v[k];
  }
}

template <bool Wide, class Vec>
__device__ __forceinline__ void gather_vectors(const DevChannel& ch, uint64_t s, Vec* dst, size_t pitch,
                                               uint32_t n, uint32_t t, uint32_t stride) {
  if constexpr (Wide) {
    for (uint32_t i = t; i < n; i += stride) gather_word(ch, s, i, dst + i, pitch);
  } else {
    for (int k = 0; k < kRanks; ++k) {
      const Vec* p = reinterpret_cast<const Vec*>(src(ch, s, k));
      for (uint32_t i = t; i < n; i += stride) dst[k * pitch + i] = __ldcv(p + i);
    }
  }
}

#ifdef DSGB10_COMM_TEST_HOOKS
// Test only: compiled into ring_test's copy of this library (dsgb10_comm_test) and out of every other build. One
// block of a pipelined reduce-scatter, all-to-all or multi-buffer all-gather stalls for ns after posting piece
// i + 1 and before reading piece i, at i = `piece` (or npieces - 4 if negative: the last piece whose send buffer
// the short last piece reuses). That holds open the window wait_posted closes (docs/ring.md, the pipelined
// reduce-scatters' race); the all-gather needs no wait, as each unit of its send buffer has one thread.
struct TestStall {
  uint32_t ns;
  int block, piece;
};
__device__ TestStall g_test_stall;
__device__ __forceinline__ void stall_for_test(size_t i, size_t npieces) {
  const TestStall t = g_test_stall;
  if (!t.ns || (int)blockIdx.x != t.block || (long)i != (t.piece < 0 ? (long)npieces - 4 : (long)t.piece)) return;
  if (threadIdx.x == 0) {
    uint64_t t0, tn;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(tn));
    while (tn - t0 < t.ns);
  }
  __syncthreads();
}
#define TEST_STALL(i, npieces) stall_for_test(i, npieces)
#else
#define TEST_STALL(i, npieces) ((void)0)
#endif

// The sum of all contributions' 16 bytes at offset off, as 16 bytes of the same element type.
template <bool kBf16>
__device__ __forceinline__ uint4 reduce16(const DevChannel& ch, uint64_t s, size_t off) {
  if constexpr (kBf16) {
    float f[8];
    sum8_bf16(ch, s, off, f);
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      __nv_bfloat162 b = __floats2bfloat162_rn(f[2 * j], f[2 * j + 1]);
      w[j] = *(uint32_t*)&b;
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
  } else {
    float4 a = sum4_f32(ch, s, off);
    return make_uint4(__float_as_uint(a.x), __float_as_uint(a.y), __float_as_uint(a.z), __float_as_uint(a.w));
  }
}

template <bool kBf16>
__global__ void __launch_bounds__(kThreads) allreduce_kernel(DevChannel ch, const uint4* in, uint4* out, uint32_t nbytes) {
  const uint64_t s = next_seq(ch);
  uint4* sb = (uint4*)send_buf(ch, s);
  const uint32_t chunks = nbytes / 16;
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  for (uint32_t c = t0; c < chunks; c += stride) sb[c] = in[c];
  post_grid(ch, s, nbytes);
  wait_all(ch, s);
  for (uint32_t c = t0; c < chunks; c += stride) out[c] = reduce16<kBf16>(ch, s, (size_t)c * 16);
  finish_grid(ch, s);
}

template <bool kBf16>
__global__ void __launch_bounds__(kThreads) reduce_scatter_kernel(DevChannel ch, const uint4* in, uint4* out, uint32_t nbytes) {
  const uint64_t s = next_seq(ch);
  uint4* sb = (uint4*)send_buf(ch, s);
  const uint32_t chunks = nbytes / 16, qchunks = chunks / kRanks;
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  for (uint32_t c = t0; c < chunks; c += stride) sb[c] = in[c];
  post_grid(ch, s, nbytes, kOpReduceScatter);
  wait_all(ch, s);
  const size_t qoff = (size_t)ch.rank * qchunks * 16;
  for (uint32_t c = t0; c < qchunks; c += stride) out[c] = reduce16<kBf16>(ch, s, qoff + (size_t)c * 16);
  finish_grid(ch, s);
}

// Two collectives per chunk: reduce-scatter s (each rank sums its slice, straight into its send
// buffer for s + 1) and all-gather s + 1. Pipelined one deep: chunk i + 1's reduce-scatter is
// posted as soon as chunk i's all-gather has arrived, and chunk i is copied out while it travels.
// That posts s + 2 before s + 1 is consumed, which three or more buffer sets allow (ring.h). wait_all's
// grid barrier keeps blocks in step, so no block overwrites a buffer another block still reads.
template <bool kBf16, bool Wide>
__global__ void __launch_bounds__(kThreads) allreduce_bulk_kernel(DevChannel ch, const uint4* in, uint4* out, size_t nbytes,
                                                                  uint32_t chunk) {
  static_assert(kSlots >= 3, "the pipelined bulk all-reduce needs three buffer sets");
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  auto len = [&](size_t i) { return (uint32_t)(nbytes - i * chunk < chunk ? nbytes - i * chunk : chunk); };
  // copy chunk i in and post its reduce-scatter (seq s)
  auto scatter = [&](size_t i, uint64_t s) {
    const uint32_t chunks = len(i) / 16;
    const uint4* cin = in + i * (chunk / 16);
    uint4* sb = (uint4*)send_buf(ch, s);
    stage_vectors<Wide>(sb, cin, chunks, t0, stride);
    post_grid(ch, s, len(i), kOpReduceScatter);
  };
  // reduce this rank's slice of chunk i's reduce-scatter s and post it as all-gather s + 1
  auto reduce = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / kScatterAlign;
    wait_all(ch, s);
    uint4* red = (uint4*)send_buf(ch, s + 1);
    const size_t qoff = (size_t)ch.rank * qchunks * 16;
    for (uint32_t j = t0; j < qchunks; j += stride) red[j] = reduce16<kBf16>(ch, s, qoff + (size_t)j * 16);
    post_grid(ch, s + 1, len(i) / kRanks);
  };
  // copy chunk i's all-gather s + 1 out (it has arrived)
  auto gather = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / kScatterAlign;
    uint4* cout = out + i * (chunk / 16);
    gather_vectors<Wide>(ch, s + 1, cout, qchunks, qchunks, t0, stride);
  };
  scatter(0, s0);
  reduce(0, s0);
  for (size_t i = 0; i < nchunks; i++) {
    const uint64_t s = s0 + 2 * i;
    wait_all(ch, s + 1);
    if (i + 1 < nchunks) scatter(i + 1, s + 2);
    gather(i, s);
    if (i + 1 < nchunks) reduce(i + 1, s + 2);
  }
  finish_grid(ch, s0 + 2 * nchunks - 1);
}

// allreduce_bulk_kernel<false> with the reduced slice rounded to bf16 before its all-gather (collectives.h:
// allreduce_bulk_f32_bf16). A 16-byte unit of the fp32 chunk becomes an 8-byte unit of the all-gather and of out.
template <bool Wide>
__global__ void __launch_bounds__(kThreads) allreduce_bulk_f32_bf16_kernel(DevChannel ch, const uint4* in, uint2* out,
                                                                           size_t nbytes, uint32_t chunk) {
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  auto len = [&](size_t i) { return (uint32_t)(nbytes - i * chunk < chunk ? nbytes - i * chunk : chunk); };
  auto scatter = [&](size_t i, uint64_t s) {
    const uint32_t chunks = len(i) / 16;
    const uint4* cin = in + i * (chunk / 16);
    uint4* sb = (uint4*)send_buf(ch, s);
    stage_vectors<Wide>(sb, cin, chunks, t0, stride);
    post_grid(ch, s, len(i), kOpReduceScatter);
  };
  auto reduce = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / kScatterAlign;
    wait_all(ch, s);
    uint2* red = (uint2*)send_buf(ch, s + 1);
    const size_t qoff = (size_t)ch.rank * qchunks * 16;
    for (uint32_t j = t0; j < qchunks; j += stride) {
      const float4 a = sum4_f32(ch, s, qoff + (size_t)j * 16);
      __nv_bfloat16 b[4] = {__float2bfloat16_rn(a.x), __float2bfloat16_rn(a.y), __float2bfloat16_rn(a.z),
                            __float2bfloat16_rn(a.w)};
      red[j] = *(const uint2*)b;
    }
    post_grid(ch, s + 1, len(i) / (2 * kRanks));
  };
  auto gather = [&](size_t i, uint64_t s) {
    const uint32_t qchunks = len(i) / kScatterAlign;
    uint2* cout = out + i * (chunk / 16);
    gather_vectors<Wide>(ch, s + 1, cout, qchunks, qchunks, t0, stride);
  };
  scatter(0, s0);
  reduce(0, s0);
  for (size_t i = 0; i < nchunks; i++) {
    const uint64_t s = s0 + 2 * i;
    wait_all(ch, s + 1);
    if (i + 1 < nchunks) scatter(i + 1, s + 2);
    gather(i, s);
    if (i + 1 < nchunks) reduce(i + 1, s + 2);
  }
  finish_grid(ch, s0 + 2 * nchunks - 1);
}

template <bool Wide>
__global__ void __launch_bounds__(kThreads) allgather_kernel(DevChannel ch, const uint4* in, uint4* out, uint32_t nbytes) {
  const uint64_t s = next_seq(ch);
  uint4* sb = (uint4*)send_buf(ch, s);
  const uint32_t chunks = nbytes / 16;
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  stage_vectors<Wide>(sb, in, chunks, t0, stride);
  post_grid(ch, s, nbytes);
  wait_all(ch, s);
  gather_vectors<Wide>(ch, s, out, chunks, chunks, t0, stride);
  finish_grid(ch, s);
}

// All-gather of more than cap bytes per rank: chunks of up to cap bytes, pipelined one deep like
// the bulk all-reduce (chunk j + 1 is posted as soon as chunk j has arrived, and chunk j is copied
// out while j + 1 travels).
template <bool Wide>
__global__ void __launch_bounds__(kThreads) allgather_bulk_kernel(DevChannel ch, const uint4* in, uint4* out, size_t nbytes,
                                                                  uint32_t chunk) {
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t nchunks = (nbytes + chunk - 1) / chunk;
  auto len = [&](size_t j) { return (uint32_t)(nbytes - j * chunk < chunk ? nbytes - j * chunk : chunk); };
  auto send = [&](size_t j, uint64_t s) {
    const uint32_t chunks = len(j) / 16;
    const uint4* cin = in + j * (chunk / 16);
    uint4* sb = (uint4*)send_buf(ch, s);
    stage_vectors<Wide>(sb, cin, chunks, t0, stride);
    post_grid(ch, s, len(j));
  };
  send(0, s0);
  for (size_t j = 0; j < nchunks; j++) {
    const uint64_t s = s0 + j;
    wait_all(ch, s);
    if (j + 1 < nchunks) send(j + 1, s + 1);
    const uint32_t chunks = len(j) / 16;
    gather_vectors<Wide>(ch, s, out + j * (chunk / 16), nbytes / 16, chunks, t0, stride);
  }
  finish_grid(ch, s0 + nchunks - 1);
}

// Exact division in 16-byte units. For d > 0 and m = floor((2^32 - 1) / d),
// 1 <= 2^32 - m*d <= d. Thus x*m/2^32 undershoots x/d by less than one,
// and q*d <= x, so the remainder test needs no wider subtraction.
struct FastDiv {
  uint32_t d, mul;

  static constexpr FastDiv make(uint32_t d) { return {d, UINT32_MAX / d}; }
  __host__ __device__ constexpr uint32_t quotient(uint32_t x) const {
    const uint32_t q = (uint64_t(x) * mul) >> 32;
    return q + (x - q * d >= d);
  }
};

static_assert(FastDiv::make(1).quotient(UINT32_MAX) == UINT32_MAX);
static_assert(FastDiv::make(320).quotient(319) == 0 && FastDiv::make(320).quotient(320) == 1);
static_assert(FastDiv::make(3).quotient(UINT32_MAX) == UINT32_MAX / 3);
static_assert(FastDiv::make(UINT32_MAX).quotient(UINT32_MAX) == 1);

// Reduce-scatter of more than cap bytes: post i carries piece i (`piece` bytes, the last one shorter)
// of every slice, so slice k of the send buffer is again rank k's. A slice is `rows` rows of
// `rb` bytes (row r of slice k at in + (k rows + r) ld_in bytes; its sum at out + r ld_out), taken
// as one stream of rows * rb bytes. Pipelined with the copies ahead:
// piece i + 1 is copied into its send buffer while i travels, so that it is posted the moment i has
// arrived; then i is reduced and i + 2 copied in while i + 1 travels.
// wait_all(s) has already retired the NIC source for s + 2. For local readers,
// wait_posted(s + 1) ensures every block has finished s - 1 and all earlier
// pieces, even when a shorter last piece changes which block owns a byte.
template <bool kBf16, bool kOutBf16 = false>
__global__ void __launch_bounds__(kThreads) reduce_scatter_bulk_kernel(DevChannel ch, const uint8_t* in, size_t ld_in,
                                                                       uint8_t* out, size_t ld_out, uint32_t rows,
                                                                       FastDiv upr, uint32_t piece,
                                                                       uint32_t out_rows = UINT32_MAX) {
  static_assert(!(kBf16 && kOutBf16), "kOutBf16 only valid for f32 input");
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t qbytes = (size_t)rows * upr.d * 16, npieces = (qbytes + piece - 1) / piece;
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  // byte offset of 16-byte unit u of a slice's stream, relative to the slice's (out's) first row
  auto at = [&](size_t u, size_t ld) {
    const uint32_t row = upr.quotient(uint32_t(u));  // rs_bulk bounds the whole slice
    return row * ld + (u - row * upr.d) * 16;
  };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;
    const size_t u0 = i * (piece / 16);
    uint4* sb = (uint4*)send_buf(ch, s);
    for (int k = 0; k < kRanks; k++) {
      const uint8_t* q = in + (size_t)k * rows * ld_in;
      for (uint32_t j = t0; j < pl; j += stride) sb[(size_t)k * pl + j] = *(const uint4*)(q + at(u0 + j, ld_in));
    }
  };
  copy(0, s0);
  post_grid(ch, s0, kRanks * len(0), kOpReduceScatter);
  if (npieces > 1) copy(1, s0 + 1);
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    wait_all(ch, s);
    if (i + 1 < npieces) post_grid(ch, s + 1, kRanks * len(i + 1), kOpReduceScatter);
    TEST_STALL(i, npieces);
    const uint32_t pl = len(i) / 16;
    const size_t u0 = i * (piece / 16), qoff = (size_t)ch.rank * pl * 16;
    for (uint32_t j = t0; j < pl; j += stride) {
      if constexpr (kOutBf16) {
        const size_t u = u0 + j;
        const uint32_t row = upr.quotient(uint32_t(u));
        if (row < out_rows) {
          const float4 a = sum4_f32(ch, s, qoff + (size_t)j * 16);
          __nv_bfloat16 b[4] = {__float2bfloat16_rn(a.x), __float2bfloat16_rn(a.y), __float2bfloat16_rn(a.z),
                                __float2bfloat16_rn(a.w)};
          *(uint2*)(out + (size_t)row * ld_out + (u - (size_t)row * upr.d) * 8) = *(const uint2*)b;
        }
      } else {
        *(uint4*)(out + at(u0 + j, ld_out)) = reduce16<kBf16>(ch, s, qoff + (size_t)j * 16);
      }
    }
    if (i + 2 < npieces) {
      if (i > 0) wait_posted(ch, s + 1);  // every block is done with s - 1's send buffer (see above)
      copy(i + 2, s + 2);
    }
  }
  finish_grid(ch, s0 + npieces - 1);
}

// All-gather of several buffers: per rank they are one stream (the segments one after another),
// sent in chunks of up to cap bytes, the copies ahead as in reduce_scatter_bulk_kernel.
struct AgArgs {
  const uint8_t* in[kMaxAgSegs];
  uint8_t* out[kMaxAgSegs];
  size_t out_stride[kMaxAgSegs];
  size_t off[kMaxAgSegs + 1];  // stream offset of each segment; off[nseg] = total
  int nseg;
};

template <bool Wide>
__global__ void __launch_bounds__(kThreads) allgather_multi_kernel(DevChannel ch, AgArgs a, uint32_t chunk) {
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t total = a.off[a.nseg], nchunks = (total + chunk - 1) / chunk;
  auto len = [&](size_t j) { return (uint32_t)(total - j * chunk < chunk ? total - j * chunk : chunk); };
  auto seg_of = [&](size_t x) {
    int g = 0;
    while (g + 1 < a.nseg && x >= a.off[g + 1]) ++g;
    return g;
  };
  auto copy = [&](size_t j, uint64_t s) {
    const uint32_t units = len(j) / 16;
    uint4* sb = (uint4*)send_buf(ch, s);
    for (uint32_t i = t0; i < units; i += stride) {
      const size_t x = j * chunk + (size_t)i * 16;
      const int g = seg_of(x);
      sb[i] = *(const uint4*)(a.in[g] + (x - a.off[g]));
    }
  };
  copy(0, s0);
  post_grid(ch, s0, len(0));
  if (nchunks > 1) copy(1, s0 + 1);
  for (size_t j = 0; j < nchunks; j++) {
    const uint64_t s = s0 + j;
    wait_all(ch, s);
    if (j + 1 < nchunks) post_grid(ch, s + 1, len(j + 1));
    TEST_STALL(j, nchunks);
    const uint32_t units = len(j) / 16;
    if constexpr (Wide) {
      for (uint32_t i = t0; i < units; i += stride) {
        const size_t x = j * chunk + (size_t)i * 16;
        const int g = seg_of(x);
        auto* dst = reinterpret_cast<uint4*>(a.out[g] + (x - a.off[g]));
        gather_word(ch, s, i, dst, a.out_stride[g] / 16);
      }
    } else {
      for (int k = 0; k < kRanks; k++) {
        const uint8_t* p = src(ch, s, k);
        for (uint32_t i = t0; i < units; i += stride) {
          const size_t x = j * chunk + (size_t)i * 16;
          const int g = seg_of(x);
          *(uint4*)(a.out[g] + k * a.out_stride[g] + (x - a.off[g])) = ld_cv16(p + (size_t)i * 16);
        }
      }
    }
    if (j + 2 < nchunks) copy(j + 2, s + 2);
  }
  finish_grid(ch, s0 + nchunks - 1);
}

// All-to-all by rows (alltoall_rows): the bulk reduce-scatter's pieces and pipeline, with every
// contribution's piece of this rank's slice copied out to its own place instead of summed.
struct A2aArgs {
  const uint8_t* in[kMaxA2aSegs];  // slice k of segment g at in[g] + k rows ld_in[g]
  uint8_t* out[kMaxA2aSegs];       // rank k's slice for this rank at out[g] + k rows ld_out[g]
  size_t ld_in[kMaxA2aSegs], ld_out[kMaxA2aSegs], rb[kMaxA2aSegs];
  FastDiv upr[kMaxA2aSegs];  // d == 0: retain size_t division for large segments
  size_t off[kMaxA2aSegs + 1];  // stream offset of each segment's rows within a slice; off[nseg] = total
  int nseg, rows;
};

// Even with a by-value channel, keep both multi-buffer argument lists under 4 KiB.
static_assert(sizeof(DevChannel) + std::max(sizeof(AgArgs), sizeof(A2aArgs)) + sizeof(uint32_t) <= 4096);
constexpr int kA2aThreads = 256;

__global__ void __launch_bounds__(kA2aThreads) alltoall_rows_kernel(DevChannel ch, A2aArgs a, uint32_t piece) {
  const uint64_t s0 = next_seq(ch);
  const uint32_t t0 = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
  const size_t qbytes = a.off[a.nseg], npieces = (qbytes + piece - 1) / piece;
  auto len = [&](size_t i) { return (uint32_t)(qbytes - i * piece < piece ? qbytes - i * piece : piece); };
  // stream offset x (a multiple of 16) -> its segment g and the byte offsets of its row in slice 0 of
  // in and of out; slice k is k * rows rows further
  auto where = [&](size_t x, int& g, size_t& o_in, size_t& o_out) {
    g = 0;
    while (g + 1 < a.nseg && x >= a.off[g + 1]) ++g;
    const size_t l = x - a.off[g];
    const size_t row = a.upr[g].d ? a.upr[g].quotient(uint32_t(l / 16)) : l / a.rb[g];
    const size_t col = l - row * a.rb[g];
    o_in = row * a.ld_in[g] + col, o_out = row * a.ld_out[g] + col;
  };
  auto copy = [&](size_t i, uint64_t s) {
    const uint32_t pl = len(i) / 16;
    uint4* sb = (uint4*)send_buf(ch, s);
    for (uint32_t j = t0; j < pl; j += stride) {
      int g;
      size_t oi, oo;
      where(i * piece + (size_t)j * 16, g, oi, oo);
      const size_t qs = (size_t)a.rows * a.ld_in[g];
      uint4 v[kRanks];
#pragma unroll
      for (int k = 0; k < kRanks; k++) v[k] = *(const uint4*)(a.in[g] + k * qs + oi);
#pragma unroll
      for (int k = 0; k < kRanks; k++) sb[(size_t)k * pl + j] = v[k];
    }
  };
  copy(0, s0);
  post_grid(ch, s0, kRanks * len(0), kOpReduceScatter);
  if (npieces > 1) copy(1, s0 + 1);
  for (size_t i = 0; i < npieces; i++) {
    const uint64_t s = s0 + i;
    wait_all(ch, s);
    if (i + 1 < npieces) post_grid(ch, s + 1, kRanks * len(i + 1), kOpReduceScatter);
    TEST_STALL(i, npieces);
    const uint32_t pl = len(i) / 16;
    const size_t qoff = (size_t)ch.rank * pl * 16;
    for (uint32_t j = t0; j < pl; j += stride) {
      int g;
      size_t oi, oo;
      where(i * piece + (size_t)j * 16, g, oi, oo);
      const size_t qs = (size_t)a.rows * a.ld_out[g];
      uint4 v[kRanks];
#pragma unroll
      for (int k = 0; k < kRanks; k++) v[k] = ld_cv16(src(ch, s, k) + qoff + (size_t)j * 16);
#pragma unroll
      for (int k = 0; k < kRanks; k++) *(uint4*)(a.out[g] + k * qs + oo) = v[k];
    }
    if (i + 2 < npieces) {
      if (i > 0) wait_posted(ch, s + 1);  // every block is done with s - 1's send buffer (see above)
      copy(i + 2, s + 2);
    }
  }
  finish_grid(ch, s0 + npieces - 1);
}

__global__ void __launch_bounds__(256) argmax_kernel(DevChannel ch, const ArgMax* in, ArgMax* out, int rows) {
  const uint64_t s = next_seq(ch);
  ArgMax* sb = (ArgMax*)send_buf(ch, s);
  for (int r = threadIdx.x; r < rows; r += blockDim.x) sb[r] = in[r];
  post_grid(ch, s, rows * sizeof(ArgMax));
  wait_all(ch, s);
  for (int r = threadIdx.x; r < rows; r += blockDim.x) {
    ArgMax best{-__int_as_float(0x7f800000), 0x7fffffff};
    for (int k = 0; k < kRanks; k++) {
      const uint2 w = __ldcv((const uint2*)(src(ch, s, k)) + r);
      const ArgMax a{__uint_as_float(w.x), (int)w.y};
      if (a.v > best.v || (a.v == best.v && a.i < best.i)) best = a;
    }
    out[r] = best;
  }
  finish_grid(ch, s);
}

__device__ __forceinline__ bool better_am2(float va, int ia, float vb, int ib) {
  return va > vb || (va == vb && ia < ib);
}

__global__ void __launch_bounds__(256) argmax2_kernel(DevChannel ch, const ArgMax2* in, ArgMax2* out, int rows,
                                                      ArgMax2* raw_out) {
  const uint64_t s = next_seq(ch);
  uint4* sb = (uint4*)send_buf(ch, s);
  const uint4* in4 = (const uint4*)in;
  for (int r = threadIdx.x; r < rows; r += blockDim.x) sb[r] = in4[r];
  post_grid(ch, s, rows * sizeof(ArgMax2));
  wait_all(ch, s);
  for (int r = threadIdx.x; r < rows; r += blockDim.x) {
    ArgMax2 best{-__int_as_float(0x7f800000), -__int_as_float(0x7f800000), 0x7fffffff, 0x7fffffff};
    for (int k = 0; k < kRanks; k++) {
      const uint4 w = ld_cv16(src(ch, s, k) + (size_t)r * 16);
      const ArgMax2 a{__uint_as_float(w.x), __uint_as_float(w.y), (int)w.z, (int)w.w};
      if (raw_out) reinterpret_cast<uint4*>(raw_out)[(size_t)r * kRanks + k] = w;
      if (better_am2(a.v1, a.i1, best.v1, best.i1)) {
        const float pv1 = best.v1;
        const int pi1 = best.i1;
        best = a;
        if (pi1 != best.i1 && better_am2(pv1, pi1, best.v2, best.i2)) {
          best.v2 = pv1;
          best.i2 = pi1;
        }
      } else {
        if (a.i1 != best.i1 && better_am2(a.v1, a.i1, best.v2, best.i2)) {
          best.v2 = a.v1;
          best.i2 = a.i1;
        }
        if (a.i2 != best.i1 && better_am2(a.v2, a.i2, best.v2, best.i2)) {
          best.v2 = a.v2;
          best.i2 = a.i2;
        }
      }
    }
    out[r] = best;
  }
  finish_grid(ch, s);
}

__global__ void __launch_bounds__(256) markov_reduce_kernel(DevChannel ch, const MarkovPkt* in, ArgMax2* cand_out,
                                                            float* cf_grec_out, int cf_nd, int cf_step, int rows,
                                                            int vocab_part) {
  const uint64_t s = next_seq(ch);
  uint4* sb = (uint4*)send_buf(ch, s);
  const uint4* in4 = (const uint4*)in;
  for (int r = threadIdx.x; r < rows; r += blockDim.x) sb[r] = in4[r];
  post_grid(ch, s, rows * sizeof(MarkovPkt));
  wait_all(ch, s);
  for (int r = threadIdx.x; r < rows; r += blockDim.x) {
    ArgMax2 best{-__int_as_float(0x7f800000), -__int_as_float(0x7f800000), 0x7fffffff, 0x7fffffff};
    for (int k = 0; k < kRanks; ++k) {
      const uint4 w = ld_cv16(src(ch, s, k) + (size_t)r * 16);
      const float v1 = __uint_as_float(w.x);
      const float v2 = __uint_as_float(w.y);
      const float se = __uint_as_float(w.z);
      const uint32_t pk = w.w;
      const int i1 = (pk & (1u << 30)) ? (k * vocab_part + (int)(pk & 0x7FFFu)) : 0x7fffffff;
      const int i2 = (pk & (1u << 31)) ? (k * vocab_part + (int)((pk >> 15) & 0x7FFFu)) : 0x7fffffff;
      if (cf_grec_out) {
        float* dst = cf_grec_out + (size_t)((k * rows + r) * cf_nd + cf_step) * 4;
        dst[0] = v1;
        dst[1] = v2;
        dst[2] = se;
        dst[3] = 0.f;
      }
      if (better_am2(v1, i1, best.v1, best.i1)) {
        const float pv1 = best.v1;
        const int pi1 = best.i1;
        best = ArgMax2{v1, v2, i1, i2};
        if (pi1 != best.i1 && better_am2(pv1, pi1, best.v2, best.i2)) {
          best.v2 = pv1;
          best.i2 = pi1;
        }
      } else {
        if (i1 != best.i1 && better_am2(v1, i1, best.v2, best.i2)) {
          best.v2 = v1;
          best.i2 = i1;
        }
        if (i2 != best.i1 && better_am2(v2, i2, best.v2, best.i2)) {
          best.v2 = v2;
          best.i2 = i2;
        }
      }
    }
    cand_out[r] = best;
  }
  finish_grid(ch, s);
}

void check_size(const DevChannel& ch, size_t bytes, size_t align = 16) {
  if (bytes % align || bytes > ch.cap || !bytes)
    die("comm: collective of %zu bytes (a multiple of %zu, at most %u)", bytes, align, ch.cap);
}

template <bool kBf16>
void bulk(const DevChannel& ch, const void* in, void* out, size_t bytes, cudaStream_t st, int blocks) {
  if (bytes % kScatterAlign || !bytes)
    die("comm: bulk all-reduce of %zu bytes (a multiple of %u)", bytes, kScatterAlign);
  const uint32_t chunk = ch.cap & ~(kScatterAlign - 1);
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  auto kernel = wide_copy() ? allreduce_bulk_kernel<kBf16, true> : allreduce_bulk_kernel<kBf16, false>;
  kernel<<<blocks, kThreads, 0, st>>>(ch, (const uint4*)in, (uint4*)out, bytes, chunk);
  CUDA_CHECK(cudaGetLastError());
}

// rows of rb bytes per slice (a multiple of 16), row strides in bytes
template <bool kBf16, bool kOutBf16 = false>
void rs_bulk(const DevChannel& ch, const void* in, size_t ld_in, void* out, size_t ld_out, size_t rows, size_t rb,
             cudaStream_t st, int blocks, uint32_t out_rows = UINT32_MAX) {
  if (rb % 16 || !rb || !rows || rb > UINT32_MAX || rows > UINT32_MAX / (rb / 16))
    die("comm: bulk reduce-scatter of %zu rows of %zu bytes per slice (a multiple of 16)", rows, rb);
  const uint32_t piece = (ch.cap / kRanks) & ~63u;
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  reduce_scatter_bulk_kernel<kBf16, kOutBf16><<<blocks, kThreads, 0, st>>>(
      ch, (const uint8_t*)in, ld_in, (uint8_t*)out, ld_out, (uint32_t)rows, FastDiv::make(uint32_t(rb / 16)), piece,
      out_rows);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

int grid_for(size_t bytes) {
  const size_t chunks = (bytes + 15) / 16;
  int g = (int)((chunks + kThreads - 1) / kThreads);
  return g < 1 ? 1 : g > 48 ? 48 : g;
}

int block_for(size_t bytes) {
  const size_t chunks = (bytes + 15) / 16;
  return chunks >= kThreads ? kThreads : (int)((chunks + 31) / 32 * 32);
}

void allreduce_bf16(const DevChannel& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n, cudaStream_t st) {
  const size_t bytes = n * 2;
  check_size(ch, bytes);
  allreduce_kernel<true><<<grid_for(bytes), block_for(bytes), 0, st>>>(ch, (const uint4*)in, (uint4*)out, (uint32_t)bytes);
  CUDA_CHECK(cudaGetLastError());
}

void allreduce_f32(const DevChannel& ch, const float* in, float* out, size_t n, cudaStream_t st) {
  const size_t bytes = n * 4;
  check_size(ch, bytes);
  allreduce_kernel<false><<<grid_for(bytes), block_for(bytes), 0, st>>>(ch, (const uint4*)in, (uint4*)out, (uint32_t)bytes);
  CUDA_CHECK(cudaGetLastError());
}

void allgather(const DevChannel& ch, const void* in, void* out, size_t nbytes, cudaStream_t st) {
  if (nbytes > ch.cap) {
    if (nbytes % 16) die("comm: all-gather of %zu bytes (a multiple of 16)", nbytes);
    auto kernel = wide_copy() ? allgather_bulk_kernel<true> : allgather_bulk_kernel<false>;
    kernel<<<16, kThreads, 0, st>>>(ch, (const uint4*)in, (uint4*)out, nbytes, ch.cap & ~63u);
  } else {
    check_size(ch, nbytes);
    auto kernel = wide_copy() ? allgather_kernel<true> : allgather_kernel<false>;
    kernel<<<grid_for(nbytes), block_for(nbytes), 0, st>>>(ch, (const uint4*)in, (uint4*)out, (uint32_t)nbytes);
  }
  CUDA_CHECK(cudaGetLastError());
}

void reduce_scatter_bf16(const DevChannel& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n, cudaStream_t st) {
  const size_t bytes = n * 2;
  check_size(ch, bytes, kScatterAlign);
  reduce_scatter_kernel<true><<<grid_for(bytes), block_for(bytes), 0, st>>>(ch, (const uint4*)in, (uint4*)out, (uint32_t)bytes);
  CUDA_CHECK(cudaGetLastError());
}

void reduce_scatter_f32(const DevChannel& ch, const float* in, float* out, size_t n, cudaStream_t st) {
  const size_t bytes = n * 4;
  check_size(ch, bytes, kScatterAlign);
  reduce_scatter_kernel<false><<<grid_for(bytes), block_for(bytes), 0, st>>>(ch, (const uint4*)in, (uint4*)out, (uint32_t)bytes);
  CUDA_CHECK(cudaGetLastError());
}

void allreduce_bulk_bf16(const DevChannel& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n, cudaStream_t st, int blocks) {
  bulk<true>(ch, in, out, n * 2, st, blocks);
}

void allreduce_bulk_f32(const DevChannel& ch, const float* in, float* out, size_t n, cudaStream_t st, int blocks) {
  bulk<false>(ch, in, out, n * 4, st, blocks);
}

void allreduce_bulk_f32_bf16(const DevChannel& ch, const float* in, __nv_bfloat16* out, size_t n, cudaStream_t st,
                             int blocks) {
  const size_t bytes = n * 4;
  // Each reduced slice must contain whole 16-byte units after conversion to bf16.
  constexpr uint32_t align = 2 * kScatterAlign;
  if (bytes % align || !bytes) die("comm: bulk all-reduce to bf16 of %zu bytes (a multiple of %u)", bytes, align);
  const uint32_t chunk = ch.cap & ~(align - 1);
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  auto kernel = wide_copy() ? allreduce_bulk_f32_bf16_kernel<true> : allreduce_bulk_f32_bf16_kernel<false>;
  kernel<<<blocks, kThreads, 0, st>>>(ch, (const uint4*)in, (uint2*)out, bytes, chunk);
  CUDA_CHECK(cudaGetLastError());
}

void reduce_scatter_bulk_bf16(const DevChannel& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n,
                              cudaStream_t st, int blocks) {
  const size_t bytes = n * 2;
  if (bytes % kScatterAlign) die("comm: bulk reduce-scatter of %zu bytes (a multiple of %u)", bytes, kScatterAlign);
  const size_t slice = bytes / kRanks;
  rs_bulk<true>(ch, in, slice, out, slice, 1, slice, st, blocks);
}

void reduce_scatter_bulk_f32(const DevChannel& ch, const float* in, float* out, size_t n, cudaStream_t st, int blocks) {
  const size_t bytes = n * 4;
  if (bytes % kScatterAlign) die("comm: bulk reduce-scatter of %zu bytes (a multiple of %u)", bytes, kScatterAlign);
  const size_t slice = bytes / kRanks;
  rs_bulk<false>(ch, in, slice, out, slice, 1, slice, st, blocks);
}

void reduce_scatter_rows_bf16(const DevChannel& ch, const __nv_bfloat16* in, size_t ld_in, __nv_bfloat16* out,
                              size_t ld_out, int rows, int cols, cudaStream_t st, int blocks) {
  rs_bulk<true>(ch, in, ld_in * 2, out, ld_out * 2, rows, (size_t)cols * 2, st, blocks);
}

void reduce_scatter_rows_f32(const DevChannel& ch, const float* in, size_t ld_in, float* out, size_t ld_out, int rows,
                             int cols, cudaStream_t st, int blocks) {
  rs_bulk<false>(ch, in, ld_in * 4, out, ld_out * 4, rows, (size_t)cols * 4, st, blocks);
}

void reduce_scatter_rows_f32_bf16(const DevChannel& ch, const float* in, size_t ld_in, __nv_bfloat16* out,
                                  size_t ld_out, int rows, int cols, cudaStream_t st, int blocks, int out_rows) {
  const uint32_t lim = out_rows < 0 ? (uint32_t)rows : (uint32_t)std::max(0, std::min(out_rows, rows));
  rs_bulk<false, true>(ch, in, ld_in * 4, out, ld_out * 2, rows, (size_t)cols * 4, st, blocks, lim);
}

void allgather_multi(const DevChannel& ch, const AgSeg* segs, int nseg, cudaStream_t st, int blocks) {
  if (nseg < 1 || nseg > kMaxAgSegs) die("comm: all-gather of %d segments (1 to %d)", nseg, kMaxAgSegs);
  AgArgs a{};
  a.nseg = nseg;
  for (int g = 0; g < nseg; ++g) {
    if (segs[g].bytes % 16 || !segs[g].bytes) die("comm: all-gather segment of %zu bytes (a multiple of 16)", segs[g].bytes);
    a.in[g] = (const uint8_t*)segs[g].in, a.out[g] = (uint8_t*)segs[g].out;
    a.out_stride[g] = segs[g].out_stride ? segs[g].out_stride : segs[g].bytes;
    if (a.out_stride[g] < segs[g].bytes || a.out_stride[g] % 16)
      die("comm: invalid all-gather stride %zu for %zu bytes", a.out_stride[g], segs[g].bytes);
    a.off[g + 1] = a.off[g] + segs[g].bytes;
  }
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  static const uint32_t ag_cap =
      std::getenv("DSGB10_AG_PIECE") ? (uint32_t)std::strtoul(std::getenv("DSGB10_AG_PIECE"), nullptr, 10) : (2u << 20);
  const uint32_t piece = std::min<uint32_t>(ch.cap, ag_cap ? ag_cap : ch.cap) & ~63u;
  auto kernel = wide_copy() ? allgather_multi_kernel<true> : allgather_multi_kernel<false>;
  kernel<<<blocks, kThreads, 0, st>>>(ch, a, piece ? piece : (ch.cap & ~63u));
  CUDA_CHECK(cudaGetLastError());
}

void alltoall_rows(const DevChannel& ch, const A2aSeg* segs, int nseg, int rows, cudaStream_t st, int blocks) {
  if (nseg < 1 || nseg > kMaxA2aSegs || rows < 1) die("comm: all-to-all of %d segments of %d rows", nseg, rows);
  A2aArgs a{};
  a.nseg = nseg, a.rows = rows;
  for (int g = 0; g < nseg; ++g) {
    const A2aSeg& e = segs[g];
    if (!e.rb || e.rb % 16 || e.ld_in % 16 || e.ld_out % 16 || e.rb > e.ld_in || e.rb > e.ld_out)
      die("comm: all-to-all segment of %zu-byte rows (strides %zu, %zu; multiples of 16)", e.rb, e.ld_in, e.ld_out);
    a.in[g] = (const uint8_t*)e.in, a.out[g] = (uint8_t*)e.out;
    a.ld_in[g] = e.ld_in, a.ld_out[g] = e.ld_out, a.rb[g] = e.rb;
    if (e.rb / 16 <= UINT32_MAX / size_t(rows)) a.upr[g] = FastDiv::make(uint32_t(e.rb / 16));
    if (e.rb > (SIZE_MAX - a.off[g]) / rows) die("comm: all-to-all stream size overflow");
    a.off[g + 1] = a.off[g] + (size_t)rows * e.rb;
  }
  blocks = blocks < 1 ? 1 : blocks > 48 ? 48 : blocks;
  alltoall_rows_kernel<<<blocks, kA2aThreads, 0, st>>>(ch, a, (ch.cap / kRanks) & ~63u);
  CUDA_CHECK(cudaGetLastError());
}

#ifdef DSGB10_COMM_TEST_HOOKS
void test_stall(uint32_t ns, int block, int piece, cudaStream_t st) {
  const TestStall t{ns, block, piece};
  CUDA_CHECK(cudaMemcpyToSymbolAsync(g_test_stall, &t, sizeof t, 0, cudaMemcpyHostToDevice, st));
  CUDA_CHECK(cudaStreamSynchronize(st));
}
#endif

void argmax_rows(const DevChannel& ch, const ArgMax* in, ArgMax* out, int rows, cudaStream_t st) {
  check_size(ch, rows * sizeof(ArgMax));
  argmax_kernel<<<1, 256, 0, st>>>(ch, in, out, rows);
  CUDA_CHECK(cudaGetLastError());
}

void argmax2_rows(const DevChannel& ch, const ArgMax2* in, ArgMax2* out, int rows, cudaStream_t st,
                  ArgMax2* raw_out) {
  check_size(ch, rows * sizeof(ArgMax2));
  argmax2_kernel<<<1, 256, 0, st>>>(ch, in, out, rows, raw_out);
  CUDA_CHECK(cudaGetLastError());
}

void markov_reduce_rows(const DevChannel& ch, const MarkovPkt* in, ArgMax2* cand_out, float* cf_grec_out, int cf_nd,
                        int cf_step, int rows, int vocab_part, cudaStream_t st) {
  check_size(ch, rows * sizeof(MarkovPkt));
  markov_reduce_kernel<<<1, 256, 0, st>>>(ch, in, cand_out, cf_grec_out, cf_nd, cf_step, rows, vocab_part);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace comm
