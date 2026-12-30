// Standalone collectives on the ring: one kernel each, producer and consumer halves together.
// Each rank must call the same collectives in the same order. All are CUDA-graph capturable.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "comm/ring.h"

namespace comm {

// out = the sum of all ranks in fp32 in rank order (bit-identical on every rank).
// n elements; n * sizeof(element) must be a multiple of 16 and at most ch.cap. in and out may alias.
void allreduce_bf16(const DevChannel& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n, cudaStream_t st);
void allreduce_f32(const DevChannel& ch, const float* in, float* out, size_t n, cudaStream_t st);

// out = [in_0 | ... | in_(kRanks-1)], each nbytes (a multiple of 16). Above ch.cap it runs in
// pipelined chunks (16 blocks), e.g. Engram's packed row segments (engine/engram/engram.h).
void allgather(const DevChannel& ch, const void* in, void* out, size_t nbytes, cudaStream_t st);

// out = slice `rank` of the sum of all ranks (same order and rounding as the all-reduce): in
// has n elements on every rank, out n / kRanks. n * sizeof(element) must be a multiple of 16 * kRanks, at most ch.cap.
void reduce_scatter_bf16(const DevChannel& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n, cudaStream_t st);
void reduce_scatter_f32(const DevChannel& ch, const float* in, float* out, size_t n, cudaStream_t st);

// All-reduce of any size, bit-identical to allreduce_bf16/f32: chunks of up to ch.cap bytes, each a
// reduce-scatter followed by an all-gather of the reduced slices in one kernel.
// n * sizeof(element) must be a multiple of 16 * kRanks; in and out may alias.
void allreduce_bulk_bf16(const DevChannel& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n, cudaStream_t st,
                         int blocks = 16);
void allreduce_bulk_f32(const DevChannel& ch, const float* in, float* out, size_t n, cudaStream_t st, int blocks = 16);

// The same sums as allreduce_bulk_f32, rounded to bf16 (round to nearest even, as __float2bfloat16_rn) on the rank
// that reduces each slice, BEFORE the all-gather: out gets what allreduce_bulk_f32 followed by a conversion of every
// element gives, bit for bit, but the all-gather carries 2 bytes an element instead of 4 and nothing converts
// afterwards. n * 4 must be a multiple of 32 * kRanks; in and out must not overlap.
void allreduce_bulk_f32_bf16(const DevChannel& ch, const float* in, __nv_bfloat16* out, size_t n, cudaStream_t st,
                             int blocks = 16);

// Reduce-scatter of any size: in has n elements on every rank, kRanks slices (slice k for rank k),
// out gets this rank's slice summed as reduce_scatter_bf16/f32 does (bit-identical). Pipelined one
// deep in posts of up to ch.cap bytes (a piece of every slice each), in one kernel of `blocks`
// blocks. n * sizeof(element) must be a multiple of 16 * kRanks; out must not overlap in except at this rank's
// own slice (out == in + rank * n / kRanks works: each piece is read before its sum is written).
void reduce_scatter_bulk_bf16(const DevChannel& ch, const __nv_bfloat16* in, __nv_bfloat16* out, size_t n,
                              cudaStream_t st, int blocks = 16);
void reduce_scatter_bulk_f32(const DevChannel& ch, const float* in, float* out, size_t n, cudaStream_t st,
                             int blocks = 16);

// The same by rows of a column block: in is [kRanks * rows][ld_in] elements and slice k its rows
// [k rows, (k + 1) rows), columns [0, cols) (offset in to the block's first column); out is [rows][ld_out].
// cols * sizeof(element) must be a multiple of 16; the sums are those of reduce_scatter_bulk_*.
void reduce_scatter_rows_bf16(const DevChannel& ch, const __nv_bfloat16* in, size_t ld_in, __nv_bfloat16* out,
                              size_t ld_out, int rows, int cols, cudaStream_t st, int blocks = 16);
void reduce_scatter_rows_f32(const DevChannel& ch, const float* in, size_t ld_in, float* out, size_t ld_out, int rows,
                             int cols, cudaStream_t st, int blocks = 16);
void reduce_scatter_rows_f32_bf16(const DevChannel& ch, const float* in, size_t ld_in, __nv_bfloat16* out,
                                  size_t ld_out, int rows, int cols, cudaStream_t st, int blocks = 16,
                                  int out_rows = -1);

// All-gather of several buffers in one pipelined collective: for each segment, out = [in_0 | ... |
// in_(kRanks-1)] of `bytes` each (a multiple of 16). With out_stride, leave gaps between ranks.
// in may be out + rank * stride (in place). All destinations must be disjoint.
struct AgSeg {
  const void* in;
  void* out;
  size_t bytes;
  size_t out_stride = 0;  // bytes between rank starts, zero for packed output
};
constexpr int kMaxAgSegs = 10;
void allgather_multi(const DevChannel& ch, const AgSeg* segs, int nseg, cudaStream_t st, int blocks = 16);

// All-to-all by rows: slice k of each segment (rows [k rows, (k + 1) rows) of in, row stride ld_in
// bytes) goes to rank k, and rank k's slice for this rank lands at out + (k rows + r) ld_out. Rows are
// rb bytes (multiples of 16, as the strides). Per slice the segments form one stream, sent in posts of
// up to ch.cap bytes on the reduce-scatter's transport, in one kernel of 256-thread blocks.
struct A2aSeg {
  const void* in;
  size_t ld_in;
  void* out;
  size_t ld_out;
  size_t rb;
};
constexpr int kMaxA2aSegs = 4;
void alltoall_rows(const DevChannel& ch, const A2aSeg* segs, int nseg, int rows, cudaStream_t st, int blocks = 32);

#ifdef DSGB10_COMM_TEST_HOOKS
// Test only (ring_test's copy of this library; compiled out of the engine): for the launches that follow on st,
// block `block` of every pipelined reduce-scatter, all-to-all and multi-buffer all-gather stalls for ns after
// posting piece i + 1 and before reading piece i, at i = piece (negative: npieces - 4, where the short last
// piece reuses i's send buffer). ns 0: off. Waits for st.
void test_stall(uint32_t ns, int block, int piece, cudaStream_t st);
#endif

// Per row, the best (value, index) of all ranks: larger value wins, ties go to the lower index.
// For distributed argmax / Gumbel-max sampling over a vocab-split head. rows * 8 must be a multiple of 16.
struct ArgMax {
  float v;
  int i;
};
void argmax_rows(const DevChannel& ch, const ArgMax* in, ArgMax* out, int rows, cudaStream_t st);

// Per row, the top-2 distinct (score, id) pairs across all ranks (16 bytes = 1 uint4, always 16-byte aligned).
struct alignas(16) ArgMax2 {
  float v1, v2;
  int i1, i2;
};
void argmax2_rows(const DevChannel& ch, const ArgMax2* in, ArgMax2* out, int rows, cudaStream_t st,
                  ArgMax2* raw_out = nullptr);  // optional [rows][kRanks]

// Fused 16-byte Markov step packet: per-rank clean top-2 logits, local sum exp(v - v1), and packed 15-bit local IDs
// (bits 0..14 id1_local, bits 15..29 id2_local, bit 30 valid1, bit 31 valid2). Exchanges 16 B/row (same wire payload
// as ArgMax2), writes global top-2 ArgMax2 to cand_out, and populates cf_grec_out [kRanks][rows][cf_nd][4] directly.
struct alignas(16) MarkovPkt {
  float v1, v2, sumexp;
  uint32_t packed;
};
static_assert(sizeof(MarkovPkt) == 16 && alignof(MarkovPkt) == 16, "MarkovPkt");
void markov_reduce_rows(const DevChannel& ch, const MarkovPkt* in, ArgMax2* cand_out, float* cf_grec_out, int cf_nd,
                        int cf_step, int rows, int vocab_part, cudaStream_t st);

// Launch shape the collectives use (one 16-byte chunk per thread where possible). All blocks of a
// kernel that waits must be resident at once, hence at most 48 blocks.
int grid_for(size_t bytes);
int block_for(size_t bytes);

}  // namespace comm
