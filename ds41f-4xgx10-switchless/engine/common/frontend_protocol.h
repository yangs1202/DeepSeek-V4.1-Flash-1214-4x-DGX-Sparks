// Front-end <-> rank-0 protocol over a Unix stream socket: frame layouts (see docs/protocol.md).
// Every frame is a FrameHeader followed by `size` payload bytes: a fixed struct, then arrays.
// Little-endian, no padding between arrays. Plain C++, no CUDA.
#pragma once
#include <cstddef>
#include <cstdint>

namespace fe {

// This fork's own numbers, clear of upstream's (1, 2, ...). Version 1 is ambiguous: upstream v1.10 and this fork
// before it both say 1 and give SubmitFlags 32 and 64 other meanings, so neither side can tell them apart; both
// are refused at HELLO. Raise it with every change of a frame or a flag.
constexpr uint32_t kVersion = 0x0F000002;
constexpr const char* kDefaultSocket = "/tmp/dsgb10-engine.sock";

enum MsgType : uint16_t {
  // front-end -> rank 0
  kHello = 0x01,    // HelloFe
  kSubmit = 0x02,   // SubmitHeader, uint32 stop_ids[n_stop_ids], uint32 prompt[n_prompt]
  kCancel = 0x03,   // Cancel
  kRelease = 0x04,  // Release
  // rank 0 -> front-end
  kHelloEngine = 0x81,  // HelloEngine, char name[name_len]
  kTokens = 0x82,       // TokensHeader, uint32 ids[n], [float logprob[n]], [TopLogprob top[n * n_top]]
  kDone = 0x83,         // DoneHeader, char error[error_len], [SchedulerStats]
};

struct FrameHeader {
  uint32_t size;  // payload bytes after this header
  uint16_t type;  // MsgType
  uint16_t reserved;
};

struct HelloFe {
  uint32_t version;
  uint32_t reserved;
};

enum SubmitFlags : uint32_t {
  kFlagSeed = 1,      // use SubmitHeader::seed
  kFlagKeep = 2,      // keep the session's state after DONE
  kFlagLogprobs = 4,  // send logprobs in TOKENS
  // vision (docs/vision.md): after prompt[], uint32 n_images, ImageSpan spans[n_images], then the spans' rows,
  // bf16 [sum rows][5120] in span order. Only image requests set it; a text SUBMIT is unchanged.
  kFlagImages = 8,
  // copy drafts (docs/copy.md): the client's `prediction` as token ids: SubmitHeader::reserved of them follow
  // prompt[] (before the image part). Drafts only: the engine verifies every token. Only requests with a prediction
  // set it, and only a front-end started with --prediction; other SUBMITs are unchanged.
  kFlagPrediction = 16,
  kFlagSchedulerStats = 32,  // accept a SchedulerStats trailer in DONE
  // vision (sparse prefix skip): with kFlagImages, the image part inserts a 128-bit presence mask
  // (uint64_t present_lo, uint64_t present_hi) after ImageSpan[n_images] and carries BF16 rows only
  // for spans whose bit is 1. Spans with bit 0 are expected to fall inside the engine's reused KV prefix.
  kFlagImagesSparse = 64,
  // Cold-burst coalescing hint (2 bits): encoded by dsfront as min(in_flight + waiting - 1, 3), i.e. 0 for
  // C=1 (0.00 ms tax), 1 for >=2, 2 for >=3, 3 for >=4 concurrent requests. Bits 7..8 here: upstream's
  // 6..7 would overlap kFlagImagesSparse, which this fork moved to 64 to keep 32 for kFlagSchedulerStats.
  kFlagBurstShift = 7,
  kFlagBurstMask = 3u << 7,
};

static_assert(((kFlagKeep | kFlagSeed | kFlagLogprobs | kFlagImages | kFlagPrediction | kFlagSchedulerStats |
                kFlagImagesSparse) & kFlagBurstMask) == 0 && (kFlagSchedulerStats & kFlagImagesSparse) == 0,
              "SubmitFlags bits overlap");

// Capability bits carried in FrameHeader::reserved on kHelloEngine (0 on older engines, ignored by older front-ends).
enum EngineCaps : uint16_t {
  kCapSparseImages = 1,
};

// An image's span of the prompt: positions [start, start + rows), every id 129264 (<｜deepseek_image｜>);
// its rows (the encoder's: IMAGE_START, the aligner rows with IMAGE_NEW_LINE after each grid row,
// IMAGE_END) replace the token embeddings there, the span routes with ffn.gate.bias_vl and is dead to Engram.
struct ImageSpan {
  uint32_t start;
  uint32_t rows;
  uint64_t hash;  // of the image's bytes (logs)
};
constexpr int kImageDim = 5120;
constexpr uint32_t kMaxImages = 100;
constexpr uint32_t kMaxImageRows = 1100;
constexpr uint32_t kImageTokenId = 129264;

struct SubmitHeader {
  uint64_t req_id;           // unique per connection
  uint64_t session_id;       // state to continue or create; never 0
  uint64_t base_session_id;  // 0, or a resident session a new session may fork from (up to the LCP)
  uint64_t seed;
  float temperature;         // 0 = greedy
  float top_p;               // 1 = off
  uint32_t top_k;            // 0 = off
  uint32_t max_new_tokens;   // >= 1, already clamped to the context by the front-end
  uint32_t flags;            // SubmitFlags
  uint32_t n_top_logprobs;   // 0..20, with kFlagLogprobs
  uint32_t prefix_hint;      // prompt tokens the front-end expects to match the session (advisory)
  uint32_t n_stop_ids;       // ids that end generation (EOS is in here)
  uint32_t n_prompt;         // >= 1
  uint32_t reserved;         // kFlagPrediction: the prediction's token ids after prompt[]; else 0
};

struct Cancel {
  uint64_t req_id;
};

struct Release {
  uint64_t session_id;
};

struct HelloEngine {
  uint32_t version;
  uint32_t max_context;   // prompt + output tokens per request
  uint32_t vocab_size;
  uint32_t eos_id;
  uint32_t max_sessions;  // resident sessions rank 0 can hold (advisory)
  uint32_t name_len;      // bytes of model/engine name that follow
};

enum TokensFlags : uint32_t {
  kTokLogprobs = 1,  // float logprob[n] follows the ids
  kTokTop = 2,       // TopLogprob top[n * n_top_logprobs] follows
};

struct TokensHeader {
  uint64_t req_id;
  uint32_t n;
  uint32_t flags;  // TokensFlags
};

struct TopLogprob {
  uint32_t id;
  float logprob;
};

enum DoneReason : uint32_t {
  kStop = 0,        // sampled a stop id (sent as the last token)
  kLength = 1,      // max_new_tokens reached
  kCancelled = 2,   // CANCEL
  kContext = 3,     // context window full
  kError = 4,       // rejected or failed; error text follows
  kNeedImages = 5,  // sparse image SUBMIT needed omitted rows (cached_tokens holds engine restart point q)
};

struct DoneHeader {
  uint64_t req_id;
  uint32_t reason;             // DoneReason
  uint32_t prompt_tokens;
  uint32_t cached_tokens;      // prompt tokens whose state was reused
  uint32_t completion_tokens;  // ids sent in TOKENS for this request
  uint64_t queue_us;           // SUBMIT received -> prefill start
  uint64_t prefill_us;         // prefill start -> first token
  uint64_t decode_us;          // first token -> DONE
  uint32_t error_len;
  uint32_t stats_len;  // 0 (legacy) or sizeof(SchedulerStats), after the error text
};

struct SchedulerStats {
  uint64_t prefill_wait_us;
  uint64_t decode_paused_us;
  uint32_t chunks;
  uint32_t tail_pairs;
};

static_assert(sizeof(FrameHeader) == 8);
static_assert(sizeof(HelloFe) == 8);
static_assert(sizeof(SubmitHeader) == 72);
static_assert(offsetof(SubmitHeader, temperature) == 32);
static_assert(offsetof(SubmitHeader, n_prompt) == 64);
static_assert(sizeof(HelloEngine) == 24);
static_assert(sizeof(TokensHeader) == 16);
static_assert(sizeof(TopLogprob) == 8);
static_assert(sizeof(ImageSpan) == 16);
static_assert(sizeof(DoneHeader) == 56);
static_assert(offsetof(DoneHeader, queue_us) == 24);
static_assert(sizeof(SchedulerStats) == 24);

}  // namespace fe
