// Rank 0 as a server (serve.h, docs/protocol.md).
//
// Threads: the reader takes the front-end's frames (a new connection replaces the old one, whose
// requests then count as cancelled); the writer sends HELLO / TOKENS / DONE, so the engine never
// blocks on the socket; the engine (the caller's thread) runs the requests, every model call mirrored on
// the other ranks by a command (cmd.h).
//
// Scheduling (docs/batching.md, B1 and B2). A request's first run prefills its prompt into a session slot
// and sends its first token; then it decodes with the others, as many as there are slots, a row each
// per step (batch_loop), or alone through the speculative loop (with drafts). A request that comes while
// others decode pauses them (prefill first), if it can have a slot: a free one, one whose session no
// request uses, or, with time-slicing (--slice), the slot of the paused request whose turn comes last.
// While more requests decode than there are slots, they take turns of --slice tokens. One slot is B1:
// one request decodes at a time, and a new one pauses it.
//
// Sessions. Each slot's working state (window rings, compressor carries, compressed caches) belongs to
// one session, live there. Every other kept session lives in the store (state.cu): its compressed
// caches by pages, an end snapshot (the whole ring and the carries at its last position) and window
// snapshots (the ring's last 128 positions) at the end of its last prompt and every snap_every positions,
// thinned further back (keep_snap). A request continues from the longest common prefix p of the session's history and its prompt
// (at most n - 1: the last prompt position runs again for its logits), restarting at the largest
// position q <= p from which the state can be rebuilt exactly:
//   - live: the working ring still holds q - 127 .. q - 1 when q >= E - 128 (E: the history's end),
//     and a ratio-2 entry completing at an odd q finds q - 1's projection in the carry when q - 1 >= E - 16;
//   - the end snapshot: the same about its position;
//   - a window snapshot at s: q = s (s even) or s - 1 (no carry is kept with it, so q is even);
//   - otherwise q = 0.
// The compressed caches are per position and append-only: entries below q are kept as they are (in the
// working buffers, or loaded from the store's pages); entries from q on are rewritten as the prefill
// passes them, and no row reads an entry beyond its own position.
// The ring's entries are exact for positions [max(lo, w - 256), end) and the carries' for [max(clo,
// w - 16), end): lo is where the state's lineage begins (a restored snapshot's first position), w past
// the last position anything wrote (a queued step, rejected drafts, the draft module's block keys).
// The draft module's windows (DSpark) follow the ring: every snapshot and restart carries them.
//
// CED (ServeOptions::ced, docs/ced.md): a turn of at least 128 new positions (n - q >= 128) runs the
// encoder over them and replays the decoder over [n - 128, n) from fresh rings, so it needs only the
// encoder's state at q; a shorter one runs every layer (an exact continuation) and needs the decoder
// layers' rings too. Those are not valid everywhere: window snapshots taken inside a CED prefill hold
// the encoder's rings only (Session::enc_snaps), and the live rings are valid from dec_lo on (from the
// replay's first position after a CED turn; nowhere after a cancelled one). The draft module's windows
// are the decoder's: the replay seeds them, and the encoder's snapshots hold none.
//
// Kept sessions (docs/engine.md): a planned stop moves the sessions to the disk tier and every rank
// indexes its file (state.cu); this server writes their histories beside it (keep). The next start
// whose store reused those files reads them back in (load_kept), and the front-end's session ids find
// their sessions as before the stop.
#include "dspark/dspark.h"
#include "model/batch_cost.h"
#include "model/v18_flags.h"
#include "server/serve.h"
#include "server/copy.h"
#include "server/snap.h"
#include "server/weave.h"

#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iterator>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <utility>
#include <vector>

#include <cuda_profiler_api.h>

#include "common/check.h"
#include "model/nvtx.h"
#include "common/frontend_protocol.h"
#include "common/keepfile.h"

namespace srv {
namespace {

// Image rows plus room for a 1M-token prompt and framing; matches frontend/src/protocol.rs.
constexpr uint32_t kMaxFrame = fe::kMaxImages * fe::kMaxImageRows * fe::kImageDim * 2u + (8u << 20);
constexpr int kIoCpu = 12;

std::atomic<bool> g_stop{false};
bool g_prof = false;  // rank 0 opened nsys's capture range (--profile-from-req)
void on_signal(int) { g_stop = true; }

bool read_all(int fd, void* p, size_t n) {
  auto* b = static_cast<char*>(p);
  while (n > 0) {
    const ssize_t r = read(fd, b, n);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    b += r;
    n -= size_t(r);
  }
  return true;
}

bool write_all(int fd, const void* p, size_t n) {
  auto* b = static_cast<const char*>(p);
  while (n > 0) {
    const ssize_t r = write(fd, b, n);
    if (r < 0 && errno == EINTR) continue;
    if (r <= 0) return false;
    b += r;
    n -= size_t(r);
  }
  return true;
}

uint64_t us(double s) { return s > 0 ? uint64_t(s * 1e6) : 0; }

double unix_now() { return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(); }

// One front-end connection. Once it is closed or replaced its requests count as cancelled and frames
// for it are dropped; the descriptor closes with the last reference.
struct Conn {
  const int fd;
  std::atomic<bool> dead{false};
  bool hello = false;  // its HELLO was of our version (Io's reader only)
  std::mutex mu;
  std::set<uint64_t> cancel;  // CANCELs received (ids are per connection)
  explicit Conn(int f) : fd(f) {}
  ~Conn() { close(fd); }
  void kill() {
    if (!dead.exchange(true)) shutdown(fd, SHUT_RDWR);
  }
};
using ConnP = std::shared_ptr<Conn>;

struct Request {
  ConnP conn;
  fe::SubmitHeader h{};
  std::vector<int32_t> stop, prompt;
  double t_recv = 0;
  // vision (fe::kFlagImages): the image spans and their rows, bf16 [sum present rows][kImageDim]; empty for text
  std::vector<fe::ImageSpan> spans;
  uint64_t span_present_lo = ~0ull, span_present_hi = ~0ull;
  std::vector<uint16_t> img;
  std::vector<int32_t> pred;  // copy drafts (fe::kFlagPrediction): the client's prediction as token ids

  bool span_has_rows(size_t i) const {
    return i < 64 ? ((span_present_lo >> i) & 1ull) != 0 : (i < 128 && ((span_present_hi >> (i - 64)) & 1ull) != 0);
  }
  bool missing_image_rows(int q) const {
    for (size_t i = 0; i < spans.size(); ++i)
      if (weave::needs_image_rows(spans[i].start, spans[i].rows, q) && !span_has_rows(i)) return true;
    return false;
  }
};

struct Event {
  bool release = false;
  uint64_t session = 0;  // release
  Request rq;            // submit
};

// A frame: header, fixed struct, then arrays.
struct Frame {
  std::vector<char> buf;
  explicit Frame(uint16_t type, uint16_t reserved = 0) : buf(sizeof(fe::FrameHeader)) {
    const fe::FrameHeader h{0, type, reserved};
    std::memcpy(buf.data(), &h, sizeof h);
  }
  template <class T>
  Frame& add(const T* p, size_t n = 1) {
    const char* c = reinterpret_cast<const char*>(p);
    buf.insert(buf.end(), c, c + n * sizeof(T));
    return *this;
  }
  std::vector<char> take() {
    const uint32_t size = uint32_t(buf.size() - sizeof(fe::FrameHeader));
    std::memcpy(buf.data(), &size, sizeof size);
    return std::move(buf);
  }
};

class Io {
 public:
  Io(const std::string& path, std::vector<char> hello, int max_ctx)
      : path_(path), hello_(std::move(hello)), max_ctx_(max_ctx) {
    lfd_ = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (lfd_ < 0 || path.size() >= sizeof addr.sun_path) die("serve: cannot make the socket %s", path.c_str());
    std::memcpy(addr.sun_path, path.c_str(), path.size() + 1);
    unlink(path.c_str());
    const mode_t old = umask(0177);  // the socket is created 0600
    const int rc = bind(lfd_, reinterpret_cast<sockaddr*>(&addr), sizeof addr);
    umask(old);
    if (rc != 0 || listen(lfd_, 4) != 0) die("serve: cannot listen on %s: %s", path.c_str(), std::strerror(errno));
    chmod(path.c_str(), 0600);
    rd_ = std::thread([this] {
      pin_self(kIoCpu);
      reader();
    });
    wr_ = std::thread([this] {
      pin_self(kIoCpu);
      writer();
    });
  }
  ~Io() {
    stop_ = true;
    wcv_.notify_all();
    rd_.join();
    wr_.join();
    close(lfd_);
    unlink(path_.c_str());
  }
  bool pop(Event& e, int timeout_ms) {
    std::unique_lock<std::mutex> l(mu_);
    if (!cv_.wait_for(l, std::chrono::milliseconds(timeout_ms), [&] { return !ev_.empty(); })) return false;
    e = std::move(ev_.front());
    ev_.pop_front();
    return true;
  }
  // Only the server thread pops events. The reader appends to a deque, which
  // preserves element references. Do not keep the pointer across pop().
  const Request* next_submit() {
    std::lock_guard<std::mutex> l(mu_);
    for (const Event& e : ev_)
      if (!e.release && !e.rq.conn->dead) return &e.rq;
    return nullptr;
  }
  bool wait_submit_us(int timeout_us) {
    std::unique_lock<std::mutex> l(mu_);
    auto has = [&] {
      for (const Event& e : ev_)
        if (!e.release && !e.rq.conn->dead) return true;
      return false;
    };
    if (has()) return true;
    if (timeout_us <= 0) return false;
    return cv_.wait_for(l, std::chrono::microseconds(timeout_us), has);
  }
  void send(const ConnP& c, std::vector<char> f) {
    if (c->dead) return;
    {
      std::lock_guard<std::mutex> l(wmu_);
      out_.emplace_back(c, std::move(f));
    }
    wcv_.notify_one();
  }
  void done(const Request& rq, uint32_t reason, uint32_t cached, uint32_t sent, double t_start, double t_first,
            std::string err = "", fe::SchedulerStats stats = {}) {
    // cut short by the server's stop, an answer is an error to its client, not a finished one
    if (reason == fe::kCancelled && Io::stopping(rq)) reason = fe::kError, err = "the server is stopping";
    const double t_end = now_s();
    if (t_first <= 0) t_first = t_end;
    fe::DoneHeader d{};
    d.req_id = rq.h.req_id;
    d.reason = reason;
    d.prompt_tokens = rq.h.n_prompt;
    d.cached_tokens = cached;
    d.completion_tokens = sent;
    d.queue_us = us(t_start - rq.t_recv);
    d.prefill_us = us(t_first - t_start);
    d.decode_us = us(t_end - t_first);
    d.error_len = (uint32_t)err.size();
    if (rq.h.flags & fe::kFlagSchedulerStats) d.stats_len = sizeof stats;
    Frame frame(fe::kDone);
    frame.add(&d).add(err.data(), err.size());
    if (d.stats_len) frame.add(&stats);
    send(rq.conn, frame.take());
    if (!err.empty()) std::printf("serve: request %llu: %s\n", (unsigned long long)rq.h.req_id, err.c_str());
  }
  static bool cancelled(const Request& r) {
    if (r.conn->dead || g_stop) return true;  // a stopping server ends the request in flight
    std::lock_guard<std::mutex> l(r.conn->mu);
    return r.conn->cancel.count(r.h.req_id) > 0;
  }
  // the server's stop ends r, not its client or its front-end going away
  static bool stopping(const Request& r) {
    if (!g_stop || r.conn->dead) return false;
    std::lock_guard<std::mutex> l(r.conn->mu);
    return r.conn->cancel.count(r.h.req_id) == 0;
  }
  static void forget(const Request& r) {
    std::lock_guard<std::mutex> l(r.conn->mu);
    r.conn->cancel.erase(r.h.req_id);
  }

 private:
  void push(Event&& e) {
    {
      std::lock_guard<std::mutex> l(mu_);
      ev_.push_back(std::move(e));
    }
    cv_.notify_one();
  }

  // Check once in the reader. Invalid submits never block the scheduler or
  // cause per-token rescans of a prompt while it waits for capacity.
  std::string validate(const Request& rq) const {
    const auto& h = rq.h;
    const size_t n = rq.prompt.size();
    if (!n) return "empty prompt";
    if (n >= (size_t)max_ctx_)
      return "a prompt of " + std::to_string(n) + " tokens does not fit the context of " + std::to_string(max_ctx_);
    if (!h.session_id) return "session id 0";
    if (!h.max_new_tokens) return "max_new_tokens 0";
    if (rq.stop.size() > (size_t)kMaxStop) return "more than " + std::to_string(kMaxStop) + " stop ids";
    if (!(h.temperature >= 0.f) || !(h.top_p > 0.f && h.top_p <= 1.f)) return "bad sampling parameters";
    for (int32_t t : rq.prompt)
      if (t < 0 || t >= model::kVocab) return "token id out of range";
    size_t end = 0;
    for (const auto& span : rq.spans) {
      if (span.rows < 3 || span.start < end || (size_t)span.start + span.rows >= n) return "bad image span";
      end = (size_t)span.start + span.rows;
      for (size_t i = span.start; i < end; ++i)
        if ((uint32_t)rq.prompt[i] != fe::kImageTokenId) return "image span over a text token";
    }
    return {};
  }

  // One frame from c: false when the connection is to be closed.
  bool frame(const ConnP& c) {
    fe::FrameHeader h;
    if (!read_all(c->fd, &h, sizeof h) || h.size > kMaxFrame) return false;
    std::vector<char> p(h.size);
    if (!p.empty() && !read_all(c->fd, p.data(), p.size())) return false;
    if (h.type == fe::kHello) {
      fe::HelloFe hi;
      if (p.size() < sizeof hi) return false;
      std::memcpy(&hi, p.data(), sizeof hi);
      if (hi.version != fe::kVersion) {
        std::fprintf(stderr, "serve: front-end speaks version %u, not %u: deploy both from the same build\n", hi.version,
                     fe::kVersion);
        return false;
      }
      c->hello = true;
    } else if (!c->hello) {
      std::fprintf(stderr, "serve: front-end sent frame 0x%x before its HELLO\n", h.type);
      return false;
    } else if (h.type == fe::kSubmit) {
      Event e;
      Request& r = e.rq;
      if (p.size() < sizeof r.h) return false;
      std::memcpy(&r.h, p.data(), sizeof r.h);
      const size_t npred = (r.h.flags & fe::kFlagPrediction) ? r.h.reserved : 0;  // copy drafts: the prediction
      const size_t base = sizeof r.h + 4 * (size_t(r.h.n_stop_ids) + r.h.n_prompt + npred);
      if (!(r.h.flags & fe::kFlagImages)) {
        if ((r.h.flags & fe::kFlagImagesSparse) || p.size() != base) return false;
      } else if (p.size() < base + 4) {
        return false;
      }
      r.stop.resize(r.h.n_stop_ids);
      r.prompt.resize(r.h.n_prompt);
      const char* a = p.data() + sizeof r.h;
      if (!r.stop.empty()) std::memcpy(r.stop.data(), a, r.stop.size() * 4);
      if (!r.prompt.empty()) std::memcpy(r.prompt.data(), a + r.stop.size() * 4, r.prompt.size() * 4);
      if (npred) {
        r.pred.resize(std::min<size_t>(npred, 1u << 18));
        std::memcpy(r.pred.data(), a + (r.stop.size() + r.prompt.size()) * 4, r.pred.size() * 4);
        for (int32_t& t : r.pred)
          if (t < 0 || t >= model::kVocab) t = -1;  // never a draft
      }
      if (r.h.flags & fe::kFlagImages) {  // vision: n, the spans, [sparse present mask], their rows
        uint32_t ni = 0;
        std::memcpy(&ni, p.data() + base, 4);
        const bool sparse = (r.h.flags & fe::kFlagImagesSparse) != 0;
        const size_t mask_bytes = sparse ? 16 : 0;
        if (ni < 1 || ni > fe::kMaxImages || p.size() < base + 4 + ni * sizeof(fe::ImageSpan) + mask_bytes)
          return false;
        r.spans.resize(ni);
        std::memcpy(r.spans.data(), p.data() + base + 4, ni * sizeof(fe::ImageSpan));
        const uint64_t valid_lo = ni >= 64 ? ~0ull : ((1ull << ni) - 1ull);
        const uint64_t valid_hi = ni > 64 ? ((1ull << (ni - 64)) - 1ull) : 0ull;
        if (sparse) {
          std::memcpy(&r.span_present_lo, p.data() + base + 4 + ni * sizeof(fe::ImageSpan), 8);
          std::memcpy(&r.span_present_hi, p.data() + base + 4 + ni * sizeof(fe::ImageSpan) + 8, 8);
          if ((r.span_present_lo & ~valid_lo) || (r.span_present_hi & ~valid_hi)) return false;
        } else {
          r.span_present_lo = valid_lo;
          r.span_present_hi = valid_hi;
        }
        size_t rows = 0;
        for (size_t i = 0; i < r.spans.size(); ++i) {
          const auto& s = r.spans[i];
          if (s.rows < 3 || s.rows > fe::kMaxImageRows) return false;
          if (r.span_has_rows(i)) rows += s.rows;
        }
        const size_t off = base + 4 + ni * sizeof(fe::ImageSpan) + mask_bytes;
        if (p.size() != off + rows * fe::kImageDim * 2) return false;
        r.img.resize(rows * fe::kImageDim);
        if (!r.img.empty()) std::memcpy(r.img.data(), p.data() + off, r.img.size() * 2);
      }
      r.conn = c;
      r.t_recv = now_s();
      const std::string err = validate(r);
      if (!err.empty()) {
        done(r, fe::kError, 0, 0, r.t_recv, 0, err);
        forget(r);
      } else {
        push(std::move(e));
      }
    } else if (h.type == fe::kCancel) {
      fe::Cancel x;
      if (p.size() < sizeof x) return false;
      std::memcpy(&x, p.data(), sizeof x);
      std::lock_guard<std::mutex> l(c->mu);
      if (c->cancel.size() > 4096) c->cancel.clear();  // ids of requests long gone
      c->cancel.insert(x.req_id);
    } else if (h.type == fe::kRelease) {
      fe::Release x;
      if (p.size() < sizeof x) return false;
      std::memcpy(&x, p.data(), sizeof x);
      Event e;
      e.release = true;
      e.session = x.session_id;
      push(std::move(e));
    }  // other types are skipped
    return true;
  }

  void reader() {
    ConnP cur;
    while (!stop_) {
      pollfd fds[2] = {{lfd_, POLLIN, 0}, {cur ? cur->fd : -1, POLLIN, 0}};
      if (poll(fds, 2, 200) <= 0) continue;
      if (fds[0].revents & POLLIN) {
        const int fd = accept4(lfd_, nullptr, nullptr, SOCK_CLOEXEC);
        if (fd >= 0) {
          if (cur) cur->kill();  // the new front-end replaces the old one
          cur = std::make_shared<Conn>(fd);
          send(cur, hello_);
          std::printf("serve: front-end connected\n");
        }
        continue;
      }
      if (cur && fds[1].revents && !frame(cur)) {
        cur->kill();
        cur.reset();
        std::printf("serve: front-end disconnected\n");
      }
    }
    if (cur) cur->kill();
  }

  void writer() {
    for (;;) {
      std::pair<ConnP, std::vector<char>> f;
      {
        std::unique_lock<std::mutex> l(wmu_);
        wcv_.wait(l, [&] { return stop_ || !out_.empty(); });
        if (stop_) return;
        f = std::move(out_.front());
        out_.pop_front();
      }
      if (!f.first->dead && !write_all(f.first->fd, f.second.data(), f.second.size())) f.first->kill();
    }
  }

  std::string path_;
  std::vector<char> hello_;
  const int max_ctx_;
  int lfd_ = -1;
  std::atomic<bool> stop_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Event> ev_;
  std::mutex wmu_;
  std::condition_variable wcv_;
  std::deque<std::pair<ConnP, std::vector<char>>> out_;
  std::thread rd_, wr_;
};

struct Session {
  int h = 0;                   // the store's handle, the same on every rank
  int slot = -1;               // the slot whose working state is this session's (-1: none, the store's only)
  std::vector<int32_t> hist;   // the tokens whose state the session holds: positions [0, size)
  std::vector<fe::ImageSpan> img_spans;  // vision: image spans in hist (start, rows, hash) for exact prefix matching
  uint64_t used = 0;           // LRU clock
  int pe_snap = -1;            // the snapshot at its last prompt's end (when not a multiple of snap_every)
  int anchor = -1;             // one periodic fork window, local to this session and server run
  int lo = 0, clo = 0, w = 0;  // the live state's exact ranges (the comment at the top)
  int end_lo = 0, end_clo = 0, end_w = 0;  // the end snapshot's
  // CED: the decoder layers' rings hold valid positions from dec_lo on (kNever: none), the end
  // snapshot's from end_dec_lo on; window snapshots holding the encoder layers' rings only
  int dec_lo = 0, end_dec_lo = 0;
  std::vector<int> enc_snaps;
  double t_used = 0;  // unix time of its last request (kept sessions age out by it)
  // WARM (DSGB10_REUSE_EXACT): positions [0, pf) of the history hold what the prefill path computed (a cold
  // prefill's bits); from pf on they are the decode step's (generated tokens, a step of prompt rows)
  int pf = 0;
  // Advance live ring/carry bounds after a prefill chunk [pos, pos + rows).
  void prefilled(int pos, int rows) {
    weave::note_prefilled(w, clo, pos, rows, model::prefill_uses_local_pair(pos, rows, model::pf_local_pair()));
  }
};

// WARM: DSGB10_REUSE_EXACT=L (default 0: as before).
//   1: a prompt's short remainder (at most --small-rows positions after the restart point) runs through the prefill
//      path, not as a decode step. The step and the prefill sum in different orders, so the step's rerun of a
//      prefilled position left a state that is not the cold prefill's: the same request again (its whole prompt
//      reused but the last position) gave a different greedy text at close calls. With 1 it gives the cold text.
//   2: also, a request restarts only where every earlier position came from the prefill path (never inside or after
//      generated tokens, which the decode step computed), and where the turn runs as a cold prefill would (CED: at
//      least 128 positions before the prompt's end, when the prompt has 128). Then every reply is the cold reply of
//      its prompt, whatever the engine holds; a follow-up turn prefills the previous answer again.
// A time-sliced request's resume keeps the step (it reruns a position the step computed).
int reuse_exact() {
  static const int v = [] {
    const char* e = getenv("DSGB10_REUSE_EXACT");
    const int x = e ? atoi(e) : 0;
    if (x) std::printf("serve: DSGB10_REUSE_EXACT=%d\n", x);
    return x;
  }();
  return v;
}

// DSGB10_END_EARLY=1 (default 0: as before). A request that ends while others of its run go on (its stop id, its
// max_new_tokens, or its cancel seen) gets its DONE at that token, not when the run returns: its client's stream closes
// at once. Its session stays in flight until the run returns (finish() does the rest, unchanged), and from then on the
// next request that arrives pauses the run as an arrival does when a slot is free: the run returns, the ended requests'
// sessions are kept and their slots can be taken. No step's rows or arithmetic change; without an arrival nothing but
// the time of the DONE does.
bool end_early() {
  static const bool v = [] {
    const char* e = getenv("DSGB10_END_EARLY");
    const bool x = e && atoi(e) > 0;
    if (x) std::printf("serve: DSGB10_END_EARLY=1: a request's DONE goes out at the step where it ends\n");
    return x;
  }();
  return v;
}

// The server's index of a planned stop's kept sessions (keep(); keepfile.h: 0600 in a 0700 directory,
// whole or not at all): a header, then each session: id, handle, restart ranges, LRU clock and time,
// history, encoder-only snapshots.
constexpr char kSrvMagic[8] = {'D', 'S', 'G', 'B', '1', '0', 'S', '2'};
struct SrvHeader {
  char magic[8];
  uint64_t gen;  // the store's (state.cu): both indexes come from the same stop
  int64_t written;
  int32_t n_sess, next_h;
  uint64_t clock;
  uint64_t body_bytes, body_hash;
};

constexpr int kNever = 1 << 30;       // Session::dec_lo of rings that are valid nowhere

enum { kCold, kLive, kEnd, kSnap };
const char* const kHow[] = {"cold", "live", "end", "snapshot"};
struct Plan {
  int q = 0, how = kCold, snap = -1;
};

int lcp(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  const size_t n = std::min(a.size(), b.size());
  size_t i = 0;
  constexpr size_t block = 64;
  while (n - i >= block && std::memcmp(a.data() + i, b.data() + i, block * sizeof(a[0])) == 0) i += block;
  while (i < n && a[i] == b[i]) ++i;
  return (int)i;
}

// A run's time split for the log: host ms from its start to the prompt's tokens and state operations
// issued (and their GPU time), the chunks' GPU time (Model::prefill_split; rows: steps of run_rows), host
// ms from the first token to the decode command, and from it to the first sample.
struct Turn {
  double ops_ms = 0, ops_gpu_ms = 0, rows_ms = 0, tail_ms = 0, dec1_ms = -1;
  float pf[4] = {};
  int chunks = 0;
  uint32_t tail_pairs = 0;
  bool pending = false;  // the last chunk's split, read once the first token is out
  void add_split(const model::Model& m) {
    float f[4];
    m.prefill_split(f);
    for (int i = 0; i < 4; ++i) pf[i] += f[i];
  }
};

// A request from its start to its DONE. Between its runs (decode with the others, or alone) it waits in
// the turns; its next token to feed is out.back(), at position prompt + out - 1 (fed again if its KV is
// there already: the same values). A request whose session lost its slot resumes from the store: the
// prompt and the tokens sent so far, one row.
struct Flight {
  Request rq;
  model::Sampling sp;        // the seed fixed at the start: each run samples what one run would
  std::vector<int32_t> out;  // the tokens sent
  int q = 0;                 // the first run's restart point (DONE's cached tokens), its plan and split
  Plan pl;
  Turn tu;
  double t_start = 0, t_first = 0, t_paused = 0;
  double last_token_enqueue_s = 0.0;  // wall-clock timestamp of last token frame enqueued to frontend
  double paused_s = 0, resume_s = 0, dec_s = 0;  // waiting in turn, resuming (to each first token), decoding
  uint64_t prefill_wait_us = 0;
  weave::DecodeBudget decode_budget;
  fe::SchedulerStats stats() const { return {prefill_wait_us, us(paused_s), (uint32_t)tu.chunks, tu.tail_pairs}; }
  int slices = 0, decoded = 0, batched = 0;  // runs; tokens decoded, of them in batches
  DecodeEnd de;                      // the slices' drafts, summed
  double spec_tok = 1, spec_ms = 0;  // the drafts' rate (SpecRate) from slice to slice
  double t_done = 0;                 // DSGB10_END_EARLY: when its DONE went out inside its run (0: not yet), and its reason
  uint32_t why_done = 0;
  int turn = 0;  // tokens of its turn decoded so far, when the interleave cut the turn into several runs
  // Saved speculative continuation from the previous paused run (cleared on slot change/restore).
  int next_slot = -1, next_rows = 0, next_pos0 = 0;
  int32_t next_tok[model::ops::kSessTok] = {};
  void clear_cont() { next_slot = -1, next_rows = 0, next_pos0 = 0; }
};

int valid_cont(const Flight& f, int slot, int pos, int pos_end) {
  if (f.next_rows <= 1 || f.next_slot != slot || f.next_pos0 != pos) return 0;
  if (f.out.empty() || f.next_tok[0] != f.out.back()) return 0;
  const int max_r = std::min({f.next_rows, (int)model::ops::kSessTok, pos_end - pos});
  return max_r > 1 ? max_r : 0;
}

// A prompt read in progress (docs/batching.md, the prefill interleave): a flight's first run, or the resume
// of one whose session lost its slot, from its plan to its first token (Server::begin, chunk, end). Between
// its chunks its session is in flight and live in its slot with the history read so far, which is the state
// a cancelled read leaves: other requests' commands run in their own slots meanwhile, and a fork of it
// starts from what it has read.
struct Read : weave::Entry {
  Flight f;
  bool resume = false;
  std::vector<int32_t> cont;  // a resume's prompt: the request's, then the tokens sent so far
  Turn resumed;               // a resume's split (the log splits a request's first run)
  double t0 = 0;              // its start
  int q = 0;                  // the restart point: it reads [q, n)
  bool owns_images = false;   // this read installed image rows on the ranks
  int slot = -1;
  bool all_pf = true;
  int src_pf = 0;             // WARM: the source's prefill frontier
  model::SampleOut first{};   // the last chunk's sample
  int first_row = 0;
  bool first_emitted = false; // token 0 already sent to front-end before m_.drain() (packed prefill)
  float ops_gpu_ms = 0;       // its state operations' GPU time, read when another read took the marks
  double t_chunk = 0, idle_s = 0;  // when its last chunk ended; the time between its chunks, summed
  uint32_t pair_us_per_row = 8;  // initial TP4 estimate, updated from full-width encoder slices
  uint32_t layer_us_per_row = 4;  // the same for one layer (DSGB10_PF_ENGRAM_YIELD)
  uint64_t extra_decode_us = 0;
  bool replay_pending = false;     // CED encoder finished at n; awaiting separate replay-only phase
  bool replay_done = false;        // sampling phase completed (distinguishes cancel-before-replay from done)
  bool end_snap = false;           // endpoint snapshot at n was requested in encoder phase
  const std::vector<int32_t>& prompt() const { return resume ? cont : f.rq.prompt; }
  Turn& tu() { return resume ? resumed : f.tu; }
};

// b's drafts and steps added to a's (a request's decode slices)
void add(DecodeEnd& a, const DecodeEnd& b) {
  a.vsteps += b.vsteps, a.verified += b.verified, a.accepted += b.accepted;
  for (int r = 0; r <= model::ops::kDrafts; ++r) a.rows_hist[r] += b.rows_hist[r];
  for (int r = 0; r <= model::kMaxRows; ++r) a.gpu_ms[r] += b.gpu_ms[r], a.gpu_n[r] += b.gpu_n[r];
  if (b.gate_n) {
    a.gate_min = a.gate_n ? std::min(a.gate_min, b.gate_min) : b.gate_min;
    a.gate_max = a.gate_n ? std::max(a.gate_max, b.gate_max) : b.gate_max;
    a.gate_sum += b.gate_sum, a.gate_n += b.gate_n;
  }
}

class Server {
 public:
  Server(model::Model& m, comm::Ring& ring, Watchdog& wd, const ServeOptions& o, Io& io, size_t budget,
         size_t pool_budget)
      : m_(m), ring_(ring), wd_(wd), o_(o), io_(io), budget_(budget), pool_budget_(pool_budget), slot_(m.slots(), 0) {}

  // Requests let go after their session's last one ended first, then those that waited for a slot (when
  // one is there), then the front-end's frames, then the work in flight: with prompt reads in progress a
  // chunk of one and a run of the requests decoding in turn (weave), else a run (run).
  void loop() {
    bool serviced_event = false;
    while (!g_stop) {
      sweep();
      Event e;
      const bool should_yield = std::exchange(yield_decode_, false);
      bool suppress_run = false;
      if (owner_.active || pending_replay_serial_ != 0) {
        if (!nest()) weave();
        continue;
      }
      if (fair_deferred_) {
        fair_deferred_ = false;
        if (!reads_.empty()) {
          weave(true);
          continue;
        }
      }
      if (should_yield && !rot_.empty()) {
        grace_until_ = o_.weave_ms > 0 ? now_s() + 1e-3 * std::min(o_.weave_ms, 100) : 0;
        run();
        grace_until_ = 0;
        continue;
      }
      if (pf_due_first_on() && pf_deadline_on() && deadline_.pending && ws_.decode_due && !rot_.empty()) {
        if (run()) continue;
        ws_.ran();  // clear due so we fall through and service events/releases or blocked reads
        suppress_run = true;
      }
      // Allow an admission between pieces, but not an unbounded stream of
      // admissions ahead of reads that have already waited two targets.
      if (serviced_event && !reads_.empty() && !rot_.empty() && fair_weave()) {
        const double cutoff = now_s() - 2e-6 * pf_target_us();
        if (std::any_of(reads_.begin(), reads_.end(), [cutoff](const Read& r) { return r.t_chunk <= cutoff; })) {
          serviced_event = false;
          weave();
          continue;
        }
      }
      serviced_event = true;
      static const bool loop_serial_req =
          getenv("DSGB10_SERIAL_REQ") && atoi(getenv("DSGB10_SERIAL_REQ")) > 0;
      // With opt-in serial admission enabled, keep global FIFO fairness: an older waiter must be
      // considered before a same-session continuation moved into ready_.
      if (!loop_serial_req && !ready_.empty()) {
        admit(ready_.front());
        ready_.pop_front();
      } else if (!wait_.empty() && admit(wait_.front(), true)) {
        continue;
      } else if (!ready_.empty()) {
        admit(ready_.front());
        ready_.pop_front();
      } else if (io_.pop(e, rot_.empty() && reads_.empty() ? 250 : 0)) {
        if (e.release) {
          if (flying_.count(e.session)) later_.insert(e.session);
          else release(e.session);
        } else if (!e.rq.conn->dead) {  // a gone front-end's requests need no answer
          admit(e.rq);
        }
      } else if (!reads_.empty()) {
        serviced_event = false;
        weave();
      } else if (!suppress_run && !rot_.empty() && !run()) {
        // nothing was admissible: wait a moment instead of spinning on the same state. Only an event
        // can change it, and io_.pop above (non-blocking while the rotation holds requests) brings it.
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
    }
    // the stop ends what is paused or held with an error (Io::stopping): "the server is stopping"
    drain_owner_for_stop();
    sweep();
    for (std::deque<Request>* d : {&ready_, &held_, &wait_}) {
      for (const Request& rq : *d) io_.done(rq, fe::kCancelled, 0, 0, now_s(), 0), Io::forget(rq);
      d->clear();
    }
    if (owner_.active) die("serve: keep() reached with active prefill slice owner");
    keep();
    bcast(ring_, Cmd{});  // stop the other ranks
  }

  // The sessions an earlier run kept at its planned stop (keep), when the store reused that stop's
  // files (Model::state_kept: the same generation): their histories and ranges from o_.keep_index, which
  // goes once read, so that a crash from now on starts clean. Sessions it names that the store does not
  // hold on disk, or unused for keep_age_s, are dropped, and so are the store's sessions it does not name.
  void load_kept() {
    if (o_.keep_index.empty()) return;
    const double t0 = now_s();
    std::vector<uint8_t> f;
    std::string why;
    const bool got = keepfile::read_private(o_.keep_index, 16ull << 30, &f, &why);
    unlink(o_.keep_index.c_str());
    unlink((o_.keep_index + ".new").c_str());
    const uint64_t gen = m_.state_kept();
    std::map<uint64_t, Session> kept;
    SrvHeader hd{};
    if (got && f.size() >= sizeof hd) std::memcpy(&hd, f.data(), sizeof hd);
    if (!got) {
      // why: "" when there is none
    } else if (!gen) {
      why = "the store did not reuse its files";
    } else if (f.size() < sizeof hd || std::memcmp(hd.magic, kSrvMagic, sizeof kSrvMagic) != 0 || hd.gen != gen ||
               hd.body_bytes != f.size() - sizeof hd ||
               keepfile::fnv(f.data() + sizeof hd, hd.body_bytes) != hd.body_hash || hd.n_sess < 0) {
      why = "the index is not of the stop whose files the store reused";
    } else {
      keepfile::Reader r{f.data() + sizeof hd, (size_t)hd.body_bytes};
      const double wall = unix_now();
      for (int i = 0; i < hd.n_sess && r.ok; ++i) {
        const uint64_t id = r.get<uint64_t>();
        Session s;
        s.h = r.get<int32_t>(), s.pe_snap = r.get<int32_t>();
        s.end_lo = r.get<int32_t>(), s.end_clo = r.get<int32_t>(), s.end_w = r.get<int32_t>(), s.end_dec_lo = r.get<int32_t>();
        s.pf = r.get<int32_t>();
        s.used = r.get<uint64_t>();
        s.t_used = r.get<double>();
        const int nh = r.get<int32_t>(), ne = r.get<int32_t>(), ns = r.get<int32_t>();
        if (!r.ok || nh < 0 || nh > o_.max_ctx || ne < 0 || ne > 4096 || ns < 0 || ns > 4096) {
          r.ok = false;
          break;
        }
        s.hist.resize(nh);
        for (int32_t& t : s.hist) t = r.get<int32_t>();
        s.enc_snaps.resize(ne);
        for (int& e : s.enc_snaps) e = r.get<int32_t>();
        s.img_spans.resize(ns);
        for (fe::ImageSpan& sp : s.img_spans) {
          sp.start = r.get<uint32_t>();
          sp.rows = r.get<uint32_t>();
          sp.hash = r.get<uint64_t>();
        }
        bool ok = r.ok && id && !kept.count(id) && s.h > 0 && wall - s.t_used <= o_.keep_age_s;
        for (const int32_t t : s.hist) ok = ok && t >= 0 && t < model::kVocab;
        const model::Model::StateInfo si = m_.state_info(s.h);
        ok = ok && si.on_disk && si.saved <= nh && si.end_pos <= nh;
        for (const auto& [k, x] : kept) ok = ok && x.h != s.h;
        s.lo = s.clo = s.w = s.dec_lo = 0;  // nothing is live
        if (ok) kept.emplace(id, std::move(s));
      }
      if (!r.ok || r.at != r.n) {
        kept.clear();
        why = "the index is damaged";
      }
    }
    // the store's sessions that no kept session names go
    std::vector<StateOp> v;
    std::set<int> named;
    for (const auto& [id, s] : kept) named.insert(s.h);
    int top = 0;
    for (const int h : m_.state_sessions()) {
      top = std::max(top, h);
      if (!named.count(h)) v.push_back({kStFree, h, 0, 0});
    }
    if (!v.empty()) state(v);
    next_h_ = std::max({next_h_, top + 1, kept.empty() ? 0 : hd.next_h});
    for (auto& [id, s] : kept) clock_ = std::max(clock_, s.used);
    size_t positions = 0;
    for (const auto& [id, s] : kept) positions += s.hist.size();
    if (!kept.empty()) clock_ = std::max<uint64_t>(clock_, hd.clock);
    sess_.insert(std::make_move_iterator(kept.begin()), std::make_move_iterator(kept.end()));
    if (!why.empty() || !sess_.empty() || !v.empty())
      std::printf("serve: kept sessions: %zu back (%zu positions, %.2f GiB on disk), %zu of the store's dropped, in %.1f ms%s%s\n",
                  sess_.size(), positions, m_.state_disk_bytes() / 1073741824.0, v.size(), 1e3 * (now_s() - t0),
                  why.empty() ? "" : "; ", why.c_str());
  }

 private:
  // Every rank: c's state operations, then c (rank 0's part of c.op is the caller's). c carries the
  // sessions live in the slots, which the store keeps (pinned).
  void issue(Cmd& c) {
    WatchdogGuard wg(wd_);
    for (size_t s = 0; s < slot_.size(); ++s) {
      const auto it = slot_[s] ? sess_.find(slot_[s]) : sess_.end();
      c.live[s] = it == sess_.end() ? 0 : it->second.h;
      if (!slot_[s] && (int)s != c.slot && (int)s != c.slot2) c.empty |= 1u << s;
    }
    bcast(ring_, c);
    apply_ops(m_, c);
  }
  // State operations on every rank, in commands of kMaxOps.
  void state(const std::vector<StateOp>& v) {
    for (size_t i = 0; i < v.size(); i += kMaxOps) {
      Cmd c{};
      c.op = kCmdState;
      c.n_ops = (int)std::min<size_t>(kMaxOps, v.size() - i);
      std::copy(v.begin() + i, v.begin() + i + c.n_ops, c.ops);
      issue(c);
    }
  }
  // A planned stop (SIGTERM): the sessions kept for the next start (load_kept; docs/engine.md). The slots'
  // sessions' states go to the store; sessions unused for keep_age_s are freed; those in device memory
  // are spilled to the disk tier, the most recently used first, as far as keep_bytes goes (the rest
  // freed); then every rank syncs its file and writes its index (kStKeep), and this server the kept
  // sessions' histories with the same generation. Spilling may drop the file's least recently used
  // sessions to make room (forget_evicted).
  void keep() {
    if (!o_.keep_bytes || o_.keep_index.empty()) return;
    const double t0 = now_s(), wall = unix_now();
    for (int s = 0; s < (int)slot_.size(); ++s) persist_slot(s, true);
    std::vector<StateOp> v;
    std::vector<std::pair<uint64_t, uint64_t>> ram;  // (used, id): the sessions in device memory
    int old = 0, before = 0;
    for (auto it = sess_.begin(); it != sess_.end();) {
      if (wall - it->second.t_used > o_.keep_age_s) {
        v.push_back({kStFree, it->second.h, 0, 0});
        it = sess_.erase(it);
        ++old;
        continue;
      }
      if (m_.state_info(it->second.h).on_disk) ++before;
      else ram.emplace_back(it->second.used, it->first);
      ++it;
    }
    std::sort(ram.rbegin(), ram.rend());
    size_t bytes = 0;
    int spilled = 0, freed = 0;
    for (const auto& [used, id] : ram) {
      const Session& s = sess_.at(id);
      const size_t b = m_.state_info(s.h).bytes;
      if (bytes + b <= o_.keep_bytes) {
        v.push_back({kStSpill, s.h, 0, 0});
        bytes += b, ++spilled;
      } else {
        v.push_back({kStFree, s.h, 0, 0});
        sess_.erase(id);
        ++freed;
      }
    }
    state(v);
    forget_evicted();  // dropped from the file to make room
    uint64_t gen = rng_();
    gen += !gen;
    state({{kStKeep, -1, (int32_t)(uint32_t)gen, (int32_t)(uint32_t)(gen >> 32)}});
    const double t1 = now_s();
    std::vector<uint8_t> f(sizeof(SrvHeader));
    using keepfile::put;
    int n = 0;
    for (const auto& [id, s] : sess_) {
      if (!m_.state_info(s.h).on_disk) continue;
      ++n;
      put<uint64_t>(f, id), put<int32_t>(f, s.h), put<int32_t>(f, s.pe_snap);
      put<int32_t>(f, s.end_lo), put<int32_t>(f, s.end_clo), put<int32_t>(f, s.end_w), put<int32_t>(f, s.end_dec_lo);
      put<int32_t>(f, s.pf);
      put<uint64_t>(f, s.used), put<double>(f, s.t_used);
      put<int32_t>(f, (int32_t)s.hist.size()), put<int32_t>(f, (int32_t)s.enc_snaps.size()),
          put<int32_t>(f, (int32_t)s.img_spans.size());
      for (const int32_t t : s.hist) put<int32_t>(f, t);
      for (const int e : s.enc_snaps) put<int32_t>(f, e);
      for (const fe::ImageSpan& sp : s.img_spans)
        put<uint32_t>(f, sp.start), put<uint32_t>(f, sp.rows), put<uint64_t>(f, sp.hash);
    }
    SrvHeader hd{};
    std::memcpy(hd.magic, kSrvMagic, sizeof kSrvMagic);
    hd.gen = gen, hd.written = (int64_t)unix_now(), hd.n_sess = n, hd.next_h = next_h_, hd.clock = clock_;
    hd.body_bytes = f.size() - sizeof hd;
    hd.body_hash = keepfile::fnv(f.data() + sizeof hd, hd.body_bytes);
    std::memcpy(f.data(), &hd, sizeof hd);
    std::string why;
    const bool ok = keepfile::write_atomic(o_.keep_index, f.data(), f.size(), &why);
    std::printf("serve: kept sessions: %d for the next start (%d on disk before, %d spilled now: %.2f GiB; %d freed past "
                "%.1f GiB, %d unused for %.0f days), the ranks' files synced and indexed in %.2f s; histories %.1f KiB "
                "in %.1f ms%s%s\n",
                ok ? n : 0, before, spilled, bytes / 1073741824.0, freed, o_.keep_bytes / 1073741824.0, old,
                o_.keep_age_s / 86400, t1 - t0, f.size() / 1024.0, 1e3 * (now_s() - t1), ok ? "" : ": NOT WRITTEN, ",
                why.c_str());
  }

  // Operations that move session x's working state (its slot's) into the store: its compressed caches as
  // far as its history goes, and its end snapshot. They act on its slot (the command's).
  void persist_ops(Session& x, std::vector<StateOp>& v) {
    const int E = (int)x.hist.size();
    const model::Model::StateInfo info = m_.state_info(x.h);
    if (info.saved < E) v.push_back({kStSave, x.h, info.saved, E});
    if (info.end_pos != E) {
      v.push_back({kStSnapEnd, x.h, E, 0});
      x.end_lo = x.lo, x.end_clo = x.clo, x.end_w = x.w, x.end_dec_lo = x.dec_lo;
    }
  }
  // Slot s's session's state into the store, in a command of its own acting on s; `free`: the slot is let
  // go (its session then lives in the store only).
  void persist_slot(int s, bool free) {
    Session* x = slot_[s] ? find(slot_[s]) : nullptr;
    if (free) {
      slot_[s] = 0;
      if (x) x->slot = -1;
    }
    if (!x) return;
    std::vector<StateOp> v;
    persist_ops(*x, v);
    if (v.empty()) return;
    Cmd c{};
    c.op = kCmdState;
    c.slot = s;
    c.n_ops = (int)v.size();
    std::copy(v.begin(), v.end(), c.ops);
    issue(c);
  }
  void release(uint64_t id) {
    const auto it = sess_.find(id);
    if (it == sess_.end()) return;
    state({{kStFree, it->second.h, 0, 0}});
    if (it->second.slot >= 0) slot_[it->second.slot] = 0;
    sess_.erase(it);
  }
  // Session s's window snapshots that keep_snap no longer keeps at its history's end, dropped (not the
  // one at its last prompt's end).
  void thin(Session& s) {
    if (!o_.snap_thin) return;
    const int E = (int)s.hist.size();
    auto gone = [&](int sn) { return sn != s.pe_snap && !keep_snap(sn, E, o_.snap_every, s.anchor); };
    std::vector<StateOp> v;
    for (const int sn : m_.state_info(s.h).snaps)
      if (gone(sn)) v.push_back({kStDropSnap, s.h, sn, 0});
    s.enc_snaps.erase(std::remove_if(s.enc_snaps.begin(), s.enc_snaps.end(), gone), s.enc_snaps.end());
    if (!v.empty()) state(v);
  }
  uint64_t resident_fork(const std::vector<int32_t>& prompt, const std::set<uint64_t>& keep, int need) const {
    const int n = (int)prompt.size();
    int best = 8191;  // require at least one full 8K chunk saved
    uint64_t id = 0;
    for (const auto& [sid, s] : sess_) {
      if (!s.img_spans.empty() || flying_.count(sid) || keep.count(sid) || (int)s.hist.size() <= best) continue;
      const int p = std::min(lcp(s.hist, prompt), n - 1);
      if (p <= best || m_.state_info(s.h).on_disk) continue;
      // An idle fixed slot can still hold a usable prefill window. The
      // ordinary fork path persists or transfers that slot after selection.
      const bool live = s.slot >= 0 && !m_.kv_pool() && fits(s.slot, need);
      const int q = choose(s, live, p, n).q;
      if (q > best) best = q, id = sid;
      if (best == n - 1) break;
    }
    return id;
  }

  // Sessions the store evicted to make room (an operation found its pool full) are gone here too.
  void forget_evicted() {
    for (const int h : m_.state_evicted())
      for (auto it = sess_.begin(); it != sess_.end(); ++it)
        if (it->second.h == h) {
          std::printf("serve: session %016llx evicted to make room\n", (unsigned long long)it->first);
          if (it->second.slot >= 0) slot_[it->second.slot] = 0;
          sess_.erase(it);
          break;
        }
  }
  // Least recently used sessions out until the store fits the budget: spilled to the disk tier (one live
  // in a slot saved first, and the slot let go), or freed without one. Sessions in flight stay.
  void evict(uint64_t keep) {
    const bool disk = m_.state_disk_capacity() > 0;
    std::vector<StateOp> v;
    std::vector<uint64_t> out;
    size_t bytes = m_.state_bytes(), live = m_.kv_bytes();
    while (bytes > budget_ || bytes + live > pool_budget_) {
      auto victim = sess_.end();
      for (auto it = sess_.begin(); it != sess_.end(); ++it)
        if (it->first != keep && !flying_.count(it->first) && std::find(out.begin(), out.end(), it->first) == out.end() &&
            (victim == sess_.end() || it->second.used < victim->second.used) &&
            !(disk && m_.state_info(it->second.h).on_disk))
          victim = it;
      if (victim == sess_.end()) break;
      const size_t b = m_.state_info(victim->second.h).bytes;
      std::printf("serve: %s session %016llx (%.1f MiB, %zu positions)\n", disk ? "spill" : "evict",
                  (unsigned long long)victim->first, b / 1048576.0, victim->second.hist.size());
      bytes -= std::min(bytes, b);
      if (victim->second.slot >= 0) live -= std::min(live, m_.kv_bytes(victim->second.slot));
      if (disk) {
        if (victim->second.slot >= 0) persist_slot(victim->second.slot, true);  // what it holds live goes with it
        v.push_back({kStSpill, victim->second.h, 0, 0});
        out.push_back(victim->first);
        continue;
      }
      v.push_back({kStFree, victim->second.h, 0, 0});
      if (victim->second.slot >= 0) slot_[victim->second.slot] = 0;
      sess_.erase(victim);
    }
    if (!v.empty()) state(v);
    forget_evicted();  // dropped from the disk tier to make room
  }
  // Clamp common prefix p so it never reuses across mismatched or partial image spans
  // (identical image placeholder token IDs can represent different images).
  static int clamp_image_prefix(int p, const std::vector<fe::ImageSpan>& a_spans,
                                const std::vector<fe::ImageSpan>& b_spans) {
    if (a_spans.empty() && b_spans.empty()) return p;
    size_t ia = 0, ib = 0;
    while (true) {
      const bool a_in = ia < a_spans.size() && (int)a_spans[ia].start < p;
      const bool b_in = ib < b_spans.size() && (int)b_spans[ib].start < p;
      if (!a_in && !b_in) break;
      if (a_in != b_in) {
        p = std::min(p, (int)(a_in ? a_spans[ia].start : b_spans[ib].start));
        break;
      }
      const fe::ImageSpan& a = a_spans[ia];
      const fe::ImageSpan& b = b_spans[ib];
      if (a.start != b.start || a.rows != b.rows || a.hash != b.hash) {
        p = std::min(p, (int)std::min(a.start, b.start));
        break;
      }
      if ((int)(a.start + a.rows) > p) {
        p = std::min(p, (int)a.start);
        break;
      }
      ++ia;
      ++ib;
    }
    return p;
  }

  // A request's session (or a fork's base) that was spilled comes back to the store before its plan
  // sees it. The slots' sessions stay where they are (every command pins them).
  void unspill(const fe::SubmitHeader& h, const std::vector<int32_t>& prompt,
               const std::vector<fe::ImageSpan>& spans) {
    Session* x = find(h.session_id);
    uint64_t id = h.session_id;
    if (!x && h.base_session_id) x = find(h.base_session_id), id = h.base_session_id;
    if (!x) return;
    const model::Model::StateInfo si = m_.state_info(x->h);
    if (!si.on_disk) return;
    // Disk metadata gives an upper bound. Re-plan after a possibly partial restore.
    const int n = (int)prompt.size();
    const int common = clamp_image_prefix(std::min(lcp(x->hist, prompt), n - 1), x->img_spans, spans);
    Plan window;
    const Plan desired = choose(*x, false, common, n, &window);
    if (desired.q == 0) return;
    int window_limit = -1;
    int preferred_snap = -1;
    bool window_first = false;
    if (spans.empty() && x->img_spans.empty()) {
      window_limit = std::min(common, n - (o_.ced ? kReplay : 1));
      preferred_snap = window.snap;
      window_first = desired.how == kSnap;
    }
    const double t0 = now_s();
    state({{window_first ? kStUnspillWindowFirst : kStUnspill, x->h, window_limit, preferred_snap}});
    m_.drain();
    std::printf("serve: session %016llx restored %.1f of %.1f MiB from disk, %zu positions, in %.1f ms\n",
                (unsigned long long)id, m_.state_info(x->h).bytes / 1048576.0, si.disk_bytes / 1048576.0,
                x->hist.size(), 1e3 * (now_s() - t0));
    forget_evicted();
  }

  // The earliest position a restart of s could start from (its snapshots, its end), for the log; -1:
  // none
  int first_restart(const Session& s) const {
    const model::Model::StateInfo info = m_.state_info(s.h);
    int r = info.end_pos;
    for (const int sn : info.snaps) {
      const int q = sn & 1 ? sn - 1 : sn;
      if (r < 0 || q < r) r = q;
    }
    return r;
  }

  // The restart point for continuing session s (its state live or stored) after a common prefix of p,
  // for a prompt of n positions.
  Plan choose(const Session& s, bool live, int p, int n, Plan* best_window = nullptr) const {
    Plan best;
    const model::Model::StateInfo info = m_.state_info(s.h);
    p = live ? p : std::min(p, info.saved);  // a stored session's compressed caches go as far as its pages
    const int lvl = reuse_exact();
    if (lvl >= 2) p = std::min(p, s.pf);  // WARM: never from positions the decode step computed
    auto consider = [&](int q, int how, int snap) {
      if (q > best.q) best = Plan{q, how, snap};
    };
    // CED: a restart at q leaving fewer than 128 positions needs the decoder's rings valid at q
    // (WARM level 2: and a prompt of 128 or more always runs CED, as its cold prefill does)
    auto usable = [&](int q, bool dec_ok) {
      if (!o_.ced) return true;
      if (lvl >= 2) return n - q >= kReplay || (dec_ok && n < kReplay);
      return n - q >= kReplay || dec_ok;
    };
    // with the ring and the carries as they were at position `end` (exact for [max(lo, w - 256), end)
    // and [max(clo, w - 16), end)), at most at `cap`
    auto from_ring = [](int end, int cap, int lo, int clo, int w) {
      return weave::ring_restart(end, cap, lo, clo, w);
    };
    // CED: else the latest restart that replays the decoder
    auto ring = [&](int end, int lo, int clo, int w, int dec_lo) {
      const int q = from_ring(end, p, lo, clo, w);
      return q < 0 || usable(q, std::max(0, q - 127) >= dec_lo) ? q
                                                                 : from_ring(end, std::min(p, n - kReplay), lo, clo, w);
    };
    if (live) consider(ring((int)s.hist.size(), s.lo, s.clo, s.w, s.dec_lo), kLive, -1);
    if (info.end_pos >= 0) consider(ring(info.end_pos, s.end_lo, s.end_clo, s.end_w, s.end_dec_lo), kEnd, -1);
    for (const int sn : info.snaps) {
      const int q = sn & 1 ? sn - 1 : sn;
      if (q <= p && usable(q, std::find(s.enc_snaps.begin(), s.enc_snaps.end(), sn) == s.enc_snaps.end())) {
        consider(q, kSnap, sn);
        if (best_window && q > best_window->q) *best_window = Plan{q, kSnap, sn};
      }
    }
    return best;
  }

  void tokens_burst(const Request& rq, const int32_t* ids, int count) {
    if (count <= 0) return;
    const fe::TokensHeader t{rq.h.req_id, (uint32_t)count, 0u};
    Frame f(fe::kTokens);
    f.add(&t);
    for (int j = 0; j < count; ++j) {
      const uint32_t id = (uint32_t)ids[j];
      f.add(&id);
    }
    io_.send(rq.conn, f.take());
  }

  static bool tokens_burst_on() {
    static const bool on = !getenv("DSGB10_TOKENS_BURST") || atoi(getenv("DSGB10_TOKENS_BURST")) != 0;
    return on;
  }

  void tokens(const Request& rq, const model::SampleOut& o, int row) {
    if (o.row[row].flags & (model::ops::kSampNumerical | model::ops::kSampApprox)) {
      std::fprintf(stderr, "ERROR: refused to emit uncertified/numerical token for req=%llu (flags=0x%x)\n",
                   (unsigned long long)rq.h.req_id, o.row[row].flags);
      return;
    }
    const bool lp = rq.h.flags & fe::kFlagLogprobs;
    const int nt = lp ? std::min<int>({(int)rq.h.n_top_logprobs, model::ops::kTopLogprobs, o.n_top}) : 0;
    const fe::TokensHeader t{rq.h.req_id, 1, (lp ? fe::kTokLogprobs : 0u) | (nt ? fe::kTokTop : 0u)};
    const uint32_t id = (uint32_t)o.row[row].token;
    Frame f(fe::kTokens);
    f.add(&t).add(&id);
    if (lp) f.add(&o.row[row].logprob);
    for (int k = 0; k < nt; ++k) {
      const fe::TopLogprob x{(uint32_t)o.top_id[row][k], o.top_lp[row][k]};
      f.add(&x);
    }
    io_.send(rq.conn, f.take());
  }

  bool can_start(const Request& rq) const {
    const int need = need_clamped(rq);
    if (!m_.kv_pool()) {
      const auto it = sess_.find(rq.h.session_id);
      if (it != sess_.end() && it->second.slot >= 0 && fits(it->second.slot, need)) return true;
    }
    return pick_slot({}, need) >= 0;
  }

  // The capacity queue is FIFO. Only its head can stay put. A busy session
  // moves to its own queue regardless of free capacity.
  bool admit(Request& pending, bool waiting = false) {
    const bool cancelled = Io::cancelled(pending);
    const bool busy = flying_.count(pending.h.session_id);
    // Opt-in (DSGB10_SERIAL_REQ=1): queue a new request while any flight is active so a second
    // request's prefill cannot contend with the active request's decode. Off by default because it
    // trades concurrent serving for per-stream latency/wall time under long-context contention.
    static const bool serial_req = getenv("DSGB10_SERIAL_REQ") && atoi(getenv("DSGB10_SERIAL_REQ")) > 0;
    const bool blocked = serial_req && !flying_.empty();
    if (!cancelled && !busy && ((!waiting && m_.kv_pool() && !wait_.empty()) || !can_start(pending) || blocked)) {
      if (waiting) return false;
      if (m_.kv_pool()) std::printf("kvpool: wait need=%d used=%d queue=%zu\n",
                                    need_clamped(pending), pool_used(), wait_.size() + 1);
      wait_.push_back(std::move(pending));
      return true;
    }
    // A one-token request can finish synchronously in start().
    Request rq = std::move(pending);
    if (waiting) wait_.pop_front();
    if (cancelled) {
      io_.done(rq, fe::kCancelled, 0, 0, now_s(), 0);
      Io::forget(rq);
    } else if (busy) held_.push_back(std::move(rq));
    else start(std::move(rq));
    return true;
  }

  void start(Request&& rq) {
    Flight f;
    f.rq = std::move(rq);
    const fe::SubmitHeader& h = f.rq.h;
    f.t_start = now_s();
    f.sp.temperature = h.temperature;
    f.sp.top_p = h.top_p;
    // couple (DSGB10_GSAMPLE): the Gumbel-path bit rides in top_k (model.h); without the variable this is the old value
    // (a top-k of 2^30 or more keeps every token either way)
    f.sp.top_k = model::gsample_top_k((int32_t)std::min<uint32_t>(h.top_k, (1u << 30) - 1), h.temperature, h.top_p,
                                      (h.flags & fe::kFlagSeed) != 0);
    f.sp.n_top = (h.flags & fe::kFlagLogprobs) ? (int32_t)std::min<uint32_t>(h.n_top_logprobs, model::ops::kTopLogprobs) : 0;
    // stack4: a request that wants logprobs keeps the full head (the certified head gives the argmax, not the partition sum)
    if ((h.flags & fe::kFlagLogprobs) && f.sp.n_top < 1) f.sp.n_top = 1;
    {  // stack4 (DSGB10_FORCE_NTOP, measurement only): every request's rows carry their top logprobs in SampleOut (the step log)
      static const int force_ntop = getenv("DSGB10_FORCE_NTOP") ? atoi(getenv("DSGB10_FORCE_NTOP")) : 0;
      if (force_ntop > 0) f.sp.n_top = std::min(force_ntop, (int)model::ops::kTopLogprobs);
    }
    f.sp.seed = (h.flags & fe::kFlagSeed) ? h.seed : rng_();
    flying_.insert(h.session_id);
    reads_.emplace_back();
    const auto it = std::prev(reads_.end());
    it->f = std::move(f);
    if (!begin(*it, {})) {
      reads_.erase(it);
      return;
    }
    if (parked_.active) {  // DSGB10_PF_NEST: only a read that fits the side buffers runs before the chunk goes on
      if (!nestable(*it)) return;
      nest_serial_ = it->serial;
      nest_new_ = it->n - it->q;
    } else if (tp8_pf_pair127_on() && rot_.empty() &&
               weave::can_interleave(o_.weave_ms, o_.ced, it->owns_images)) {
      const int max_pack = tp8_pf_pack4_on() ? model::Model::kMaxPackSegs : 2;
      int same_elig = 0;
      bool other_elig = false;
      const bool my_elig = pair_eligible(*it);
      const bool my_toa = it->n >= 64;
      int burst_target = 1;
      for (auto r = reads_.begin(); r != reads_.end(); ++r) {
        const int bt = 1 + (int)((r->f.rq.h.flags & fe::kFlagBurstMask) >> fe::kFlagBurstShift);
        if (bt > burst_target) burst_target = bt;
        if (pair_eligible(*r)) {
          if (r != it) other_elig = true;
          if (my_elig && (r->n >= 64) == my_toa) ++same_elig;
        }
      }
      if (my_elig && same_elig < max_pack) {
        // Zero tax on short-cold 17-tok C=1 (M<=32 when no concurrent burst hint); capture C=2/C=4 bursts
        // within one bounded burst deadline so all 2..4 cold requests pack into a single joint pass.
        const bool burst_window =
            tp8_pf_pack4_on() && (burst_target > same_elig || same_elig >= 2 || it->n >= 33);
        const int wait_us = burst_window ? pf_burst_us() : pf_coalesce_us();
        if (wait_us > 0 && !io_.next_submit()) {
          const double tnow = now_s();
          if (same_elig == 1 || burst_deadline_s_ <= 0.0) burst_deadline_s_ = tnow + 1e-6 * wait_us;
          const int rem_us = (int)((burst_deadline_s_ - tnow) * 1e6);
          if (rem_us > 0) io_.wait_submit_us(std::min(wait_us, rem_us));
        }
        if (io_has_cold_pair_partner(it->n)) return;
      }
      if (other_elig) return;  // weave() packs or runs shortest-first without long-read jump
    }
    burst_deadline_s_ = 0.0;
    if (!whole(*it)) return;  // a long read: its chunks take their turns (weave)
    const bool had_decoders = !rot_.empty();
    const bool did_prefill = it->n - it->q > o_.small_rows;
    // A whole() read runs to completion without yielding between chunks (e.g. an image read),
    // so keep full prefill_rows instead of shrinking to weave_rows or splitting/slicing CED replay.
    while (!chunk(*it, false)) {
    }
    settle(it);  // it decodes in the next run, first
    if (had_decoders && did_prefill && o_.weave_ms > 0) yield_decode_ = true;
  }

  // Adaptive chunk size: full prefill_rows (or paired 2x when idle CED) vs bounded weave_rows while decoding.
  int active_chunk_rows(bool has_decoders) const {
    if (o_.weave_ms > 0 && o_.ced && o_.weave_rows > 0 && has_decoders)
      return std::min(o_.weave_rows, o_.prefill_rows);
    if (!has_decoders && o_.ced) return m_.prefill_paired_rows();
    return o_.prefill_rows;
  }

  static int pf_slice_mask() {
    static const int mask = [] {
      const char* v = std::getenv("DSGB10_PF_SLICE");
      return v ? std::atoi(v) : 7;
    }();
    return mask;
  }

  static bool pf_deadline_on() {
    static const bool on = !std::getenv("DSGB10_PF_DEADLINE") || std::atoi(std::getenv("DSGB10_PF_DEADLINE")) != 0;
    return on;
  }
  static bool pf_tail_pair_on() {
    static const bool on = std::getenv("DSGB10_PF_TAIL_PAIR") && std::strcmp(std::getenv("DSGB10_PF_TAIL_PAIR"), "1") == 0;
    return on;
  }
  static bool pf_due_first_on() {
    static const bool on = !std::getenv("DSGB10_PF_DUE_FIRST") || std::atoi(std::getenv("DSGB10_PF_DUE_FIRST")) != 0;
    return on;
  }

  static uint32_t pf_target_us() {
    static const uint32_t v =
        std::getenv("DSGB10_PF_TARGET_US") ? (uint32_t)std::max(30000, std::atoi(std::getenv("DSGB10_PF_TARGET_US"))) : 96000u;
    return v;
  }

  bool fair_weave() const {
    static const bool on = std::getenv("DSGB10_PF_FAIR") && std::strcmp(std::getenv("DSGB10_PF_FAIR"), "1") == 0;
    return on && model::kRanks == 4 && o_.ced && o_.weave_ms > 0 && o_.weave_rows > 0 &&
           (pf_slice_mask() & 2) && pf_deadline_on() && pf_due_first_on();
  }

  bool engram_yield() const { return model::pf_engram_yield() && fair_weave(); }

  // DSGB10_PF_NEST (model.h): the rows of a read that may run inside a long chunk; 0: off. It needs the
  // fair weave's layer slices, and slots of the server's own.
  int nest_rows() const { return fair_weave() && !m_.kv_pool() ? model::pf_nest_rows() : 0; }

  weave::FairBudget fair_budget(double now, double oldest, int active) const {
    if (!active) return {pf_target_us(), pf_guard_us(), 0, 0};
    const int bs = std::min(16, active);
    const double measured = bs == 1 ? weave_step_ms_[1] : weave_step_ms_first_[bs];
    const uint32_t step = measured > 0 ? (uint32_t)std::ceil(measured * 1000) : (bs == 1 ? 26000u : 38000u);
    const uint32_t reserve = std::max(step, model::batch_tail_us(bs, model::ops::spec_body(bs) + 1));
    const double age = oldest > 0 ? std::clamp((now - oldest) * 1e6, 0.0, double(UINT32_MAX)) : 0;
    return {pf_target_us(), pf_guard_us(), (uint32_t)std::ceil(age), reserve};
  }

  static uint32_t pf_guard_us() {
    static const uint32_t v =
        std::getenv("DSGB10_PF_GUARD_US") ? (uint32_t)std::max(0, std::atoi(std::getenv("DSGB10_PF_GUARD_US"))) : 6000u;
    return v;
  }

  double oldest_live_decode_enqueue_s(int* active = nullptr) const {
    double oldest = 0.0;
    const bool fair = fair_weave();
    int count = 0;
    for (const Flight& f : rot_) {
      if (fair) {
        // A paused session that lost its slot cannot run during a slice.
        const auto it = sess_.find(f.rq.h.session_id);
        if (it == sess_.end() || it->second.slot < 0 || !fits(it->second.slot, need_clamped(f.rq))) continue;
      }
      ++count;
      if (f.last_token_enqueue_s > 0.0 && (oldest == 0.0 || f.last_token_enqueue_s < oldest))
        oldest = f.last_token_enqueue_s;
    }
    if (active) *active = count;
    if (fair && !count) return 0.0;
    return oldest > 0.0 ? oldest : last_decode_out_s_;
  }

  static int whole_exact_rows() {
    static const int v = [] {
      const char* s = std::getenv("DSGB10_WHOLE_EXACT_ROWS");
      return s ? std::atoi(s) : 0;
    }();
    return v;
  }

  static constexpr uint64_t kEngramNoYieldMask = [] {
    uint64_t mask = 0;
    for (int l = 0; l < model::kLayers; ++l)
      if (model::engram_layer(l)) mask |= uint64_t(1) << l;
    return mask;
  }();

  // Installed image rows are shared across slots until end(). Fully reused images need no rows.
  // Global --exact also runs whole: chunk sizes can affect whether the tail uses a decode step.
  bool whole(const Read& r, bool has_decoders) const {
    if (!weave::can_interleave(o_.weave_ms, o_.ced, r.owns_images)) return true;
    // With active decoders, route CED reads through weave() so encoder chunks and CED replay
    // interleave with decode turns instead of running back-to-back.
    if (has_decoders && r.ced) return false;
    // Opt-in: a tiny exact turn (non-CED) runs whole instead of four layer slices.
    const int whole_rows = whole_exact_rows();
    if (has_decoders && !r.ced && whole_rows > 0 && r.n - r.q <= whole_rows) return true;
    // v8 Bet 1 (bit 1): with active decoders, route 9..127 row exact text prompts through weave()
    // so they slice across layer boundaries [0,10)[10,20)[20,30)[30,40) instead of blocking decode.
    if (has_decoders && !r.ced && (pf_slice_mask() & 1) && r.n - r.q > o_.small_rows) return false;
    if (ws_.decode_due && has_decoders) return false;
    return r.n - r.q <= active_chunk_rows(has_decoders);
  }
  bool whole(const Read& r) const { return whole(r, !rot_.empty()); }

  // DSGB10_PF_NEST: a read that has not begun and is one chunk of text rows for the side buffers.
  bool nestable(const Read& r) const {
    return !r.resume && !r.owns_images && r.f.rq.spans.empty() && r.pos == r.q && !r.replay_pending &&
           weave::nest_fits(nest_rows(), r.n - r.q) && !Io::cancelled(r.f.rq);
  }

  // Whether the submit `rq` would be such a read, as far as its plan can be told before begin(): it can
  // start now, and it is neither of the session whose chunk is set aside nor a fork of it (a fork saves
  // what its base's read has reached, which between two layers of a chunk is no state of the session).
  bool nest_ok(const Request& rq, uint64_t chunk_session) const {
    const fe::SubmitHeader& h = rq.h;
    if (Io::cancelled(rq) || !rq.spans.empty() || flying_.count(h.session_id) || !can_start(rq)) return false;
    if (h.session_id == chunk_session || h.base_session_id == chunk_session) return false;
    auto it = sess_.find(h.session_id);
    if (it == sess_.end() && h.base_session_id) it = sess_.find(h.base_session_id);
    const int n = (int)rq.prompt.size();
    int q = 0;
    if (it != sess_.end()) {
      const Session& x = it->second;
      if (!x.img_spans.empty()) return false;
      const bool live = x.slot >= 0 && (it->first == h.session_id || !flying_.count(it->first)) &&
                        fits(x.slot, need_clamped(rq));
      q = choose(x, live, std::min(lcp(x.hist, rq.prompt), n - 1), n).q;
    }
    return weave::nest_fits(nest_rows(), n - q);
  }

  // DSGB10_PF_NEST. Between two layer slices of a long CED chunk, after the decode run that followed
  // the last one: a short read that waits for a chunk, or the next submit when it is one, runs to its
  // first token before the chunk goes on. The chunk's state stays in the first prefill buffers and its
  // session live in its slot; the read's chunks run in the side buffers (kPfSide), with the decode runs
  // between its slices as ever. Without this the request waits for the chunk's other layers and the
  // decode runs between them. False: nothing to nest (the chunk's next slice is due).
  bool nest() {
    if ((ws_.decode_due && !rot_.empty()) || pending_replay_serial_ != 0 ||
        !weave::nest_at(nest_rows(), owner_.ced, owner_.replay, owner_.pair, owner_.cancelled, owner_.rows,
                        owner_.active ? owner_.next_layer : 0, owner_.end_layer, owner_.nest_layer))
      return false;
    auto own = reads_.begin();
    for (; own != reads_.end(); ++own)
      if (own->serial == owner_.serial) break;
    if (own == reads_.end()) die("serve: slice owner serial=%llu missing from reads_", (unsigned long long)owner_.serial);
    auto waiting = reads_.end();  // admitted between chunks, and a waited or aged pick gave the chunk to the long read
    for (auto it = reads_.begin(); it != reads_.end(); ++it)
      if (it != own && nestable(*it) && (waiting == reads_.end() || it->n - it->q < waiting->n - waiting->q)) waiting = it;
    const uint64_t chunk_session = own->f.rq.h.session_id;
    if (waiting == reads_.end()) {
      if (!wait_.empty() || !ready_.empty()) return false;  // those come first, when the chunk has ended
      const Request* next = io_.next_submit();
      if (!next || !nest_ok(*next, chunk_session)) return false;
    }
    const double t0 = now_s();
    const int at = owner_.next_layer, rows = owner_.rows;
    const unsigned long long chunk_req = own->f.rq.h.req_id;
    parked_ = owner_;
    parked_.nest_layer = at;
    owner_ = SliceOwner{};
    parked_pf_ = ws_.pf;
    ws_.pf = {};
    unsigned long long req = 0;
    nest_new_ = -1;
    if (waiting != reads_.end()) {
      nest_serial_ = waiting->serial;
      req = waiting->f.rq.h.req_id, nest_new_ = waiting->n - waiting->q;
    } else {
      Event e;
      bool got = false;
      while (!got && io_.pop(e, 0)) {  // the releases before it, as the loop takes them
        if (e.release) {
          if (flying_.count(e.session)) later_.insert(e.session);
          else release(e.session);
        } else if (!e.rq.conn->dead) {
          got = true;
        }
      }
      if (got && !nest_ok(e.rq, chunk_session)) {  // a release before it changed its plan
        ready_.push_back(std::move(e.rq));
      } else if (got) {
        req = e.rq.h.req_id;
        start(std::move(e.rq));  // nest_serial_: its read, when it does fit (start); a whole read is over here
      }
    }
    while (!g_stop && nest_serial_ != 0 &&
           std::any_of(reads_.begin(), reads_.end(), [this](const Read& r) { return r.serial == nest_serial_; })) {
      sweep();
      weave();
    }
    if (g_stop) drain_owner_for_stop();  // the nested read's slices in progress, in the side buffers
    ws_.pf = parked_pf_;
    owner_ = parked_;
    parked_ = SliceOwner{};
    nest_serial_ = 0;
    if (!rot_.empty()) ws_.decode_due = true;  // the requests decoding, then the chunk's next slice
    if (nest_new_ >= 0)
      std::printf("serve: req %llu ran inside req %llu's chunk of %d rows, at layer %d: %d new rows, %.1f ms\n", req,
                  chunk_req, rows, at, nest_new_, 1e3 * (now_s() - t0));
    return true;
  }

  // With reads in progress: a chunk of one of them, then a run of the requests decoding that the
  // interleave pauses after weave_ms (run, due), and so on (weave.h: which read, and what is next); the
  // loop takes the front-end's frames between the two, so a request that arrives waits for one chunk at
  // most.
  void weave(bool deferred = false) {
    if (ws_.decode_due) {
      if (!rot_.empty()) {
        run();
        return;
      }
      ws_.decode_due = false;
    }
    const bool has_decoders = !rot_.empty();
    if (owner_.active) {
      if (owner_.pair) {
        auto it1 = reads_.end(), it2 = reads_.end();
        for (auto it = reads_.begin(); it != reads_.end(); ++it) {
          if (it->serial == owner_.serial) it1 = it;
          else if (it->serial == owner_.serial2) it2 = it;
        }
        if (it1 == reads_.end() || it2 == reads_.end())
          die("serve: pair owner serials=%llu,%llu missing from reads_",
              (unsigned long long)owner_.serial, (unsigned long long)owner_.serial2);
        if (step_owner_pair(*it1, *it2, false)) {
          std::list<Read>::iterator its[2] = {it2, it1};
          settle_pack(its, 2);
        }
        return;
      }
      auto it = reads_.begin();
      for (; it != reads_.end(); ++it)
        if (it->serial == owner_.serial) break;
      if (it == reads_.end()) die("serve: slice owner serial=%llu missing from reads_", (unsigned long long)owner_.serial);
      if (step_owner(*it, false)) settle(it);
      return;
    }
    if (pending_replay_serial_ != 0) {
      auto it = reads_.begin();
      for (; it != reads_.end(); ++it)
        if (it->serial == pending_replay_serial_) break;
      if (it == reads_.end()) {
        pending_replay_serial_ = 0;
        return;
      }
      ws_.decode_due = true;
      if (chunk(*it, has_decoders)) settle(it);
      return;
    }
    if (parked_.active) {  // DSGB10_PF_NEST: the nested read's chunk, of all its rows (nest)
      auto it = reads_.begin();
      for (; it != reads_.end(); ++it)
        if (it->serial == nest_serial_) break;
      if (it == reads_.end()) return;
      it->picked = ++ws_.picks;
      it->again = false;
      ws_.decode_due = true;
      if (chunk(*it, has_decoders, nest_rows())) settle(it);
      return;
    }
    const bool fair = has_decoders && fair_weave();
    const double now = fair ? now_s() : 0;
    const auto aged = fair ? weave::aged_read(reads_.begin(), reads_.end(), ws_.picks + 1, now - 2e-6 * pf_target_us())
                           : reads_.end();
    const auto next = aged != reads_.end() ? aged : weave::pick(reads_.begin(), reads_.end(), ws_.picks + 1);
    int limit = active_chunk_rows(has_decoders);
    if (fair && next->ced && !next->resume && !next->owns_images && !Io::cancelled(next->f.rq)) {
      int active = 0;
      const double oldest = oldest_live_decode_enqueue_s(&active);
      const auto budget = fair_budget(now, oldest, active);
      if (active && budget.decode_first(deferred, std::min(limit, next->n - next->pos), next->pair_us_per_row)) {
        // run() may change the read list. Re-select on return to the loop.
        fair_deferred_ = true;
        deadline_.pending = true;
        deadline_.oldest_enqueue_s = oldest;
        if (!run()) {
          deadline_.pending = false;
          deadline_.oldest_enqueue_s = 0.0;
        }
        return;
      }
      if (active) limit = budget.rows(limit, engram_yield() ? next->layer_us_per_row : next->pair_us_per_row);
    }
    const bool can_cold_pair =
        !has_decoders && tp8_pf_pair127_on() && weave::can_interleave(o_.weave_ms, o_.ced, false) && reads_.size() >= 2;
    // The fair weave's aged read goes first, alone.
    const bool can_active_pair =
        aged == reads_.end() && has_decoders && model::pf_segment() == 2 && (pf_slice_mask() & 1) && reads_.size() >= 2 &&
        rot_.size() >= 1 && rot_.size() <= 14;
    if (can_cold_pair || can_active_pair) {
      const auto it1 = next;
      if (pair_eligible(*it1)) {
        if (can_cold_pair && tp8_pf_pack4_on()) {
          std::list<Read>::iterator its[model::Model::kMaxPackSegs];
          const int nseg = pick_pack_partners(it1, its);
          if (nseg >= 2) {
            for (int i = 0; i < nseg; ++i) its[i]->picked = ++ws_.picks;
            run_cold_pack(its, nseg);
            return;
          }
        } else {
          const auto it2 = pick_second_for_pair(it1);
          if (it2 != reads_.end() && (can_cold_pair || pair_schedule_ok(it1->n + it2->n, (int)rot_.size()))) {
            it1->picked = ++ws_.picks;
            it2->picked = ++ws_.picks;
            owner_ = SliceOwner{};
            owner_.active = true;
            owner_.pair = true;
            owner_.serial = it1->serial;
            owner_.serial2 = it2->serial;
            owner_.rows = it1->n;
            owner_.rows2 = it2->n;
            owner_.next_layer = 0;
            owner_.end_layer = model::kLayers;
            owner_.pc_last = true;
            owner_.pc_fresh = true;
            it1->t_chunk = it2->t_chunk = now_s();
            if (step_owner_pair(*it1, *it2, false)) {
              std::list<Read>::iterator its[2] = {it2, it1};
              settle_pack(its, 2);
            }
            return;
          }
        }
      }
    }
    ws_.assign(reads_.begin(), reads_.end(), next, limit);
    if (chunk(*next, has_decoders, limit)) settle(next);
  }

  // Finish any in-progress sliced prefill piece before shutdown (g_stop) so all ranks stay
  // synchronized and no partial KV rings or snapshots are ever persisted by keep().
  void drain_owner_for_stop() {
    if (!owner_.active) return;
    owner_.cancelled = true;
    if (owner_.pair) {
      owner_.cancelled2 = true;
      auto it1 = reads_.end(), it2 = reads_.end();
      for (auto it = reads_.begin(); it != reads_.end(); ++it) {
        if (it->serial == owner_.serial) it1 = it;
        else if (it->serial == owner_.serial2) it2 = it;
      }
      if (it1 == reads_.end() || it2 == reads_.end())
        die("serve: stop drain missing pair owner serials=%llu,%llu",
            (unsigned long long)owner_.serial, (unsigned long long)owner_.serial2);
      while (owner_.active) {
        if (step_owner_pair(*it1, *it2, true)) {
          settle(it2);
          settle(it1);
          break;
        }
      }
      return;
    }
    auto it = reads_.begin();
    for (; it != reads_.end(); ++it)
      if (it->serial == owner_.serial) break;
    if (it == reads_.end()) die("serve: stop drain missing owner serial=%llu", (unsigned long long)owner_.serial);
    while (owner_.active) {
      if (step_owner(*it, true)) {
        settle(it);
        break;
      }
    }
  }

  // A read that is over (chunk said so, or its client cancelled): its first token, and the flight decodes
  // in the next run, first, unless that ended it.
  void settle(std::list<Read>::iterator it) {
    const bool on = end(*it);
    Flight f = std::move(it->f);
    reads_.erase(it);
    if (!on) return;
    f.t_paused = now_s();
    rot_.push_front(std::move(f));
  }

  // Read r's prompt run in a slot, in three parts: begin (the slot, the plan, the state operations and the
  // prompt's tokens), chunk until it says the read is over, end (the first token). The flight's first run
  // (resume false), or the resume of a request whose session lost its slot, which runs the prompt and the
  // tokens sent so far (the session holds them: it restarts at their last position, exact continuation, one
  // row; `keep`: the sessions whose slots it may not take). Either way end sends a token, the flight's next
  // to feed, and leaves its session live in the slot. The sampler's noise is a function of the seed and the
  // position, so a request run in pieces samples what a single run would. Other requests' commands may run
  // between the three parts and between chunks (Read); nothing but the read's own chunks touches its slot's
  // state, but for a fork of its session, which saves what the read has reached.
  // begin: false when the request ended here (a resume cancelled, or out of context).
  bool begin(Read& r, const std::set<uint64_t>& keep) {
    Flight& f = r.f;
    const bool resume = r.resume;
    const fe::SubmitHeader& h = f.rq.h;
    const double t0 = now_s();
    r.t0 = t0;
    ws_.admit(r);
    std::vector<int32_t>& cont = r.cont;
    if (resume) {
      if (Io::cancelled(f.rq)) return ended(f, fe::kCancelled);
      cont.reserve(f.rq.prompt.size() + f.out.size());
      cont.assign(f.rq.prompt.begin(), f.rq.prompt.end());
      cont.insert(cont.end(), f.out.begin(), f.out.end());
      if ((int)cont.size() >= o_.max_ctx) return ended(f, fe::kContext);
    }
    const std::vector<int32_t>& prompt = resume ? cont : f.rq.prompt;
    const int n = (int)prompt.size();
    Turn& tu = r.tu();  // the log splits a request's first run
    forget_evicted();
    unspill(h, prompt, f.rq.spans);

    // ---- the slot, where the state comes from, and from which position on it is computed
    Session* S = find(h.session_id);
    Session* src = S;
    uint64_t src_id = h.session_id;
    if (!S && h.base_session_id) src = find(h.base_session_id), src_id = h.base_session_id;
    // The front-end's persisted text index can outlive the engine's KV. Only
    // borrow idle resident text snapshots, never unspill speculative candidates.
    static const bool fallback = std::getenv("DSGB10_FORK_FALLBACK") &&
                                 std::strcmp(std::getenv("DSGB10_FORK_FALLBACK"), "1") == 0;
    const int need = need_clamped(f.rq);
    if (fallback && !resume && !src && h.base_session_id && f.rq.spans.empty() && n > 8192) {
      uint64_t alt = resident_fork(prompt, keep, need);
      if (alt) {
        std::printf("serve: req %llu missing base %016llx, resident fallback %016llx\n",
                    (unsigned long long)h.req_id, (unsigned long long)src_id, (unsigned long long)alt);
        src = find(alt);
        src_id = alt;
      }
    }
    // Check sparse-image availability before mutating any slot or KV reservation.
    const bool src_will_live =
        src && ((S && S->slot >= 0 && fits(S->slot, need)) ||
                (!S && src->slot >= 0 && !m_.kv_pool() && !flying_.count(src_id) && fits(src->slot, need)));
    const int p = src ? clamp_image_prefix(std::min(lcp(src->hist, prompt), n - 1), src->img_spans, f.rq.spans) : 0;
    Plan pl = src ? choose(*src, src_will_live, p, n) : Plan{};
    int q = pl.q;
    if (f.rq.missing_image_rows(q)) {
      if (!resume) {
        std::printf("serve: req %llu images: sparse submit needs rows past reused %d, asking front-end\n",
                    (unsigned long long)h.req_id, q);
        io_.done(f.rq, fe::kNeedImages, (uint32_t)q, 0, f.t_start, 0, "");
        io_.forget(f.rq);
        flying_.erase(h.session_id);
        return false;
      }
      return ended(f, fe::kError);
    }
    // the session's own slot. A fork takes its base's when no request of the base is in flight: the base's
    // state goes to the store, and the fork goes on from it in place. A base in flight keeps its slot; its
    // state goes to the store, and the fork starts from there in a slot of its own.
    int s = S ? S->slot : -1;
    if (m_.kv_pool() && s >= 0) die("kv pool: inactive session still owns a slot");
    if (s >= 0 && !fits(s, need)) persist_slot(s, true), s = -1;  // a small slot: the session moves to a big one
    if (!S && src && src->slot >= 0) {
      if (!m_.kv_pool() && !flying_.count(src_id) && fits(src->slot, need)) s = src->slot;
      else {
        persist_slot(src->slot, false);
        // The first stored plan was capped by the pages saved before this
        // fork. A busy parent keeps its live slot; only borrow saved pages.
        if (!resume && p >= 8192 && q == 0 && flying_.count(src_id) &&
            src->img_spans.empty() && f.rq.spans.empty()) {
          pl = choose(*src, false, p, n);
          q = pl.q;
        }
      }
    }
    if (s < 0) s = pick_slot(keep, need);
    if (s < 0) die("serve: no slot for request %llu", (unsigned long long)h.req_id);  // admit() saw one
    if (m_.kv_pool()) reserve_kv(s, need);
    const bool src_live = src && src->slot == s;
    r.src_pf = src ? src->pf : 0;  // WARM: the source's prefill frontier (S may be src: read it now)
    r.all_pf = true;               // every row of this run went through the prefill path
    NVTX_RANGE("req %llu new %d ctx %d %s", (unsigned long long)h.req_id, n - q, n, kHow[pl.how]);
    if (!resume) {
      f.q = q, f.pl = pl;
      // where the state came from, for the log (counts only), and why a start is cold: no base named
      // (the front-end found no session to continue), a session or base this engine does not hold (lost
      // at a restart, or evicted), or a common prefix short of every restart point of the one it holds.
      // A request's first run only: a resume continues from the session's own end.
      char from[192];
      if (!src) {
        if (h.base_session_id)
          std::snprintf(from, sizeof from, "a fork of %016llx, which this engine does not hold",
                        (unsigned long long)h.base_session_id);
        else
          std::snprintf(from, sizeof from, "no base named, and this engine does not hold the session");
      } else {
        const int k = S ? std::snprintf(from, sizeof from, "its own history: common prefix %d ids", p)
                        : std::snprintf(from, sizeof from, "a fork of %016llx: common prefix %d ids",
                                        (unsigned long long)src_id, p);
        if (pl.how == kCold && k > 0 && k < (int)sizeof from) {
          const int fr = first_restart(*src);
          if (fr < 0) std::snprintf(from + k, sizeof from - k, ", and it has no restart point");
          else if (p < fr) std::snprintf(from + k, sizeof from - k, ", under its first restart point %d", fr);
          else std::snprintf(from + k, sizeof from - k, ", and no restart point up to it is usable");
        }
      }
      std::printf("serve: req %llu restart: %s; reused %d (%s)\n", (unsigned long long)h.req_id, from, q, kHow[pl.how]);
    }
    std::vector<StateOp> v;
    if (slot_[s] && slot_[s] != h.session_id) {  // the slot's session (a fork's base too) keeps its state in the store
      if (Session* y = find(slot_[s])) {
        persist_ops(*y, v);
        y->slot = -1;
      }
      slot_[s] = 0;
    }
    if (!S) {
      Session ns;
      ns.h = next_h_++;
      S = &sess_.emplace(h.session_id, std::move(ns)).first->second;
    }
    if (!m_.kv_pool()) v.push_back({kStKvTrim, s, n, 0});  // what the slot's last session had past this prompt
    if (src) {
      if (!src_live && q > 0) v.push_back({kStLoad, src->h, q, 0});
      if (pl.how == kSnap) v.push_back({kStRestore, src->h, pl.snap, 0});
      if (pl.how == kEnd) v.push_back({kStRestoreEnd, src->h, 0, 0});
      if (src != S) {
        if (q > 0) v.push_back({kStCopySnaps, src->h, S->h, q});  // a cold fork leaves its base on disk
      } else {
        // Drop(0) leaves a disk session that the next save would unspill.
        v.push_back({q ? kStDrop : kStFree, S->h, q, 0});
      }
    }
    // the new live state's exact ranges
    if (pl.how == kCold) S->lo = S->clo = S->w = 0;
    else if (pl.how == kSnap) S->lo = pl.snap - 128, S->clo = q, S->w = q;
    else if (pl.how == kEnd) S->lo = src->end_lo, S->clo = src->end_clo, S->w = src->end_w;
    else S->lo = src->lo, S->clo = src->clo, S->w = src->w;
    slot_[s] = h.session_id;
    S->slot = s;
    S->used = ++clock_;
    S->t_used = unix_now();
    S->hist.assign(prompt.begin(), prompt.begin() + q);
    if (src && src != S) S->img_spans = src->img_spans;
    S->img_spans.erase(std::remove_if(S->img_spans.begin(), S->img_spans.end(),
                                      [q](const fe::ImageSpan& sp) { return (int)(sp.start + sp.rows) > q; }),
                       S->img_spans.end());
    if (S->pe_snap > q) S->pe_snap = -1;  // dropped
    S->anchor = retained_anchor(S->anchor, q);
    // CED: S's encoder-only snapshots up to q (a fork's are src's), where its decoder rings are valid
    if (src && src != S) S->enc_snaps = src->enc_snaps;
    S->enc_snaps.erase(std::remove_if(S->enc_snaps.begin(), S->enc_snaps.end(), [q](int x) { return x > q; }),
                       S->enc_snaps.end());
    S->dec_lo = !src || pl.how == kCold ? 0
                : pl.how == kSnap       ? std::max(0, q - 127)
                : pl.how == kEnd        ? src->end_dec_lo
                                        : src->dec_lo;
    const bool ced = o_.ced && n - q >= kReplay;  // else an exact continuation
    if (ced) S->dec_lo = kNever;                  // until the replay has run
    // A fork copies windows through q, never the parent's thinning exception. The
    // child's own window may already be among those copies (including at q).
    static const bool anchor_on = model::kRanks == 4 && std::getenv("DSGB10_FORK_ANCHOR") &&
                                  std::strcmp(std::getenv("DSGB10_FORK_ANCHOR"), "1") == 0;
    if (anchor_on && o_.snap_thin && ced && !resume && src && src != S && (h.flags & fe::kFlagKeep) &&
        src->img_spans.empty() && f.rq.spans.empty())
      S->anchor = fork_anchor(p, n, o_.snap_every, reuse_exact(), r.src_pf);

    // ---- the prompt's tokens (Engram hashes 3 positions back), with the state operations, in the slot
    {
      Cmd c{};
      c.op = kCmdTokens;
      c.slot = s;
      // copy drafts (server/copy.h): every rank's matcher reads the whole prompt, so it goes from position 0
      static const bool copy_on = CopyKnobs::get().on && m_.spec_copy();
      c.pos0 = copy_on ? 0 : std::max(0, q - 3);
      // copy drafts (DSGB10_COPY_DELTA): every rank's history of the slot is this rank's (the same commands and steps); what
      // it holds of the prompt already is not sent again: from the first token that differs, at most q - 3 (the start
      // without copy drafts). A slot that held another sequence gets the whole prompt.
      static const bool delta_on = copy_on && CopyKnobs::get().delta;
      if (delta_on) {
        const std::vector<int32_t>& hh = m_.history(s);
        const int lim = std::min<int>((int)hh.size(), std::max(0, q - 3));
        int L = 0;
        if (f.rq.spans.empty()) {
          while (L < lim && hh[L] == prompt[L]) ++L;
        } else {  // vision: the history holds -1 at image positions
          std::vector<int32_t> w(prompt.begin(), prompt.begin() + lim);
          for (const fe::ImageSpan& sp : f.rq.spans)
            for (int k = sp.start; k < (int)(sp.start + sp.rows) && k < lim; ++k) w[k] = -1;
          while (L < lim && hh[L] == w[L]) ++L;
        }
        c.pos0 = L;
        c.delta = 1;
        c.hist_hash = copy_hist_hash(hh.data(), L);
      }
      c.n = n - c.pos0;
      c.n_pred = copy_on ? (int)f.rq.pred.size() : 0;
      if (v.size() > (size_t)kMaxOps) die("serve: %zu state operations for one command", v.size());
      c.n_ops = (int)v.size();
      std::copy(v.begin(), v.end(), c.ops);
      tu = Turn{};
      if (!resume && o_.profile_from_req && h.req_id == o_.profile_from_req && !g_prof) {
        c.flags |= model::kFlagProfile;  // the other ranks open it too (cmd.cpp follow)
        CUDA_CHECK(cudaProfilerStart());
        g_prof = true;
      }
      if (mark_read_) mark_read_->ops_gpu_ms = m_.mark_ms(0, 1);  // a read in progress: its marks go
      mark_read_ = &r;
      m_.mark(0);
      issue(c);
      m_.mark(1);
      std::vector<int32_t> t(prompt.begin() + c.pos0, prompt.end());
      for (const fe::ImageSpan& sp : f.rq.spans)  // vision: image positions are dead to Engram (-1)
        for (int k = std::max<int>(sp.start, c.pos0); k < (int)(sp.start + sp.rows); ++k) t[k - c.pos0] = -1;
      bcast_payload(ring_, t.data(), t.size() * 4, 0);
      m_.set_tokens(c.pos0, c.n, t.data());
      if (copy_on) {  // the request's prediction, to every rank (none: the slot's earlier one is dropped)
        if (c.n_pred > 0) bcast_payload(ring_, f.rq.pred.data(), f.rq.pred.size() * 4, 0);
        set_prediction(s, f.rq.pred.data(), c.n_pred);
      }
      // Recompute on every begin, including a resume that lost its session.
      r.owns_images = !f.rq.spans.empty() && images(f.rq, q);
      tu.ops_ms = 1e3 * (now_s() - (resume ? t0 : f.t_start));
    }
    r.n = n, r.q = r.pos = q, r.slot = s, r.ced = ced;
    r.t_chunk = now_s();
    return true;
  }

  static int gap_trace_lvl() {
    static const int v = getenv("DSGB10_GAP_TRACE") ? atoi(getenv("DSGB10_GAP_TRACE")) : 0;
    return v;
  }

  // Frozen conservative lower bound (us) on an exact 10-layer prefill slice duration.
  // Bins: [27,32), [32,48), [48,64), [64,96), [96,128) x lbeg in {0,10,20,30}.
  // 0 = insufficient observations (never suppresses). Populated from P0 SLICE_TRACE.
  static uint32_t ramp_slice_lower_us(int rows, int lbeg) {
    if (rows < 27 || rows >= kReplay) return 0;
    if (lbeg != 0 && lbeg != 10 && lbeg != 20 && lbeg != 30) return 0;
    const int rbin = rows < 32 ? 0 : rows < 48 ? 1 : rows < 64 ? 2 : rows < 96 ? 3 : 4;
    const int lbin = lbeg / 10;
    // Populated from 9 C=16 ramp runs (3x trace_c16: prose, code, t1_think) as floor(min_us/500)*500 for n>=16.
    // Verified 0/69 false suppressions in shadow replay (Arm A: 51/0, Arm B: 18/0).
    static constexpr uint32_t kTable[5][4] = {
        {22500, 21000, 20000, 22500},  // [27,32): n=57 per lbeg
        {24500, 23000, 21500, 25000},  // [32,48): n=30 per lbeg
        {32500, 31000, 32000, 33500},  // [48,64): n=45 per lbeg
        {0, 0, 0, 0},                  // [64,96): n=0 (insufficient)
        {0, 0, 0, 0},                  // [96,128): n=0 (insufficient)
    };
    return kTable[rbin][lbin];
  }

  static bool tp8_pf_pair127_on() {
    return model::pf_pair127() && model::pf_segment() == 2;
  }

  static bool tp8_pf_pack4_on() {
    return tp8_pf_pair127_on() && model::pf_pack4();
  }

  // A segment's rows at most. Beside decodes TP4 keeps 63: pair_slice_upper_us prices more than 126 rows with
  // TP8's measurements, which do not bound this ring's slices.
  static int pair_max_seg(bool has_decoders) {
    return tp8_pf_pair127_on() && (model::kRanks == 8 || !has_decoders) ? 127 : 63;
  }

  static int pf_coalesce_us() {
    static const int v = [] {
      const char* s = std::getenv(model::kRanks == 8 ? "DSGB10_TP8_PF_COALESCE_US" : "DSGB10_PF_COALESCE_US");
      if (!s || !*s) return 0;
      const int n = std::atoi(s);
      return n < 0 ? 0 : (n > 5000 ? 5000 : n);
    }();
    return v;
  }

  static int pf_burst_us() {
    static const int v = [] {
      const char* s = std::getenv(model::kRanks == 8 ? "DSGB10_TP8_PF_BURST_US" : "DSGB10_PF_BURST_US");
      if (!s || !*s) return 2000;
      const int n = std::atoi(s);
      return n < 0 ? 0 : (n > 10000 ? 10000 : n);
    }();
    return v;
  }

  bool io_has_cold_pair_partner(int first_n) const {
    const Request* next = io_.next_submit();
    if (!next) return false;
    if (Io::cancelled(*next) || flying_.count(next->h.session_id)) return false;
    const int n = (int)next->prompt.size();
    if (n < 9 || n > pair_max_seg(!rot_.empty()) || n <= o_.small_rows || !next->spans.empty()) return false;
    if ((n >= 64) != (first_n >= 64)) return false;
    if (o_.snap_every > 0 && n >= o_.snap_every) return false;
    return can_start(*next);
  }

  bool pair_eligible(const Read& r) const {
    const int lim = pair_max_seg(!rot_.empty());
    if (r.q != 0 || r.pos != 0 || r.n < 9 || r.n > lim || r.n <= o_.small_rows) return false;
    if (r.n > active_chunk_rows(!rot_.empty())) return false;
    if (r.ced || r.resume || r.owns_images || r.replay_pending || !r.f.rq.spans.empty()) return false;
    if (o_.snap_every > 0 && r.n >= o_.snap_every) return false;
    return !Io::cancelled(r.f.rq);
  }

  std::list<Read>::iterator pick_second_for_pair(std::list<Read>::iterator it1) {
    const uint64_t no = ws_.picks + 2;
    const bool waited = (no % weave::kWaitedEvery) == 0;
    const bool toa1 = it1->n >= 64;
    const int cap = std::max(o_.prefill_rows, kReplay);
    const int max_m = std::min(2 * pair_max_seg(!rot_.empty()), cap);
    auto pair_ok = [&](const Read& r) {
      if (!pair_eligible(r) || (r.n >= 64) != toa1) return false;
      if (r.slot == it1->slot || r.f.rq.h.session_id == it1->f.rq.h.session_id) return false;
      const int tot = it1->n + r.n;
      if (tot > max_m) return false;
      if (toa1) {
        const int qr = ((tot + model::kRanks - 1) / model::kRanks + 7) & ~7;
        if (model::kRanks * qr > cap) return false;
      }
      return true;
    };
    if (waited) {
      // Preserve weave fairness (kWaitedEvery): never let a short pair consume a reserved turn
      // belonging to a longer or opposite-bucket read.
      auto old = reads_.end();
      for (auto it = reads_.begin(); it != reads_.end(); ++it)
        if (it != it1 && (old == reads_.end() || it->picked < old->picked)) old = it;
      return (old != reads_.end() && pair_ok(*old)) ? old : reads_.end();
    }
    auto best = reads_.end();
    for (auto it = reads_.begin(); it != reads_.end(); ++it) {
      if (it == it1 || !pair_ok(*it)) continue;
      if (best == reads_.end() || (it->n - it->pos) < (best->n - best->pos)) best = it;
    }
    return best;
  }

  int pick_pack_partners(std::list<Read>::iterator it1, std::list<Read>::iterator out[model::Model::kMaxPackSegs]) {
    out[0] = it1;
    int nseg = 1;
    int tot = it1->n;
    const bool toa1 = it1->n >= 64;
    const int cap = std::max(o_.prefill_rows, kReplay);
    const int max_m = std::min(model::Model::kMaxPackSegs * pair_max_seg(!rot_.empty()), std::min(512, cap));
    auto already = [&](std::list<Read>::iterator cand) {
      for (int i = 0; i < nseg; ++i)
        if (out[i] == cand) return true;
      return false;
    };
    auto pack_ok = [&](const Read& r) {
      if (!pair_eligible(r) || (r.n >= 64) != toa1) return false;
      for (int i = 0; i < nseg; ++i) {
        if (r.slot == out[i]->slot || r.f.rq.h.session_id == out[i]->f.rq.h.session_id) return false;
      }
      const int ntot = tot + r.n;
      if (ntot > max_m) return false;
      if (toa1) {
        const int qr = ((ntot + model::kRanks - 1) / model::kRanks + 7) & ~7;
        if (model::kRanks * qr > cap) return false;
      }
      return true;
    };
    while (nseg < model::Model::kMaxPackSegs) {
      const uint64_t no = ws_.picks + (uint64_t)(nseg + 1);
      const bool waited = (no % weave::kWaitedEvery) == 0;
      std::list<Read>::iterator next = reads_.end();
      if (waited) {
        auto old = reads_.end();
        for (auto it = reads_.begin(); it != reads_.end(); ++it)
          if (!already(it) && (old == reads_.end() || it->picked < old->picked)) old = it;
        if (old != reads_.end() && pack_ok(*old)) next = old;
      } else {
        for (auto it = reads_.begin(); it != reads_.end(); ++it) {
          if (already(it) || !pack_ok(*it)) continue;
          if (next == reads_.end() || (it->n - it->pos) < (next->n - next->pos)) next = it;
        }
      }
      if (next == reads_.end()) break;
      out[nseg++] = next;
      tot += next->n;
    }
    return nseg;
  }

  // Pre-emit sampled first tokens for all uncancelled packed segments BEFORE m_.drain() (matching solo end()),
  // then settle every segment in reverse order so its decode priority and drain/accounting match settle().
  void settle_pack(std::list<Read>::iterator* its, int nseg) {
    for (int i = nseg - 1; i >= 0; --i) {
      Read& r = *its[i];
      if (!r.replay_done || Io::cancelled(r.f.rq)) continue;
      if (r.first.row[r.first_row].flags & (model::ops::kSampNumerical | model::ops::kSampApprox)) continue;
      if (!r.first_emitted) {
        const double t_emit = now_s();
        if (!r.resume) r.f.t_first = t_emit;
        const int32_t tok0 = r.first.row[r.first_row].token;
        tokens(r.f.rq, r.first, r.first_row);
        r.f.last_token_enqueue_s = t_emit;
        r.f.out.push_back(tok0);
        r.first_emitted = true;
      }
    }
    for (int i = 0; i < nseg; ++i) settle(its[i]);
  }

  void run_cold_pack(std::list<Read>::iterator* its, int nseg) {
    Session* ss[model::Model::kMaxPackSegs];
    bool canc[model::Model::kMaxPackSegs];
    const double now = now_s();
    int M = 0;
    Cmd c{};
    c.op = kCmdPrefillPack;
    c.pack_n = nseg;
    c.pf_lbeg = 0;
    c.pf_lend = model::kLayers;
    c.flags = kPfFresh;
    for (int i = 0; i < nseg; ++i) {
      Read& r = *its[i];
      ss[i] = find(r.f.rq.h.session_id);
      if (!ss[i] || ss[i]->slot != r.slot || !ss[i]->hist.empty()) die("serve: cold pack session mismatch");
      canc[i] = Io::cancelled(r.f.rq);
      r.idle_s += now - r.t_chunk;
      r.t_chunk = now;
      c.pack_slot[i] = r.slot;
      c.pack_rows[i] = r.n;
      c.pack_handle[i] = ss[i]->h;
      c.pack_sp[i] = r.f.sp;
      if (!canc[i]) c.pack_sample_mask |= (1u << i);
      M += r.n;
    }
    const bool sl_trace = gap_trace_lvl() > 0;
    const double t_sl0 = sl_trace ? now_s() : 0.0;
    uint64_t ks[model::Model::kMaxPackSegs];
    int krows[model::Model::kMaxPackSegs] = {};
    for (auto& k : ks) k = ~0ull;
    {
      WatchdogGuard wd_guard(wd_);
      issue(c);
      run_prefill_pack(m_, c, ks, krows);
      for (int i = 0; i < nseg; ++i) {
        if (ks[i] != ~0ull) {
          its[i]->first = m_.wait(ks[i]);
          its[i]->first_row = krows[i];
          if (its[i]->first.row[krows[i]].flags & (model::ops::kSampNumerical | model::ops::kSampApprox)) {
            std::fprintf(stderr, "ERROR: uncertified/numerical packed terminal sample req=%llu (flags=0x%x)\n",
                         (unsigned long long)its[i]->f.rq.h.req_id, its[i]->first.row[krows[i]].flags);
          }
        }
      }
    }
    if (sl_trace) {
      std::fprintf(stderr, "PACK_TRACE nseg=%d M=%d sl_ms=%.2f\n", nseg, M, (now_s() - t_sl0) * 1e3);
    }
    bool set_pend = false;
    for (int i = 0; i < nseg; ++i) {
      Read& r = *its[i];
      const auto& pr = r.prompt();
      ++r.tu().chunks;
      ss[i]->prefilled(0, r.n);
      ss[i]->hist.insert(ss[i]->hist.end(), pr.begin(), pr.begin() + r.n);
      r.pos = r.n;
      r.replay_done = !canc[i];
      if (!canc[i] && !set_pend) {
        r.tu().pending = true;
        set_pend = true;
      } else {
        r.tu().pending = false;
      }
    }
    ws_.pf = {};
    burst_deadline_s_ = 0.0;
    // Reverse order so its[0] settles last and lands at rot_.front() (matching pair convention).
    std::list<Read>::iterator rev[model::Model::kMaxPackSegs];
    for (int i = 0; i < nseg; ++i) rev[i] = its[nseg - 1 - i];
    settle_pack(rev, nseg);
    if (!rot_.empty() && !reads_.empty()) ws_.decode_due = true;
  }

  // Conservative upper bound (us) for a paired prefill slice of `layers` (5 or 10) at total M.
  // M<=126 bins calibrated from PAIR_TRACE; M=128..254 TP=8 bins are conservative upper bounds (10L <=46..52 ms).
  static uint32_t pair_slice_upper_us(int M, int layers, bool terminal) {
    const int mbin = M <= 32 ? 0 : M <= 64 ? 1 : M <= 96 ? 2 : M <= 192 ? 3 : 4;
    static constexpr uint32_t k10[5] = {26000, 35000, 42000, 46000, 52000};
    const uint32_t base = (layers == 10) ? k10[mbin] : (k10[mbin] * 55u) / 100u;
    return base + (terminal ? 5000u : 0u);
  }

  uint32_t pair_budget_us(int S_eff) const {
    const int sc = std::clamp(S_eff, 1, (int)model::ops::kMaxSess);
    const uint32_t tail = model::batch_tail_us(sc, model::ops::spec_body(sc) + 1);
    uint32_t age_us = 0;
    const double old = oldest_live_decode_enqueue_s();
    if (old > 0.0) {
      const double age = (now_s() - old) * 1e6;
      if (age > 0.0) age_us = (uint32_t)std::min(age, 90000.0);
    }
    const uint32_t used = tail + age_us;
    return used < 90000u ? (90000u - used) : 0u;
  }

  bool pair_schedule_ok(int M, int S) const {
    int visits = 0;
    for (int L = 0; L < model::kLayers;) {
      const bool can10 = (L + 10 <= model::kLayers);
      const bool term10 = (L + 10 == model::kLayers);
      const uint32_t b10 = pair_budget_us(term10 ? S + 2 : S);
      const bool term5 = (L + 5 == model::kLayers);
      const uint32_t b5 = pair_budget_us(term5 ? S + 2 : S);
      if (can10 && b10 >= pair_slice_upper_us(M, 10, term10)) L += 10;
      else if (b5 >= pair_slice_upper_us(M, 5, term5)) L += 5;
      else return false;
      ++visits;
    }
    return visits < 8;
  }

  bool step_owner_pair(Read& r1, Read& r2, bool draining_stop) {
    Flight &f1 = r1.f, &f2 = r2.f;
    Session* S1 = find(f1.rq.h.session_id);
    Session* S2 = find(f2.rq.h.session_id);
    if (!S1 || S1->slot != r1.slot || (int)S1->hist.size() != 0 ||
        !S2 || S2->slot != r2.slot || (int)S2->hist.size() != 0)
      die("serve: pair owner session mismatch");
    if (Io::cancelled(f1.rq)) owner_.cancelled = true;
    if (Io::cancelled(f2.rq)) owner_.cancelled2 = true;
    const double now = now_s();
    r1.idle_s += now - r1.t_chunk;
    r2.idle_s += now - r2.t_chunk;
    const int M = owner_.rows + owner_.rows2;
    const int lbeg = owner_.next_layer;
    int lend = owner_.end_layer;
    if (!draining_stop && (!rot_.empty() || !tp8_pf_pair127_on())) {
      const int S = (int)rot_.size();
      const bool can10 = (lbeg + 10 <= owner_.end_layer);
      const bool term10 = (lbeg + 10 == owner_.end_layer);
      if (can10 && pair_budget_us(term10 ? S + 2 : S) >= pair_slice_upper_us(M, 10, term10)) lend = lbeg + 10;
      else lend = std::min(lbeg + 5, owner_.end_layer);
      if (!rot_.empty() && pf_deadline_on()) {
        const double old = oldest_live_decode_enqueue_s();
        if (old > 0.0) {
          deadline_.pending = true;
          deadline_.oldest_enqueue_s = old;
        }
      }
    }
    const bool first_slice = (lbeg == 0);
    const bool last_slice = (lend == owner_.end_layer);
    Cmd c{};
    c.op = kCmdPrefillPair;
    c.slot = r1.slot;
    c.rows = owner_.rows;
    c.handle = S1->h;
    c.sp = f1.sp;
    c.slot2 = r2.slot;
    c.rows2 = owner_.rows2;
    c.handle2 = S2->h;
    c.sp2 = f2.sp;
    c.pf_lbeg = lbeg;
    c.pf_lend = lend;
    c.flags = (last_slice && !owner_.cancelled ? kPfSample : 0) |
              (last_slice && !owner_.cancelled2 ? kPfSample2 : 0) |
              (first_slice ? kPfFresh : 0);
    const bool sl_trace = gap_trace_lvl() > 0;
    const double t_sl0 = sl_trace ? now_s() : 0.0;
    uint64_t k0 = ~0ull, k1 = ~0ull;
    int kr0 = 0, kr1 = 0;
    {
      WatchdogGuard wd_guard(wd_);
      issue(c);
      run_prefill_pair(m_, c, &k0, &k1, &kr0, &kr1);
      if (k0 != ~0ull) r1.first = m_.wait(k0), r1.first_row = kr0;
      if (k1 != ~0ull) r2.first = m_.wait(k1), r2.first_row = kr1;
      if (!last_slice || draining_stop || !tp8_pf_pair127_on()) m_.drain();
      if (k0 != ~0ull && (r1.first.row[kr0].flags & (model::ops::kSampNumerical | model::ops::kSampApprox))) {
        std::fprintf(stderr, "ERROR: uncertified/numerical paired terminal sample req=%llu (flags=0x%x)\n",
                     (unsigned long long)f1.rq.h.req_id, r1.first.row[kr0].flags);
      }
      if (k1 != ~0ull && (r2.first.row[kr1].flags & (model::ops::kSampNumerical | model::ops::kSampApprox))) {
        std::fprintf(stderr, "ERROR: uncertified/numerical paired terminal sample req=%llu (flags=0x%x)\n",
                     (unsigned long long)f2.rq.h.req_id, r2.first.row[kr1].flags);
      }
    }
    if (sl_trace) {
      std::fprintf(stderr, "PAIR_TRACE ser=%llu,%llu M=%d+%d=%d lbeg=%d lend=%d S=%zu sl_ms=%.2f\n",
                   (unsigned long long)r1.serial, (unsigned long long)r2.serial, owner_.rows, owner_.rows2, M,
                   lbeg, lend, rot_.size(), (now_s() - t_sl0) * 1e3);
    }
    if (!last_slice) {
      owner_.next_layer = lend;
      if (!draining_stop) ws_.decode_due = true;
      r1.t_chunk = r2.t_chunk = now_s();
      return false;
    }
    const bool c1 = owner_.cancelled, c2 = owner_.cancelled2;
    const auto &p1 = r1.prompt(), &p2 = r2.prompt();
    ++r1.tu().chunks;
    S1->prefilled(0, owner_.rows);
    S1->hist.insert(S1->hist.end(), p1.begin(), p1.begin() + owner_.rows);
    r1.pos = owner_.rows;
    r1.replay_done = !c1;
    r1.tu().pending = !c1;
    ++r2.tu().chunks;
    S2->prefilled(0, owner_.rows2);
    S2->hist.insert(S2->hist.end(), p2.begin(), p2.begin() + owner_.rows2);
    r2.pos = owner_.rows2;
    r2.replay_done = !c2;
    r2.tu().pending = false;
    ws_.pf = {};
    owner_ = SliceOwner{};
    if (!draining_stop && !rot_.empty() && pf_deadline_on()) ws_.decode_due = true;
    return true;
  }

  // Match the single-step speculative decoder. Without a measured cost and
  // a token timestamp for every live flight, keep the original boundary.
  int tail_end(int normal, double oldest, bool aged) const {
    if (!owner_.pair_us || rot_.empty() || rot_.size() > 2 || !m_.spec()) return normal;
    if (engram_yield() && !owner_.engram_measured) return normal;  // [0,1) alone understates [1,3)
    const int bs = (int)rot_.size();
    if (bs == 2 && (m_.spec_batch_rows() < 4 || m_.spec_batch_entries() < 2)) return normal;
    for (const Flight& d : rot_)
      if (d.last_token_enqueue_s <= 0) return normal;
    const double step_ms = bs == 1 ? weave_step_ms_[1] : weave_step_ms_first_[bs];
    const uint32_t budget = pf_target_us() > pf_guard_us() ? pf_target_us() - pf_guard_us() : 0;
    const double age = 1e6 * (now_s() - oldest);
    if (!(step_ms > 0 && age >= 0 && age < budget)) return normal;
    const uint32_t decode = std::max((uint32_t)std::ceil(1e3 * step_ms),
                                     model::batch_tail_us(bs, model::ops::spec_body(bs) + 1));
    return weave::tail_slice_end(owner_.next_layer, owner_.rows, owner_.end_layer,
                                 weave::no_yield_layers(engram_yield(), kEngramNoYieldMask),
                                 budget, (uint32_t)std::ceil(age), decode, owner_.pair_us, aged);
  }

  // Execute one layer slice of the currently owned interruptible prefill piece.
  // Returns true when the read itself is finished (sampled, or finished-on-cancel) and ready to settle().
  bool step_owner(Read& r, bool draining_stop) {
    Flight& f = r.f;
    const std::vector<int32_t>& prompt = r.prompt();
    const int n = r.n, s = r.slot;
    Session* S = find(f.rq.h.session_id);
    if (!S || S->slot != s || (int)S->hist.size() != r.pos)
      die("serve: req %llu: owner session mismatch in slot %d at pos %d", (unsigned long long)f.rq.h.req_id, s, r.pos);
    if (Io::cancelled(f.rq)) owner_.cancelled = true;
    Turn& tu = r.tu();
    r.idle_s += now_s() - r.t_chunk;
    const int lbeg = owner_.next_layer;
    int lend = draining_stop ? owner_.end_layer
                             : weave::slice_end(owner_.ced, owner_.replay, lbeg, owner_.rows, owner_.end_layer,
                                                weave::no_yield_layers(engram_yield(), kEngramNoYieldMask));
    const bool measure = !draining_stop && owner_.ced && !owner_.replay && !r.resume &&
                         owner_.rows >= 2048 && !rot_.empty() && fair_weave();
    static const int long_layers = [] {
      const char* value = std::getenv("DSGB10_PF_LONG_LAYERS");
      return value ? std::atoi(value) : 0;
    }();
    if (long_layers > 1 && !draining_stop && owner_.ced && !owner_.replay && !r.resume &&
        !owner_.cancelled && !owner_.pair && rot_.size() == 1 && reads_.size() == 1 &&
        fair_weave() && engram_yield() && !pending_admission() && f.rq.t_recv <= rot_.front().t_first) {
      const Flight& d = rot_.front();
      lend = weave::long_pair_end(lend, lbeg, owner_.end_layer, long_layers, owner_.rows,
                                  int(d.rq.h.n_prompt) - d.q, r.n - r.q, owner_.pos - r.q);
    }
    static const bool warm = std::getenv("DSGB10_PF_WARM_TURN") &&
                             std::strcmp(std::getenv("DSGB10_PF_WARM_TURN"), "1") == 0;
    if (warm && !draining_stop && owner_.ced && !r.resume && !r.owns_images &&
        !owner_.cancelled && !owner_.pair && rot_.size() == 1 && reads_.size() == 1 &&
        fair_weave() && engram_yield() && !pending_admission())
      lend = weave::warm_end(lend, lbeg, owner_.end_layer, r.q, r.n - r.q, owner_.replay);
    const bool aged = measure && r.idle_s - owner_.idle_before >= 2e-6 * pf_target_us();
    const bool tail = model::kRanks == 4 && pf_tail_pair_on() && owner_.split_replay && owner_.pos > r.q &&
                      weave::tail_rows(owner_.rows) && pf_deadline_on() && pf_due_first_on();
    const bool join = (tail || aged) && !draining_stop && !owner_.cancelled &&
                      owner_.ced && !owner_.replay && !r.resume && o_.spec;
    if (!draining_stop && !rot_.empty() && pf_deadline_on()) {
      const double old = oldest_live_decode_enqueue_s();
      if (old > 0.0) {
        deadline_.pending = true;
        deadline_.oldest_enqueue_s = old;
        if (join && lend == lbeg + 1) {
          const int normal = lend;
          lend = tail_end(normal, old, aged);
          if (lend > normal) ++tu.tail_pairs;  // exclude mandatory Engram pairs
        }
      }
    }
    const bool first_slice = owner_.replay ? (lbeg == 20) : (lbeg == 0);
    const bool last_slice = (lend == owner_.end_layer);
    Cmd c{};
    c.op = kCmdPrefill;
    c.slot = s;
    c.pos0 = owner_.pos;
    c.rows = owner_.rows;
    c.sp = f.sp;
    c.handle = S->h;
    c.pf_lbeg = lbeg;
    c.pf_lend = lend;
    c.n_snaps = owner_.n_snaps;
    std::copy(owner_.snaps, owner_.snaps + owner_.n_snaps, c.snaps);
    if (owner_.replay) {
      c.flags = kPfCed | kPfReplayOnly | (last_slice ? kPfSample : 0);
    } else {
      const bool do_sample = last_slice && owner_.pc_last && !owner_.split_replay && !owner_.cancelled;
      c.flags = (do_sample ? kPfSample : 0) | (owner_.ced ? kPfCed : 0) |
                ((first_slice && owner_.pc_fresh) ? kPfFresh : 0);
      c.next = (last_slice && !owner_.cancelled) ? owner_.next_rows : 0;
    }
    if (parked_.active) c.flags |= kPfSide;
    const bool sl_trace = gap_trace_lvl() > 0;
    const double t_sl0 = (sl_trace || join || measure) ? now_s() : 0.0;
    uint64_t k = ~0ull;
    {
      WatchdogGuard wd_guard(wd_);
      issue(c);
      k = run_prefill(m_, c);
      if (!last_slice) {
        m_.drain();
        tu.add_split(m_);
      } else {
        if (k != ~0ull) r.first = m_.wait(k), r.first_row = 0;
        if (owner_.replay) {
          if (owner_.cancelled) m_.drain();
          else tu.pending = true;
        } else {
          if (!owner_.pc_last || owner_.split_replay || owner_.cancelled) {
            m_.drain();
            tu.add_split(m_);
          } else {
            tu.pending = true;
          }
        }
      }
    }
    const double sl_ms = (sl_trace || join || measure) ? (now_s() - t_sl0) * 1e3 : 0.0;
    if ((join || measure) && !last_slice) {
      // The initial Engram pair [0,2) seeds this chunk's estimate (with
      // DSGB10_PF_ENGRAM_YIELD, [0,1) and then [1,2)). Retain the slowest
      // observed cost normalized to two layers until owner reset.
      const double us = 2e3 * sl_ms / (lend - lbeg);
      owner_.pair_us = std::max(owner_.pair_us, (uint32_t)std::ceil(std::min<double>(UINT32_MAX, us)));
      if (engram_yield() && weave::covers_layers(kEngramNoYieldMask, lbeg, lend)) owner_.engram_measured = true;
      if (measure) r.pair_us_per_row = std::max(1u, (uint32_t)std::ceil(double(owner_.pair_us) / owner_.rows));
      if (measure && engram_yield()) r.layer_us_per_row = weave::layer_us_per_row(owner_.pair_us, owner_.rows);
    }
    if (sl_trace) {
      int compat = 0;
      const int cr_lim = active_chunk_rows(!rot_.empty());
      for (const Read& qrd : reads_) {
        if (qrd.serial == r.serial) continue;
        if (!qrd.ced && !qrd.resume && !qrd.owns_images && !qrd.replay_pending && !Io::cancelled(qrd.f.rq) &&
            qrd.n - qrd.pos <= cr_lim) ++compat;
      }
      std::fprintf(stderr,
                   "SLICE_TRACE req=%llu ser=%llu slot=%d n=%d q=%d pos=%d rows=%d lbeg=%d lend=%d ced=%d rep=%d S=%zu sl_ms=%.2f compat=%d\n",
                   (unsigned long long)f.rq.h.req_id, (unsigned long long)r.serial, s, n, r.q, owner_.pos,
                   owner_.rows, lbeg, lend, (int)owner_.ced, (int)owner_.replay, rot_.size(), sl_ms, compat);
    }
    if (!last_slice) {
      owner_.next_layer = lend;
      if (!draining_stop) ws_.decode_due = true;
      r.t_chunk = now_s();
      return false;
    }
    // Terminal slice completed: commit logical chunk state once.
    const bool was_replay = owner_.replay;
    const bool was_ced = owner_.ced;
    const bool was_split_replay = owner_.split_replay;
    const bool was_cancelled = owner_.cancelled;
    if (was_replay) {
      owner_ = SliceOwner{};
      r.replay_pending = false;
      r.replay_done = !was_cancelled;
      if (pending_replay_serial_ == r.serial) pending_replay_serial_ = 0;
      if (!draining_stop && !rot_.empty() && pf_deadline_on()) ws_.decode_due = true;
      return true;
    }
    for (int i = 0; i < owner_.n_snaps; ++i) {
      if (was_ced && owner_.snaps[i] < n) S->enc_snaps.push_back(owner_.snaps[i]);
      else if (was_split_replay && owner_.snaps[i] == n) r.end_snap = true;
    }
    ++tu.chunks;
    S->prefilled(owner_.pos, owner_.rows);
    S->hist.insert(S->hist.end(), prompt.begin() + owner_.pos, prompt.begin() + owner_.pos + owner_.rows);
    r.pos += owner_.rows;
    ws_.pf = owner_.pf_after;
    owner_ = SliceOwner{};
    if (was_cancelled) {
      r.replay_done = false;
      if (!draining_stop && !rot_.empty() && pf_deadline_on()) ws_.decode_due = true;
      return true;
    }
    if (r.pos == n) {
      if (was_split_replay) {
        r.replay_pending = true;
        pending_replay_serial_ = r.serial;
        ws_.decode_due = true;
        r.t_chunk = now_s();
        return false;
      }
      r.replay_done = true;
      if (!draining_stop && !rot_.empty() && pf_deadline_on()) ws_.decode_due = true;
      return true;
    }
    ws_.decode_due = true;
    r.t_chunk = now_s();
    return false;
  }

  // The next chunk of r's read, of at most prefill_rows rows; a short remainder as one step. With it, at
  // once, what may not be parted from it (weave.h). True when the read is over: its last chunk ran (its
  // sample: r.first), or its client cancelled.
  bool chunk(Read& r, bool has_decoders, int row_limit = 0) {
    if (owner_.active && owner_.serial == r.serial) return step_owner(r, false);
    Flight& f = r.f;
    const std::vector<int32_t>& prompt = r.prompt();
    const int n = r.n, s = r.slot, lvl = reuse_exact();
    const bool ced = r.ced, resume = r.resume;
    Session* S = find(f.rq.h.session_id);
    if (!S || S->slot != s || (int)S->hist.size() != r.pos)
      die("serve: req %llu: its session is not in slot %d at position %d as its read left it",
          (unsigned long long)f.rq.h.req_id, s, r.pos);
    Turn& tu = r.tu();
    const double idle_before = r.idle_s;
    r.idle_s += now_s() - r.t_chunk;
    if (r.replay_pending) {
      if (Io::cancelled(f.rq)) return true;
      if (has_decoders && (pf_slice_mask() & 4) && !owner_.active) {
        owner_ = SliceOwner{};
        owner_.active = true;
        owner_.serial = r.serial;
        owner_.replay = true;
        owner_.ced = true;
        owner_.pos = n;
        owner_.rows = kReplay;
        owner_.next_layer = 20;
        owner_.end_layer = model::kLayers;
        if (r.end_snap) owner_.snaps[owner_.n_snaps++] = n;
        r.t_chunk = now_s();
        return step_owner(r, false);
      }
      Cmd c{};
      c.op = kCmdPrefill;
      c.slot = s;
      c.pos0 = n;
      c.rows = kReplay;
      c.flags = kPfCed | kPfSample | kPfReplayOnly | (parked_.active ? kPfSide : 0);
      c.sp = f.sp;
      c.handle = S->h;
      if (r.end_snap) c.snaps[c.n_snaps++] = n;
      {
        WatchdogGuard wd_guard(wd_);
        issue(c);
        const uint64_t k = run_prefill(m_, c);
        if (k != ~0ull) r.first = m_.wait(k), r.first_row = 0;
        tu.pending = true;
      }
      r.replay_pending = false;
      r.replay_done = true;
      if (pending_replay_serial_ == r.serial) pending_replay_serial_ = 0;
      return true;
    }
    for (;;) {
      if (Io::cancelled(f.rq)) return true;
      const int pos = r.pos;
      const int base_cr = row_limit > 0 ? row_limit : active_chunk_rows(has_decoders);
      int cr = (has_decoders && ced) ? weave::ced_chunk_rows(r.n - pos, base_cr, kReplay) : base_cr;
      weave::Last pf_copy = ws_.pf;
      const weave::Piece pc = weave::piece(r, pf_copy, cr, kReplay);
      const int R = pc.rows;
      const bool last = pc.last;
      const bool split_replay = has_decoders && ced && last && o_.weave_ms > 0;
      bool img = false;  // vision: rows of an image span take the chunk path (the step path has no injection)
      for (const fe::ImageSpan& sp : f.rq.spans) img = img || weave::needs_image_rows(sp.start, sp.rows, pos);
      const bool step_ok = resume || lvl < 1 || n <= o_.small_rows;
      const bool use_rows_step = R <= o_.small_rows && !ced && !img && step_ok;
      const int smask = pf_slice_mask();
      const bool whole_exact = has_decoders && !ced && whole_exact_rows() > 0 && R <= whole_exact_rows();
      const bool want_slice = has_decoders && !use_rows_step && !whole_exact && !r.owns_images && !owner_.active &&
                              ((ced && (smask & 2)) || (!ced && (smask & 1) && R > o_.small_rows));
      if (want_slice) {
        owner_ = SliceOwner{};
        owner_.active = true;
        owner_.serial = r.serial;
        owner_.replay = false;
        owner_.ced = ced;
        owner_.split_replay = split_replay;
        owner_.pc_last = last;
        owner_.pc_fresh = pc.fresh;
        owner_.pc_more = pc.more;
        owner_.idle_before = idle_before;
        owner_.pos = pos;
        owner_.rows = R;
        const int rest = n - pos - R;
        const int next_cr = (has_decoders && ced) ? weave::ced_chunk_rows(rest, base_cr, kReplay) : base_cr;
        owner_.next_rows = pc.lookahead && (rest > o_.small_rows || ced || !step_ok) ? std::min(next_cr, rest) : 0;
        owner_.next_layer = 0;
        owner_.end_layer = ced ? 20 : model::kLayers;
        owner_.pf_after = pf_copy;
        owner_.n_snaps = prefill_snaps(owner_.snaps, pos, R, n, o_.snap_every, o_.snap_thin, S->anchor);
        r.t_chunk = now_s();
        return step_owner(r, false);
      }
      ws_.pf = pf_copy;
      Cmd c{};
      c.slot = s;
      c.pos0 = pos;
      c.rows = R;
      c.sp = f.sp;
      c.handle = S->h;
      c.n_snaps = prefill_snaps(c.snaps, pos, R, n, o_.snap_every, o_.snap_thin, S->anchor);
      {
        WatchdogGuard wd_guard(wd_);
        // WARM: a prompt's remainder keeps the prefill path. INTEG: except a prompt of at most --small-rows positions, which a
        // cold run computes as one decode step (so with the level on, a cold short prompt still gives today's reply)
        if (use_rows_step) {
          r.all_pf = false;
          c.op = kCmdRows;
          std::copy(prompt.begin() + pos, prompt.begin() + pos + R, c.tokens);
          issue(c);
          const uint64_t k = run_rows(m_, c);
          r.first = m_.wait(k);
          tu.rows_ms += m_.last_gpu_ms();
          r.first_row = R - 1;
          S->w = std::max(S->w, pos + R + (m_.spec() ? std::max(dspark::draft_rows(), dspark::draft_rows_batch()) : 0));  // its draft's block keys
        } else {
          c.op = kCmdPrefill;
          c.flags = ((last && !split_replay) ? kPfSample : 0) | (ced ? kPfCed : 0) | (pc.fresh ? kPfFresh : 0) |
                    (parked_.active ? kPfSide : 0);
          const int rest = n - pos - R;
          // The next chunk's Engram lookups start now, when it comes next (weave.h): they run while this
          // chunk computes. A run of the requests decoding may come between the two; they are done by then.
          const int next_cr = (has_decoders && ced) ? weave::ced_chunk_rows(rest, base_cr, kReplay) : base_cr;
          c.next = pc.lookahead && (rest > o_.small_rows || ced || !step_ok) ? std::min(next_cr, rest) : 0;
          for (int i = 0; i < c.n_snaps; ++i) {
            if (ced && c.snaps[i] < n) S->enc_snaps.push_back(c.snaps[i]);  // the replay covers only one at n
            else if (split_replay && c.snaps[i] == n) r.end_snap = true;
          }
          issue(c);
          const uint64_t k = run_prefill(m_, c);
          if (k != ~0ull) r.first = m_.wait(k), r.first_row = 0;
          if (!last || split_replay) m_.drain();  // the last chunk's tail (the draft windows' seeding) drains after tok0 is out
          if (!last || split_replay) tu.add_split(m_);
          else tu.pending = true;
          ++tu.chunks;
          S->prefilled(pos, R);
        }
      }
      S->hist.insert(S->hist.end(), prompt.begin() + pos, prompt.begin() + pos + R);
      r.pos += R;
      if (r.pos == n) {
        if (split_replay) {
          r.replay_pending = true;
          pending_replay_serial_ = r.serial;
          r.t_chunk = now_s();
          return false;
        }
        r.replay_done = true;
        return true;
      }
      if (!pc.more) break;
    }
    r.t_chunk = now_s();
    return false;
  }

  // The end of r's read: its first token (the flight's next to feed) sent, the last chunk's tail drained,
  // the snapshot at the prompt's end. False when that token (or a cancel) ended the request.
  bool end(Read& r) {
    Flight& f = r.f;
    const bool resume = r.resume, ced = r.ced, cancelled = !r.replay_done;
    if (pending_replay_serial_ == r.serial) pending_replay_serial_ = 0;
    const fe::SubmitHeader& h = f.rq.h;
    const int n = r.n, q = r.q, pos = r.pos, s = r.slot;
    Turn& tu = r.tu();
    Session* S = find(h.session_id);
    if (!S || S->slot != s) die("serve: req %llu: its session left slot %d during its read", (unsigned long long)h.req_id, s);
    if (mark_read_ == &r) {  // else another read's begin took the marks, and read this one's
      if (!cancelled) r.ops_gpu_ms = m_.mark_ms(0, 1);
      mark_read_ = nullptr;
    }
    if (!resume && r.idle_s >= 0.005)
      std::printf("serve: req %llu read: %d rows in %d chunks, %.1f ms between them (other requests' reads and "
                  "decode steps)\n", (unsigned long long)h.req_id, pos - q, tu.chunks, 1e3 * r.idle_s);
    if (r.owns_images) {  // only the installing read clears the rows, including on cancel
      Cmd c{};
      c.op = kCmdImages;
      c.n = 0;
      issue(c);
      m_.set_images(0, nullptr, nullptr, nullptr);
      r.owns_images = false;
    }
    if (!f.rq.spans.empty()) {
      for (const fe::ImageSpan& sp : f.rq.spans) {
        if ((int)(sp.start + sp.rows) > q && (int)(sp.start + sp.rows) <= pos) S->img_spans.push_back(sp);
      }
    }
    // WARM: [0, pos) is the prefill path's when this run was, from a restart at or below the source's frontier
    S->pf = r.all_pf && q <= r.src_pf ? pos : std::min(r.src_pf, q);
    const double t_first = now_s();
    if (resume) f.resume_s += t_first - r.t0;
    else {
      if (!r.first_emitted) f.t_first = t_first;
      f.prefill_wait_us = us(r.idle_s);
    }
    if (ced && !cancelled) S->dec_lo = n - kReplay;
    auto drain = [&] {
      WatchdogGuard wd_guard(wd_);
      m_.drain();
    };
    if (cancelled || Io::cancelled(f.rq)) {
      drain();
      if (r.end_snap && !r.replay_done) {
        Cmd c{};
        c.op = kCmdState;
        c.slot = s;
        c.ops[c.n_ops++] = {kStDropSnap, S->h, n, 0};
        issue(c);
      }
      return ended(f, fe::kCancelled);
    }

    // ---- the token, the next to feed; then the last chunk's tail drains
    if (r.first.row[r.first_row].flags & (model::ops::kSampNumerical | model::ops::kSampApprox)) {
      std::fprintf(stderr, "ERROR: uncertified/numerical first token for req=%llu (flags=0x%x); aborting request\n",
                   (unsigned long long)f.rq.h.req_id, r.first.row[r.first_row].flags);
      drain();
      if (r.end_snap && !r.replay_done) {
        Cmd c{};
        c.op = kCmdState;
        c.slot = s;
        c.ops[c.n_ops++] = {kStDropSnap, S->h, n, 0};
        issue(c);
      }
      return ended(f, fe::kError);
    }
    const int32_t tok0 = r.first.row[r.first_row].token;
    if (!r.first_emitted) {
      tokens(f.rq, r.first, r.first_row);
      f.last_token_enqueue_s = now_s();
      f.out.push_back(tok0);
      r.first_emitted = true;
    }
    drain();
    tu.ops_gpu_ms = r.ops_gpu_ms;
    if (tu.pending) tu.add_split(m_);  // the last chunk's
    tu.tail_ms = 1e3 * (now_s() - t_first);
    // the window snapshot at the prompt's end (a first run's): a later request that keeps the prompt but
    // not what was generated after it (an agent dropping the reasoning, say) restarts there
    if (!resume && n >= 128 && n % o_.snap_every != 0 && n != S->pe_snap) {
      Cmd c{};
      c.op = kCmdState;
      c.slot = s;
      if (S->pe_snap >= 0) c.ops[c.n_ops++] = {kStDropSnap, S->h, S->pe_snap, 0};
      c.ops[c.n_ops++] = {kStSnap, S->h, n, 0};
      S->pe_snap = n;
      issue(c);
    }
    if (stop_id(f, tok0)) return ended(f, fe::kStop);
    if ((int)f.out.size() >= (int)h.max_new_tokens) return ended(f, fe::kLength);
    return true;
  }

  // Vision: rq's spans and rows to every rank (kCmdImages), for the prefill chunks that follow. A span that
  // ends at or before q is already in the slot's state - the plan reused it - so its rows are neither sent
  // nor injected: a turn that re-sends the figures of its transcript then costs no ring traffic at all
  // (73 MB, ~1.5 s for ten images before this). The rows of the rest go out as one block, in span order.
  // True only when this read installed shared model state.
  bool images(const Request& rq, int q) {
    std::vector<size_t> keep;
    std::vector<size_t> offs(rq.spans.size());  // each present span's rows' offset in rq.img
    size_t acc = 0, rows = 0;
    for (size_t i = 0; i < rq.spans.size(); ++i) {
      const fe::ImageSpan& sp = rq.spans[i];
      offs[i] = acc;
      if (rq.span_has_rows(i)) acc += sp.rows;
      if (weave::needs_image_rows(sp.start, sp.rows, q)) {
        if (!rq.span_has_rows(i)) die("serve: req %llu missing rows for image span %zu", (unsigned long long)rq.h.req_id, i);
        keep.push_back(i), rows += sp.rows;
      }
    }
    if (keep.empty()) {
      std::printf("serve: req %llu images: %zu spans, all within the reused %d tokens, nothing to send\n",
                  (unsigned long long)rq.h.req_id, rq.spans.size(), q);
      return false;
    }
    const double t0 = now_s();
    Cmd c{};
    c.op = kCmdImages;
    c.n = (int)keep.size();
    issue(c);
    std::vector<int32_t> lh(2 * keep.size());
    std::vector<uint16_t> buf;
    buf.reserve(rows * fe::kImageDim);
    for (size_t k = 0; k < keep.size(); ++k) {
      const fe::ImageSpan& sp = rq.spans[keep[k]];
      lh[k] = (int32_t)sp.start, lh[keep.size() + k] = (int32_t)(sp.start + sp.rows);
      const uint16_t* a = rq.img.data() + offs[keep[k]] * fe::kImageDim;
      buf.insert(buf.end(), a, a + (size_t)sp.rows * fe::kImageDim);
    }
    bcast_payload(ring_, lh.data(), lh.size() * 4, 0);
    bcast_payload(ring_, buf.data(), buf.size() * 2, 0);
    m_.set_images(c.n, lh.data(), lh.data() + c.n, buf.data());
    std::printf("serve: req %llu images: %d of %zu spans, %zu rows, sent to every rank in %.1f ms\n",
                (unsigned long long)rq.h.req_id, c.n, rq.spans.size(), buf.size() / fe::kImageDim,
                1e3 * (now_s() - t0));
    return true;
  }

  bool ended(Flight& f, uint32_t why) {
    finish(f, why);
    return false;
  }
  static bool stop_id(const Flight& f, int32_t t) { return std::count(f.rq.stop.begin(), f.rq.stop.end(), t) > 0; }

  // Positions a request may reach: its prompt and every token it may generate (the slot must hold them).
  int need_clamped(const Request& rq) const {
    return (int)std::min<int64_t>((int64_t)rq.prompt.size() + rq.h.max_new_tokens, o_.max_ctx);
  }
  bool fits(int s, int need) const { return need <= m_.slot_ctx(s); }

  // Pool mode only keeps in-flight sessions in slot_. An idle session's restart
  // state belongs to the existing snapshot store, not the live reservation.
  int pool_used() const {
    int used = 0;
    for (int s = 0; s < (int)slot_.size(); ++s)
      if (slot_[s]) used += m_.slot_ctx(s);
    return used;
  }
  static int rounded_kv(int n) {
    return ((n + model::kKvQuantum - 1) / model::kKvQuantum) * model::kKvQuantum;
  }
  void reserve_kv(int slot, int need) {
    const int size = rounded_kv(need), used = pool_used();
    if (slot_[slot] || size <= 0 || used + size > m_.kv_pool()) die("kv pool: invalid reservation");
    std::vector<int> live;
    for (int s = 0; s < (int)slot_.size(); ++s)
      if (slot_[s]) live.push_back(s);
    std::sort(live.begin(), live.end(), [&](int a, int b) { return m_.kv_base(a) < m_.kv_base(b); });
    const int span = size + model::kKvGuard;
    const int end = m_.kv_pool() + (int)slot_.size() * model::kKvGuard;
    int base = 0;
    for (int s : live) {
      if (m_.kv_base(s) - base >= span) break;
      base = m_.kv_base(s) + m_.slot_ctx(s) + model::kKvGuard;
    }
    // First fit failed despite enough total space. Compact left in source
    // order so a move never overwrites a later source. No kernel is in flight
    // across the command boundary; operations run in order on every rank.
    std::vector<StateOp> ops;
    int moved = 0;
    if (base + span > end) {
      base = 0;
      for (int s : live) {
        if (m_.kv_base(s) != base) {
          // Between chunks the committed history covers the prefill frontier.
          // w also covers speculative writes ahead of that history. An older
          // end snapshot may record a high-water mark past this reservation.
          const Session& x = sess_.at(slot_[s]);
          const int cap = m_.slot_ctx(s);
          if ((int)x.hist.size() > cap) die("kv pool: history exceeds reservation");
          const int high = std::min(cap, std::max((int)x.hist.size(), x.w));
          const int copy = (high + model::kKvGuard - 1) / model::kKvGuard * model::kKvGuard;
          ops.push_back({kStKvMove, s, base, copy});
          moved += copy;
        }
        base += m_.slot_ctx(s) + model::kKvGuard;
      }
    }
    ops.push_back({kStKvBind, slot, base, size});
    state(ops);
    std::printf("kvpool: bind slot=%d need=%d size=%d base=%d used=%d live=%zu moves=%zu copied=%d\n",
                slot, need, size, base, used + size, live.size() + 1, ops.size() - 1, moved);
  }
  // A slot for a session that holds none, among those that hold `need` positions (with big slots, the small
  // ones first): a free one; else the least recently used one whose session no request uses (its state goes
  // to the store); else, with time-slicing, the slot of the paused request whose turn comes last. Never the
  // slot of a session in `keep`. -1: none.
  int pick_slot(const std::set<uint64_t>& keep, int need = 0) const {
    const int ns = (int)slot_.size();
    if (m_.kv_pool()) {
      if (pool_used() + rounded_kv(need) > m_.kv_pool()) return -1;
      for (int s = 0; s < ns; ++s)
        if (!slot_[s]) return s;
      return -1;
    }
    const int big = m_.slot_ctx(0);
    for (int pass = 0; pass < 2; ++pass)  // small slots first (big_slots), so that the big ones stay for long requests
      for (int s = 0; s < ns; ++s)
        if (!slot_[s] && fits(s, need) && (pass == 1 || m_.slot_ctx(s) < big)) return s;
    int best = -1;
    uint64_t used = UINT64_MAX;
    for (int s = 0; s < ns; ++s) {
      if (!fits(s, need) || flying_.count(slot_[s]) || keep.count(slot_[s])) continue;
      const auto it = sess_.find(slot_[s]);
      const uint64_t u = it == sess_.end() ? 0 : it->second.used;
      if (u < used) best = s, used = u;
    }
    if (best >= 0 || o_.slice <= 0) return best;
    for (auto it = rot_.rbegin(); it != rot_.rend(); ++it) {
      const auto x = sess_.find(it->rq.h.session_id);
      if (x != sess_.end() && x->second.slot >= 0 && !keep.count(x->first) && fits(x->second.slot, need))
        return x->second.slot;
    }
    return -1;
  }
  // Peeking the oldest pending submit avoids pausing a full batch just to
  // move another request from the input queue to the capacity queue.
  static bool serial_req_on() {
    static const bool on = getenv("DSGB10_SERIAL_REQ") && atoi(getenv("DSGB10_SERIAL_REQ")) > 0;
    return on;
  }
  // True while an active flight holds the opt-in serial-admission gate: queued requests cannot be
  // admitted until it finishes, so they must not count as imminent admissions for pause/burst/ramp.
  bool serial_gated() const { return serial_req_on() && !flying_.empty(); }
  const Request* pending_admission() const {
    if (serial_gated()) return nullptr;
    if (!wait_.empty()) return &wait_.front();
    if (!ready_.empty()) return &ready_.front();
    return io_.next_submit();
  }
  bool pause_for_admission(bool retiring = false) const {
    const Request* next = pending_admission();
    if (retiring && (next || (serial_req_on() && !wait_.empty()))) return true;  // finish() releases its extent only after this run
    if (!next) return false;
    if (!m_.kv_pool()) return o_.slice > 0 || pick_slot({}) >= 0;
    return Io::cancelled(*next) || flying_.count(next->h.session_id) || can_start(*next);
  }

  static constexpr uint32_t kPaused = ~0u, kTurn = ~0u - 1;  // a run's ends that are not the request's

  // the interleave's pause of a run is due (run)
  bool due() const { return weave_until_ > 0 && now_s() >= weave_until_; }
  // A run's end `why` for flight f after `sampled` tokens, with its turn counted (weave.h): a turn that the
  // interleave paused (woven) goes on in the next run, until its tokens add up to a turn's.
  uint32_t turn_end(Flight& f, bool turns, bool /*woven*/, int sampled, uint32_t why) const {
    if (turns && why == kPaused) return weave::turn_spent(f.turn, o_.slice, sampled) ? kTurn : kPaused;
    f.turn = 0;
    return why;
  }

  // Check again *after* the normal one-step pause. Do not prelaunch a
  // second step across a cancellation, admission or long first step.
  uint32_t decode_solo(Flight& f, bool turns, int steps) {
    static const bool on = std::getenv("DSGB10_PF_DECODE_BUDGET") &&
                           std::strcmp(std::getenv("DSGB10_PF_DECODE_BUDGET"), "1") == 0;
    if (!on || steps != 1 || !owner_.active || !owner_.ced || owner_.pair || owner_.replay ||
        owner_.cancelled || pending_replay_serial_ || !deadline_.pending || !rot_.empty() ||
        !fair_weave() || !o_.spec || !m_.spec())
      return decode_one(f, turns, steps);

    const double start = now_s();
    const auto why = decode_one(f, turns, steps);
    if (why != kPaused || g_stop || f.last_token_enqueue_s < start) return why;
    const int rows = std::max(1, f.next_rows);
    const int left = (int)f.rq.h.max_new_tokens - (int)f.out.size();
    if (!weave::DecodeBudget::can_extend(Io::cancelled(f.rq), pending_admission() != nullptr, left, rows)) return why;
    const double now = now_s();
    Read* read = nullptr;
    for (Read& r : reads_) {
      if (r.serial == owner_.serial) read = &r;
      else if (now - r.t_chunk >= 2e-6 * pf_target_us()) return why;
    }
    if (!read || read->resume || read->owns_images || Io::cancelled(read->f.rq)) return why;
    const bool small = read->n - read->q <= 2048;
    if (!small && !weave::DecodeBudget::fits_long_read(left, read->n - owner_.pos - owner_.rows,
                                                       active_chunk_rows(true), kReplay)) return why;
    // Price the entire continuation before granting it, even if decode_one
    // later trims or invalidates it. Keep one deadline across both steps.
    auto budget = fair_budget(now, read->t_chunk, 1);
    budget.decode_us = std::max(budget.decode_us, model::batch_tail_us(1, model::ops::spec_body(rows) + 1));
    if (!f.decode_budget.allow(budget, read->extra_decode_us, small,
                               us(start - f.t_paused), us(now - start)))
      return why;
    deadline_.oldest_enqueue_s = read->t_chunk;
    const auto result = decode_one(f, turns, 1);
    f.decode_budget.charge(read->extra_decode_us, us(now_s() - now));
    return result;
  }

  // A run: the requests at the front of the turns, as many as there are slots, each with its session live
  // in its slot (one that lost its slot resumes first, in a slot taken from a request further back), decode
  // together (batch_loop, a row of each per step) or one alone (the speculative loop, with drafts). Each runs
  // to its end, or until a new request that can have a slot pauses them all (prefill first), or, while
  // requests wait for a slot, for a turn of o_.slice tokens. Then they wait again: the paused ones first, in
  // their order, those whose turn is over last.
  bool run() {  // whether anything ran: a flight was admitted to a slot and decoded
    std::vector<Flight> fl;
    std::set<uint64_t> keep;
    std::deque<Flight> later;  // big_slots: flights that need a big slot while every one is in this run
    while (fl.size() < slot_.size() && !rot_.empty()) {
      Flight f = std::move(rot_.front());
      rot_.pop_front();
      const auto it = sess_.find(f.rq.h.session_id);
      const int need = need_clamped(f.rq);
      const bool live = it != sess_.end() && it->second.slot >= 0 && fits(it->second.slot, need);
      if (!live && (owner_.active || parked_.active || pending_replay_serial_ != 0 || pick_slot(keep, need) < 0)) {
        later.push_back(std::move(f));
        continue;
      }
      f.paused_s += now_s() - f.t_paused;
      if (!live) {  // its session lost its slot: the prompt and the tokens sent so far, read from the store
        f.clear_cont();
        reads_.emplace_back();
        const auto rd = std::prev(reads_.end());
        rd->f = std::move(f);
        rd->resume = true;
        if (!begin(*rd, keep)) {  // it ended
          reads_.erase(rd);
          continue;
        }
        const bool has_dec = !rot_.empty() || !fl.empty();
        if (!whole(*rd, has_dec)) continue;  // a long one (the store lost the session): its chunks take their turns
        while (!chunk(*rd, false)) {
        }
        const bool on = end(*rd);
        f = std::move(rd->f);
        reads_.erase(rd);
        if (!on) continue;
      }
      keep.insert(f.rq.h.session_id);
      fl.push_back(std::move(f));
    }
    for (auto it = later.rbegin(); it != later.rend(); ++it) rot_.push_front(std::move(*it));
    if (fl.empty()) {
      ws_.ran();
      // every flight in the rotation waits for a slot that fits none of them: a request whose need
      // (prompt + max_new_tokens) exceeds every slot's context, or whose session's slot a flying
      // request holds. Only an event can change this (a submit, a release, a cancel), so say so once
      // in a while: otherwise the engine serves, the log is silent, and loop() re-checks the same
      // state as fast as it can on a core of its own.
      if (unix_now() - rot_wait_log_ >= 10.0) {
        int mx = 0;
        for (const Flight& f : rot_) mx = std::max(mx, need_clamped(f.rq));
        rot_wait_log_ = unix_now();
        std::printf("serve: %zu request(s) wait in the rotation: no slot fits (need up to %d positions, the biggest slot holds %d)\n",
                    rot_.size(), mx, m_.slot_ctx(0));
      }
      return false;
    }
    const bool turns = o_.slice > 0 && !rot_.empty();  // requests wait for a slot: a turn each
    std::vector<uint32_t> why(fl.size());
    // the interleave: with reads in progress the run pauses after weave_ms, for a read's next chunk;
    // broadcast a deterministic planned step budget using measured per-batch-size step duration so
    // spec_loop / spec_batch_loop stop ahead-launching on the final planned step without overrunning weave_ms.
    weave_until_ = reads_.empty() ? 0 : now_s() + 1e-3 * o_.weave_ms;
    const int bs = std::min<int>((int)fl.size(), 16);
    const double est_step = weave_step_ms_[bs] > 0 ? weave_step_ms_[bs] : (bs == 1 ? 26.0 : 38.0);
    const int planned_steps = (owner_.active || parked_.active || pending_replay_serial_ != 0 ||
                               (pf_deadline_on() && deadline_.pending)) ? 1
                              : !reads_.empty() && o_.weave_ms > 0
                                  ? std::clamp((int)std::lround((double)o_.weave_ms / est_step), 1, 6)
                              : grace_until_ > 0 ? 2
                                                 : 0;
    if (fl.size() == 1) why[0] = decode_solo(fl[0], turns, planned_steps);
    else decode_batch(fl, turns, why, planned_steps);
    last_decode_out_s_ = now_s();
    deadline_.pending = false;
    deadline_.oldest_enqueue_s = 0.0;
    ++deadline_.generation;
    weave_until_ = 0;
    // the interleave: a run that a new request cut short is not the run after a chunk (weave.h): the next is.
    // Must also clear decode_due while pending_replay_serial_ != 0 because loop() skips io_.pop() until replay finishes.
    const bool interrupted = !owner_.active && !parked_.active && pending_replay_serial_ == 0 && io_.next_submit() &&
                             grace_until_ <= 0;
    ws_.after_run(interrupted, !reads_.empty() && fair_weave());
    std::vector<Flight> paused;
    for (size_t k = 0; k < fl.size(); ++k) {
      fl[k].t_paused = now_s();
      if (why[k] == kPaused) paused.push_back(std::move(fl[k]));
      else if (why[k] == kTurn) rot_.push_back(std::move(fl[k]));
      else finish(fl[k], why[k]);
    }
    for (auto it = paused.rbegin(); it != paused.rend(); ++it) rot_.push_front(std::move(*it));
    return true;
  }

  // Session S's history for a run that feeds the flight's next token at pos: the positions before it (one
  // more, the token's own, when a run before fed it: it goes in again, with the same KV).
  void rejoin(Session& S, int pos, uint64_t req) {
    if ((int)S.hist.size() < pos)
      die("serve: req %llu: its session holds %zu positions, its next token goes at %d", (unsigned long long)req,
          S.hist.size(), pos);
    S.hist.resize(pos);
  }

  // Flight f's run alone, in its slot: the decode loop (speculative with drafts, unless --no-spec) from its
  // next token on. Its end (fe::k*), or kPaused / kTurn.
  uint32_t decode_one(Flight& f, bool turns, int planned_steps = 0) {
    const fe::SubmitHeader& h = f.rq.h;
    Session* S = find(h.session_id);
    const int pos = (int)(f.rq.prompt.size() + f.out.size()) - 1, max_new = (int)h.max_new_tokens;
    const int left = max_new - (int)f.out.size();
    rejoin(*S, pos, h.req_id);
    Cmd c{};
    c.op = kCmdDecode;
    c.slot = S->slot;
    c.pos0 = pos;
    c.tokens[0] = f.out.back();
    c.sp = f.sp;
    c.max_new = turns ? std::min(left, weave::turn_left(f.turn, o_.slice)) : left;  // a turn while others wait for a slot
    c.limit = m_.slot_ctx(S->slot);
    const int pos_end_solo = (int)std::min<int64_t>(c.limit, (int64_t)pos + c.max_new);
    int rr = o_.spec ? valid_cont(f, S->slot, pos, pos_end_solo) : 0;
    if (rr > 1 && pf_deadline_on() && (owner_.active || parked_.active || deadline_.pending)) {
      const double dl_ref = deadline_.oldest_enqueue_s > 0.0 ? deadline_.oldest_enqueue_s : last_decode_out_s_;
      if (dl_ref > 0.0) {
        const double elapsed_ms = 1e3 * std::max(0.0, now_s() - dl_ref);
        const uint32_t budget_us = pf_target_us() > pf_guard_us() ? pf_target_us() - pf_guard_us() : 0u;
        const double slack_ms = 1e-3 * (double)budget_us - elapsed_ms;
        if (slack_ms <= 0.0) {
          rr = 1;
        } else {
          const uint32_t slack_us = (uint32_t)(slack_ms * 1000.0);
          rr = slack_us == 0 ? 1 : std::min(rr, model::batch_resume_row_cap(1, rr, slack_us));
        }
      }
    }
    if (rr > 1) {
      c.rows = rr;
      std::copy(f.next_tok, f.next_tok + rr, c.tokens);
    } else {
      c.rows = 1;
      c.tokens[0] = f.out.back();
    }
    f.clear_cont();
    c.n_stop = (int)f.rq.stop.size();
    std::copy(f.rq.stop.begin(), f.rq.stop.end(), c.stop);
    c.ahead = 1;
    c.handle = S->h;
    c.snap_every = o_.snap_every;
    c.spec = o_.spec;
    c.max_steps = o_.spec ? planned_steps : 0;
    c.spec_drafts = o_.spec_drafts;
    c.spec_thresh = o_.spec_thresh;
    std::copy(o_.spec_cost, o_.spec_cost + 3, c.spec_cost);
    c.spec_gate = o_.spec_gate;
    std::copy(o_.spec_row_ms, o_.spec_row_ms + model::ops::kDrafts + 1, c.spec_row_ms);
    c.spec_tok = f.spec_tok, c.spec_ms = f.spec_ms;  // the drafts' rate goes on from the last run
    const double t_dec = now_s();
    issue(c);
    std::vector<int32_t> samples;
    uint32_t ctl = 0;
    bool cancel = false, pause = false, woven = false;
    const bool use_burst = tokens_burst_on() && !(f.rq.h.flags & fe::kFlagLogprobs);
    std::vector<int32_t> burst;
    if (use_burst) burst.reserve(model::ops::kSessTok);
    auto flush_burst = [&] {
      if (!burst.empty()) {
        tokens_burst(f.rq, burst.data(), (int)burst.size());
        f.last_token_enqueue_s = now_s();
        burst.clear();
      }
    };
    const DecodeEnd e = decode_loop(m_, c, wd_, [&](int, const model::SampleOut& o, int row) {
      samples.push_back(o.row[row].token);
      if (f.tu.dec1_ms < 0) f.tu.dec1_ms = 1e3 * (now_s() - t_dec);
      if (cancel) return;
      if (Io::cancelled(f.rq)) {
        if (!(ctl & kCtlCancel)) m_.set_ctl(ctl |= kCtlCancel);  // every rank stops after the step that reads it
        cancel = true;
        return;
      }
      if (use_burst) burst.push_back(o.row[row].token);
      else {
        tokens(f.rq, o, row);  // a paused request's last tokens too: the session holds them
        f.last_token_enqueue_s = now_s();
      }
      f.out.push_back(o.row[row].token);
      const bool grace_over = grace_until_ <= 0 || now_s() >= grace_until_;
      if (!(ctl & kCtlPause) && grace_over && pause_for_admission()) {
        m_.set_ctl(ctl |= kCtlPause);
        pause = true;
      } else if (!(ctl & kCtlPause) && c.max_steps <= 0 && due()) {  // fallback wall-clock interleave pause
        m_.set_ctl(ctl |= kCtlPause);
        pause = woven = true;
      }
    }, use_burst ? OnStepFlush(flush_burst) : OnStepFlush());
    flush_burst();
    if (ctl) m_.set_ctl(0);
    const double dec_dt = now_s() - t_dec;
    f.dec_s += dec_dt;
    if (e.vsteps > 0 && dec_dt > 0) update_weave_step_ms(1, 1e3 * dec_dt / e.vsteps);
    f.decoded += e.sampled;
    f.spec_tok = e.spec_tok, f.spec_ms = e.spec_ms;
    add(f.de, e);
    ++f.slices;
    S->w = std::max(S->w, e.written);
    if (e.fed > 0 && e.why != kEndNumerical) {  // the history: the token it started from, and the samples fed after it
      S->hist.push_back(c.tokens[0]);
      S->hist.insert(S->hist.end(), samples.begin(), samples.begin() + std::max(0, e.fed - 1));
    }
    // a pause's last token may be a stop id (the control word ends the loop before it checks them)
    const bool planned_pause = e.why == kEndPause && !pause;
    if (planned_pause) pause = woven = true;
    const uint32_t why = e.why == kEndNumerical                              ? fe::kError
                         : cancel || e.why == kEndCancel                     ? fe::kCancelled
                         : e.why == kEndStop || (!f.out.empty() && stop_id(f, f.out.back())) ? fe::kStop
                         : e.why == kEndContext                              ? fe::kContext
                         : (int)f.out.size() >= max_new                      ? fe::kLength
                         : pause || e.why == kEndPause                       ? kPaused
                                                                             : kTurn;
    const uint32_t res_why = turn_end(f, turns, woven, e.sampled, why);
    if (res_why == kPaused && e.why == kEndPause && e.next_rows > 1) {
      const int npos = (int)(f.rq.prompt.size() + f.out.size()) - 1;
      if (e.next_pos0 == npos && !f.out.empty() && e.next_tok[0] == f.out.back()) {
        f.next_slot = S->slot;
        f.next_rows = e.next_rows;
        f.next_pos0 = e.next_pos0;
        std::copy(e.next_tok, e.next_tok + e.next_rows, f.next_tok);
      }
    }
    return res_why;
  }

  // The flights' run together, each in its own slot: a row of each per step (batch_loop), or with drafts
  // (spec_batch_loop, B3) when the server has them and the batch is small enough for a draft each; with
  // drafts the last one left pauses, to go on alone. Each one's end (fe::k*), or kPaused / kTurn, in why.
  void decode_batch(std::vector<Flight>& fl, bool turns, std::vector<uint32_t>& why, int planned_steps = 0) {
    const int n = (int)fl.size();
    const bool drafts = o_.spec && m_.spec() && n <= m_.spec_batch_rows() / 2 && n <= m_.spec_batch_entries();
    std::vector<BatchEntry> e(n);
    std::vector<Session*> S(n);
    std::vector<int> rr(n, 1);
    int tot_rr = 0;
    for (int k = 0; k < n; ++k) {
      Flight& f = fl[k];
      S[k] = find(f.rq.h.session_id);
      const int pos = (int)(f.rq.prompt.size() + f.out.size()) - 1;
      rejoin(*S[k], pos, f.rq.h.req_id);
      BatchEntry& x = e[k];
      x.slot = S[k]->slot, x.handle = S[k]->h, x.pos0 = pos, x.token = f.out.back();
      const int left = (int)f.rq.h.max_new_tokens - (int)f.out.size();
      x.max_new = turns ? std::min(left, weave::turn_left(f.turn, o_.slice)) : left;  // a turn while others wait for a slot
      x.limit = m_.slot_ctx(S[k]->slot), x.snap_every = o_.snap_every;
      x.n_stop = (int)f.rq.stop.size();
      std::copy(f.rq.stop.begin(), f.rq.stop.end(), x.stop);
      x.sp = f.sp;
      x.spec_tok = f.spec_tok, x.spec_ms = f.spec_ms;  // the drafts' rate goes on from the last run
      const int pos_end_k = (int)std::min<int64_t>(x.limit, (int64_t)pos + x.max_new);
      const int vc = drafts ? valid_cont(f, S[k]->slot, pos, pos_end_k) : 0;
      rr[k] = vc > 1 ? vc : 1;
      tot_rr += rr[k];
    }
    const int requested_rows = tot_rr;  // valid continuations plus one row for each fresh entry
    static const bool alloc_v7 = !getenv("DSGB10_BATCH_ALLOC_V7") || atoi(getenv("DSGB10_BATCH_ALLOC_V7")) != 0;
    if (drafts) {
      const int wide_s = model::batch_wide_min_sessions();
      int rows_cap = n >= wide_s ? m_.spec_batch_rows() : model::kDecodeRows;
      if (alloc_v7 && n >= 2) {
        uint32_t cap_us = model::batch_max_step_us(n);
        const bool use_dl = pf_deadline_on() && deadline_.pending;
        const double dl_ref = use_dl ? (deadline_.oldest_enqueue_s > 0.0 ? deadline_.oldest_enqueue_s : last_decode_out_s_)
                                     : (owner_.active || parked_.active ? last_decode_out_s_ : 0.0);
        if ((owner_.active || parked_.active || use_dl) && dl_ref > 0.0) {
          const double elapsed_ms = 1e3 * std::max(0.0, now_s() - dl_ref);
          const uint32_t budget_us = pf_target_us() > pf_guard_us() ? pf_target_us() - pf_guard_us() : 0u;
          const double slack_ms = 1e-3 * (double)budget_us - elapsed_ms;
          if (slack_ms <= 0.0) {
            rows_cap = n;  // explicit mandatory R = S (0 would disable batch_resume_row_cap)
            cap_us = 0;
          } else {
            const uint32_t slack_us = (uint32_t)(slack_ms * 1000.0);
            if (slack_us == 0) {
              rows_cap = n;
              cap_us = 0;
            } else {
              cap_us = cap_us > 0 ? std::min(cap_us, slack_us) : slack_us;
            }
          }
        }
        if (cap_us > 0) rows_cap = model::batch_resume_row_cap(n, rows_cap, cap_us);
      }
      while (tot_rr > rows_cap) {
        int best = -1;
        for (int k = 0; k < n; ++k)
          if (rr[k] > 1 && (best < 0 || rr[k] >= rr[best])) best = k;
        if (best < 0) break;
        --rr[best];
        --tot_rr;
      }
      for (int k = 0; k < n; ++k) {
        if (rr[k] > 1) {
          e[k].resume_rows = rr[k];
          std::copy(fl[k].next_tok, fl[k].next_tok + rr[k], e[k].resume_tokens);
        }
        fl[k].clear_cont();
      }
    } else {
      for (int k = 0; k < n; ++k) fl[k].clear_cont();
    }
    Cmd c{};
    c.op = drafts ? kCmdSpecBatch : kCmdBatch;
    c.n = n;
    c.slot = e[0].slot;
    c.flags = o_.spec ? kBatchSolo : 0;
    c.max_steps = drafts ? planned_steps : 0;
    if (drafts) {
      c.spec = 1;
      c.spec_drafts = o_.spec_drafts;
      c.spec_thresh = o_.spec_thresh;
      std::copy(o_.spec_cost, o_.spec_cost + 3, c.spec_cost);
      c.spec_gate = o_.spec_gate;
      std::copy(o_.spec_row_ms, o_.spec_row_ms + model::ops::kDrafts + 1, c.spec_row_ms);
    }
    // Bet 1 (DSGB10_RAMP_SKIP_DRAFT): suppress unusable outgoing DSpark proposals on 1-step high-S ramp turns
    // when the next exact prefill slice + first extra continuation row exceeds the decode deadline budget.
    static const int ramp_mode = [] {
      const char* v = getenv("DSGB10_RAMP_SKIP_DRAFT");
      if (!v || !*v) return 2;
      const int m = atoi(v);
      return (m == 0 || m == 1 || m == 2) ? m : 0;
    }();
    static const bool ramp_shadow = getenv("DSGB10_RAMP_SHADOW") && atoi(getenv("DSGB10_RAMP_SHADOW")) != 0;
    static const bool skip_zero = !getenv("DSGB10_DSPARK_SKIP_ZERO") || atoi(getenv("DSGB10_DSPARK_SKIP_ZERO")) != 0;
    const CopyKnobs& kn = CopyKnobs::get();
    if (drafts && (ramp_mode > 0 || ramp_shadow) && !o_.bgraph_check && skip_zero && planned_steps == 1 && n >= 10 &&
        !turns && alloc_v7 && pf_deadline_on() && deadline_.pending && ws_.decode_due && pending_replay_serial_ == 0 &&
        !(kn.on && kn.shared > 0)) {
      char arm = 0;
      int pf_rows = 0, pf_lbeg = -1;
      if (owner_.active) {
        if (!owner_.pair && !owner_.ced && !owner_.replay && !owner_.cancelled && !owner_.split_replay && owner_.pc_last &&
            (owner_.next_layer == 10 || owner_.next_layer == 20 || owner_.next_layer == 30)) {
          arm = 'A';
          pf_rows = owner_.rows;
          pf_lbeg = owner_.next_layer;
        }
      } else if (!parked_.active && (ramp_mode == 2 || (ramp_shadow && ramp_mode == 0)) && (pf_slice_mask() & 1) &&
                 !reads_.empty() &&
                 !pending_admission() && pf_due_first_on() && grace_until_ <= 0) {
        const auto it = weave::pick(reads_.begin(), reads_.end(), ws_.picks + 1);
        const bool may_pair = model::pf_segment() == 2 && reads_.size() >= 2 && rot_.size() <= 14 &&
                              pair_eligible(*it) && pick_second_for_pair(it) != reads_.end();
        if (!may_pair && !it->ced && !it->resume && !it->owns_images && !it->replay_pending && !Io::cancelled(it->f.rq) &&
            it->n - it->pos <= active_chunk_rows(true)) {
          arm = 'B';
          pf_rows = it->n - it->pos;
          pf_lbeg = 0;
        }
      }
      if (arm != 0 && pf_rows >= 27 && pf_rows < kReplay && pf_rows > o_.small_rows) {
        int next_S = 0;
        for (int k = 0; k < n; ++k) {
          if (std::min(e[k].max_new, e[k].limit - e[k].pos0) > rr[k] && !Io::cancelled(fl[k].rq)) ++next_S;
        }
        next_S = std::max(0, next_S - 1);  // conservative reserve for 1 unexpected stop
        if (next_S >= 10) {
          const uint32_t budget_us = pf_target_us() > pf_guard_us() ? pf_target_us() - pf_guard_us() : 0u;
          const uint32_t lower = ramp_slice_lower_us(pf_rows, pf_lbeg);
          const uint32_t tail = model::batch_tail_us(next_S, model::ops::spec_body(next_S + 1) + 1);
          const bool would_skip = lower > 0 && (uint64_t)lower + (uint64_t)tail > (uint64_t)budget_us + 1500u;
          if (ramp_shadow) {
            std::fprintf(stderr,
                         "RAMP_SHADOW arm=%c mode=%d n=%d nextS=%d rows=%d lbeg=%d lower=%u tail=%u budget=%u skip=%d req0=%llu pos0=%d tot_rr=%d\n",
                         arm, ramp_mode, n, next_S, pf_rows, pf_lbeg, lower, tail, budget_us, (int)would_skip,
                         (unsigned long long)fl[0].rq.h.req_id, e[0].pos0, tot_rr);
          } else if (would_skip) {
            c.spec_drafts = 0;
            if (gap_trace_lvl() > 0) {
              std::fprintf(stderr, "RAMP_SKIP arm=%c n=%d nextS=%d rows=%d lbeg=%d lower=%u tail=%u budget=%u tot_rr=%d\n",
                           arm, n, next_S, pf_rows, pf_lbeg, lower, tail, budget_us, tot_rr);
            }
          }
        }
      }
    }
    const double t_dec = now_s();
    issue(c);
    bcast_payload(ring_, e.data(), e.size() * sizeof(BatchEntry), 0);
    uint32_t ctl = 0;
    bool woven = false;  // the interleave paused the batch, not an arrival
    std::vector<std::vector<int32_t>> samples(n);
    std::vector<char> cancel(n, 0);
    // DSGB10_END_EARLY: the requests of this run whose DONE went out already (ended or cancelled). Their sessions stay
    // in flight until the run returns, so a request that arrives pauses the run for them as it does for a free slot.
    const bool early = end_early();
    const bool burst_on = tokens_burst_on();
    struct EarlyEm {
      bool active = false;
      int row0 = 0;
      int count = 0;
      int rem = 0;
    };
    std::vector<EarlyEm> early_em(n);
    const OnBatchEarly on_early = [&](uint64_t, int k, const model::SampleOut& o, int row0, int count) -> bool {
      if (!burst_on || !drafts || cancel[k] || early_em[k].active) return false;
      Flight& f = fl[k];
      if (f.t_done > 0 || Io::cancelled(f.rq) || (f.rq.h.flags & fe::kFlagLogprobs)) return false;
      if ((ctl & kCtlPause) != 0 || pending_admission()) return false;
      if ((int)f.out.size() + count >= (int)f.rq.h.max_new_tokens) return false;
      if (count < 1 || count > model::kMaxRows) return false;
      int32_t tmp[model::kMaxRows];
      for (int j = 0; j < count; ++j) {
        if (o.row[row0 + j].flags & (model::ops::kSampNumerical | model::ops::kSampApprox)) return false;
        const int32_t t = o.row[row0 + j].token;
        if (stop_id(f, t)) return false;
        tmp[j] = t;
      }
      tokens_burst(f.rq, tmp, count);
      f.last_token_enqueue_s = now_s();
      early_em[k] = {true, row0, count, count};
      return true;
    };
    std::vector<std::vector<int32_t>> bursts(n);
    auto flush_k = [&](int k) {
      early_em[k].active = false;
      if (!bursts[k].empty()) {
        tokens_burst(fl[k].rq, bursts[k].data(), (int)bursts[k].size());
        fl[k].last_token_enqueue_s = now_s();
        bursts[k].clear();
      }
    };
    bool retiring = false;  // sticky even across the grace period and without early DONE
    auto end_now = [&](int k, Flight& f, uint32_t reason) {
      flush_k(k);  // always enqueue Tokens before Done
      io_.done(f.rq, reason, (uint32_t)f.q, (uint32_t)f.out.size(), f.t_start, f.t_first, "", f.stats());
      f.t_done = now_s(), f.why_done = reason;
      retiring = true;
    };
    // Both early-published and ordinary tokens trigger the same admission check.
    auto check_pause = [&](bool ends) {
      const bool grace_over = grace_until_ <= 0 || now_s() >= grace_until_;
      if (!(ctl & kCtlPause) && grace_over && pause_for_admission(retiring || ends)) {
        m_.set_ctl(ctl |= kCtlPause);
      } else if (!(ctl & kCtlPause) && c.max_steps <= 0 && due()) {  // fallback wall-clock interleave pause
        m_.set_ctl(ctl |= kCtlPause);
        woven = true;
      }
    };
    const OnBatch cb = [&](int k, const model::SampleOut& o, int row) {
      Flight& f = fl[k];
      samples[k].push_back(o.row[row].token);
      if (f.tu.dec1_ms < 0) f.tu.dec1_ms = 1e3 * (now_s() - t_dec);
      const bool was_early = early_em[k].active && row >= early_em[k].row0 && row < early_em[k].row0 + early_em[k].count;
      if (was_early) {
        f.out.push_back(o.row[row].token);
        if (--early_em[k].rem > 0) return;
        early_em[k].active = false;
        if (!cancel[k] && Io::cancelled(f.rq)) {
          cancel[k] = 1;
          m_.set_ctl(ctl |= 1u << e[k].slot);
          if (early && f.t_done <= 0) end_now(k, f, fe::kCancelled);
          return;
        }
        check_pause(false);
        return;
      }
      if (cancel[k]) return;
      if (Io::cancelled(f.rq)) {  // its slot's bit: it ends after the step that reads it
        cancel[k] = 1;
        m_.set_ctl(ctl |= 1u << e[k].slot);
        if (early && f.t_done <= 0) end_now(k, f, fe::kCancelled);  // its tokens stop here; the run's end says cancelled too
        return;
      }
      if (f.t_done > 0) return;  // never: an ended request has no further token
      const int32_t t = o.row[row].token;
      if (burst_on && drafts && !(f.rq.h.flags & fe::kFlagLogprobs)) bursts[k].push_back(t);
      else {
        tokens(f.rq, o, row);  // a paused request's last tokens too: the session holds them
        f.last_token_enqueue_s = now_s();
      }
      f.out.push_back(t);
      // a new request pauses the batch when it can have a slot; one waiting for a slot does when this one
      // ends, which frees one (its session no longer in flight)
      const bool ends = stop_id(f, t) || (int)f.out.size() >= (int)f.rq.h.max_new_tokens;
      if (early && ends) end_now(k, f, stop_id(f, t) ? fe::kStop : fe::kLength);  // the reasons the run's end gives it
      check_pause(ends);
    };
    std::vector<BatchEnd> end(n);
    std::vector<DecodeEnd> dend;
    SpecBatchStats st;
    if (drafts) {
      dend = spec_batch_loop(m_, c, e, wd_, cb, &st, nullptr, 0, burst_on ? OnBatchFlush(flush_k) : OnBatchFlush(),
                             burst_on ? on_early : OnBatchEarly(), &retiring);
      for (int k = 0; k < n; ++k) flush_k(k);
      for (int k = 0; k < n; ++k) end[k].sampled = dend[k].sampled, end[k].fed = dend[k].fed, end[k].why = dend[k].why;
    } else {
      end = batch_loop(m_, c, e, wd_, cb, &retiring);
    }
    if (ctl) m_.set_ctl(0);
    const double dt = now_s() - t_dec;
    std::string ends;
    for (int k = 0; k < n; ++k) {
      Flight& f = fl[k];
      const BatchEnd& x = end[k];
      f.dec_s += dt;
      f.decoded += x.sampled, f.batched += x.sampled;
      ++f.slices;
      if (drafts) {
        f.spec_tok = dend[k].spec_tok, f.spec_ms = dend[k].spec_ms;
        add(f.de, dend[k]);
        S[k]->w = std::max(S[k]->w, dend[k].written);
      } else {
        S[k]->w = std::max(S[k]->w, e[k].pos0 + x.fed);
      }
      if (x.fed > 0 && x.why != kEndNumerical) {  // the history: the token it started from, and the samples fed after it
        S[k]->hist.push_back(e[k].token);
        S[k]->hist.insert(S[k]->hist.end(), samples[k].begin(), samples[k].begin() + std::max(0, x.fed - 1));
      }
      const int max_new = (int)f.rq.h.max_new_tokens;
      why[k] = x.why == kEndNumerical                                          ? fe::kError
               : cancel[k] || x.why == kEndCancel                              ? fe::kCancelled
               : x.why == kEndStop || (!f.out.empty() && stop_id(f, f.out.back())) ? fe::kStop
               : x.why == kEndContext                                          ? fe::kContext
               : (int)f.out.size() >= max_new                                  ? fe::kLength
               : x.why == kEndPause                                            ? kPaused
                                                                               : kTurn;
      why[k] = turn_end(f, turns, woven, x.sampled, why[k]);
      if (drafts && why[k] == kPaused && dend[k].why == kEndPause && dend[k].next_rows > 1) {
        const int npos = (int)(f.rq.prompt.size() + f.out.size()) - 1;
        if (dend[k].next_pos0 == npos && !f.out.empty() && dend[k].next_tok[0] == f.out.back()) {
          f.next_slot = S[k]->slot;
          f.next_rows = dend[k].next_rows;
          f.next_pos0 = dend[k].next_pos0;
          std::copy(dend[k].next_tok, dend[k].next_tok + dend[k].next_rows, f.next_tok);
        }
      }
      if (f.t_done > 0 && why[k] != f.why_done) {  // never: its DONE went out with the reason the run's end gives
        std::printf("serve: req %llu: DONE went out early with reason %u, the run ended it with %u\n",
                    (unsigned long long)f.rq.h.req_id, f.why_done, why[k]);
        why[k] = f.why_done;
      }
      char b[64];
      std::snprintf(b, sizeof b, "%s%llu %d %s", k ? ", " : "", (unsigned long long)f.rq.h.req_id, x.sampled,
                    why[k] == kPaused ? "paused" : why[k] == kTurn ? "turn" : why[k] == fe::kStop ? "stop"
                    : why[k] == fe::kLength ? "length" : why[k] == fe::kCancelled ? "cancelled" : "context");
      ends += b;
    }
    // the run for the log: its steps' median (g_t_wait: when each step's samples came); with drafts, the
    // tokens and rows per step, the drafts accepted of those verified, and the steps' GPU ms by rows
    std::vector<double> d;
    for (size_t i = 1; i < g_t_wait.size(); ++i) d.push_back(1e3 * (g_t_wait[i] - g_t_wait[i - 1]));
    std::sort(d.begin(), d.end());
    if (!d.empty()) update_weave_step_ms(std::min(n, 16), d[d.size() / 2]);
    else if (!g_t_wait.empty()) update_weave_step_ms_first(std::min(n, 16), 1e3 * (g_t_wait[0] - t_dec));
    std::string dr;
    if (drafts) {
      int ver = 0, acc = 0;
      for (int k = 0; k < n; ++k) ver += dend[k].verified, acc += dend[k].accepted;
      char b[160];
      std::snprintf(b, sizeof b, "; drafts: %.2f tokens and %.2f rows per step, %d of %d drafts accepted; GPU ms by rows:",
                    st.steps ? (double)st.emitted / st.steps : 0.0, st.steps ? (double)st.rows / st.steps : 0.0, acc, ver);
      dr = b;
      for (int r = 1; r <= model::kMaxRows; ++r)
        if (st.gpu_n[r]) {
          std::snprintf(b, sizeof b, " %d: %.2f (%d)", r, st.gpu_ms[r] / st.gpu_n[r], st.gpu_n[r]);
          dr += b;
        }
      if (st.pause_drained || st.pause_discarded || st.kv_retire) {
        std::snprintf(b, sizeof b, "; pause drained=%d discarded=%d kv_retire=%d",
                      st.pause_drained, st.pause_discarded, st.kv_retire);
        dr += b;
      }
      if (planned_steps == 1) {
        std::snprintf(b, sizeof b, "; resume rows=%d->%d", requested_rows, tot_rr);
        dr += b;
      }
    }
    std::printf("serve: batch of %d: %zu steps in %.1f ms, %.2f ms a step (median); req, tokens, end: %s%s\n", n,
                g_t_wait.size(), 1e3 * dt, d.empty() ? 0.0 : d[d.size() / 2], ends.c_str(), dr.c_str());
  }

  // Paused requests that their client cancelled, or that the server's stop ends, end now, not at their
  // turn; so do requests waiting for a slot, and reads in progress (not at their next chunk).
  void sweep() {
    for (auto it = reads_.begin(); it != reads_.end();) {
      const auto cur = it++;
      if (owner_.active && (cur->serial == owner_.serial || (owner_.pair && cur->serial == owner_.serial2))) {
        if (Io::cancelled(cur->f.rq)) {
          if (cur->serial == owner_.serial) owner_.cancelled = true;
          else owner_.cancelled2 = true;
        }
        continue;  // finish-on-cancel: hold read & live slot until started logical piece completes
      }
      if (parked_.active && cur->serial == parked_.serial) continue;  // seen when its chunk goes on (step_owner)
      if (Io::cancelled(cur->f.rq)) settle(cur);
    }
    for (auto it = wait_.begin(); it != wait_.end();) {
      if (!Io::cancelled(*it)) {
        ++it;
        continue;
      }
      io_.done(*it, fe::kCancelled, 0, 0, now_s(), 0);
      Io::forget(*it);
      it = wait_.erase(it);
      if (m_.kv_pool()) std::printf("kvpool: cancel waiting used=%d queue=%zu\n", pool_used(), wait_.size());
    }
    for (size_t i = 0; i < rot_.size();) {
      if (!Io::cancelled(rot_[i].rq)) {
        ++i;
        continue;
      }
      Flight f = std::move(rot_[i]);
      rot_.erase(rot_.begin() + (std::ptrdiff_t)i);
      f.paused_s += now_s() - f.t_paused;
      finish(f, fe::kCancelled);
    }
  }

  // DONE, then the session kept (its snapshots thinned) or freed, and the store held to its budget; the
  // requests held for the session go on.
  void finish(Flight& f, uint32_t why) {
    const fe::SubmitHeader& h = f.rq.h;
    const std::string err = why == fe::kError ? "numerical_corruption: invalid numerical state detected" : "";
    if (f.t_done <= 0) io_.done(f.rq, why, (uint32_t)f.q, (uint32_t)f.out.size(), f.t_start, f.t_first, err, f.stats());
    Io::forget(f.rq);
    const double t_end = f.t_done > 0 ? f.t_done : now_s();  // DSGB10_END_EARLY: its DONE went out inside its run
    flying_.erase(h.session_id);
    const bool released = later_.erase(h.session_id) > 0;  // the front-end let it go meanwhile
    forget_evicted();
    Session* S = (h.flags & fe::kFlagKeep) && !released && why != fe::kError ? find(h.session_id) : nullptr;
    if (S) thin(*S);
    if (m_.kv_pool() && S && S->slot >= 0) persist_slot(S->slot, true);
    const model::Model::StateInfo si = S ? m_.state_info(S->h) : model::Model::StateInfo{};
    const DecodeEnd* de = &f.de;
    if (de->vsteps) {
      char h67[48] = "";  // Copy windows can fill the upper bins even with short model drafts.
      if (de->rows_hist[6] || de->rows_hist[7] ||
          dspark::draft_rows() > dspark::kDraftModel || dspark::draft_rows_batch() > dspark::kDraftModel)
        std::snprintf(h67, sizeof h67, " 6..7: %d %d;", de->rows_hist[6], de->rows_hist[7]);
      std::printf("serve: req %llu drafts: %d verify steps, %.2f drafts verified and %.2f accepted per step, "
                  "steps verifying 0..5: %d %d %d %d %d %d;%s gate %.3f (%.3f-%.3f); GPU ms by rows:",
                  (unsigned long long)h.req_id, de->vsteps, (double)de->verified / de->vsteps,
                  (double)de->accepted / de->vsteps, de->rows_hist[0], de->rows_hist[1], de->rows_hist[2],
                  de->rows_hist[3], de->rows_hist[4], de->rows_hist[5], h67,
                  de->gate_sum / std::max(1, de->gate_n),
                  de->gate_min, de->gate_max);
      for (int r = 1; r <= model::kMaxRows; ++r)
        if (de->gpu_n[r]) std::printf(" %d: %.2f (%d)", r, de->gpu_ms[r] / de->gpu_n[r], de->gpu_n[r]);
      std::printf("\n");
    }
    // the decode's time: from the first token to the end, less the time paused and resuming
    const double t_dec = f.t_first > 0 ? std::max(0.0, t_end - f.t_first - f.paused_s - f.resume_s) : 0;
    char sl[224] = "";  // (a request waits a moment in the turns between its first token and its decode)
    if (f.slices > 1 || f.paused_s >= 0.005 || f.batched)
      std::snprintf(sl, sizeof sl, "; %d slices, paused %.2f s, resumes %.1f ms, %d tokens in batches", f.slices,
                    f.paused_s, 1e3 * f.resume_s, f.batched);
    if (f.t_done > 0) {
      const size_t at = std::strlen(sl);
      std::snprintf(sl + at, sizeof sl - at, "; done sent %.1f ms before its run returned", 1e3 * (now_s() - f.t_done));
    }
    std::printf("serve: req %llu session %016llx: prompt %u, reused %d (%s), prefill %.1f ms (%.0f tok/s), %zu tokens "
                "in %.1f ms (%.1f tok/s), %s; store %.1f MiB, live KV %.1f MiB; session %d positions, %.1f MiB, %zu window snapshots%s\n",
                (unsigned long long)h.req_id, (unsigned long long)h.session_id, h.n_prompt, f.q, kHow[f.pl.how],
                1e3 * (f.t_first > 0 ? f.t_first - f.t_start : 0.0),
                (h.n_prompt - f.q) / std::max(1e-9, f.t_first - f.t_start), f.out.size(), 1e3 * t_dec,
                f.decoded / std::max(1e-9, t_dec),
                why == fe::kStop ? "stop" : why == fe::kLength ? "length" : why == fe::kCancelled ? "cancelled" : "context",
                m_.state_bytes() / 1048576.0, m_.kv_bytes() / 1048576.0, S ? (int)S->hist.size() : 0,
                si.bytes / 1048576.0, si.snaps.size(), sl);
    if (f.decode_budget.extras)
      std::printf("serve: req %llu extra decode steps: %u in %.1f ms\n", (unsigned long long)h.req_id,
                  f.decode_budget.extras, 1e-3 * f.decode_budget.spent_us);
    const Turn& u = f.tu;
    std::printf("serve: req %llu turn: state ops %.1f ms (GPU %.1f), %d chunks: layers 0-19 %.1f ms, replay %.1f ms, "
                "head %.1f ms, draft windows %.1f ms, rows %.1f ms; first token to decode %.1f ms, first decode step "
                "%.1f ms\n",
                (unsigned long long)h.req_id, u.ops_ms, u.ops_gpu_ms, u.chunks, u.pf[0], u.pf[1], u.pf[2], u.pf[3],
                u.rows_ms, u.tail_ms, u.dec1_ms);
    if (!S) release(h.session_id);
    if (m_.kv_pool()) std::printf("kvpool: release used=%d live=%zu queue=%zu\n",
                                  pool_used(), flying_.size(), wait_.size());
    for (auto it = held_.begin(); it != held_.end();)  // the session's held requests go on, in order
      if (it->h.session_id == h.session_id) ready_.push_back(std::move(*it)), it = held_.erase(it);
      else ++it;
    evict(h.session_id);
  }

  Session* find(uint64_t id) {
    const auto it = sess_.find(id);
    return it == sess_.end() ? nullptr : &it->second;
  }

  model::Model& m_;
  comm::Ring& ring_;
  Watchdog& wd_;
  const ServeOptions& o_;
  Io& io_;
  const size_t budget_;  // the store's bytes kept between requests (the rest: room for the next one)
  const size_t pool_budget_;  // and with the live KV's: of the pool that backs both
  std::map<uint64_t, Session> sess_;
  std::vector<uint64_t> slot_;  // the session whose working state each slot holds (0: none)
  std::deque<Flight> rot_;      // requests between their first token and their end, in turn
  double rot_wait_log_ = 0;     // the last "wait in the rotation" log (unix_now), once per 10 s
  std::list<Read> reads_;       // prompt reads in progress, the oldest first (their sessions are in flight)
  Read* mark_read_ = nullptr;   // the read whose state operations the model's marks time (Model::mark)
  weave::Sched ws_;             // whose chunk is next, and when the requests decoding have a run
  void update_weave_step_ms(int bs, double ms) {
    if (bs < 1 || bs > 16 || !(ms > 0.0)) return;
    const double clamped = std::clamp(ms, 15.0, 90.0);
    weave_step_ms_[bs] = weave_step_ms_[bs] > 0.0 ? 0.35 * clamped + 0.65 * weave_step_ms_[bs] : clamped;
  }
  void update_weave_step_ms_first(int bs, double ms) {
    if (bs < 1 || bs > 16 || !(ms > 0.0)) return;
    const double clamped = std::clamp(ms, 15.0, 120.0);
    weave_step_ms_first_[bs] =
        weave_step_ms_first_[bs] > 0.0 ? 0.35 * clamped + 0.65 * weave_step_ms_first_[bs] : clamped;
  }

  double weave_until_ = 0;      // the interleave pauses the run in progress at this time (0: no pause)
  double grace_until_ = 0;      // brief decode grace window after a whole() admission while arrivals queue
  double weave_step_ms_[17] = {};        // measured EMA consecutive-step duration (ms) by active batch size 1..16
  double weave_step_ms_first_[17] = {};  // measured EMA 1-step (launch->wait) duration (ms) by active batch size 1..16
  bool yield_decode_ = false;   // true after a whole() prefill so active decoders run before the next admission
  bool fair_deferred_ = false;  // at most one extra decode before a new CED piece
  struct DecodeDeadline {
    bool pending = false;
    double oldest_enqueue_s = 0.0;
    uint64_t generation = 0;
  };
  DecodeDeadline deadline_{};
  struct SliceOwner {
    bool active = false;
    bool pair = false;
    uint64_t serial = 0;
    uint64_t serial2 = 0;
    bool replay = false;
    bool ced = false;
    bool split_replay = false;
    bool pc_last = false;
    bool pc_fresh = false;
    bool pc_more = false;
    int pos = 0;
    int rows = 0;
    int rows2 = 0;
    double idle_before = 0;  // cumulative wait before this encoder chunk
    uint32_t pair_us = 0;
    bool engram_measured = false;  // DSGB10_PF_ENGRAM_YIELD: pair_us includes an Engram layer
    int next_rows = 0;
    int next_layer = 0;
    int end_layer = 0;
    int n_snaps = 0;
    int32_t snaps[kMaxSnaps] = {};
    weave::Last pf_after{};
    bool cancelled = false;
    bool cancelled2 = false;
    int nest_layer = -1;  // DSGB10_PF_NEST: its next layer when it was last set aside
  };
  SliceOwner owner_{};
  // DSGB10_PF_NEST (nest): a long chunk set aside between two of its layers, the read that runs
  // meanwhile, and what the first prefill buffers hold (ws_.pf is the side buffers' until the chunk goes on)
  SliceOwner parked_{};
  uint64_t nest_serial_ = 0;
  int nest_new_ = -1;  // its new rows; -1: the submit did not fit after all
  weave::Last parked_pf_{};
  double burst_deadline_s_ = 0.0;
  double last_decode_out_s_ = 0.0;
  uint64_t pending_replay_serial_ = 0;  // serial of read awaiting standalone CED replay phase
  std::deque<Request> held_, ready_, wait_;  // submits for a session in flight; those let go when it ended;
                                             // those waiting for a slot
  std::set<uint64_t> flying_, later_;  // the sessions in flight; RELEASEs of them, applied at their end
  int next_h_ = 1;
  uint64_t clock_ = 0;
  std::mt19937_64 rng_{std::random_device{}()};
};

}  // namespace

int serve(model::Model& m, comm::Ring& ring, Watchdog& wd, const ServeOptions& o) {
  if (o.prefill_rows / o.snap_every > kMaxSnaps) die("serve: more than %d snapshots per prefill chunk", kMaxSnaps);
  if (o.prefill_rows < kReplay) die("serve: prefill chunks of %d rows, fewer than CED's replay", o.prefill_rows);
  signal(SIGPIPE, SIG_IGN);
  signal(SIGINT, on_signal);
  signal(SIGTERM, on_signal);
  fe::HelloEngine hi{};
  hi.version = fe::kVersion;
  hi.max_context = (uint32_t)o.max_ctx;
  hi.vocab_size = model::kVocab;
  hi.eos_id = 1;
  // between requests the store keeps at most its pool less room for one long request (a 64k-position
  // one holds ~0.25 GiB); a request that needs more evicts in the store (model.h state_reserve)
  const size_t cap = std::min(o.budget, m.state_capacity()), room = std::max<size_t>(256ull << 20, cap / 16);
  const size_t budget = cap > room ? cap - room : 0;
  const size_t pool = m.state_pool(), pool_budget = pool > room ? pool - room : 0;
  hi.max_sessions = (uint32_t)std::max<size_t>(1, budget / (64ull << 20));
  hi.name_len = (uint32_t)o.name.size();
  Io io(o.socket, Frame(fe::kHelloEngine, fe::kCapSparseImages).add(&hi).add(o.name.data(), o.name.size()).take(),
        o.max_ctx);
  std::printf("serve: listening on %s (context %d, session store %.2f GiB, kept between requests %.2f GiB)\n",
              o.socket.c_str(), o.max_ctx, m.state_capacity() / 1073741824.0, budget / 1073741824.0);
  end_early();  // its line in the start log
  if (o.weave_ms > 0 && o.ced)
    std::printf("serve: prefill interleave: reads run in chunks (%d rows idle, %d rows while decoding), "
                "%d ms of decode steps after each\n",
                o.prefill_rows, o.weave_rows > 0 ? std::min(o.weave_rows, o.prefill_rows) : o.prefill_rows,
                o.weave_ms);
  Server s(m, ring, wd, o, io, budget, pool_budget);
  s.load_kept();
  s.loop();
  if (g_prof) CUDA_CHECK(cudaProfilerStop());
  std::printf("serve: stopped\n");
  return 0;
}

}  // namespace srv
