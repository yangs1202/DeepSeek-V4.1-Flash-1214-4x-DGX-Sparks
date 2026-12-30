// The server as it is (serve.cpp, cmd.cpp) on the fake model, with a follower process running follow() on
// the same commands, and a front-end that sends agent-like traffic. Every reply must be the text its prompt
// gives by itself, whatever ran between its chunks and steps. Run by server/tests/serve_fake_test.py.
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>

#include "common/check.h"
#include "common/frontend_protocol.h"
#include "server/serve.h"
#include "server/tests/fake/fake_model.h"

using Ids = std::vector<int32_t>;

namespace {

struct Reply {
  Ids ids;
  std::vector<float> lp;
  bool done = false;
  fe::DoneHeader d{};
  fe::SchedulerStats st{};
  double t0 = 0, first = 0;
};

class Client {
 public:
  explicit Client(const std::string& path) {
    fd_ = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    std::snprintf(a.sun_path, sizeof a.sun_path, "%s", path.c_str());
    for (int i = 0; connect(fd_, (sockaddr*)&a, sizeof a) != 0; ++i) {
      if (i > 500) die("test: no server at %s", path.c_str());
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const fe::HelloFe h{fe::kVersion, 0};
    send(fe::kHello, &h, sizeof h, {}, {});
    reader_ = std::thread([this] { read_loop(); });
  }
  ~Client() {
    shutdown(fd_, SHUT_RDWR);
    reader_.join();
    close(fd_);
  }
  struct Opt {
    uint64_t base = 0;
    float temperature = 0;
    uint64_t seed = 0;
    int burst = 0;
    bool keep = true;
  };
  uint64_t submit(uint64_t session, const Ids& prompt, int max_new, Opt o) {
    fe::SubmitHeader h{};
    {
      std::lock_guard<std::mutex> l(mu_);
      h.req_id = ++next_;
      Reply& r = r_[h.req_id];
      r.t0 = srv::now_s();
    }
    h.session_id = session, h.base_session_id = o.base, h.seed = o.seed;
    h.temperature = o.temperature, h.top_p = 1;
    h.max_new_tokens = max_new;
    h.flags = fe::kFlagSeed | fe::kFlagLogprobs | fe::kFlagSchedulerStats | (o.keep ? fe::kFlagKeep : 0) |
              (uint32_t)o.burst << fe::kFlagBurstShift;
    h.n_stop_ids = 1, h.n_prompt = prompt.size();
    send(fe::kSubmit, &h, sizeof h, {1}, prompt);
    return h.req_id;
  }
  void cancel(uint64_t id) {
    const fe::Cancel c{id};
    send(fe::kCancel, &c, sizeof c, {}, {});
  }
  // until the reply has n tokens, or is over (n < 0)
  Reply wait(uint64_t id, int n = -1) {
    std::unique_lock<std::mutex> l(mu_);
    if (!cv_.wait_for(l, std::chrono::seconds(40), [&] { return r_[id].done || (n >= 0 && (int)r_[id].ids.size() >= n); }))
      die("test: request %llu: no answer (%zu tokens)", (unsigned long long)id, r_[id].ids.size());
    return r_[id];
  }

 private:
  void send(uint16_t type, const void* fixed, size_t n, const Ids& a, const Ids& b) {
    std::string s(sizeof(fe::FrameHeader), 0);
    s.append((const char*)fixed, n).append((const char*)a.data(), a.size() * 4).append((const char*)b.data(), b.size() * 4);
    fe::FrameHeader h{(uint32_t)(s.size() - sizeof h), type, 0};
    std::memcpy(s.data(), &h, sizeof h);
    for (size_t i = 0; i < s.size();) {
      const ssize_t k = ::send(fd_, s.data() + i, s.size() - i, MSG_NOSIGNAL);
      if (k <= 0) die("test: the server closed the socket");
      i += (size_t)k;
    }
  }
  bool get(void* p, size_t n) {
    for (size_t i = 0; i < n;) {
      const ssize_t k = recv(fd_, (char*)p + i, n - i, 0);
      if (k <= 0) return false;
      i += (size_t)k;
    }
    return true;
  }
  void read_loop() {
    fe::FrameHeader h;
    while (get(&h, sizeof h)) {
      std::string b(h.size, 0);
      if (!get(b.data(), b.size())) return;
      std::lock_guard<std::mutex> l(mu_);
      if (h.type == fe::kTokens) {
        fe::TokensHeader t;
        std::memcpy(&t, b.data(), sizeof t);
        Reply& r = r_[t.req_id];
        const size_t at = r.ids.size();
        if (!at) r.first = srv::now_s();
        r.ids.resize(at + t.n);
        std::memcpy(&r.ids[at], b.data() + sizeof t, t.n * 4);
        if (t.flags & fe::kTokLogprobs) r.lp.resize(at + t.n), std::memcpy(&r.lp[at], b.data() + sizeof t + t.n * 4, t.n * 4);
      } else if (h.type == fe::kDone) {
        fe::DoneHeader d;
        std::memcpy(&d, b.data(), sizeof d);
        r_[d.req_id].d = d, r_[d.req_id].done = true;
        if (d.stats_len == sizeof(fe::SchedulerStats)) std::memcpy(&r_[d.req_id].st, b.data() + sizeof d + d.error_len, d.stats_len);
        else die("test: DONE without the scheduler's figures");
      }
      cv_.notify_all();
    }
  }
  int fd_;
  std::thread reader_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::map<uint64_t, Reply> r_;
  uint64_t next_ = 0;
};

Ids text(int n, uint64_t seed) {
  Ids v(n);
  uint64_t h = seed + 77;
  for (auto& t : v) t = 200 + (int32_t)((h = fake::mix(h, 5)) % 90000);
  return v;
}
Ids join(Ids a, const Ids& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

int g_checked = 0;
void check(const char* what, const Reply& r, const Ids& prompt, int max_new, Client::Opt o = {}, int min_cached = 0,
           int max_cached = 1 << 30) {
  uint64_t h = 0;
  for (int32_t t : prompt) h = fake::mix(h, (uint32_t)t);
  if (!r.done || r.d.reason != fe::kLength || (int)r.ids.size() != max_new || (int)r.d.completion_tokens != max_new)
    die("test: %s: reason %u, %zu of %d tokens", what, r.d.reason, r.ids.size(), max_new);
  for (int i = 0; i < max_new; ++i) {
    if (r.ids[i] != fake::token_of(h, o.temperature, o.seed) || r.lp.at(i) != fake::logprob_of(h))
      die("test: %s: token %d is %d (%.4f), not %d (%.4f)", what, i, r.ids[i], r.lp[i],
          fake::token_of(h, o.temperature, o.seed), fake::logprob_of(h));
    h = fake::mix(h, (uint32_t)r.ids[i]);
  }
  if (r.d.prompt_tokens != prompt.size() || (int)r.d.cached_tokens < min_cached || (int)r.d.cached_tokens > max_cached)
    die("test: %s: %u of %u prompt tokens reused, expected %d..%d", what, r.d.cached_tokens, r.d.prompt_tokens, min_cached, max_cached);
  if (r.d.queue_us > 60e6 || r.d.prefill_us > 60e6 || r.d.decode_us > 60e6 || r.st.prefill_wait_us > 60e6)
    die("test: %s: times out of range (%llu, %llu, %llu, wait %llu us)", what, (unsigned long long)r.d.queue_us,
        (unsigned long long)r.d.prefill_us, (unsigned long long)r.d.decode_us, (unsigned long long)r.st.prefill_wait_us);
  std::printf("check: %-34s cached %5u of %5zu, ttft %7.1f ms, chunks %u\n", what, r.d.cached_tokens, prompt.size(),
              1e3 * (r.first - r.t0), r.st.chunks);
  ++g_checked;
}

// What a peer that sends `frames` gets: true when the server keeps the connection.
bool accepted(const std::string& path, const std::string& frames) {
  const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
  sockaddr_un a{};
  a.sun_family = AF_UNIX;
  std::snprintf(a.sun_path, sizeof a.sun_path, "%s", path.c_str());
  for (int i = 0; connect(fd, (sockaddr*)&a, sizeof a) != 0; ++i) {
    if (i > 500) die("test: no server at %s", path.c_str());
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  struct {
    fe::FrameHeader h;
    fe::HelloEngine e;
  } hi;
  if (recv(fd, &hi, sizeof hi, MSG_WAITALL) != sizeof hi || hi.h.type != fe::kHelloEngine) die("test: no HELLO");
  if (hi.e.version != 0x0F000002) die("test: the engine speaks version %u", hi.e.version);  // a version 1 front-end leaves here
  if (::send(fd, frames.data(), frames.size(), MSG_NOSIGNAL) != (ssize_t)frames.size()) die("test: send");
  timeval tv{0, 300000};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  std::string rest(4096, 0);
  ssize_t k;
  while ((k = recv(fd, rest.data(), rest.size(), 0)) > 0) {
  }
  const bool open = k < 0 && (errno == EAGAIN || errno == EWOULDBLOCK);
  close(fd);
  return open;
}
std::string hello(uint32_t version) {
  struct {
    fe::FrameHeader h{sizeof(fe::HelloFe), fe::kHello, 0};
    fe::HelloFe f;
  } x;
  x.f = {version, 0};
  return {(const char*)&x, sizeof x};
}

void scenarios(const std::string& path) {
  {  // upstream's front-end and this fork's older one say version 1: refused, also with a SUBMIT behind it
    struct {
      fe::FrameHeader h{sizeof(fe::SubmitHeader) + 4, fe::kSubmit, 0};
      fe::SubmitHeader s{};
      uint32_t prompt = 5;
    } x;
    x.s.req_id = x.s.session_id = 9, x.s.top_p = 1, x.s.max_new_tokens = 1, x.s.n_prompt = 1;
    x.s.flags = 1u << 6;  // upstream's burst hint of 1, kFlagImagesSparse here
    const std::string submit((const char*)&x, sizeof(fe::FrameHeader) + sizeof(fe::SubmitHeader) + 4);
    if (accepted(path, hello(1)) || accepted(path, hello(1) + submit)) die("test: a version 1 front-end was accepted");
    if (accepted(path, submit)) die("test: a SUBMIT before HELLO was accepted");
    if (!accepted(path, hello(fe::kVersion))) die("test: our own version was refused");
  }
  Client c(path);
  uint64_t sid = 1000;
  // cold bursts of 1, 2, 4 and 6 short prompts, both of the pack's row buckets, greedy and seeded
  for (const int rows : {17, 40, 100, 200})
    for (const int n : {1, 2, 4, 6}) {
      std::vector<uint64_t> id;
      std::vector<Ids> pr;
      std::vector<Client::Opt> op;
      for (int i = 0; i < n; ++i) {
        pr.push_back(text(rows + i, sid));
        Client::Opt o;
        o.burst = std::min(n - 1, 3), o.seed = sid, o.temperature = i & 1 ? 0.7f : 0.f;
        op.push_back(o);
        id.push_back(c.submit(sid++, pr[i], 12, o));
      }
      for (int i = 0; i < n; ++i) check("cold burst", c.wait(id[i]), pr[i], 12, op[i], 0, 0);
    }
  {  // a cancel inside a burst leaves the others alone
    std::vector<uint64_t> id;
    std::vector<Ids> pr;
    for (int i = 0; i < 4; ++i) pr.push_back(text(50 + i, sid)), id.push_back(c.submit(sid++, pr[i], 20, {.burst = 3}));
    c.cancel(id[1]);
    for (int i : {0, 2, 3}) check("burst beside a cancel", c.wait(id[i]), pr[i], 20);
    c.wait(id[1]);
  }
  for (const int rows : {40, 100}) {  // two short prompts at once beside a decode: a pair of at most 126 rows, or alone
    const Ids d = text(300, 81 + rows);
    const uint64_t dec = c.submit(sid++, d, 150, {});
    c.wait(dec, 3);
    std::vector<uint64_t> id;
    std::vector<Ids> pr;
    for (int i = 0; i < 2; ++i) pr.push_back(text(rows + i, sid)), id.push_back(c.submit(sid++, pr[i], 12, {.burst = 2}));
    for (int i = 0; i < 2; ++i) check("two short beside a decode", c.wait(id[i]), pr[i], 12);
    check("decode beside two short", c.wait(dec), d, 150);
  }
  {  // 30K and a short request behind it, idle and beside a decode
    for (const bool busy : {false, true}) {
      const Ids d = text(300, 91 + busy), l = text(30000, 92 + busy), s = text(11, 93 + busy);
      const uint64_t dec = busy ? c.submit(sid++, d, 150, {}) : 0;
      if (busy) c.wait(dec, 4);
      const uint64_t a = c.submit(sid++, l, 8, {});
      std::this_thread::sleep_for(std::chrono::milliseconds(120));
      const uint64_t b = c.submit(sid++, s, 8, {});
      check(busy ? "11 behind 30K, decoding" : "11 behind 30K", c.wait(b), s, 8);
      check(busy ? "30K, decoding" : "30K", c.wait(a), l, 8);
      if (busy) check("decode beside 30K", c.wait(dec), d, 150);
    }
  }
  {  // 32K cached turns, alone and beside a decode: the prefix is not read again
    const uint64_t s = sid++;
    Ids p = text(32000, 201);
    Reply r = c.wait(c.submit(s, p, 16, {}));
    check("32K first turn", r, p, 16);
    for (int turn = 0; turn < 4; ++turn) {
      const Ids d = text(80, 210 + turn);
      const uint64_t dec = turn & 1 ? c.submit(sid++, d, 120, {}) : 0;
      if (dec) c.wait(dec, 3);
      const int before = (int)p.size();
      p = join(join(p, r.ids), text(turn < 2 ? 600 : 40, 220 + turn));
      r = c.wait(c.submit(s, p, 16, {}));
      check(dec ? "cached turn, decoding" : "cached turn", r, p, 16, {}, before);
      if (dec) check("decode beside a cached turn", c.wait(dec), d, 120);
    }
  }
  {  // forks of a 49K parent that is still decoding, and of an idle one
    const uint64_t parent = sid++;
    const Ids p = text(49000, 301);
    const uint64_t a = c.submit(parent, p, 260, {});
    c.wait(a, 3);
    std::vector<uint64_t> id;
    std::vector<Ids> pr;
    for (int i = 0; i < 2; ++i) {
      pr.push_back(join(Ids(p.begin(), p.begin() + 48000), text(500 + 40 * i, 310 + i)));
      id.push_back(c.submit(sid++, pr[i], 12, {.base = parent}));
    }
    for (int i = 0; i < 2; ++i) check("fork of an active 49K parent", c.wait(id[i]), pr[i], 12, {}, 40000);
    check("the active 49K parent", c.wait(a), p, 260);
    const Ids q = join(Ids(p.begin(), p.begin() + 48000), text(300, 320));
    check("fork of an idle 49K parent", c.wait(c.submit(sid++, q, 12, {.base = parent})), q, 12, {}, 40000);
    const Ids m = join(Ids(p.begin(), p.begin() + 47000), text(300, 321));  // its base is unknown here
    check("fork of a base not held", c.wait(c.submit(sid++, m, 12, {.base = 77})), m, 12);
  }
  for (const int n : {1, 2, 6}) {  // a 60K read among n agents that decode, then take a short turn
    std::vector<uint64_t> s, id;
    std::vector<Ids> pr;
    for (int i = 0; i < n; ++i) s.push_back(sid++), pr.push_back(text(900 + 700 * i, 400 + 10 * n + i)), id.push_back(c.submit(s[i], pr[i], 60, {}));
    for (int i = 0; i < n; ++i) c.wait(id[i], 2);
    const Ids l = text(60000, 500 + n);
    const uint64_t a = c.submit(sid++, l, 8, {});
    for (int i = 0; i < n; ++i) {
      const Reply r = c.wait(id[i]);
      check("agent beside 60K", r, pr[i], 60);
      const int before = (int)pr[i].size();
      pr[i] = join(join(pr[i], r.ids), text(150, 600 + 10 * n + i));
      check("agent's turn beside 60K", c.wait(c.submit(s[i], pr[i], 20, {})), pr[i], 20, {}, before);
    }
    check("60K among agents", c.wait(a), l, 8);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) die("usage: %s SOCKET", argv[0]);
  setvbuf(stdout, nullptr, _IOLBF, 0);
  void* m = mmap(nullptr, sizeof(fake::Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (m == MAP_FAILED) die("mmap");
  fake::g_shared = new (m) fake::Shared();
  int sv[2];
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) die("socketpair");
  const pid_t pid = fork();  // before any thread: rank 1 is a process of its own
  if (pid < 0) die("fork");
  const int rank = pid == 0 ? 1 : 0;
  fake::g_fd = sv[rank];
  close(sv[1 - rank]);
  comm::Options ro;
  ro.rank = rank;
  comm::Ring ring(ro);
  model::Options mo;
  mo.max_ctx = 131072, mo.prefill_rows = 8192, mo.slots = 16;
  model::Model model(rank, mo);
  srv::Watchdog wd(30, ring, rank, 0);
  if (rank == 1) {
    srv::follow(model, ring, wd, rank);
    return 0;
  }
  srv::ServeOptions o;
  o.socket = argv[1], o.max_ctx = mo.max_ctx, o.prefill_rows = mo.prefill_rows, o.weave_rows = 8192;
  o.budget = (size_t)32 << 30;
  std::thread t([&] {
    scenarios(argv[1]);
    kill(getpid(), SIGTERM);
  });
  srv::serve(model, ring, wd, o);
  t.join();
  int st = 0;
  waitpid(pid, &st, 0);
  if (!WIFEXITED(st) || WEXITSTATUS(st)) die("test: the follower ended with %d", st);
  const fake::Shared& s = *fake::g_shared;
  std::printf("counts: checked=%d steps=%llu follower=%llu pack2=%llu pack3=%llu pack4=%llu heads=%llu side=%llu slices=%llu "
              "replays=%llu snaps=%llu mixed_packs=%llu mixed_rows=%llu\n", g_checked, (unsigned long long)s.steps, (unsigned long long)s.follower_steps,
              (unsigned long long)s.packs[2], (unsigned long long)s.packs[3], (unsigned long long)s.packs[4],
              (unsigned long long)s.shared_heads, (unsigned long long)s.side_chunks, (unsigned long long)s.slices,
              (unsigned long long)s.replays, (unsigned long long)s.snaps, (unsigned long long)s.sliced_packs,
              (unsigned long long)s.sliced_pack_rows);
  return 0;
}
