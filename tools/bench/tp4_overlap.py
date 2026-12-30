"""Run on the host of an isolated loopback TP4 front on port 18893.

Use fresh RAM-only sessions per arm and identical builds. Redirect stdout to
an exclusive JSONL file. Stderr carries warmup and fatal errors. A partial
file is not a baseline. Never run this client against the serving front.
The #27 filler is unchanged. Both arms request seeds, full token logprobs
and fixed lengths, so compare these arms only with one another.
"""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import math
import random
import sys
import threading
import time

TOPICS = ["a lighthouse keeper who decodes messages from ships that do not exist",
          "a cartographer mapping a city that rearranges itself every night",
          "an engineer restoring a clock tower whose gears predict the weather",
          "a botanist cataloguing plants that only grow during solar eclipses",
          "a translator hired to interpret a language spoken by migrating birds",
          "a librarian who finds that one shelf rewrites its books at dawn"]
WORDS = ("river stone ledger signal harbor lantern copper market winter orchard engine garden "
         "archive bridge pocket thunder meadow quartz violet compass harvest canyon station "
         "glacier ribbon tunnel parcel beacon falcon marble cotton silver timber velvet anchor "
         "kettle mirror needle saddle thistle walnut cobalt ember fennel granite harbor island").split()


def filler(seed, chars):
    rng, lines, size = random.Random(seed), [], 0
    while size < chars:
        line = "Record %d: %s.\n" % (len(lines), " ".join(rng.choice(WORDS) for _ in range(rng.randint(8, 16))))
        lines.append(line)
        size += len(line)
    return "".join(lines)


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def metrics():
    c = http.client.HTTPConnection("127.0.0.1", 18893, timeout=4)
    try:
        c.request("GET", "/metrics")
        r = c.getresponse()
        m = {s.split()[0]: float(s.split()[-1]) for s in r.read().decode().splitlines()
             if s.startswith("tensorfold:")}
        if r.status != 200 or any(m["tensorfold:requests_" + k] for k in ("running", "waiting")):
            raise RuntimeError("test front busy")
        return m["tensorfold:time_to_first_token_seconds_count"]
    finally:
        c.close()


def stream(messages, count, seed, ready=None):
    body = dict(model="DeepSeek-V4.1-Flash-1214", messages=messages, temperature=0, seed=seed,
                max_tokens=count, ignore_eos=True, logprobs=True, stream=True,
                stream_options={"include_usage": True})
    c = http.client.HTTPConnection("127.0.0.1", 18893, timeout=120)
    text, lp, frames, tokens = [], [], [], []
    usage = None
    done = False
    t0 = time.monotonic()
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            raise RuntimeError("HTTP %d" % r.status)
        for line in r:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            now = time.monotonic()
            ev = json.loads(data)
            if "error" in ev:
                raise RuntimeError("stream error")
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                d = ch.get("delta") or {}
                value = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if value:
                    frames.append(now)
                    text.append(value)
                    if ready:
                        ready.set()
                for entry in (ch.get("logprobs") or {}).get("content") or []:
                    lp.append((entry["bytes"], entry["logprob"]))
                    tokens.append(now)
    finally:
        c.close()
    if not done or not usage or len(lp) != count or usage["completion_tokens"] != count or not frames:
        raise RuntimeError("incomplete output or logprob coverage: %d/%d" % (len(lp), count))
    if not all(math.isfinite(v) for _, v in lp) or not any(v != 0 for _, v in lp):
        raise RuntimeError("absent or invalid logprobs")
    return dict(start=t0, end=time.monotonic(), frames=frames, tokens=tokens, request=digest(body),
                output=digest("".join(text)), logprob=digest(lp), n=count, text="".join(text),
                prompt=usage["prompt_tokens"], cached=usage["prompt_tokens_details"]["cached_tokens"])


def gaps(rows, key, left=-math.inf, right=math.inf):
    x = sorted(1000 * (b - a) for r in rows for a, b in zip(r[key], r[key][1:]) if left <= a and b <= right)
    if not x:
        raise RuntimeError("no overlap samples")
    return dict(n=len(x), p99=x[round(.99 * (len(x)-1))], maximum=x[-1])


def summary(r):
    first = r["frames"][0]
    return dict(**{k: r[k] for k in ("request", "output", "logprob", "n", "prompt", "cached")},
                ttft_ms=1000 * (first-r["start"]), tps=(r["n"]-1)/(r["end"]-first),
                arrival_ms=gaps([r], "tokens"), frame_ms=gaps([r], "frames"))


def run(k, repeat, mixed=False):
    before = metrics()
    key = ("nest" if mixed else "engram-yield") + "/C%d/r%d" % (k, repeat)
    seed = 1000*k + 10*repeat
    offsets = (0.7, 1.9, 3.1, 4.3) if mixed else ()
    primes, followups = [], []
    for i in range(len(offsets)):
        tag = "%s/s%d" % (key, i)
        prompt = "[bench %s s%d] Notes:\n\n%s\n\nName one word from the notes." % (key, i, filler(tag, 4000))
        first = [dict(role="user", content=prompt)]
        primed = stream(first, 16, seed+100+i)
        primes.append(summary(primed))
        extra = "More notes:\n\n%s\n\nWhich word is new here?" % filler(tag+"/next", 1200)
        followups.append(first+[dict(role="assistant", content=primed["text"]), dict(role="user", content=extra)])
    long = "[bench %s long] Read the records below.\n\n%s\n\nIn one sentence, which word appears most often?" % (
        key, filler(key, 240000))
    events = [threading.Event() for _ in range(k)]
    with concurrent.futures.ThreadPoolExecutor(k+1+len(offsets)) as pool:
        jobs = []
        for i, event in enumerate(events):
            msg = "[bench %s d%d] Write a long, detailed story about %s. Keep going with new chapters; do not stop." % (
                key, i, TOPICS[i % len(TOPICS)])
            jobs.append(pool.submit(stream, [dict(role="user", content=msg)], 1024, seed+i, event))
        for event in events:
            if not event.wait(30):
                raise RuntimeError("decoder did not start")
        start = time.monotonic()
        big = pool.submit(stream, [dict(role="user", content=long)], 32, seed+8)
        small = []
        for i, offset in enumerate(offsets):
            time.sleep(max(0, start + offset - time.monotonic()))
            small.append(pool.submit(stream, followups[i], 32, seed+200+i))
        cold = big.result()
        short = [j.result() for j in small]
        dec = [j.result() for j in jobs]
    follow = [dict(role="user", content=long), dict(role="assistant", content=cold["text"]),
              dict(role="user", content="More records:\n\n%s\n\nNow list the three rarest words." % filler(key+"/follow", 8000))]
    warm = stream(follow, 32, seed+9)
    if metrics()-before != k+2+2*len(offsets) or cold["cached"] or not warm["cached"]:
        raise RuntimeError("request count or cache state mismatch")
    a, b = cold["start"], cold["frames"][0]
    for r, offset in zip(short, offsets):
        if not r["cached"] or r["start"] >= b or abs(r["start"]-a-offset) > .1:
            raise RuntimeError("short outside expected overlap or cache miss")
    if any(r["end"] <= a or not (r["frames"][0] <= a) for r in dec):
        raise RuntimeError("missing decoder")
    wall = max(r["end"] for r in dec+[cold]+short)-min(r["start"] for r in dec)
    return dict(k=k, repeat=repeat, cold=summary(cold), warm=summary(warm), dec=list(map(summary, dec)),
                primes=primes, short=list(map(summary, short)), combined_tps=k*1024/wall,
                total_tps=(k*1024+64+32*len(short))/(warm["end"]-min(r["start"] for r in dec)),
                overlap_frame_ms=gaps(dec, "frames", a, b), overlap_arrival_ms=gaps(dec, "tokens", a, b),
                frame_ms=gaps(dec, "frames"), arrival_ms=gaps(dec, "tokens"))


def check(base, trial):
    if (base["k"], base["repeat"]) != (trial["k"], trial["repeat"]):
        raise RuntimeError("scenario mismatch")
    def requests(row):
        return row["dec"]+[row["cold"], row["warm"]]+row["primes"]+row["short"]
    for x, y in zip(requests(base), requests(trial), strict=True):
        for key in ("request", "prompt", "cached", "n", "output", "logprob"):
            if x[key] != y[key]:
                raise RuntimeError(key+" mismatch")
    for key in ("overlap_frame_ms", "overlap_arrival_ms", "frame_ms", "arrival_ms"):
        if trial[key]["p99"] > 1.05 * base[key]["p99"]:
            raise RuntimeError(key+" p99 regression")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--baseline")
    p.add_argument("--mixed", action="store_true", help="add four staggered warm short requests")
    p.add_argument("--execute-isolated", action="store_true", required=True)
    args = p.parse_args()
    refs = {}
    if args.baseline:
        with open(args.baseline) as src:
            for line in src:
                row = json.loads(line)
                refs[row["k"], row["repeat"]] = row
        if set(refs) != {(k, r) for k in (1, 2, 6, 8) for r in (1, 2, 3)}:
            raise RuntimeError("incomplete baseline")
    metrics()
    warmup = stream([dict(role="user", content="Synthetic warmup. Count upwards from 1.")], 32, 42)
    print(json.dumps({"warmup": summary(warmup)}), file=sys.stderr, flush=True)
    for c in (1, 2, 6, 8):
        for rep in (1, 2, 3):
            try:
                trial = run(c, rep, args.mixed)
                print(json.dumps(trial), flush=True)
                if refs:
                    check(refs[c, rep], trial)
            except Exception as exc:
                print(json.dumps(dict(failed=True, k=c, repeat=rep, error=type(exc).__name__)),
                      file=sys.stderr, flush=True)
                raise
