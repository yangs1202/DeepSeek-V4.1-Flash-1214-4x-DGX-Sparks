"""Run on the host of an isolated loopback TP4 front on port 18893.

Use fresh RAM-only sessions per arm and identical builds. Redirect stdout to
an exclusive JSONL file. Stderr carries warmup and fatal errors. A partial
file is not a baseline. Never run this client against the serving front.
The #27 filler is unchanged. Both arms request seeds, full token logprobs
and fixed lengths, so compare these arms only with one another. Times are
client SSE observations, not engine ITL. Tokens in one event share a timestamp.
"""
import argparse
import concurrent.futures
import hashlib
import http.client
import json
import math
import random
import statistics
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


class CoverageError(RuntimeError):
    def __init__(self, stats):
        self.stats = stats
        super().__init__("invalid SSE coverage " + json.dumps(stats, sort_keys=True))


def story(index):
    return "Write a long, detailed story about %s. Keep going with new chapters; do not stop." % TOPICS[index % len(TOPICS)]


def request_body(messages, count, seed):
    return dict(model="DeepSeek-V4.1-Flash-1214", messages=messages, temperature=0, seed=seed,
                max_tokens=count, thinking=False, ignore_eos=True, logprobs=True, stream=True,
                stream_options={"include_usage": True})


def stream(messages, count, seed, ready=None):
    body = request_body(messages, count, seed)
    c = http.client.HTTPConnection("127.0.0.1", 18893, timeout=120)
    text, lp, frames, tokens = [], [], [], []
    usage = None
    done = False
    stats = dict(requested=count, events=0, content_frames=0, reasoning_frames=0,
                 logprob_frames=0, malformed=0, finish=None)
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
            stats["events"] += 1
            if "error" in ev:
                raise RuntimeError("stream error")
            if ev.get("usage") is not None:
                if usage is not None:
                    stats["malformed"] += 1
                usage = ev["usage"]
            choices = ev.get("choices", [])
            if len(choices) > 1 or (choices and stats["finish"] is not None):
                stats["malformed"] += 1
            for ch in choices:
                if ch.get("finish_reason") is not None:
                    reason = ch["finish_reason"]
                    stats["finish"] = reason if reason in ("length", "stop", "tool_calls") else "other"
                d = ch.get("delta") or {}
                stats["content_frames"] += bool(d.get("content"))
                stats["reasoning_frames"] += bool(d.get("reasoning_content"))
                value = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if value:
                    frames.append(now)
                    text.append(value)
                    if ready:
                        ready.set()
                schema = ch.get("logprobs")
                if schema is None:
                    continue
                if not isinstance(schema, dict) or not isinstance(schema.get("content"), list):
                    stats["malformed"] += 1
                    continue
                entries = schema["content"]
                stats["logprob_frames"] += bool(entries)
                for entry in entries:
                    if (not isinstance(entry, dict) or not isinstance(entry.get("bytes"), list) or not entry["bytes"]
                            or not all(type(v) is int and 0 <= v <= 255 for v in entry["bytes"])
                            or type(entry.get("logprob")) not in (int, float)
                            or not math.isfinite(entry["logprob"])):
                        stats["malformed"] += 1
                        continue
                    lp.append((entry["bytes"], entry["logprob"]))
                    tokens.append(now)
    finally:
        c.close()
    usage = usage or {}
    stats.update(done=done, completion=usage.get("completion_tokens"), frames=len(frames),
                 reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                 logprobs=len(lp), nonzero=sum(v != 0 for _, v in lp))
    # ignore_eos does not make tokens after a frontend EOS visible.
    if (not done or stats["finish"] != "length" or stats["malformed"] or not stats["nonzero"]
            or stats["reasoning_tokens"] != 0 or stats["reasoning_frames"]
            or any(bytes(token) == "<｜end▁of▁sentence｜>".encode() for token, _ in lp)
            or len(lp) != count or stats["completion"] != count or len(frames) < 2):
        raise CoverageError(stats)
    return dict(start=t0, end=time.monotonic(), frames=frames, tokens=tokens, request=digest(body), coverage=stats,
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
                coverage=r["coverage"], ttft_ms=1000 * (first-r["start"]), tps=(r["n"]-1)/(r["end"]-first),
                arrival_ms=gaps([r], "tokens"), frame_ms=gaps([r], "frames"))


def overlap(dec, a, b):
    """Offsets from cold submit. A delayed HTTP close does not count as decoding."""
    if b <= a:
        raise RuntimeError("invalid cold window")
    rows = []
    for i, r in enumerate(dec):
        first, last = r["frames"][0], r["frames"][-1]
        start, end = max(first, a), min(last, b)
        frames = [t for t in r["frames"] if a <= t <= b]
        tokens = [t for t in r["tokens"] if a <= t <= b]
        def stats(key, samples):
            return gaps([r], key, a, b) if len(samples) >= 2 else dict(n=0, p99=None, maximum=None)
        rows.append(dict(index=i, start_ms=1000*(start-a) if end > start else None,
                         end_ms=1000*(end-a) if end > start else None,
                         first_ms=1000*(first-a), last_ms=1000*(last-a),
                         early=last < b, late=first > a, frames=len(frames), tokens=len(tokens),
                         tps=len(tokens)/(end-start) if end > start else None,
                         frame_ms=stats("frames", frames), arrival_ms=stats("tokens", tokens)))
    valid = all(not r["early"] and not r["late"] and min(r["frames"], r["tokens"]) >= 2 for r in rows)
    result = dict(valid=valid, duration_ms=1000*(b-a), decoders=rows,
                  early_count=sum(r["early"] for r in rows), late_count=sum(r["late"] for r in rows),
                  combined_tps=sum(r["tokens"] for r in rows)/(b-a))
    if valid:
        slowest = min(rows, key=lambda r: r["tps"])
        result.update(slowest_index=slowest["index"], slowest_tps=slowest["tps"],
                      worst_p99_ms=max(r["frame_ms"]["p99"] for r in rows),
                      worst_max_ms=max(r["frame_ms"]["maximum"] for r in rows))
    return result


def run(k, repeat, mixed=False):
    before = metrics()
    key = ("nest" if mixed else "engram-yield") + "/C%d/r%d" % (k, repeat)
    seed = 1000*k + 10*repeat
    offsets = (0.7, 1.9, 3.1, 4.3) if mixed else ()
    primes, followups = [], []
    for i in range(len(offsets)):
        tag = "%s/s%d" % (key, i)
        prompt = "[bench %s s%d] Notes:\n\n%s\n\nUse the notes as inspiration. %s" % (
            key, i, filler(tag, 4000), story(i))
        first = [dict(role="user", content=prompt)]
        primed = stream(first, 16, seed+100+i)
        primes.append(summary(primed))
        extra = "More notes:\n\n%s\n\nUse these clues for the next ten chapters. %s" % (
            filler(tag+"/next", 1200), story(i))
        followups.append(first+[dict(role="assistant", content=primed["text"]), dict(role="user", content=extra)])
    long = "[bench %s long] Read the records below.\n\n%s\n\nUse these records as inspiration. %s" % (
        key, filler(key, 240000), story(4))
    events = [threading.Event() for _ in range(k)]
    with concurrent.futures.ThreadPoolExecutor(k+1+len(offsets)) as pool:
        jobs = []
        for i, event in enumerate(events):
            # Preserve the historical #27 decoder messages, including the per-run prefix.
            msg = "[bench engram-yield/C%d/r%d d%d] %s" % (k, repeat, i, story(i))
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
    a, b = cold["start"], cold["frames"][0]
    window = overlap(dec, a, b)
    if not window["valid"]:
        return dict(k=k, repeat=repeat, overlap=window, invalid="decoder coverage")
    follow = [dict(role="user", content=long), dict(role="assistant", content=cold["text"]),
              dict(role="user", content="More records:\n\n%s\n\nUse these clues for the next ten chapters. %s" % (
                  filler(key+"/follow", 8000), story(4)))]
    warm = stream(follow, 32, seed+9)
    if metrics()-before != k+2+2*len(offsets) or cold["cached"] or not warm["cached"]:
        raise RuntimeError("request count or cache state mismatch")
    for r, offset in zip(short, offsets):
        if not r["cached"] or r["start"] >= b or abs(r["start"]-a-offset) > .1:
            raise RuntimeError("short outside expected overlap or cache miss")
    wall = max(r["end"] for r in dec+[cold]+short)-min(r["start"] for r in dec)
    return dict(k=k, repeat=repeat, overlap=window, cold=summary(cold), warm=summary(warm), dec=list(map(summary, dec)),
                primes=primes, short=list(map(summary, short)), combined_tps=k*1024/wall,
                total_tps=(k*1024+64+32*len(short))/(warm["end"]-min(r["start"] for r in dec)),
                overlap_frame_ms=gaps(dec, "frames", a, b), overlap_arrival_ms=gaps(dec, "tokens", a, b),
                frame_ms=gaps(dec, "frames"), arrival_ms=gaps(dec, "tokens"))


def validate(row):
    w = row["overlap"]
    if not w["valid"] or w["early_count"] or w["late_count"] or len(w["decoders"]) != row["k"]:
        raise RuntimeError("invalid decoder overlap")


def check(base, trial, *, calibration=False, paired=False):
    validate(base)
    validate(trial)
    if (base["k"], base["repeat"]) != (trial["k"], trial["repeat"]):
        raise RuntimeError("scenario mismatch")
    def requests(row):
        return row["dec"]+[row["cold"], row["warm"]]+row["primes"]+row["short"]
    for x, y in zip(requests(base), requests(trial), strict=True):
        for key in ("request", "prompt", "cached", "n", "output", "logprob"):
            if x[key] != y[key]:
                raise RuntimeError(key+" mismatch")
    if paired:
        for key in ("experiment", "warmup_digest"):
            if trial[key] != base[key]:
                raise RuntimeError(key+" mismatch")
        for key, ratio in ratios(base, trial).items():
            if key.endswith("tps") and ratio < .90:
                raise RuntimeError(key+" severe throughput regression")
            if key.endswith("_ms") and not key.endswith("_maximum_ms") and ratio > 1.20:
                raise RuntimeError(key+" severe latency regression")
        return  # Only emergency limits apply while collecting paired samples.
    limit = 1.05
    for key in ("overlap_frame_ms", "overlap_arrival_ms", "frame_ms", "arrival_ms"):
        if trial[key]["p99"] > limit * base[key]["p99"]:
            raise RuntimeError(key+" p99 regression")
    for x, y in zip(base["overlap"]["decoders"], trial["overlap"]["decoders"], strict=True):
        for key in ("frame_ms", "arrival_ms"):
            if y[key]["p99"] > limit * x[key]["p99"]:
                raise RuntimeError("decoder %d %s p99 regression" % (x["index"], key))
        if y["tps"] < x["tps"]:
            raise RuntimeError("decoder %d overlap throughput regression" % x["index"])
    for key in ("combined_tps", "total_tps"):
        if trial[key] < base[key]:
            raise RuntimeError(key+" regression")


def measures(row):
    w = row["overlap"]
    m = dict(total_tps=row["total_tps"], combined_tps=row["combined_tps"],
             overlap_tps=w["combined_tps"], slowest_tps=w["slowest_tps"],
             cold_ms=row["cold"]["ttft_ms"], warm_ms=row["warm"]["ttft_ms"],
             short_ms=statistics.median(s["ttft_ms"] for s in row["short"]))
    def gaps_for(prefix, source):
        for kind in ("frame", "arrival"):
            for stat in ("p99", "maximum"):
                m[f"{prefix}{kind}_{stat}_ms"] = source[kind+"_ms"][stat]
    gaps_for("pooled_", row)
    gaps_for("pooled_overlap_", {key.removeprefix("overlap_"): value for key, value in row.items()
                                 if key.startswith("overlap_")})
    for i, (d, o) in enumerate(zip(row["dec"], w["decoders"], strict=True)):
        m[f"d{i}_tps"] = d["tps"]
        m[f"d{i}_overlap_tps"] = o["tps"]
        m[f"d{i}_ttft_ms"] = d["ttft_ms"]
        gaps_for(f"d{i}_", d)
        gaps_for(f"d{i}_overlap_", o)
    for i, s in enumerate(row["short"]):
        m[f"short{i}_ttft_ms"] = s["ttft_ms"]
    return m


def ratios(base, trial):
    a, b = measures(base), measures(trial)
    if a.keys() != b.keys() or not all(math.isfinite(x) and x > 0 for x in (*a.values(), *b.values())):
        raise RuntimeError("invalid measurements")
    return {key: b[key]/a[key] for key in a}


def paired_summary(off, aa, on=None):
    def spread(ref, trial):
        pairs = [ratios(x, y) for x, y in zip(ref, trial, strict=True)]
        return {key: sorted(p[key] for p in pairs) for key in pairs[0]}
    for arm in (off, aa) if on is None else (off, aa, on):
        if [(r["k"], r["repeat"]) for r in arm] != [(off[0]["k"], i) for i in (1, 2, 3)]:
            raise RuntimeError("incomplete paired block")
    noise = spread(off, aa)
    def raw(arm):
        values = [measures(row) for row in arm]
        return {key: sorted(v[key] for v in values) for key in values[0]}
    result = dict(k=off[0]["k"], aa_over_off=noise, off=raw(off), aa=raw(aa))
    if on is not None:
        effects = [spread(ref, on) for ref in (off, aa)]
        result.update(on_over_off=effects[0], on_over_aa=effects[1], on=raw(on))
        failed, uncertain = set(), set()
        for effect in effects:
            for key, values in effect.items():
                if key.endswith("_p99_ms"):
                    if max(values) > 1.05:
                        failed.add(key)
                    continue
                # Maxima are descriptive. Individual TTFTs also have an emergency stop.
                if not key.endswith("tps") and key not in ("cold_ms", "warm_ms", "short_ms"):
                    continue
                loss = (1-values[1]) if key.endswith("tps") else (values[1]-1)
                if loss > 0:
                    band = max(abs(x-1) for x in noise[key])
                    (failed if loss > band + 1e-12 else uncertain).add(key)
        result["regressions"] = sorted(failed)
        result["inconclusive"] = sorted(uncertain - failed)
        noise_max = max(abs(x-1) for x in noise["short_ms"])
        result["short_separated"] = all(max(e["short_ms"]) < 1-noise_max for e in effects)
        result["status"] = ("fail" if failed else "inconclusive" if uncertain or not result["short_separated"]
                            else "requires_admission_evidence")
    return result


def read_arm(path, experiment, arm):
    refs = {}
    with open(path) as src:
        for line in src:
            row = json.loads(line)
            validate(row)
            if experiment and (row.get("experiment"), row.get("arm")) != (experiment, arm):
                raise RuntimeError("wrong experiment or arm")
            key = row["k"], row["repeat"]
            if key in refs:
                raise RuntimeError("duplicate baseline")
            refs[key] = row
    if set(refs) != {(k, r) for k in (1, 2, 6, 8) for r in (1, 2, 3)}:
        raise RuntimeError("incomplete baseline")
    return refs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline")
    p.add_argument("--experiment", help="unique fresh mixed run ID, shared by OFF, AA and ON")
    p.add_argument("--control", help="completed AA JSONL for paired ON, alongside --baseline OFF")
    p.add_argument("--mixed", action="store_true", help="add four staggered warm short requests")
    p.add_argument("--execute-isolated", action="store_true", required=True)
    p.add_argument("--warmup-only", action="store_true", help="validate one synthetic stream without collecting cases")
    args = p.parse_args()
    if args.warmup_only and (args.baseline or args.mixed):
        p.error("--warmup-only cannot be combined with comparison options")
    if args.experiment and not args.mixed:
        p.error("paired experiments require --mixed")
    if args.control and not (args.experiment and args.baseline):
        p.error("--control requires --experiment and --baseline")
    refs = read_arm(args.baseline, args.experiment, "off") if args.baseline else {}
    controls = read_arm(args.control, args.experiment, "aa") if args.control else {}
    for key in controls:
        check(refs[key], controls[key], calibration=True, paired=True)
    metrics()
    try:
        warmup = stream([dict(role="user", content="[bench warmup] " + story(0))], 32, 42)
    except CoverageError as exc:
        print(json.dumps({"warmup_failed": exc.stats}), file=sys.stderr, flush=True)
        raise SystemExit(1) from None
    warm = summary(warmup)
    print(json.dumps({"warmup": warm}), file=sys.stderr, flush=True)
    if args.warmup_only:
        return
    if args.experiment:
        warm_id = digest([warm[k] for k in ("request", "output", "logprob", "prompt", "cached", "n")])
        if any(row["warmup_digest"] != warm_id for row in refs.values()):
            raise RuntimeError("warmup mismatch")
    reports = []
    for c in (1, 2, 6, 8):
        block = []
        for rep in (1, 2, 3):
            try:
                trial = run(c, rep, args.mixed)
                if args.experiment:
                    trial.update(experiment=args.experiment, arm="on" if controls else "aa" if refs else "off",
                                 warmup_digest=warm_id)
                print(json.dumps(trial), flush=True)
                validate(trial)
                if refs and args.experiment:
                    check(refs[c, rep], trial, calibration=not controls, paired=True)
                    if controls:
                        check(controls[c, rep], trial, paired=True)
                    block.append(trial)
                elif refs:
                    check(refs[c, rep], trial)
            except Exception as exc:
                print(json.dumps(dict(failed=True, k=c, repeat=rep, error=type(exc).__name__)),
                      file=sys.stderr, flush=True)
                raise
        if block:
            off = [refs[c, i] for i in (1, 2, 3)]
            control = [controls[c, i] for i in (1, 2, 3)] if controls else block
            report = paired_summary(off, control, block if controls else None)
            print(json.dumps(report), file=sys.stderr, flush=True)
            reports.append(report)
    if controls:
        statuses = [report["status"] for report in reports]
        verdict = ("fail" if "fail" in statuses else "inconclusive" if "inconclusive" in statuses
                   else "requires_admission_evidence")
        print(json.dumps({"paired_verdict": verdict}), file=sys.stderr, flush=True)
        if verdict == "fail":
            raise RuntimeError("final paired gate failed")


if __name__ == "__main__":
    main()
