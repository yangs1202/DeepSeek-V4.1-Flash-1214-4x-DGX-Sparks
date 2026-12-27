#!/usr/bin/env python3
"""stepms.py RANK0LOG [SKIP_FIRST_N_REQS] [LAST_N]: per-request decode stats from the engine log: tokens, verify steps, GPU ms by rows -> tok/s by GPU time and wall."""
import re, sys, collections
with open(sys.argv[1], errors="replace") as f:
    log = f.read()
dr = re.findall(r"req (\d+) drafts: (\d+) verify steps, ([\d.]+) drafts verified and ([\d.]+) accepted per step, "
                r"steps verifying 0\.\.5: [\d ]+;(?: 6\.\.7: \d+ \d+;)? gate [^;\n]*; GPU ms by rows:(.*)", log)
ss = {int(m[0]): m for m in re.findall(r"req (\d+) session \S+ prompt (\d+), reused \d+ \((?:cold|warm|live|end|snapshot)[^)]*\), prefill ([\d.]+) ms \([\d.]+ tok/s\), (\d+) tokens in ([\d.]+) ms \(([\d.]+) tok/s\)", log)}
a = int(sys.argv[2]) if len(sys.argv) > 2 else 0; b = int(sys.argv[3]) if len(sys.argv) > 3 else None
dr = dr[a:] if b is None else dr[a:a + b]
tot = collections.Counter(); byR = collections.defaultdict(lambda: [0, 0.0])
for m in dr:
    q = int(m[0]); vs = int(m[1]); tot["vs"] += vs; tot["ver"] += vs * float(m[2]); tot["acc"] += vs * float(m[3])
    for R, t, n in re.findall(r"(\d+): ([\d.]+) \((\d+)\)", m[4]):
        if not int(n): continue
        byR[int(R)][0] += int(n); byR[int(R)][1] += float(t) * int(n)
    if q in ss:
        # Cancellation can suppress emitted tokens after sampling. Weight the
        # engine's logged rate by decode time. Both values are rounded in the log.
        ms, rate = map(float, ss[q][4:6])
        tot["tok"] += ms * rate / 1000
        tot["wall"] += ms; tot["n"] += 1; tot["session_vs"] += vs
ng = sum(v[0] for v in byR.values()); gm = sum(v[1] for v in byR.values())

def ratio(value, count, digits=3):
    return f"{value / count:.{digits}f}" if count else "n/a"

print(f"reqs {len(dr)} ({tot['n']} with a session line): verify steps {tot['vs']}, "
      f"verified {ratio(tot['ver'], tot['vs'])}, accepted {ratio(tot['acc'], tot['vs'])} per step")
print(f"  GPU ms/step {ratio(gm, ng)} over {ng} timed steps; by rows: " + ", ".join(f"{R}: {v[1]/v[0]:.2f} ({v[0]})" for R, v in sorted(byR.items())))
if tot["n"]:
    print(f"  estimated sampled tokens {tot['tok']:.1f}, wall {tot['wall']:.0f} ms -> {ratio(1000*tot['tok'], tot['wall'], 2)} tok/s decode; "
          f"wall/step {ratio(tot['wall'], tot['session_vs'])} ms; tok/step {ratio(tot['tok'], tot['session_vs'])}")
