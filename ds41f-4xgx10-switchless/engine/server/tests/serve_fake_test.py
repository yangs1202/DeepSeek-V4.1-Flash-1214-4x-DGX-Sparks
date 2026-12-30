"""The merged server loop on a fake model (server/tests/fake): no CUDA, no weights.

Builds serve.cpp and cmd.cpp unchanged with a host compiler and sends agent-like traffic with the fork's
recipe, with upstream v1.10's cold packs on and off, and with everything off. Every reply is checked token by
token; the counts show that each path really ran. Decode is without drafts, and no kernel or ring code runs.

  python3 server/tests/serve_fake_test.py [-v]
"""
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ENGINE = Path(__file__).resolve().parents[2]
FAKE = "server/tests/fake"
SOURCES = ["server/serve.cpp", "server/cmd.cpp", f"{FAKE}/fake_model.cpp", f"{FAKE}/serve_fake_test.cpp"]
FORK = {f"DSGB10_{k}": v for k, v in {
    "PF_TAIL_PAIR": "1", "PF_FAIR": "1", "PF_DECODE_BUDGET": "1", "FORK_ANCHOR": "1", "PF_ENGRAM_YIELD": "1",
    "PF_NEST": "1024", "PF_WARM_TURN": "1", "FORK_FALLBACK": "1"}.items()}
PACK_OFF = {"DSGB10_PF_PACK4": "0", "DSGB10_PF_PAIR127": "0", "DSGB10_PF_PACK_HEAD": "0"}
CASES = {"fork + v1.10": FORK, "fork, packs off": {**FORK, **PACK_OFF}, "v1.10 alone": {}, "all off": PACK_OFF}


def main():
    verbose = "-v" in sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="sf") as tmp:  # short: a Unix socket's path has 107 bytes
        objs = [f"{tmp}/{i}.o" for i in range(len(SOURCES))]
        cc = [subprocess.Popen(["g++", "-std=c++20", "-O1", "-DDSGB10_RANKS=4", "-I.", f"-I{FAKE}/cuda", "-c", s, "-o", o],
                               cwd=ENGINE) for s, o in zip(SOURCES, objs)]
        if any([p.wait() for p in cc]):
            sys.exit("build failed")
        subprocess.run(["g++", *objs, "-lpthread", "-o", f"{tmp}/t"], check=True)
        base = {k: v for k, v in os.environ.items() if not k.startswith("DSGB10_")}
        logs = [open(f"{tmp}/{i}.log", "w+") for i in range(len(CASES))]
        runs = [subprocess.Popen(["timeout", "-k", "5", "100", f"{tmp}/t", f"{tmp}/{i}.s"], env={**base, **env},
                                 stdout=log, stderr=log) for i, (env, log) in enumerate(zip(CASES.values(), logs))]
        bad = 0
        for name, run, log in zip(CASES, runs, logs):
            rc = run.wait()
            log.seek(0)
            out = log.read()
            m = re.search(r"^counts: (.*)$", out, re.M)
            c = {k: int(v) for k, v in (x.split("=") for x in m[1].split())} if m else {}
            c["nested"] = len(re.findall(r"ran inside req", out))
            c["fallback"] = out.count("resident fallback")
            fork, packs = "fork" in name, "off" not in name
            want = {"the run ends": rc == 0 and bool(m)}
            if m:
                want.update({
                    "the follower ran every step": c["steps"] == c["follower"],
                    "packs of 3 or 4": (c["pack3"] + c["pack4"] > 0) == packs,
                    "one head for a pack": (c["heads"] > 0) == packs,
                    "nested short reads": (c["nested"] > 0 and c["side"] > 0) == fork,
                    "resident fallback": (c["fallback"] > 0) == fork,
                    "sliced prefill": c["slices"] > 0,
                    "pairs beside decodes keep to 126 rows": c["mixed_packs"] > 0 and c["mixed_rows"] <= 126,
                })
            failed = [k for k, ok in want.items() if not ok]
            print(f"{'FAIL' if failed else 'ok  '} {name}: {c}", *failed, sep="\n       ")
            if failed or verbose:
                print("\n".join(out.splitlines()[-60:] if not verbose else out.splitlines()))
            bad += bool(failed)
    sys.exit(bad != 0)


if __name__ == "__main__":
    main()
