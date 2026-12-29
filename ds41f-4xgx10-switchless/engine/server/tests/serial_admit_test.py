#!/usr/bin/env python3
"""Regression test for opt-in DSGB10_SERIAL_REQ admission fairness.

With DSGB10_SERIAL_REQ=1 a same-session follow-up moved into ready_ must not jump ahead of an
older cross-session waiter in wait_. Run against a server started with DSGB10_SERIAL_REQ=1:

  python3 engine/server/tests/serial_admit_test.py --socket S --tokens TOKENS.npy
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_test import load_npy_i32  # noqa: E402
from slice_test import Mux  # noqa: E402

SID = 0x7365726900000000  # 'seri'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--socket', default='/tmp/dsgb10-engine.sock')
    ap.add_argument('--tokens', default='/data/dsgb10/golden/synth270k/tokens.npy')
    a = ap.parse_args()
    T = load_npy_i32(a.tokens)
    e = Mux(a.socket)

    # Session A runs long enough for us to queue both an older unrelated request and A's next turn.
    r_a1 = e.start('A1', SID + 1, T[:1000], max_new=120, n_top=0)
    e.pump(lambda: e.ntok(r_a1) >= 10)
    r_r = e.start('R', SID + 2, T[20000:22000], max_new=40, n_top=0)
    r_a2 = e.start('A2', SID + 1, T[:1000], max_new=40, n_top=0)
    e.pump(lambda: e.finished(r_a1, r_r, r_a2))

    t_r = e.recs[r_r]['t_tok'][0] if e.recs[r_r]['t_tok'] else float('inf')
    t_a2 = e.recs[r_a2]['t_tok'][0] if e.recs[r_a2]['t_tok'] else float('inf')
    ok = t_r < t_a2
    print('%s: older cross-session waiter first token %.3f s vs same-session continuation %.3f s' % (
        'ok' if ok else 'FAIL', t_r - e.recs[r_r]['t_submit'], t_a2 - e.recs[r_a2]['t_submit']))
    for sid in (SID + 1, SID + 2):
        e.release(sid)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
