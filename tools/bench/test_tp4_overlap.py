import copy
import json
import unittest
from unittest.mock import patch

import tp4_overlap as b


class OverlapTest(unittest.TestCase):
    def test_grouped_arrival(self):
        def chunk(text, n):
            ch = dict(delta=dict(content=text), logprobs=dict(content=[dict(bytes=[65], logprob=-1)] * n))
            return ("data: " + json.dumps(dict(choices=[ch]))).encode()
        events = [chunk("AA", 2), chunk("A", 1),
                  b'data: {"usage":{"completion_tokens":3,"prompt_tokens":10,"prompt_tokens_details":{"cached_tokens":0}}}',
                  b'data: [DONE]']
        with patch.object(b.http.client, "HTTPConnection") as client:
            resp = client.return_value.getresponse.return_value
            resp.status = 200
            resp.__iter__.return_value = events
            row = b.stream([], 3, 42)
            self.assertEqual(row["tokens"][0], row["tokens"][1])
            self.assertEqual(b.gaps([row], "tokens")["n"], 2)
            self.assertEqual(b.gaps([row], "frames")["n"], 1)
            self.assertNotIn("text", b.summary(row))
            with self.assertRaises(RuntimeError):
                b.stream([], 4, 42)

    def test_gate(self):
        req = dict(request="x", prompt=100, cached=0, n=32, output="d", logprob="l")
        base = dict(k=1, repeat=1, dec=[req], cold=req.copy(), warm=dict(req, cached=90), primes=[], short=[])
        base.update(overlap=b.overlap([dict(frames=[0, 1, 2, 3], tokens=[0, 1, 2, 3])], 1, 2),
                    combined_tps=100, total_tps=90)
        for name in ("overlap_frame_ms", "overlap_arrival_ms", "frame_ms", "arrival_ms"):
            base[name] = {"p99": 100}
        trial = copy.deepcopy(base)
        trial["overlap_frame_ms"]["p99"] = 105
        b.check(base, trial)
        trial["overlap_frame_ms"]["p99"] = 105.01
        with self.assertRaisesRegex(RuntimeError, "regression"):
            b.check(base, trial)
        trial = copy.deepcopy(base)
        trial["overlap"]["decoders"][0]["frame_ms"]["p99"] *= 1.06
        with self.assertRaisesRegex(RuntimeError, "decoder 0"):
            b.check(base, trial)
        trial = copy.deepcopy(base)
        trial["overlap"]["decoders"][0]["tps"] -= .1
        with self.assertRaisesRegex(RuntimeError, "throughput"):
            b.check(base, trial)
        for name in req:
            trial = copy.deepcopy(base)
            trial["warm"][name] = None
            with self.assertRaisesRegex(RuntimeError, name):
                b.check(base, trial)

    def test_no_overlap(self):
        with self.assertRaises(RuntimeError):
            b.gaps([dict(frames=[1, 2])], "frames", 1.5, 3)

    def test_c8_collapse_and_delayed_close(self):
        def row(times):
            return dict(frames=times, tokens=times, end=10)
        full = row([0, 2, 3, 6])
        early = row([0, 2, 3])
        window = b.overlap([full]*2+[early]*6, 1, 5)
        self.assertEqual(window["early_count"], 6)
        self.assertEqual(window["decoders"][-1]["end_ms"], 2000)
        with self.assertRaisesRegex(RuntimeError, "invalid decoder"):
            b.validate(dict(k=8, overlap=window))
        for times in ([0, .5], [2, 3, 6], [0, 6], [0, 3, 6]):
            self.assertFalse(b.overlap([row(times)], 1, 5)["valid"])
        ok = b.overlap([full, row([0, 2, 3, 4, 6])], 1, 5)
        self.assertTrue(ok["valid"])
        self.assertEqual(ok["slowest_index"], 0)
        self.assertEqual(ok["slowest_tps"], .5)
        self.assertEqual(ok["combined_tps"], 1.25)

    def test_matrix(self):
        def fake(messages, count, seed, ready=None):
            if ready:
                ready.set()
            times = [0, 2, 3, 8] if ready else [6, 7, 8]
            start = 0 if ready else 1
            if seed % 1000 >= 200:
                start += (0.7, 1.9, 3.1, 4.3)[seed % 10]
            return dict(start=start, end=9, tokens=times, frames=times, n=count,
                        prompt=10, cached=8 if len(messages) > 1 else 0, text="test",
                        request=b.digest([messages, seed]), output="d", logprob="lp")

        with patch.object(b, "stream", fake), patch.object(b, "filler", return_value="synthetic"):
            for k in (1, 2, 6, 8):
                with patch.object(b, "metrics", side_effect=[0, k+2, 0, k+2]):
                    off, on = b.run(k, 1), b.run(k, 1)
                b.check(off, on)
                self.assertEqual(off["overlap_frame_ms"]["n"], k)
                self.assertNotIn("synthetic", json.dumps(off))
            with patch.object(b, "metrics", side_effect=[0, 4]):
                with self.assertRaisesRegex(RuntimeError, "request count"):
                    b.run(1, 1)
            with patch.object(b, "metrics", side_effect=[0, 11]), patch.object(b.time, "sleep"):
                mixed = b.run(1, 1, True)
                self.assertEqual(len(mixed["short"]), 4)
                b.check(mixed, mixed)


if __name__ == "__main__":
    unittest.main()
