import copy
import io
import json
import tempfile
import unittest
from unittest.mock import patch

import tp4_overlap as b


class OverlapTest(unittest.TestCase):
    def collect_on(self, change, error=None):
        req = dict(request="q", output="o", logprob="l", prompt=10, cached=0, n=32,
                   ttft_ms=100, tps=100, frame_ms=dict(p99=100, maximum=150), arrival_ms=dict(p99=100, maximum=150))
        warm_id = b.digest(["q", "o", "l", 10, 0, 32])
        off = {}
        for k in (1, 2, 6, 8):
            for i in (1, 2, 3):
                w = b.overlap([dict(frames=[0, 1, 2, 3], tokens=[0, 1, 2, 3])]*k, 1, 2)
                row = dict(k=k, repeat=i, experiment="new", warmup_digest=warm_id, overlap=w,
                           dec=[copy.deepcopy(req) for _ in range(k)], short=[req]*4, primes=[req]*4,
                           cold=req, warm=req, total_tps=100, combined_tps=100)
                for name in ("frame_ms", "arrival_ms", "overlap_frame_ms", "overlap_arrival_ms"):
                    row[name] = dict(p99=100, maximum=150)
                off[k, i] = row
        aa = copy.deepcopy(off)
        aa[1, 1]["total_tps"] = 97
        def run(k, rep, mixed):
            row = copy.deepcopy(off[k, rep])
            if k == 1:
                change(row)
            return row
        args = ["bench", "--execute-isolated", "--mixed", "--experiment", "new",
                "--baseline", "off", "--control", "aa"]
        with (patch.object(b.sys, "argv", args), patch.object(b.sys, "stderr", io.StringIO()) as err,
              patch.object(b.sys, "stdout", io.StringIO()), patch.object(b, "metrics"),
              patch.object(b, "read_arm", side_effect=[off, aa]), patch.object(b, "run", side_effect=run) as calls,
              patch.object(b, "stream"), patch.object(b, "summary", return_value=req)):
            if error:
                with self.assertRaisesRegex(RuntimeError, error):
                    b.main()
            else:
                b.main()
            return calls.call_count, [json.loads(x) for x in err.getvalue().splitlines()]

    def test_small_loss_collects_all_and_is_inconclusive(self):
        count, reports = self.collect_on(lambda row: row.update(total_tps=99))
        self.assertEqual(count, 12)
        self.assertIn("total_tps", reports[1]["inconclusive"])
        self.assertEqual(reports[-1]["paired_verdict"], "inconclusive")

    def test_p99_and_throughput_fail_only_after_all_blocks(self):
        def regress(row):
            row["total_tps"] = 94
            if row["repeat"] == 1:
                row["dec"][0]["frame_ms"]["p99"] = 106
        count, reports = self.collect_on(regress, "final paired gate")
        self.assertEqual(count, 12)
        self.assertEqual(reports[1]["regressions"], ["d0_frame_p99_ms", "total_tps"])
        self.assertEqual(reports[1]["on"]["d0_frame_maximum_ms"], [150]*3)
        self.assertEqual(reports[-1]["paired_verdict"], "fail")

    def test_exact_mismatch_stops_first_pair(self):
        count, _ = self.collect_on(lambda r: r["dec"][0].update(logprob="different"), "logprob mismatch")
        self.assertEqual(count, 1)

    def test_paired_calibration_and_effect(self):
        req = dict(request="q", prompt=10, cached=0, n=32, output="o", logprob="l",
                   tps=100, ttft_ms=100, frame_ms=dict(p99=100, maximum=120), arrival_ms=dict(p99=100, maximum=120))
        def row(i, rate, short):
            w = b.overlap([dict(frames=[0, 1, 2, 3], tokens=[0, 1, 2, 3])], 1, 2)
            w["decoders"][0]["tps"] = rate
            r = dict(k=1, repeat=i, experiment="fresh", warmup_digest="warm", overlap=w,
                     cold=req.copy(), warm=req.copy(), primes=[req.copy() for _ in range(4)],
                     short=[dict(req, ttft_ms=short) for _ in range(4)], dec=[req.copy()],
                     total_tps=100, combined_tps=100)
            for key in ("overlap_frame_ms", "overlap_arrival_ms", "frame_ms", "arrival_ms"):
                r[key] = dict(p99=100, maximum=120)
            return copy.deepcopy(r)
        off = [row(i, 100, 100) for i in (1, 2, 3)]
        aa = [row(1, 96, 103), row(2, 102, 98), row(3, 100, 100)]
        on = [row(i, 103, 90) for i in (1, 2, 3)]
        for a, x in zip(off, aa):
            b.check(a, x, calibration=True, paired=True)
        with self.assertRaisesRegex(RuntimeError, "throughput"):
            b.check(off[0], aa[0])
        result = b.paired_summary(off, aa, on)
        self.assertEqual(result["aa_over_off"]["d0_overlap_tps"], [.96, 1, 1.02])
        self.assertTrue(result["short_separated"])
        self.assertEqual(result["regressions"], [])
        on[0] = row(1, 98, 99)
        on[1] = row(2, 98, 90)
        result = b.paired_summary(off, aa, on)
        self.assertFalse(result["short_separated"])
        self.assertIn("d0_overlap_tps", result["inconclusive"])
        self.assertEqual(result["status"], "inconclusive")
        on[0] = row(1, 93, 90)
        on[1] = row(2, 93, 90)
        result = b.paired_summary(off, aa, on)
        self.assertIn("d0_overlap_tps", result["regressions"])
        self.assertEqual(result["status"], "fail")
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            b.paired_summary(off, aa[:2], on)
        with self.assertRaisesRegex(RuntimeError, "severe"):
            b.check(off[0], row(1, 89, 100), paired=True, calibration=True)
        for key in ("request", "logprob", "output", "cached", "prompt", "n"):
            bad = copy.deepcopy(aa[0])
            bad["short"][3][key] = None
            with self.assertRaisesRegex(RuntimeError, key):
                b.check(off[0], bad, paired=True, calibration=True)
        aa[0]["dec"][0]["frame_ms"]["p99"] = 105.01
        b.check(off[0], aa[0], paired=True, calibration=True)
        b.check(off[0], aa[0], paired=True)
        aa[0]["dec"][0]["frame_ms"]["p99"] = 121
        with self.assertRaisesRegex(RuntimeError, "severe"):
            b.check(off[0], aa[0], paired=True)

    def test_paired_cli_rejects_historical_rows(self):
        with tempfile.NamedTemporaryFile(mode="w") as f:
            w = b.overlap([dict(frames=[0, 1, 2, 3], tokens=[0, 1, 2, 3])], 1, 2)
            f.write(json.dumps(dict(k=1, repeat=1, overlap=w)) + "\n")
            f.flush()
            args = ["bench", "--execute-isolated", "--mixed", "--experiment", "fresh", "--baseline", f.name]
            with patch.object(b.sys, "argv", args), patch.object(b, "metrics") as metrics:
                with self.assertRaisesRegex(RuntimeError, "wrong experiment"):
                    b.main()
                metrics.assert_not_called()

    def test_warmup_only_never_emits_a_case(self):
        stats = dict(requested=32, completion=32, logprobs=1)
        with (patch.object(b.sys, "argv", ["bench", "--execute-isolated", "--warmup-only"]),
              patch.object(b.sys, "stdout", io.StringIO()) as stdout,
              patch.object(b.sys, "stderr", io.StringIO()) as stderr,
              patch.object(b, "metrics"), patch.object(b, "run") as run,
              patch.object(b, "stream", side_effect=[b.CoverageError(stats), {}]) as stream,
              patch.object(b, "summary", return_value={"n": 32})):
            with self.assertRaises(SystemExit) as exc:
                b.main()
            self.assertEqual(exc.exception.code, 1)
            self.assertEqual(json.loads(stderr.getvalue()), {"warmup_failed": stats})
            b.main()
            self.assertEqual(stream.call_count, 2)
            self.assertEqual(stream.call_args.args[1:], (32, 42))
            self.assertEqual(stream.call_args.args[0][0]["content"], "[bench warmup] " + b.story(0))
            self.assertEqual(stdout.getvalue(), "")
            run.assert_not_called()

    def test_exact_warmup_coverage(self):
        # Synthetic SSE shapes. The failed run retained counts, not the wire events.
        def replay(groups, completion=32, finish="length", done=True, value=-1.0, reasoning=0, token=b"A"):
            def data(obj):
                return ("data: " + json.dumps(obj)).encode()
            events = [b": keep-alive", data(dict(choices=[dict(delta=dict(role="assistant", content=""))]))]
            for field, n in groups:
                lp = None if not n else {"content": [{"bytes": list(token), "logprob": value}] * n}
                if n < 0:
                    lp = {"tokens": ["private"]}
                events.append(data(dict(choices=[dict(delta={field: "A"*max(n, 1)}, logprobs=lp)])))
            events.append(data(dict(choices=[dict(delta={}, finish_reason=finish)])))
            events.append(data(dict(choices=[], usage=dict(completion_tokens=completion, prompt_tokens=15,
                                                           completion_tokens_details=dict(reasoning_tokens=reasoning),
                                                           prompt_tokens_details=dict(cached_tokens=0)))))
            if done:
                events.append(b"data: [DONE]")
            with patch.object(b.http.client, "HTTPConnection") as client:
                resp = client.return_value.getresponse.return_value
                resp.status = 200
                resp.__iter__.return_value = events
                return b.stream([], 32, 42)

        one = [("content", 1)]
        with self.assertRaises(b.CoverageError) as exc:
            replay(one)
        self.assertEqual(exc.exception.stats, dict(requested=32, completion=32, events=4, frames=1,
                         content_frames=1, reasoning_frames=0, reasoning_tokens=0, logprob_frames=1,
                         logprobs=1, nonzero=1, malformed=0, finish="length", done=True))
        with self.assertRaises(b.CoverageError) as exc:
            replay([("reasoning_content", 0)]*31 + one)
        self.assertEqual(exc.exception.stats["reasoning_frames"], 31)
        self.assertEqual(exc.exception.stats["frames"], 32)
        self.assertEqual(exc.exception.stats["logprobs"], 1)
        with self.assertRaises(b.CoverageError) as exc:
            replay([("content", 32)])
        self.assertEqual(exc.exception.stats["logprobs"], 32)
        self.assertEqual(exc.exception.stats["frames"], 1)  # no measurable frame gap
        grouped = replay([("content", 16)]*2)
        full = replay(one*32)
        self.assertEqual(grouped["coverage"]["logprob_frames"], 2)
        self.assertEqual(grouped["coverage"]["logprobs"], 32)
        self.assertEqual(grouped["logprob"], b.digest([([65], -1.0)]*32))
        self.assertEqual(grouped["logprob"], full["logprob"])
        self.assertEqual(grouped["output"], full["output"])
        for opts in (dict(completion=31), dict(done=False), dict(finish="stop"),
                     dict(reasoning=1), dict(reasoning=None), dict(token="<｜end▁of▁sentence｜>".encode()),
                     dict(value=0), dict(value=float("nan"))):
            with self.subTest(opts=opts), self.assertRaises(b.CoverageError):
                replay(one*32, **opts)
        with self.assertRaises(b.CoverageError) as exc:
            replay(one*32 + [("content", -1)])
        self.assertEqual(exc.exception.stats["malformed"], 1)
        self.assertNotIn("private", str(exc.exception))

    def test_grouped_arrival(self):
        def chunk(text, n):
            ch = dict(delta=dict(content=text), logprobs=dict(content=[dict(bytes=[65], logprob=-1)] * n))
            return ("data: " + json.dumps(dict(choices=[ch]))).encode()
        events = [chunk("AA", 2), chunk("A", 1),
                  b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}',
                  b'data: {"usage":{"completion_tokens":3,"completion_tokens_details":{"reasoning_tokens":0},"prompt_tokens":10,"prompt_tokens_details":{"cached_tokens":0}}}',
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

    def test_frozen_mixed_inputs(self):
        # Only assistant history is mocked. Exercise real filler, offsets, seeds and request options.
        def fake(messages, count, seed, ready=None):
            body = b.request_body(messages, count, seed)
            self.assertIs(body["thinking"], False)
            self.assertTrue(body["logprobs"] and body["ignore_eos"])
            self.assertEqual(body["temperature"], 0)
            self.assertTrue(messages[-1]["content"].endswith("Keep going with new chapters; do not stop."))
            start = 0 if ready else 1
            if ready:
                ready.set()
            if seed % 1000 >= 200:
                start += (0.7, 1.9, 3.1, 4.3)[seed % 10]
            times = [.1, 2, 3, 8] if ready else [6, 7, 8]
            return dict(start=start, end=9, tokens=times, frames=times, n=count, coverage={},
                        prompt=10, cached=8 if len(messages) > 1 else 0, text="fixed history",
                        request=b.digest(body), output="d", logprob="lp")

        def matrix():
            requests = []
            for k in (1, 2, 6, 8):
                for rep in (1, 2, 3):
                    with patch.object(b, "metrics", side_effect=[0, k+10]):
                        row = b.run(k, rep, True)
                    ordered = row["primes"] + row["dec"] + [row["cold"]] + row["short"] + [row["warm"]]
                    self.assertEqual([r["n"] for r in ordered], [16]*4 + [1024]*k + [32]*6)
                    requests.extend(r["request"] for r in ordered)
            self.assertEqual(len(requests), 171)
            self.assertEqual(len(set(requests)), 171)
            return b.digest(requests)

        with patch.object(b, "stream", fake), patch.object(b.time, "sleep"):
            off = matrix()
            self.assertEqual(off, matrix())
            self.assertEqual(off, "2eb7339b7f83de98878582bafa16e1dd1ab407ff075491292a5c82ec4b14b6e1")

    def test_no_retry_or_case_skipping_after_early_eos(self):
        with (patch.object(b.sys, "argv", ["bench", "--execute-isolated", "--mixed"]),
              patch.object(b.sys, "stdout", io.StringIO()) as stdout,
              patch.object(b.sys, "stderr", io.StringIO()), patch.object(b, "metrics"),
              patch.object(b, "stream"), patch.object(b, "summary", return_value={}),
              patch.object(b, "run", side_effect=b.CoverageError(dict(completion=32, logprobs=1))) as run):
            with self.assertRaises(b.CoverageError):
                b.main()
            run.assert_called_once_with(1, 1, True)
            self.assertEqual(stdout.getvalue(), "")

    def test_matrix(self):
        def fake(messages, count, seed, ready=None):
            if ready:
                ready.set()
            times = [.1, 2, 3, 8] if ready else [6, 7, 8]
            start = 0 if ready else 1
            if seed % 1000 >= 200:
                start += (0.7, 1.9, 3.1, 4.3)[seed % 10]
            return dict(start=start, end=9, tokens=times, frames=times, n=count, coverage={},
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

            with tempfile.TemporaryDirectory() as tmp, patch.object(b.time, "sleep"):
                args = ["bench", "--execute-isolated", "--mixed", "--experiment", "cpu"]
                for arm in ("off", "aa", "on"):
                    path = tmp + "/" + arm
                    counts = [0] + [n for k in (1, 2, 6, 8) for _ in range(3) for n in (0, k+10)]
                    with (open(path, "w") as out, patch.object(b.sys, "argv", args),
                          patch.object(b.sys, "stdout", out), patch.object(b.sys, "stderr", io.StringIO()) as err,
                          patch.object(b, "metrics", side_effect=counts)):
                        b.main()
                    with open(path) as src:
                        self.assertEqual([json.loads(line)["arm"] for line in src], [arm]*12)
                    if arm == "on":
                        reports = [json.loads(line) for line in err.getvalue().splitlines()[1:-1]]
                        self.assertEqual(json.loads(err.getvalue().splitlines()[-1])["paired_verdict"], "inconclusive")
                        self.assertEqual([r["k"] for r in reports], [1, 2, 6, 8])
                        self.assertTrue(all(not r["short_separated"] and not r["regressions"] for r in reports))
                    else:
                        args.extend(["--baseline" if arm == "off" else "--control", path])


if __name__ == "__main__":
    unittest.main()
