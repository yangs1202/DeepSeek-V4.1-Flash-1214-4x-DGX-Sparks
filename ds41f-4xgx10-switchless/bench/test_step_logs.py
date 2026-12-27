"""Run with python3 -B bench/test_step_logs.py."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import editbench
import multistream

STEPMS = Path(__file__).resolve().parents[1] / "tools/stack4/stepms.py"


def sample(i, how, extended=True, gpu=" 64: 12.50 (2)", wall="20.0"):
    hist = "0 0 0 0 0 1; 6..7: 1 2;" if extended else "0 0 0 0 0 4;"
    return (f"serve: req {i} drafts: 4 verify steps, {34.25 if extended else 5.00:.2f} drafts verified and "
            f"1.00 accepted per step, steps verifying 0..5: {hist} gate 0.300 (0.100-0.500); GPU ms by rows:{gpu}\n"
            f"serve: req {i} session 000000000000abcd: prompt 100, reused 0 ({how}), prefill 10.0 ms (10000 tok/s), "
            f"8 tokens in {wall} ms (350.0 tok/s), length; store 0.0 MiB\n")


class StepLogs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "rank.0.log"

    def stepms(self, *args):
        return subprocess.check_output([sys.executable, "-B", STEPMS, self.log, *args], text=True)

    def test_batch_resume(self):
        tail = multistream.LogTail(str(self.log))
        one = ("serve: batch of 3: 1 steps in 42.0 ms, 0.00 ms a step (median); req, tokens, end: "
               "1 2 paused, 2 1 paused, 3 2 paused; drafts: 5.00 tokens and 6.00 rows per step, "
               "2 of 3 drafts accepted; GPU ms by rows:")
        self.log.write_text(one + "\n" + one + "; resume rows=10->6\n" +
                            one + "; pause drained=1 discarded=0 kv_retire=0; resume rows=6->6\n")
        out = StringIO()
        with redirect_stdout(out):
            r = tail.report(True)
        self.assertIsNone(r["step_ms_median"])
        self.assertEqual((r["single_step_runs"], r["single_step_elapsed_ms_median"]), (3, 42.0))
        self.assertEqual((r["resume_runs"], r["resume_runs_clipped"], r["resume_rows_clipped"]), (2, 1, 4))
        self.assertEqual((r["accepted"], r["verified"]), (6, 9))
        self.assertNotIn("0.00 ms a step", out.getvalue())

    def test_batch_mixed_legacy(self):
        tail = multistream.LogTail(str(self.log))
        self.log.write_text("serve: batch of 2: 1 steps in 31.0 ms, 0.00 ms a step (median)\n"
                            "serve: batch of 2: 1 steps in 35.0 ms, 0.00 ms a step (median)\n"
                            "serve: batch of 2: 3 steps in 98.1 ms, 30.12 ms a step (median)\n")
        with redirect_stdout(StringIO()):
            r = tail.report(True)
        self.assertEqual(r["step_ms_median"], 30.12)
        self.assertEqual(r["single_step_elapsed_ms_median"], 33.0)
        self.assertNotIn("resume_runs", r)

    def test_batch_planned_one_with_retirement(self):
        tail = multistream.LogTail(str(self.log))
        self.log.write_text("serve: batch of 2: 2 steps in 58.0 ms, 21.00 ms a step (median); "
                            "drafts: 1.50 tokens and 2.50 rows per step, 1 of 2 drafts accepted; "
                            "GPU ms by rows:; pause drained=0 discarded=0 kv_retire=1; resume rows=6->4\n")
        with redirect_stdout(StringIO()):
            r = tail.report(False)
        self.assertEqual((r["step_ms_median"], r["resume_rows_clipped"]), (21.0, 2))
        self.assertNotIn("single_step_runs", r)

    def test_current(self):
        how = ["cold", "live", "end", "snapshot"]
        self.log.write_text("".join(sample(i, how[i % 4]) for i in range(86)))
        out = self.stepms()
        self.assertIn("reqs 86 (86 with a session line): verify steps 344", out)
        self.assertIn("64: 12.50 (172)", out)
        self.assertIn("350.00 tok/s decode", out)
        self.assertIn("reqs 2 (2 with a session line)", self.stepms("1", "2"))
        rows = editbench.parse_log(self.log)
        self.assertEqual([r["how"] for r in rows.values()], [how[i % 4] for i in range(86)])
        self.assertEqual(sum(r["vsteps"] for r in rows.values()), 344)

    def test_mixed(self):
        self.log.write_text(sample(1, "warm", False, " 8: 7.50 (2)") + sample(2, "snapshot"))
        old, new = editbench.parse_log(self.log).values()
        self.assertEqual((old["how"], new["how"]), ("warm", "snapshot"))
        self.assertEqual(new["gpu_by_rows"][64], (12.5, 2))
        group = editbench.agg([old, new])
        self.assertEqual(group["hist"], [0] * 5 + [5 / 8, 1 / 8, 2 / 8])
        self.assertIn("7+", editbench.fmt_table([("all", group)]))
        self.assertIsNone(editbench.agg([dict(old, vsteps=5)])["hist"])
        self.assertIn("GPU ms/step 10.000 over 4 timed steps", self.stepms())

    def test_partial_step_at_cancel(self):
        # Only one decode token reached the client, but the engine sampled five.
        partial = sample(2, "snapshot", wall="10.0").replace(
            "8 tokens in 10.0 ms (350.0 tok/s), length", "2 tokens in 10.0 ms (500.0 tok/s), cancelled")
        self.log.write_text(sample(1, "live") + partial)
        out = self.stepms()
        self.assertIn("400.00 tok/s decode", out)
        self.assertIn("tok/step 1.500", out)
        self.assertIn("500.00 tok/s decode", self.stepms("1"))
        self.assertAlmostEqual(editbench.agg(list(editbench.parse_log(self.log).values()))["decode_tps"], 400)

    def test_missing(self):
        self.log.write_text(sample(1, "end", gpu="", wall="0.0"))
        out = self.stepms()
        self.assertIn("GPU ms/step n/a over 0 timed steps", out)
        self.assertIn("n/a tok/s decode", out)
        self.assertEqual(editbench.parse_log(self.log)[1]["gpu_by_rows"], {})
        self.assertIn("verify steps 0, verified n/a", self.stepms("1"))


if __name__ == "__main__":
    unittest.main()
