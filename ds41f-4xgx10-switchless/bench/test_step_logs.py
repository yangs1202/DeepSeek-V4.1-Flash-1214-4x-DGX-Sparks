"""Run with python3 -B bench/test_step_logs.py."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import editbench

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
