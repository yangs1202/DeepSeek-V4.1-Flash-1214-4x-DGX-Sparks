"""Offline tests for scripts/common.sh detect_vision_python: an interpreter without NumPy is not picked. No GPU required."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

COMMON = Path(__file__).resolve().parents[1] / "scripts" / "common.sh"
RUN = 'source "$COMMON"; VISION_PYTHON=auto; detect_vision_python'

# Stands in for a Python: `-c CODE` succeeds only when every module on CODE's import line is listed beside it.
STUB = r"""#!/usr/bin/env bash
[[ "$1" == -c ]] || exit 2
for m in $(sed -n 's/^import \([^;]*\).*/\1/p' <<< "$2" | tr ',' ' '); do
  grep -qw -- "$m" "$0.modules" || exit 1
done
"""


def system_python_serves_vision():
    """detect_vision_python also tries /usr/bin/python3; where that one qualifies, it wins before any fallback."""
    check = "import torch, PIL, safetensors; assert torch.cuda.is_available()"
    try:
        return subprocess.run(["/usr/bin/python3", "-c", check], capture_output=True).returncode == 0
    except OSError:
        return False


def detect(venvs):
    """Run detect_vision_python with HOME holding `venvs` ({name: modules}); return (name of the venv picked, stderr)."""
    with tempfile.TemporaryDirectory() as home:
        for name, modules in venvs.items():
            py = Path(home, "venvs", name, "bin", "python")
            py.parent.mkdir(parents=True)
            py.write_text(STUB)
            py.chmod(0o755)
            Path(f"{py}.modules").write_text(modules)
        run = subprocess.run(["bash", "-euo", "pipefail", "-c", RUN], env=dict(os.environ, HOME=home, COMMON=str(COMMON)),
                             capture_output=True, text=True)
        out = run.stdout.strip()
        return (Path(out).parents[1].name if out else None), run.stderr


class TestDetectVisionPython(unittest.TestCase):
    def test_interpreter_without_numpy_is_passed_over(self):
        picked, _ = detect({"a-no-numpy": "av torch PIL safetensors", "b-complete": "av numpy torch PIL safetensors"})
        self.assertEqual(picked, "b-complete")

    @unittest.skipIf(system_python_serves_vision(), "/usr/bin/python3 here serves vision and is picked first")
    def test_fallback_without_pyav_still_needs_numpy(self):
        picked, err = detect({"a-no-numpy": "torch PIL safetensors", "b-no-av": "numpy torch PIL safetensors"})
        self.assertEqual(picked, "b-no-av")
        self.assertIn("PyAV", err)

    @unittest.skipIf(system_python_serves_vision(), "/usr/bin/python3 here serves vision and is picked first")
    def test_no_interpreter_names_numpy_in_the_error(self):
        picked, err = detect({"a-no-numpy": "av torch PIL safetensors"})
        self.assertIsNone(picked)
        self.assertIn("NumPy", err)


if __name__ == "__main__":
    unittest.main()
