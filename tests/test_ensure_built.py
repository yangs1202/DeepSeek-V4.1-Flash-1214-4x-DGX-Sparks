"""Offline tests for scripts/common.sh ensure_built: the engine targets it builds, and when (#67). No toolchain required."""
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

ENGINE_BIN = "engine/build/server/dsgb10_rank"
LOAD_BIN = "engine/build/weights/dsw_load"
FRONT_BIN = "frontend/target/release/dsfront"

# Stands in for cmake and cargo: records the call, builds nothing.
STUB = '#!/usr/bin/env bash\nprintf \'%s %s\\n\' "${0##*/}" "$*" >> "$CALLS"\n'
RUN = 'source "$COMMON"; ENGINE_DIR=$TREE ENGINE_BUILD_DIR=engine/build TP_RANKS=4 REBUILD=0; ensure_built'


def executable(path, text="#!/bin/sh\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


def ensure_built(built=()):
    """Run ensure_built on a scratch engine tree that already holds `built`; return the cmake and cargo calls."""
    with tempfile.TemporaryDirectory() as td:
        tree, tools, calls = Path(td, "tree"), Path(td, "tools"), Path(td, "calls")
        for sub in ("engine", "frontend/src"):
            (tree / sub).mkdir(parents=True)
        for rel in built:
            executable(tree / rel)
        for name in ("cmake", "cargo"):
            executable(tools / name, STUB)
        env = dict(os.environ, PATH=f"{tools}{os.pathsep}{os.environ['PATH']}", CALLS=str(calls),
                   TREE=str(tree), COMMON=str(SCRIPTS / "common.sh"))
        subprocess.run(["bash", "-euo", "pipefail", "-c", RUN], env=env, check=True, capture_output=True)
        return calls.read_text().splitlines() if calls.exists() else []


class TestEnsureBuilt(unittest.TestCase):
    def targets(self, calls):
        builds = [c for c in calls if c.startswith("cmake --build ")]
        self.assertEqual(len(builds), 1, f"expected one engine build, got calls: {calls}")
        return set(builds[0].split(" --target ", 1)[1].split())

    def test_fresh_tree_builds_every_tool_prepare_weights_takes_from_the_build_tree(self):
        text = (SCRIPTS / "prepare-weights.sh").read_text()
        used = set(re.findall(r"\$B/(\w+)", text)) | set(re.findall(r"\$ENGINE_BUILD_DIR/engram/(\w+)", text))
        self.assertIn("dsw_load", used)  # copied to every Spark; also proves the patterns still match the script
        self.assertEqual(used - self.targets(ensure_built()), set())

    def test_tree_built_before_dsw_load_was_a_target_builds_it(self):
        self.assertIn("dsw_load", self.targets(ensure_built(built=[ENGINE_BIN, FRONT_BIN])))

    def test_complete_tree_builds_nothing(self):
        self.assertEqual(ensure_built(built=[ENGINE_BIN, LOAD_BIN, FRONT_BIN]), [])


if __name__ == "__main__":
    unittest.main()
