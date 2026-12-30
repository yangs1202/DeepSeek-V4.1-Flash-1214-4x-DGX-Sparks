"""Offline tests for scripts/common.sh ensure_built & ensure_cuda_135, plus start.sh flag handling. No toolchain required."""
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

ENGINE_BIN = "engine/build/server/dsgb10_rank"
LOAD_BIN = "engine/build/weights/dsw_load"
FRONT_BIN = "frontend/target/release/dsfront"
CMAKE_CACHE = "engine/build/CMakeCache.txt"

# Stands in for cmake, cargo, sudo, apt-get, apt-cache: records the call, builds nothing.
STUB = '#!/usr/bin/env bash\nprintf \'%s %s\\n\' "${0##*/}" "$*" >> "$CALLS"\n'
RUN = 'source "$COMMON"; ENGINE_DIR=$TREE ENGINE_BUILD_DIR=engine/build TP_RANKS=4 REBUILD=0; ensure_built'


def executable(path, text="#!/bin/sh\n"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)


def run_ensure_built(built=(), cache_text=None, install_cuda_135=0, cuda135_present=True, apt_has_pkg=True,
                     cuda130_present=False):
    """Run ensure_built on a scratch engine tree; return (calls, stdout, stderr, cache_exists)."""
    with tempfile.TemporaryDirectory() as td:
        tree, tools, calls = Path(td, "tree"), Path(td, "tools"), Path(td, "calls")
        for sub in ("engine", "frontend/src"):
            (tree / sub).mkdir(parents=True)
        for rel in built:
            executable(tree / rel)
        if cache_text is not None:
            cache_path = tree / CMAKE_CACHE
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(cache_text)
        for name in ("cmake", "cargo"):
            executable(tools / name, STUB)

        cuda135_nvcc = Path(td, "cuda-13.5/bin/nvcc")
        if cuda135_present:
            executable(cuda135_nvcc)
        cuda130_nvcc = Path(td, "cuda-13.0/bin/nvcc")
        if cuda130_present:
            executable(cuda130_nvcc)

        # Stub sudo/apt-get/apt-cache so INSTALL_CUDA_135=1 can be tested offline without root or network.
        executable(
            tools / "sudo",
            '#!/usr/bin/env bash\nprintf \'sudo %s\\n\' "$*" >> "$CALLS"\nexec "$@"\n',
        )
        executable(
            tools / "apt-cache",
            f'#!/usr/bin/env bash\nprintf \'apt-cache %s\\n\' "$*" >> "$CALLS"\nexit {0 if apt_has_pkg else 1}\n',
        )
        executable(
            tools / "apt-get",
            '#!/usr/bin/env bash\n'
            'printf \'apt-get %s\\n\' "$*" >> "$CALLS"\n'
            'if [[ "$*" == *"install"* && "$*" == *"cuda-toolkit-13-5"* ]]; then\n'
            '  mkdir -p "$(dirname "$CUDA_135_NVCC")"\n'
            '  printf \'#!/bin/sh\\n\' > "$CUDA_135_NVCC"\n'
            '  chmod 0755 "$CUDA_135_NVCC"\n'
            'fi\n',
        )

        env = dict(
            os.environ,
            PATH=f"{tools}{os.pathsep}{os.environ['PATH']}",
            CALLS=str(calls),
            TREE=str(tree),
            COMMON=str(SCRIPTS / "common.sh"),
            INSTALL_CUDA_135=str(install_cuda_135),
            CUDA_135_NVCC=str(cuda135_nvcc),
            CUDA_130_NVCC=str(cuda130_nvcc),
        )
        proc = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", RUN],
            env=env,
            capture_output=True,
            text=True,
        )
        recorded = calls.read_text().splitlines() if calls.exists() else []
        return proc, recorded, (tree / CMAKE_CACHE).exists()


def ensure_built(built=()):
    proc, recorded, _ = run_ensure_built(built=built)
    proc.check_returncode()
    return recorded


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

    def test_missing_cuda_135_default_flag_does_not_install_and_builds_fallback(self):
        proc, calls, _ = run_ensure_built(built=[], install_cuda_135=0, cuda135_present=False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(any(c.startswith(("sudo ", "apt-get ", "apt-cache ")) for c in calls), calls)
        self.assertIn("--install-cuda-13-5", proc.stdout)
        self.assertIn("dsgb10_rank", self.targets(calls))

    def test_install_flag_skips_apt_when_cuda_135_already_installed(self):
        proc, calls, _ = run_ensure_built(
            built=[ENGINE_BIN, LOAD_BIN, FRONT_BIN],
            cache_text="DSGB10_RANKS:STRING=4\nCUDA_cudart_static_LIBRARY:FILEPATH=/usr/local/cuda-13.5/targets/sbsa-linux/lib/libcudart_static.a\n",
            install_cuda_135=1,
            cuda135_present=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(calls, [])
        self.assertIn("already installed", proc.stdout)

    def test_install_flag_installs_cuda_135_clears_stale_cache_and_rebuilds(self):
        proc, calls, cache_exists = run_ensure_built(
            built=[ENGINE_BIN, LOAD_BIN, FRONT_BIN],
            cache_text="DSGB10_RANKS:STRING=4\nCUDA_cudart_static_LIBRARY:FILEPATH=/usr/local/cuda-13.0/targets/sbsa-linux/lib/libcudart_static.a\n",
            install_cuda_135=1,
            cuda135_present=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(any(c == "apt-get update -qq" for c in calls), calls)
        self.assertTrue(any(c == "apt-cache show cuda-toolkit-13-5" for c in calls), calls)
        self.assertTrue(
            any("apt-get install -y --no-install-recommends cuda-toolkit-13-5" in c for c in calls),
            calls,
        )
        self.assertFalse(cache_exists, "stale CUDA 13.0 CMakeCache.txt should have been cleared")
        self.assertIn("dsgb10_rank", self.targets(calls))

    def test_install_flag_fails_cleanly_when_package_not_in_apt_repo(self):
        proc, calls, _ = run_ensure_built(
            built=[ENGINE_BIN, LOAD_BIN, FRONT_BIN],
            install_cuda_135=1,
            cuda135_present=False,
            apt_has_pkg=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Package cuda-toolkit-13-5 not found", proc.stderr)
        self.assertFalse(any("apt-get install" in c for c in calls), calls)

    CACHE_130 = "DSGB10_RANKS:STRING=4\nCUDA_cudart_static_LIBRARY:FILEPATH=/usr/local/cuda-13.0/lib/libcudart_static.a\n"
    CACHE_135 = CACHE_130.replace("13.0", "13.5")

    def test_installed_cuda_135_is_not_taken_up_without_the_flag(self):
        proc, calls, cache_exists = run_ensure_built(
            built=[ENGINE_BIN, LOAD_BIN, FRONT_BIN], cache_text=self.CACHE_130, install_cuda_135=0, cuda135_present=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(calls, [])
        self.assertTrue(cache_exists)

    def test_new_build_names_cuda_135_only_with_the_flag(self):
        for flag in (0, 1):
            proc, calls, _ = run_ensure_built(built=[], install_cuda_135=flag, cuda135_present=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            configure = next(c for c in calls if c.startswith("cmake -S"))
            self.assertEqual("-DCMAKE_CUDA_COMPILER=" in configure, flag == 1, configure)
            self.assertFalse(any(c.startswith(("sudo ", "apt-get ", "apt-cache ")) for c in calls), calls)

    def test_dropping_the_flag_goes_back_to_cuda_130(self):
        proc, calls, cache_exists = run_ensure_built(
            built=[ENGINE_BIN, LOAD_BIN, FRONT_BIN], cache_text=self.CACHE_135, install_cuda_135=0, cuda130_present=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(cache_exists)
        self.assertIn("dsgb10_rank", self.targets(calls))
        self.assertNotIn("-DCMAKE_CUDA_COMPILER", " ".join(calls))

    def test_stale_cache_rebuilds_when_cuda_135_is_requested(self):
        proc, calls, cache_exists = run_ensure_built(
            built=[ENGINE_BIN, LOAD_BIN, FRONT_BIN],
            cache_text="DSGB10_RANKS:STRING=4\nCUDA_cudart_static_LIBRARY:FILEPATH=/usr/local/cuda-13.0/targets/sbsa-linux/lib/libcudart_static.a\n",
            install_cuda_135=1,
            cuda135_present=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(cache_exists)
        self.assertIn("dsgb10_rank", self.targets(calls))

    def test_state_batch_copy_reaches_every_ranks_arguments(self):
        """service.sh starts all four ranks with DSGB10_ENGINE_ARGS, so the switch must be in it once, last wins."""
        run = ('source "$COMMON"; ROOT_DIR=$TREE; set +e; load_config; [[ -z ${1:-} ]] || :; '
               'check() { printf "%s\\n" "$DSGB10_ENGINE_ARGS"; }; '
               'resolve_fleet_file() { echo f; }; detect_listen_addrs() { echo 127.0.0.1; }; build_service_env; check')
        for from_env, from_local, want in ((None, None, []), ("0", None, ["0"]), (None, "0", ["0"]), ("0", "1", ["0"])):
            with tempfile.TemporaryDirectory() as tmp:
                tree = Path(tmp)
                (tree / "scripts").mkdir()
                (tree / "scripts/config.sh").write_text((SCRIPTS / "config.sh").read_text())
                if from_local is not None:
                    (tree / "scripts/local.sh").write_text(f"DSGB10_STATE_BATCH_COPY={from_local}\n")
                env = {k: v for k, v in os.environ.items() if not k.startswith("DSGB10_")}
                env.update(COMMON=str(SCRIPTS / "common.sh"), TREE=tmp, TP_RANKS="4")
                if from_env is not None:
                    env["DSGB10_STATE_BATCH_COPY"] = from_env
                proc = subprocess.run(["bash", "-c", run], env=env, capture_output=True, text=True)
                self.assertIn("--max-ctx", proc.stdout, proc.stderr)
                self.assertEqual(re.findall(r"--setenv DSGB10_STATE_BATCH_COPY=(\S+)", proc.stdout), want, proc.stderr)

    def test_start_sh_dry_run_accepts_install_cuda_135_flag_in_either_order(self):
        for args in (["--install-cuda-13-5"], ["restart", "--install-cuda-13-5"], ["--install-cuda-13-5", "restart"]):
            env = dict(os.environ, DRY_RUN="1", CUDA_135_NVCC="/nonexistent/cuda-13.5/bin/nvcc",
                       FLEET_FILE=str(ROOT / "ds41f-4xgx10-switchless/fleet/homelab.conf"))
            # start.sh refuses workers other than the fleet file's
            fleet = dict(re.findall(r"^(RANK\d_SSH)=[\"']?([^\"'\s#]+)", Path(env["FLEET_FILE"]).read_text(), re.M))
            env.update(WORKER=fleet["RANK1_SSH"], WORKER2=fleet["RANK2_SSH"], WORKER3=fleet["RANK3_SSH"])
            proc = subprocess.run(
                [str(ROOT / "start.sh"), *args],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f"args={args} stderr={proc.stderr}")
            self.assertIn("INSTALL_CUDA_135=1 -> would install cuda-toolkit-13-5", proc.stdout)


if __name__ == "__main__":
    unittest.main()
