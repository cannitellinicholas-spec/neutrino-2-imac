#!/usr/bin/env python3
"""N2-242 offline tests: final argv vs estimator, recording stub, production untouched."""
from __future__ import annotations

import sys
import json
import os
import shlex
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PATCHED = ROOT / "run-neutrino2-imac.sh"
PYTHON = sys.executable

PROD_SERVE_FLAGS = [
    "serve",
    "--host",
    "127.0.0.1",
    "--port",
    "8104",
    "--alias",
    "neutrino-2",
    "--kv",
    "q4_0/q4_0",
    "--ctx",
    "16384",
    "--draft-n",
    "3",
    "--spec-type",
    "draft-dspark",
    "--draft-kv",
    "q4_0/q4_0",
]


def parse_dry_run_argv(stdout: str, stderr: str = "") -> list[str]:
    # The launcher prints "DRY RUN — command:" on stderr and the argv on stdout.
    for line in stdout.splitlines():
        raw = line.strip()
        if raw:
            return shlex.split(raw)
    raise AssertionError(
        "dry-run command line not found on stdout.\nSTDOUT:\n"
        + stdout
        + "\nSTDERR:\n"
        + stderr
    )


def last_wins(argv: list[str], names: tuple[str, ...], default=None):
    value = default
    i = 0
    names_l = {n.lower() for n in names}
    while i < len(argv):
        tok = argv[i]
        flag = tok
        eq = None
        if tok.startswith("-") and "=" in tok:
            flag, eq = tok.split("=", 1)
        if flag.lower() in names_l:
            if eq is not None:
                value = eq
                i += 1
                continue
            if i + 1 < len(argv):
                value = argv[i + 1]
                i += 2
                continue
        i += 1
    return value


class N242LauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="n2_242_"))
        self.bin_dir = self.tmp / "bin"
        self.bin_dir.mkdir()
        self.model_dir = self.tmp / "models"
        self.model_dir.mkdir()
        (self.model_dir / "neutrino-2-packed.gguf").write_bytes(b"stub-packed")
        (self.model_dir / "neutrino-2-draft.gguf").write_bytes(b"stub-draft")
        self.plist = self.tmp / "ioreg.plist"
        subprocess.check_call(
            [PYTHON, str(HERE / "make_fake_ioreg.py"), str(self.plist)]
        )
        self.fake_ioreg = self.tmp / "fake_ioreg"
        self.fake_ioreg.write_text(
            "#!/usr/bin/env bash\ncat '" + str(self.plist) + "'\n", encoding="utf-8"
        )
        self.fake_ioreg.chmod(self.fake_ioreg.stat().st_mode | stat.S_IEXEC)
        stub_src = HERE / "record_stub.py"
        self.stub = self.bin_dir / "llama-server"
        shutil.copy(stub_src, self.stub)
        self.stub.chmod(self.stub.stat().st_mode | stat.S_IEXEC)
        self.argv_out = self.tmp / "stub-argv.json"
        self.est_out = self.tmp / "estimator.json"
        self.assertEqual(self.stub.parent, self.bin_dir)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _env(self, extra=None):
        env = {
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": str(self.tmp),
            "PYTHON_BIN": PYTHON,
            "NEUTRINO2_ROUTE_A_BIN": str(self.bin_dir),
            "FERMION_MODEL_DIR": str(self.model_dir),
            "NEUTRINO2_IOREG_CMD": str(self.fake_ioreg),
            "NEUTRINO2_STUB_ARGV_OUT": str(self.argv_out),
            "NEUTRINO2_ESTIMATOR_RECEIPT": str(self.est_out),
        }
        if extra:
            env.update(extra)
        return env

    def _run_patched(self, extra_cli, dry_run=True, isolated=False):
        cmd = ["/usr/bin/env", "bash", str(PATCHED), *PROD_SERVE_FLAGS, "--route", "a"]
        if dry_run:
            cmd.append("--dry-run")
        if isolated:
            cmd.append("--isolated-test")
        cmd.extend(extra_cli)
        return subprocess.run(cmd, env=self._env(), capture_output=True, text=True)

    def test_no_silent_memory_override(self):
        for args in (["--cache-ram", "1024"], ["-cram=1024"], ["--cache_ram=128"],
                     ["--ctx-checkpoints", "16"], ["--swa-checkpoints=16"], ["-ctxcp", "1"],
                     ["--model=other"], ["-md", "other"], ["--n_gpu_layers=1"],
                     ["--ctx_size=32768"], ["--cache_type_k=q8_0"], ["-ot", ".*=CPU"]):
            with self.subTest(args=args):
                p = self._run_patched(["--", *args], dry_run=False)
                self.assertNotEqual(p.returncode, 0)
                self.assertFalse(self.argv_out.exists())

    def test_defaults(self):
        patched = self._run_patched([])
        self.assertEqual(patched.returncode, 0, patched.stderr)
        patched_argv = parse_dry_run_argv(patched.stdout, patched.stderr)

        # Dry-run must not exec the real binary; compare the full production argv.
        self.assertEqual(Path(patched_argv[0]).resolve(), self.stub.resolve())
        self.assertEqual(last_wins(patched_argv, ("-c", "--ctx-size")), "16384")
        self.assertEqual(last_wins(patched_argv, ("-ub", "--ubatch-size")), "256")
        self.assertEqual(last_wins(patched_argv, ("-ctk", "--cache-type-k")), "q4_0")
        self.assertEqual(last_wins(patched_argv, ("-ctv", "--cache-type-v")), "q4_0")
        self.assertEqual(last_wins(patched_argv, ("-np", "--parallel")), "1")
        self.assertNotIn("--mmap=0", patched_argv)
        self.assertNotIn("--no-mmap", patched_argv)

        receipt = json.loads(self.est_out.read_text(encoding="utf-8"))
        self.assertEqual(receipt["ctx"], 16384)
        self.assertEqual(receipt["ub"], 256)
        self.assertEqual(receipt["ctk"], "q4_0")
        self.assertEqual(receipt["ctv"], "q4_0")
        self.assertEqual(receipt["np"], 1)
        self.assertEqual(receipt["final_cmd"], patched_argv)

    def test_02_recording_stub_captures_exec_argv_without_model_load(self):
        dry = self._run_patched([], dry_run=True)
        self.assertEqual(dry.returncode, 0, dry.stderr)
        dry_argv = parse_dry_run_argv(dry.stdout, dry.stderr)

        live = self._run_patched([], dry_run=False)
        self.assertEqual(live.returncode, 0, live.stderr + live.stdout)
        self.assertIn("RECORDING_STUB", live.stderr)
        stub = json.loads(self.argv_out.read_text(encoding="utf-8"))
        stub_argv = stub["argv"]
        self.assertEqual(stub_argv[1:], dry_argv[1:])
        self.assertTrue(str(stub_argv[0]).endswith("llama-server"))
        self.assertEqual(Path(stub_argv[0]).resolve(), self.stub.resolve())

        receipt = json.loads(self.est_out.read_text(encoding="utf-8"))
        self.assertEqual(int(last_wins(stub_argv, ("-c", "--ctx-size"))), receipt["ctx"])
        self.assertEqual(int(last_wins(stub_argv, ("-ub", "--ubatch-size"))), receipt["ub"])
        self.assertEqual(int(last_wins(stub_argv, ("-b", "--batch-size"))), receipt["batch"])
        self.assertEqual(last_wins(stub_argv, ("-ctk", "--cache-type-k")), receipt["ctk"])
        self.assertEqual(last_wins(stub_argv, ("-ctv", "--cache-type-v")), receipt["ctv"])
        self.assertEqual(int(last_wins(stub_argv, ("-np", "--parallel"))), receipt["np"])
        self.assertEqual(receipt["final_cmd"], stub_argv)


    def test_03_refuse_np_2(self):
        p = self._run_patched(["--", "-np", "2"], dry_run=True)
        self.assertNotEqual(p.returncode, 0, p.stderr)
        self.assertIn("-np 2", p.stderr)
        self.assertFalse(self.argv_out.exists())

    def test_04_refuse_mmap_eq_0(self):
        p = self._run_patched(["--", "--mmap=0"], dry_run=True)
        self.assertNotEqual(p.returncode, 0, p.stderr)
        self.assertRegex(p.stderr, r"mmap=0|mmap")
        self.assertFalse(self.argv_out.exists())

    def test_05_refuse_mmap_space_0(self):
        p = self._run_patched(["--", "--mmap", "0"], dry_run=True)
        self.assertNotEqual(p.returncode, 0, p.stderr)
        self.assertIn("mmap", p.stderr)
        self.assertFalse(self.argv_out.exists())

    def test_06_refuse_ctx_32768(self):
        p = self._run_patched(["--", "-c", "32768"], dry_run=True)
        self.assertNotEqual(p.returncode, 0, p.stderr)
        self.assertIn("ctx 16384->32768", p.stderr)
        self.assertFalse(self.argv_out.exists())

    def test_07_refuse_no_mmap(self):
        p = self._run_patched(["--", "--no-mmap"], dry_run=True)
        self.assertNotEqual(p.returncode, 0, p.stderr)
        self.assertIn("--no-mmap", p.stderr)
        self.assertFalse(self.argv_out.exists())

    def test_08_refuse_alias_and_kv_ubatch_overrides(self):
        cases = [
            (["--", "--ctx-size", "32768"], "ctx 16384->32768"),
            (["--", "-ub", "128"], "ubatch 256->128"),
            (["--", "--ubatch-size", "64"], "ubatch 256->64"),
            (["--", "-ctk", "f16", "-ctv", "f16"], "ctk q4_0->f16"),
            (["--", "--cache-type-k=q8_0"], "ctk q4_0->q8_0"),
            (["--", "--load-mode", "none"], "load-mode none"),
            (["--", "--load-mode=none"], "load-mode=none"),
        ]
        for extra, needle in cases:
            with self.subTest(extra=extra):
                p = self._run_patched(extra, dry_run=True)
                self.assertNotEqual(p.returncode, 0, p.stderr)
                self.assertIn(needle, p.stderr)

    def test_09_refuse_ambiguous_ctx_aliases(self):
        p = self._run_patched(["--", "-c", "16384", "--ctx-size", "8192"], dry_run=True)
        self.assertNotEqual(p.returncode, 0, p.stderr)
        self.assertIn("ambiguous", p.stderr)

    def test_10_same_value_alias_allowed(self):
        p = self._run_patched(["--", "--ctx-size", "16384"], dry_run=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        argv = parse_dry_run_argv(p.stdout, p.stderr)
        self.assertEqual(last_wins(argv, ("-c", "--ctx-size")), "16384")
        receipt = json.loads(self.est_out.read_text(encoding="utf-8"))
        self.assertEqual(receipt["ctx"], 16384)

    def test_11_isolated_test_reestimates_ctx_override(self):
        p = self._run_patched(["--", "-c", "32768"], dry_run=True, isolated=True)
        # Re-estimated 32K q4/q4 may still fail the ceiling; either way estimator must
        # have consumed ctx=32768 rather than the pre-passthrough 16384.
        self.assertTrue(self.est_out.exists(), p.stderr)
        receipt = json.loads(self.est_out.read_text(encoding="utf-8"))
        self.assertEqual(receipt["ctx"], 32768)
        self.assertTrue(receipt["isolated_test"])
        self.assertIn("32768", " ".join(receipt["final_cmd"]))
        if p.returncode == 0:
            argv = parse_dry_run_argv(p.stdout, p.stderr)
            self.assertEqual(last_wins(argv, ("-c", "--ctx-size")), "32768")
        else:
            self.assertRegex(p.stderr, r"32768|5450|headroom|ceiling|F16|Estimated")

    def test_12_benign_passthrough_allowed(self):
        p = self._run_patched(["--", "--metrics"], dry_run=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        argv = parse_dry_run_argv(p.stdout, p.stderr)
        self.assertIn("--metrics", argv)
        receipt = json.loads(self.est_out.read_text(encoding="utf-8"))
        self.assertEqual(receipt["np"], 1)
        self.assertEqual(receipt["ctx"], 16384)

    def test_13_stub_not_invoked_on_refusal(self):
        p = self._run_patched(["--", "-np", "2"], dry_run=False)
        self.assertNotEqual(p.returncode, 0, p.stderr)
        self.assertFalse(self.argv_out.exists())
        self.assertNotIn("RECORDING_STUB", p.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
