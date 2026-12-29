#!/usr/bin/env python3
"""CPU-only offline mock unit tests for Neutrino-2 iMac readiness, recovery, and N2-242 guards.

Covers:
  - Rebased tools/imac_guard.py (empty [], malformed JSON, occupied/unknown slots,
    strict /health & /v1/models, shlex ps scanner, competing GPU llama-server,
    and Homebrew Cellar MoltenVK env scrub)
  - Rebased scripts/start-neutrino2-imac (N2-240 idempotency, refusal of --takeover
    and --force, preflight-to-launch concurrency lock & post-mount re-scan,
    fail-closed lsof, startup timeout & fast-fail, --restore failure paths with exit 75,
    and zero retired-Gemma resurrection)
  - Rebased scripts/check-neutrino2-imac (strict /slots & --require-idle, PID correlation,
    no double-FAIL on stopped LaunchAgent, retired services disabled & unloaded)
  - Rebased run-neutrino2-imac.sh (N2-242 closing post-preflight EXTRA_ARGS bypass)
"""
import importlib.util
import json
import os
import plistlib
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent

TOOLS_DIR = REPO / "tools"
SCRIPTS_DIR = REPO / "scripts"
REBASED_GUARD_PY = TOOLS_DIR / "imac_guard.py"
START_SH = SCRIPTS_DIR / "start-neutrino2-imac"
CHECK_PY = SCRIPTS_DIR / "check-neutrino2-imac"
RUN_SH = REPO / "run-neutrino2-imac.sh"


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rebased_guard = _load_module("rebased_imac_guard", REBASED_GUARD_PY)


def write_exec(path, body):
    p = Path(path)
    p.write_text(body, encoding="utf-8")
    p.chmod(0o755)
    return str(p)


def make_ioreg_plist_bytes(in_use_mib=1800.0, free_mib=6000.0, orphan_reuse_mib=300.0, temp_c=55, recovery=0):
    mib = 1024 * 1024
    data = [
        {
            "IOClass": "AMDRadeonX6000_AMDNavi14GraphicsAccelerator",
            "PerformanceStatistics": {
                "inUseVidMemoryBytes": int(in_use_mib * mib),
                "vramFreeBytes": int(free_mib * mib),
                "orphanedReusableVidMemoryBytes": int(orphan_reuse_mib * mib),
                "orphanedNonReusableVidMemoryBytes": 0,
                "vramEvictionWaitTime": 0,
                "texturePageOutBytes": 0,
                "ioSurfacePageOutBytes": 0,
                "surfaceBufferPageOutBytes": 0,
                "recoveryCount": recovery,
                "Temperature(C)": temp_c,
            },
        }
    ]
    return plistlib.dumps(data)


class TestRebasedImacGuard(unittest.TestCase):
    """Tests for hardened, permanent-default tools/imac_guard.py."""

    def test_01_slots_rejects_empty_malformed_occupied_and_count_mismatch(self):
        malformed_cases = [
            ("empty_str", ""),
            ("whitespace", "   \n"),
            ("non_json", "<html>200 OK</html>"),
            ("empty_list", "[]"),
            ("null_body", "null"),
            ("object_body", "{}"),
            ("empty_slot", "[{}]"),
            ("scalar_slot", "[123]"),
            ("missing_id", '[{"is_processing":false}]'),
            ("bool_id", '[{"id":true,"is_processing":false}]'),
            ("unknown_id", '[{"id":1,"is_processing":false}]'),
            ("neg_id", '[{"id":-1,"is_processing":false}]'),
            ("dup_id", '[{"id":0,"is_processing":false},{"id":0,"is_processing":false}]'),
            ("missing_is_processing", '[{"id":0}]'),
            ("null_is_processing", '[{"id":0,"is_processing":null}]'),
            ("int_is_processing", '[{"id":0,"is_processing":0}]'),
            ("str_is_processing", '[{"id":0,"is_processing":"false"}]'),
            ("dup_key", '[{"id":0,"is_processing":true,"is_processing":false}]'),
            ("nan", '[{"id":0,"is_processing":false,"x":NaN}]'),
            ("inf_float", '[{"id":0,"is_processing":false,"x":1e999}]'),
            ("utf8_bom", '\ufeff[{"id":0,"is_processing":false}]'),
            ("bool_state", '[{"id":0,"is_processing":false,"state":false}]'),
            ("float_state", '[{"id":0,"is_processing":false,"state":0.0}]'),
            ("contradict_state", '[{"id":0,"is_processing":false,"state":"processing"}]'),
            ("contradict_extra_flag", '[{"id":0,"is_processing":false,"busy":true}]'),
            ("bad_n_ctx", '[{"id":0,"is_processing":false,"n_ctx":0}]'),
            ("bad_speculative", '[{"id":0,"is_processing":false,"speculative":"true"}]'),
            ("mixed_idle_malformed", '[{"id":0,"is_processing":false},{}]'),
        ]
        for label, raw in malformed_cases:
            with self.subTest(case=label):
                ok_idle, state, _, _ = rebased_guard.validate_slots(raw, require_idle=True, expected_count=1)
                self.assertFalse(ok_idle)
                self.assertEqual(state, "malformed")
                # Even --allow-occupied MUST reject malformed payloads!
                ok_occ, state_occ, _, _ = rebased_guard.validate_slots(raw, require_idle=False, expected_count=1)
                self.assertFalse(ok_occ)
                self.assertEqual(state_occ, "malformed")

        # Occupied slot: rejected when require_idle=True, accepted as state='occupied' when require_idle=False
        occ_raw = '[{"id":0,"n_ctx":16384,"speculative":true,"is_processing":true}]'
        ok_req, st_req, _, sm_req = rebased_guard.validate_slots(occ_raw, require_idle=True, expected_count=1)
        self.assertFalse(ok_req)
        self.assertEqual(st_req, "occupied")
        self.assertEqual(sm_req["busy_ids"], [0])

        ok_allow, st_allow, _, _ = rebased_guard.validate_slots(occ_raw, require_idle=False, expected_count=1)
        self.assertTrue(ok_allow)
        self.assertEqual(st_allow, "occupied")

        # Mixed idle+busy rejected for idle and count mismatch when expected_count=1
        mixed = '[{"id":0,"is_processing":false},{"id":1,"is_processing":true}]'
        ok_m, st_m, _, _ = rebased_guard.validate_slots(mixed, require_idle=True)
        self.assertFalse(ok_m)
        self.assertEqual(st_m, "occupied")
        ok_c, st_c, _, _ = rebased_guard.validate_slots(
            '[{"id":0,"is_processing":false},{"id":1,"is_processing":false}]',
            require_idle=True,
            expected_count=1,
        )
        self.assertFalse(ok_c)
        self.assertEqual(st_c, "count_mismatch")

        # Invalid UTF-8 bytes exit 2 via CLI
        p_utf8 = subprocess.run(
            [sys.executable, str(REBASED_GUARD_PY), "check-slots"],
            input=b"\xff\xfe[]",
            capture_output=True,
        )
        self.assertEqual(p_utf8.returncode, 2)

    def test_02_health_and_models_strict_json(self):
        self.assertTrue(rebased_guard.check_health_ok('{"status":"ok"}')[0])
        for bad in ("", "OK", '[]', '{"status":"loading"}', '{"status":"ok","status":"err"}', '{"status":"ok","n":NaN}'):
            self.assertFalse(rebased_guard.check_health_ok(bad)[0], msg=bad)

        good_models = '{"object":"list","data":[{"id":"neutrino-2","object":"model"}]}'
        ok, _, ids = rebased_guard.check_models_has_alias(good_models, "neutrino-2")
        self.assertTrue(ok)
        self.assertEqual(ids, ["neutrino-2"])
        for bad_m in (
            "",
            "[]",
            "{}",
            '{"data":[]}',
            '{"data":[{"id":"gemma-4"}]}',
            '{"data":[{"id":"neutrino-2"}],"data":[]}',
            '\ufeff{"data":[{"id":"neutrino-2"}]}',
            '{"data":[{"id":123}]}',
        ):
            self.assertFalse(rebased_guard.check_models_has_alias(bad_m, "neutrino-2")[0], msg=bad_m)

    def test_03_ps_scan_remote_ssh_kettle_and_competing_gpu_llama(self):
        ps_safe = (
            "100 /usr/sbin/syslogd /usr/sbin/syslogd\n"
            "200 /usr/bin/ssh ssh worker-a 'usualkettle --status && llama-server --port 18082 -ngl 0'\n"
            "201 /usr/bin/rsync rsync -avz worker-b:/tmp/llama-server --port 18081 /tmp/\n"
            "202 /usr/bin/vim vim /tmp/notes_llama-server_--port_18084.md\n"
            "300 /opt/bin/llama-server /opt/bin/llama-server -m n2.gguf -ngl 99 --port 8104 --alias neutrino-2\n"
        )
        res = rebased_guard.inspect_ps_text(ps_safe, allowed_llama_port="8104")
        self.assertEqual(res["kettle_hits"], [])
        self.assertEqual(res["competing_llama_hits"], [])
        self.assertEqual(len(res["port_8104_hits"]), 1)

        # Competing GPU llama-server: -p short flag, --port=, and NO port flag (default 8080)
        for label, line, exp_port in [
            ("build_path_spaces", "406 llama-server /tmp/Christmas Sprint/build/bin/llama-server --port 8111\n", "8111"),
            ("short_p", "401 /opt/bin/llama-server /opt/bin/llama-server -m other.gguf -ngl 99 -p 18084\n", "18084"),
            ("long_eq", "402 /opt/bin/llama-server /opt/bin/llama-server -m other.gguf -ngl 99 --port=8099\n", "8099"),
            ("default_port", "403 /opt/bin/llama-server /opt/bin/llama-server -m other.gguf -ngl 99\n", "8080"),
            ("with_grep_in_model", "404 /opt/bin/llama-server /opt/bin/llama-server -m grep_ssh_model.gguf --port 18085\n", "18085"),
        ]:
            with self.subTest(case=label):
                r = rebased_guard.inspect_ps_text(line, allowed_llama_port="8104")
                self.assertEqual(len(r["competing_llama_hits"]), 1)
                self.assertEqual(r["competing_llama_hits"][0]["port"], exp_port)

        # Local UsualKettle & CPU llama-server (-ngl 0, --n-gpu-layers=00)
        for label, line in [
            ("kettle_wrapped", "501 /usr/bin/env env FOO=1 nice -n 5 /usr/local/bin/kettle-coopd --mode auto\n"),
            ("cpu_llama_0", "502 /opt/bin/llama-server /opt/bin/llama-server -m foo.gguf -ngl 0\n"),
            ("cpu_llama_00", "503 /opt/bin/llama-server /opt/bin/llama-server -m foo.gguf --n-gpu-layers=00\n"),
        ]:
            with self.subTest(case=label):
                r = rebased_guard.inspect_ps_text(line, allowed_llama_port="8104")
                self.assertEqual(len(r["kettle_hits"]), 1)

    def test_04_scrub_moltenvk_preserves_homebrew_cellar_case_and_drops_sdk(self):
        tmp = tempfile.mkdtemp(prefix="n2_mvk_scrub_")
        try:
            cellar_lib = Path(tmp) / "usr" / "local" / "Cellar" / "molten-vk" / "1.4.2" / "lib"
            sdk_lib = Path(tmp) / "opt" / "VulkanSDK" / "1.4.357.0" / "macOS" / "lib"
            foreign_lib = Path(tmp) / "opt" / "foreign-vk" / "lib"
            for d in (cellar_lib, sdk_lib, foreign_lib):
                d.mkdir(parents=True)
                (d / "libMoltenVK.dylib").write_bytes(b"fake")

            env = {
                "VULKAN_SDK": str(sdk_lib.parent.parent),
                "VK_ICD_FILENAMES": "/bad/icd.json",
                "VK_DRIVER_FILES": "/bad/drv.json",
                "VK_LAYER_PATH": "/bad/layers",
                "DYLD_LIBRARY_PATH": f"{sdk_lib}:{cellar_lib}:{foreign_lib}",
                "DYLD_FALLBACK_LIBRARY_PATH": f"{foreign_lib}:{cellar_lib}",
            }
            res = rebased_guard.scrub_moltenvk_env("/opt/route-a/bin", env)
            self.assertIn(str(cellar_lib), res["dyld_library_path"])
            self.assertIn(str(cellar_lib), res["dyld_fallback_library_path"])
            self.assertNotIn(str(sdk_lib), res["dyld_library_path"])
            self.assertNotIn(str(foreign_lib), res["dyld_library_path"])
            self.assertNotIn(str(foreign_lib), res["dyld_fallback_library_path"])
            self.assertIn(str(sdk_lib), res["removed_dyld_entries"])
            self.assertIn(str(foreign_lib), res["removed_dyld_entries"])
            self.assertEqual(set(res["dropped_present_vars"]), set(rebased_guard.HIJACK_ENV_VARS))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestStartNeutrino2ImacGuards(unittest.TestCase):
    """End-to-end offline mock tests for rebased scripts/start-neutrino2-imac."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="n2_start_guard_")
        self.state = Path(self.tmp) / "state"
        self.state.mkdir()
        self.model_dir = Path(self.tmp) / "models"
        self.model_dir.mkdir()
        (self.model_dir / "neutrino-2-packed.gguf").write_bytes(b"packed")
        (self.model_dir / "neutrino-2-draft.gguf").write_bytes(b"draft")
        self.plist = Path(self.tmp) / "ai.local.neutrino2-imac.plist"
        self.plist.write_text("<plist/>", encoding="utf-8")
        self.lock_dir = Path(self.tmp) / "start.lock"

        self.ps_file = self.state / "ps.txt"
        self.health_up = self.state / "health_up"
        self.health_body = self.state / "health_body"
        self.models_body = self.state / "models_body"
        self.slots_body = self.state / "slots_body"
        self.lsof_out = self.state / "lsof_out"
        self.lsof_err = self.state / "lsof_err"
        self.lsof_rc = self.state / "lsof_rc"
        self.lc_log = self.state / "launchctl.log"
        self.lc_loaded = self.state / "lc_loaded"
        self.lc_list = self.state / "lc_list"
        self.launcher_log = self.state / "launcher.log"
        self.launcher_vram_rc = self.state / "launcher_vram_rc"

        self.ps_file.write_text(
            "100 /usr/sbin/syslogd /usr/sbin/syslogd\n"
            "200 /usr/bin/ssh ssh worker-a 'usualkettle --status && llama-server --port 18082 -ngl 0'\n",
            encoding="utf-8",
        )
        self.health_body.write_text('{"status":"ok"}', encoding="utf-8")
        self.models_body.write_text('{"data":[{"id":"neutrino-2"}]}', encoding="utf-8")
        self.slots_body.write_text('[{"id":0,"n_ctx":16384,"speculative":true,"is_processing":false}]', encoding="utf-8")
        self.lsof_out.write_text("", encoding="utf-8")
        self.lsof_err.write_text("", encoding="utf-8")
        self.lsof_rc.write_text("1", encoding="utf-8")
        self.lc_list.write_text("PID\tStatus\tLabel\n", encoding="utf-8")
        self.launcher_vram_rc.write_text("0", encoding="utf-8")

        self.fake_ps = write_exec(
            Path(self.tmp) / "fake_ps",
            f"#!/usr/bin/env bash\n"
            f"if [ -f '{self.state}/ps_fail' ]; then echo 'ps denied' >&2; exit 1; fi\n"
            f"if [ -f '{self.state}/ps_empty' ]; then exit 0; fi\n"
            f"cat '{self.ps_file}'\n",
        )
        self.fake_curl = write_exec(
            Path(self.tmp) / "fake_curl",
            f"#!/usr/bin/env bash\n"
            f"url=\"${{@: -1}}\"\n"
            f"if [ ! -f '{self.health_up}' ]; then exit 7; fi\n"
            f"if [[ \"$url\" == */health ]]; then cat '{self.health_body}'; exit 0; fi\n"
            f"if [[ \"$url\" == */v1/models ]]; then cat '{self.models_body}'; exit 0; fi\n"
            f"if [[ \"$url\" == */slots ]]; then cat '{self.slots_body}'; exit 0; fi\n"
            f"exit 22\n",
        )
        self.fake_lsof = write_exec(
            Path(self.tmp) / "fake_lsof",
            f"#!/usr/bin/env bash\n"
            f"cat '{self.lsof_out}'\n"
            f"if [ -s '{self.lsof_err}' ]; then cat '{self.lsof_err}' >&2; fi\n"
            f"exit $(cat '{self.lsof_rc}')\n",
        )
        self.fake_launchctl = write_exec(
            Path(self.tmp) / "fake_launchctl",
            f"#!/usr/bin/env bash\n"
            f"echo \"$*\" >> '{self.lc_log}'\n"
            f"case \"$1\" in\n"
            f"  enable) exit 0 ;;\n"
            f"  list) cat '{self.lc_list}'; exit 0 ;;\n"
            f"  print)\n"
            f"    if [ -f '{self.lc_loaded}' ]; then echo 'state = running'; exit 0; fi\n"
            f"    exit 113 ;;\n"
            f"  kickstart)\n"
            f"    if [ -f '{self.state}/kickstart_fail' ]; then exit 3; fi\n"
            f"    if [ ! -f '{self.state}/no_become_ready' ]; then touch '{self.health_up}'; fi\n"
            f"    exit 0 ;;\n"
            f"  bootstrap)\n"
            f"    if [ -f '{self.state}/bootstrap_fail' ]; then exit 5; fi\n"
            f"    touch '{self.lc_loaded}'\n"
            f"    if [ -f '{self.state}/crash_on_boot' ]; then\n"
            f"      printf 'PID\\tStatus\\tLabel\\n-\\t1\\tai.local.neutrino2-imac\\n' > '{self.lc_list}'\n"
            f"    elif [ ! -f '{self.state}/no_become_ready' ]; then\n"
            f"      touch '{self.health_up}'\n"
            f"      printf 'PID\\tStatus\\tLabel\\n9999\\t0\\tai.local.neutrino2-imac\\n' > '{self.lc_list}'\n"
            f"    fi\n"
            f"    exit 0 ;;\n"
            f"esac\n"
            f"exit 0\n",
        )
        self.fake_launcher = write_exec(
            Path(self.tmp) / "fake_launcher",
            f"#!/usr/bin/env bash\n"
            f"echo \"ARGS=$*\" >> '{self.launcher_log}'\n"
            f"if [ \"$1\" = 'check-vram' ]; then exit $(cat '{self.launcher_vram_rc}'); fi\n"
            f"exit 0\n",
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _env(self, extra=None):
        e = {
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": self.tmp,
            "TMPDIR": self.tmp,
            "PYTHON_BIN": sys.executable,
            "FERMION_MODEL_DIR": str(self.model_dir),
            "NEUTRINO2_ROUTE_A_BIN": "/opt/fake-route-a/bin",
            "NEUTRINO2_GUARD_PY": str(REBASED_GUARD_PY),
            "NEUTRINO2_LAUNCHER": self.fake_launcher,
            "NEUTRINO2_PLIST": str(self.plist),
            "NEUTRINO2_PS_CMD": self.fake_ps,
            "NEUTRINO2_CURL_CMD": self.fake_curl,
            "NEUTRINO2_LAUNCHCTL_CMD": self.fake_launchctl,
            "NEUTRINO2_LSOF_CMD": self.fake_lsof,
            "NEUTRINO2_LOCK_DIR": str(self.lock_dir),
            "NEUTRINO2_READY_TIMEOUT": "3",
            "NEUTRINO2_MOUNT_WAIT_ITERS": "3",
            "NEUTRINO2_MOUNT_WAIT_SLEEP": "0.1",
            "NEUTRINO2_POLL_SLEEP": "0.05",
        }
        if extra:
            e.update(extra)
        return e

    def _lc_calls(self):
        if not self.lc_log.exists():
            return []
        return [ln for ln in self.lc_log.read_text(encoding="utf-8").splitlines() if ln.strip()]

    def _assert_zero_gemma_launchctl(self):
        for call in self._lc_calls():
            self.assertNotIn("llama-server", call, msg=f"retired Gemma touched: {call}")
            self.assertNotIn("gemma", call.lower(), msg=f"retired Gemma touched: {call}")

    def _set_port_occupied(self, pid=7777):
        self.lsof_out.write_text(
            f"COMMAND PID USER FD TYPE DEVICE SIZE/OFF NODE NAME\n"
            f"llama-ser {pid} test 5u IPv4 0x1 0t0 TCP 127.0.0.1:8104 (LISTEN)\n",
            encoding="utf-8",
        )
        self.lsof_rc.write_text("0", encoding="utf-8")

    def test_05_idempotent_live_no_restart_n2_240(self):
        self.health_up.write_text("1", encoding="utf-8")
        self._set_port_occupied()
        p = subprocess.run(["/usr/bin/env", "bash", str(START_SH)], env=self._env(), capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, msg=p.stderr)
        self.assertIn("already running", p.stdout)
        self.assertEqual(self._lc_calls(), [])
        self.assertFalse(self.launcher_log.exists())

        # Validly occupied slot is STILL recognized as running (idempotent!) without --require-idle
        self.slots_body.write_text('[{"id":0,"n_ctx":16384,"speculative":true,"is_processing":true}]', encoding="utf-8")
        p_occ = subprocess.run(["/usr/bin/env", "bash", str(START_SH)], env=self._env(), capture_output=True, text=True)
        self.assertEqual(p_occ.returncode, 0, msg=p_occ.stderr)
        self.assertEqual(self._lc_calls(), [])

        # With --require-idle, occupied slot is NOT treated as idle and refuses to restart
        p_req = subprocess.run(
            ["/usr/bin/env", "bash", str(START_SH), "--require-idle"],
            env=self._env(),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p_req.returncode, 0)
        self.assertIn("slots_occupied", p_req.stderr)
        self.assertEqual(self._lc_calls(), [])
        self._assert_zero_gemma_launchctl()

    def test_06_live_check_rejects_empty_malformed_wrong_model_and_wrong_slot_count(self):
        self.health_up.write_text("1", encoding="utf-8")
        self._set_port_occupied()
        cases = [
            ("empty_slots", '{"status":"ok"}', '{"data":[{"id":"neutrino-2"}]}', "[]", "slots_invalid"),
            ("malformed_slot", '{"status":"ok"}', '{"data":[{"id":"neutrino-2"}]}', "[{}]", "slots_invalid"),
            ("null_proc", '{"status":"ok"}', '{"data":[{"id":"neutrino-2"}]}', '[{"id":0,"is_processing":null}]', "slots_invalid"),
            ("multi_slot_np2", '{"status":"ok"}', '{"data":[{"id":"neutrino-2"}]}', '[{"id":0,"is_processing":false},{"id":1,"is_processing":false}]', "slots_invalid"),
            ("wrong_model", '{"status":"ok"}', '{"data":[{"id":"gemma-4"}]}', '[{"id":0,"is_processing":false}]', "wrong_model"),
            ("non_json_health", "OK", '{"data":[{"id":"neutrino-2"}]}', '[{"id":0,"is_processing":false}]', "health_invalid"),
        ]
        for label, h, m, s, exp_reason in cases:
            with self.subTest(case=label):
                self.health_body.write_text(h, encoding="utf-8")
                self.models_body.write_text(m, encoding="utf-8")
                self.slots_body.write_text(s, encoding="utf-8")
                p = subprocess.run(["/usr/bin/env", "bash", str(START_SH)], env=self._env(), capture_output=True, text=True)
                self.assertNotEqual(p.returncode, 0, msg=f"case={label} unexpectedly passed")
                self.assertIn(exp_reason, p.stderr, msg=f"case={label} stderr={p.stderr}")
                self.assertEqual(self._lc_calls(), [], msg=f"case={label} touched launchctl")
        self._assert_zero_gemma_launchctl()

    def test_07_refuses_takeover_force_and_non_loopback_host(self):
        for bad_args in (
            ["--takeover"],
            ["--isolated-test"],
            ["--port=9090"],
            ["--", "-p", "9090"],
            ["--", "--alias=other"],
            ["--force"],
            ["--force-unsafe"],
            ["--host", "0.0.0.0"],
            ["--host=0.0.0.0"],
            ["--", "--host", "0.0.0.0"],
            ["--", "--host=0.0.0.0"],
            ["--", "--force"],
        ):
            with self.subTest(args=bad_args):
                p = subprocess.run(
                    ["/usr/bin/env", "bash", str(START_SH)] + bad_args,
                    env=self._env(),
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(p.returncode, 0)
                self.assertEqual(self._lc_calls(), [])
                self.assertFalse(self.launcher_log.exists())

    def test_08_competing_gpu_llama_and_kettle_blocked_remote_ssh_allowed(self):
        # Competing GPU llama-server via -p short flag and via default port (no --port)
        for label, ps_line in [
            ("short_p", "301 /opt/bin/llama-server /opt/bin/llama-server -m other.gguf -ngl 99 -p 18084\n"),
            ("default_port", "302 /opt/bin/llama-server /opt/bin/llama-server -m other.gguf -ngl 99\n"),
            ("local_kettle", "303 /usr/local/bin/usualkettle /usr/local/bin/usualkettle --port 18082\n"),
        ]:
            with self.subTest(case=label):
                self.ps_file.write_text(ps_line, encoding="utf-8")
                p = subprocess.run(["/usr/bin/env", "bash", str(START_SH)], env=self._env(), capture_output=True, text=True)
                self.assertNotEqual(p.returncode, 0)
                self.assertEqual(self._lc_calls(), [])

        # ps failure -> fail-closed
        (self.state / "ps_fail").write_text("1", encoding="utf-8")
        p_fail = subprocess.run(["/usr/bin/env", "bash", str(START_SH)], env=self._env(), capture_output=True, text=True)
        self.assertNotEqual(p_fail.returncode, 0)
        self.assertIn("fail-closed", p_fail.stderr.lower())
        (self.state / "ps_fail").unlink()

    def test_09_preflight_to_launch_race_lock_contention_post_mount_rescan_and_lsof_fail_closed(self):
        # A. Live PID holding lock blocks concurrent start with zero launchctl calls
        self.lock_dir.mkdir()
        (self.lock_dir / "pid").write_text(str(os.getpid()), encoding="utf-8")
        p_lock = subprocess.run(["/usr/bin/env", "bash", str(START_SH)], env=self._env(), capture_output=True, text=True)
        self.assertNotEqual(p_lock.returncode, 0)
        self.assertIn("startup lock", p_lock.stderr)
        self.assertEqual(self._lc_calls(), [])
        shutil.rmtree(self.lock_dir)

        # B. Stale lock from dead PID is recovered cleanly
        self.lock_dir.mkdir()
        (self.lock_dir / "pid").write_text("9999999", encoding="utf-8")
        p_stale = subprocess.run(["/usr/bin/env", "bash", str(START_SH)], env=self._env(), capture_output=True, text=True)
        self.assertEqual(p_stale.returncode, 0, msg=p_stale.stderr)
        self.assertFalse(self.lock_dir.exists())

        # C. --foreground re-scans AFTER volume mount wait (closes stale-scan TOCTOU)
        self.launcher_log.unlink(missing_ok=True)
        (self.model_dir / "neutrino-2-packed.gguf").unlink()
        env_fg = self._env({"NEUTRINO2_MOUNT_WAIT_ITERS": "8", "NEUTRINO2_MOUNT_WAIT_SLEEP": "0.1"})
        proc = subprocess.Popen(
            ["/usr/bin/env", "bash", str(START_SH), "--foreground"],
            env=env_fg,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        time.sleep(0.25)
        # During the mount wait, local UsualKettle appears AND volume finishes mounting
        self.ps_file.write_text("601 /usr/local/bin/usualkettle /usr/local/bin/usualkettle --port 18082\n", encoding="utf-8")
        (self.model_dir / "neutrino-2-packed.gguf").write_bytes(b"packed")
        _, err_fg = proc.communicate(timeout=10)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("usualkettle", err_fg.lower())
        self.assertFalse(self.launcher_log.exists())

        # D. Broken lsof fails closed instead of treating port as free
        self.ps_file.write_text("100 /usr/sbin/syslogd /usr/sbin/syslogd\n", encoding="utf-8")
        self.health_up.unlink(missing_ok=True)
        self.lsof_err.write_text("lsof: permission denied\n", encoding="utf-8")
        self.lsof_rc.write_text("2", encoding="utf-8")
        p_lsof = subprocess.run(["/usr/bin/env", "bash", str(START_SH)], env=self._env(), capture_output=True, text=True)
        self.assertNotEqual(p_lsof.returncode, 0)
        self.assertIn("fail-closed", p_lsof.stderr.lower())
        self._assert_zero_gemma_launchctl()

    def test_10_startup_timeout_fast_fail_and_missing_artifacts(self):
        # A. Timeout waiting for readiness
        (self.state / "no_become_ready").write_text("1", encoding="utf-8")
        p_to = subprocess.run(["/usr/bin/env", "bash", str(START_SH)], env=self._env(), capture_output=True, text=True)
        self.assertNotEqual(p_to.returncode, 0)
        self.assertIn("timed out", p_to.stderr)
        self.assertIn("health_unreachable", p_to.stderr)
        (self.state / "no_become_ready").unlink()
        self.lc_loaded.unlink(missing_ok=True)

        # B. Fast-fail when LaunchAgent crashes immediately (exit=1 in launchctl list)
        (self.state / "crash_on_boot").write_text("1", encoding="utf-8")
        p_cr = subprocess.run(
            ["/usr/bin/env", "bash", str(START_SH)],
            env=self._env({"NEUTRINO2_READY_TIMEOUT": "30"}),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p_cr.returncode, 0)
        self.assertIn("startup_failed(exit=1)", p_cr.stderr)
        (self.state / "crash_on_boot").unlink()

        # C. --foreground fails cleanly if GGUF artifacts never appear
        (self.model_dir / "neutrino-2-draft.gguf").unlink()
        p_miss = subprocess.run(
            ["/usr/bin/env", "bash", str(START_SH), "--foreground"],
            env=self._env(),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p_miss.returncode, 0)
        self.assertIn("artifacts not ready", p_miss.stderr)
        (self.model_dir / "neutrino-2-draft.gguf").write_bytes(b"draft")

        # D. Direct launch with custom args refuses collision when LaunchAgent is loaded
        self.lc_loaded.write_text("1", encoding="utf-8")
        self.health_up.unlink(missing_ok=True)
        p_col = subprocess.run(
            ["/usr/bin/env", "bash", str(START_SH), "--threads", "4"],
            env=self._env(),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p_col.returncode, 0)
        self.assertIn("dual-spawn race", p_col.stderr)
        self._assert_zero_gemma_launchctl()

    def test_11_restore_failure_paths_and_verified_recovery_zero_gemma(self):
        # A. Missing plist -> exit 75
        self.plist.unlink()
        p_mp = subprocess.run(["/usr/bin/env", "bash", str(START_SH), "--restore"], env=self._env(), capture_output=True, text=True)
        self.assertEqual(p_mp.returncode, 75, msg=p_mp.stderr)
        self.assertIn("restore_attempted=1 restore_verified=0 restore_status=missing_plist", p_mp.stderr)
        self.plist.write_text("<plist/>", encoding="utf-8")

        # B. VRAM preflight failure -> exit 75, zero launchctl calls
        self.lc_log.unlink(missing_ok=True)
        self.launcher_vram_rc.write_text("1", encoding="utf-8")
        p_vr = subprocess.run(["/usr/bin/env", "bash", str(START_SH), "--restore"], env=self._env(), capture_output=True, text=True)
        self.assertEqual(p_vr.returncode, 75, msg=p_vr.stderr)
        self.assertIn("restore_status=vram_preflight_failed", p_vr.stderr)
        self.assertEqual(self._lc_calls(), [])
        self.launcher_vram_rc.write_text("0", encoding="utf-8")

        # C. launchctl bootstrap failure -> exit 75
        (self.state / "bootstrap_fail").write_text("1", encoding="utf-8")
        p_bs = subprocess.run(["/usr/bin/env", "bash", str(START_SH), "--restore"], env=self._env(), capture_output=True, text=True)
        self.assertEqual(p_bs.returncode, 75, msg=p_bs.stderr)
        self.assertIn("restore_status=bootstrap_failed(rc=5)", p_bs.stderr)
        (self.state / "bootstrap_fail").unlink()

        # D. launchctl kickstart failure (when already loaded) -> exit 75
        self.lc_loaded.write_text("1", encoding="utf-8")
        (self.state / "kickstart_fail").write_text("1", encoding="utf-8")
        p_ks = subprocess.run(["/usr/bin/env", "bash", str(START_SH), "--restore"], env=self._env(), capture_output=True, text=True)
        self.assertEqual(p_ks.returncode, 75, msg=p_ks.stderr)
        self.assertIn("restore_status=kickstart_failed(rc=3)", p_ks.stderr)
        (self.state / "kickstart_fail").unlink()
        self.lc_loaded.unlink()

        # E. bootstrap returns 0, readiness times out -> exit 75
        (self.state / "no_become_ready").write_text("1", encoding="utf-8")
        p_to = subprocess.run(["/usr/bin/env", "bash", str(START_SH), "--restore"], env=self._env(), capture_output=True, text=True)
        self.assertEqual(p_to.returncode, 75, msg=p_to.stderr)
        self.assertIn("restore_status=readiness_timeout(health_unreachable)", p_to.stderr)
        (self.state / "no_become_ready").unlink()
        self.lc_loaded.unlink(missing_ok=True)

        # F. bootstrap returns 0, wrong model advertised -> exit 75
        self.models_body.write_text('{"data":[{"id":"gemma-4"}]}', encoding="utf-8")
        p_wm = subprocess.run(["/usr/bin/env", "bash", str(START_SH), "--restore"], env=self._env(), capture_output=True, text=True)
        self.assertEqual(p_wm.returncode, 75, msg=p_wm.stderr)
        self.assertIn("restore_status=readiness_timeout(wrong_model)", p_wm.stderr)
        self.models_body.write_text('{"data":[{"id":"neutrino-2"}]}', encoding="utf-8")
        self.health_up.unlink(missing_ok=True)
        self.lc_loaded.unlink(missing_ok=True)

        # G. bootstrap returns 0, empty [] or malformed [{}] /slots -> exit 75
        for bad_slots in ("[]", "[{}]"):
            self.slots_body.write_text(bad_slots, encoding="utf-8")
            p_sl = subprocess.run(["/usr/bin/env", "bash", str(START_SH), "--restore"], env=self._env(), capture_output=True, text=True)
            self.assertEqual(p_sl.returncode, 75, msg=p_sl.stderr)
            self.assertIn("restore_status=readiness_timeout(slots_invalid)", p_sl.stderr)
            self.health_up.unlink(missing_ok=True)
            self.lc_loaded.unlink(missing_ok=True)

        # H. --restore --require-idle with occupied slot -> exit 75
        self.slots_body.write_text('[{"id":0,"n_ctx":16384,"speculative":true,"is_processing":true}]', encoding="utf-8")
        p_oc = subprocess.run(
            ["/usr/bin/env", "bash", str(START_SH), "--restore", "--require-idle"],
            env=self._env(),
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_oc.returncode, 75, msg=p_oc.stderr)
        self.assertIn("restore_status=readiness_timeout(slots_occupied)", p_oc.stderr)
        self.health_up.unlink(missing_ok=True)
        self.lc_loaded.unlink(missing_ok=True)

        # I. Verified happy-path recovery -> exit 0
        self.slots_body.write_text('[{"id":0,"n_ctx":16384,"speculative":true,"is_processing":false}]', encoding="utf-8")
        p_ok = subprocess.run(
            ["/usr/bin/env", "bash", str(START_SH), "--restore", "--require-idle"],
            env=self._env(),
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_ok.returncode, 0, msg=p_ok.stderr)
        self.assertIn("restore_attempted=1 restore_verified=1 restore_status=verified", p_ok.stderr)
        self._assert_zero_gemma_launchctl()


    def test_package_via_symlink_prefers_current_build(self):
        checkout = self.state / "Christmas Sprint"
        helper = self.state / "start"
        for src in (START_SH, RUN_SH, REBASED_GUARD_PY):
            dst = checkout / src.relative_to(REPO)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
        helper.symlink_to(checkout / START_SH.relative_to(REPO))
        for target in ("build/llama.cpp-vulkan/bin", "worktrees/route-a-vulkan/build/bin"):
            folder = checkout / target
            folder.mkdir(parents=True)
            write_exec(folder / "llama-server", "#!/bin/sh\nexit 80\n")
        fixture = self.state / "ioreg.plist"
        fixture.write_bytes(make_ioreg_plist_bytes())
        fake_ioreg = write_exec(self.state / "fake_ioreg", f"#!/bin/bash\ncat {shlex.quote(str(fixture))}\n")
        env = self._env({"NEUTRINO2_IOREG_CMD": fake_ioreg})
        for key in ("NEUTRINO2_LAUNCHER", "NEUTRINO2_GUARD_PY", "NEUTRINO2_ROUTE_A_BIN"):
            del env[key]
        result = subprocess.run([str(helper), "--dry-run"], cwd=self.state, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        command = shlex.split(result.stdout.strip().splitlines()[-1])
        self.assertEqual(Path(command[0]).resolve(), (checkout / "build/llama.cpp-vulkan/bin/llama-server").resolve())
        self.assertEqual(self._lc_calls(), [])

    def test_18_packaged_dry_run_defaults(self):
        fixture = self.state / "ioreg.plist"
        fixture.write_bytes(make_ioreg_plist_bytes())
        fake_ioreg = write_exec(self.state / "fake_ioreg", f"#!/bin/bash\ncat {shlex.quote(str(fixture))}\n")
        env = self._env({"NEUTRINO2_IOREG_CMD": fake_ioreg})
        # In the empty test HOME both the launch script and guard must resolve in this package.
        del env["NEUTRINO2_LAUNCHER"], env["NEUTRINO2_GUARD_PY"]
        commands = []
        for script, port in ((RUN_SH, "8090"), (START_SH, "8104")):
            p = subprocess.run(
                [str(script), "--dry-run", "--route", "a"], env=env, capture_output=True, text=True,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            args = shlex.split(p.stdout.strip().splitlines()[-1])
            for flag, value in {
                "--host": "127.0.0.1", "--port": port, "--alias": "neutrino-2",
                "-ctk": "q4_0", "-ctv": "q4_0", "-ctkd": "q4_0", "-ctvd": "q4_0",
                "-t": "8", "-c": "16384", "-np": "1", "--spec-type": "draft-dspark",
                "--spec-draft-n-max": "3",
            }.items():
                self.assertEqual(args.count(flag), 1, args)
                self.assertEqual(args[args.index(flag) + 1], value, args)
            self.assertNotIn("--backend-sampling", args)
            self.assertNotIn("--kettle-coop-enforce", args)
            args[args.index("--port") + 1] = "<port>"
            commands.append(args)
        self.assertEqual(commands[0], commands[1])
        self.assertEqual(self._lc_calls(), [])


class TestCheckNeutrino2Imac(unittest.TestCase):
    """End-to-end offline mock tests for rebased scripts/check-neutrino2-imac."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="n2_check_guard_")
        self.state = Path(self.tmp) / "state"
        self.state.mkdir()
        self.bin_file = Path(self.tmp) / "llama-server"
        self.bin_file.write_bytes(b"bin")
        self.model_dir = Path(self.tmp) / "models"
        self.model_dir.mkdir()
        (self.model_dir / "neutrino-2-packed.gguf").write_bytes(b"p")
        (self.model_dir / "neutrino-2-draft.gguf").write_bytes(b"d")
        self.wrapper = write_exec(Path(self.tmp) / "opencode-neutrino", "#!/bin/sh\nexit 0\n")
        self.oc_cfg = Path(self.tmp) / "opencode.json"
        self.oc_cfg.write_text(
            json.dumps({"provider": {"neutrino": {"options": {"baseURL": "http://127.0.0.1:8104/v1"}}}}),
            encoding="utf-8",
        )

        self.ps_file = self.state / "ps.txt"
        self.ps_file.write_text(
            "100 /usr/sbin/syslogd /usr/sbin/syslogd\n"
            "13602 /opt/bin/llama-server /opt/bin/llama-server --port 8104 --alias neutrino-2 -ngl 99\n",
            encoding="utf-8",
        )
        self.lc_list = self.state / "lc_list.txt"
        self.lc_list.write_text("PID\tStatus\tLabel\n13602\t0\tai.local.neutrino2-imac\n", encoding="utf-8")
        self.lc_dis = self.state / "lc_dis.txt"
        self.lc_dis.write_text(
            '"ai.local.llama-server" => disabled\n"ai.local.llama-gemma4" => disabled\n',
            encoding="utf-8",
        )
        self.health_body = self.state / "health.json"
        self.health_body.write_text('{"status":"ok"}', encoding="utf-8")
        self.models_body = self.state / "models.json"
        self.models_body.write_text('{"data":[{"id":"neutrino-2"}]}', encoding="utf-8")
        self.slots_body = self.state / "slots.json"
        self.slots_body.write_text('[{"id":0,"n_ctx":16384,"speculative":true,"is_processing":false}]', encoding="utf-8")
        self.lsof_8104 = self.state / "lsof_8104.txt"
        self.lsof_8104.write_text(
            "COMMAND PID USER FD TYPE DEVICE SIZE/OFF NODE NAME\n"
            "llama-ser 13602 test 5u IPv4 0x1 0t0 TCP 127.0.0.1:8104 (LISTEN)\n",
            encoding="utf-8",
        )
        self.lsof_mvk = self.state / "lsof_mvk.txt"
        self.lsof_mvk.write_text(
            f"llama-ser 13602 test txt REG 1,5 123 {self.bin_file}\n"
            "llama-ser 13602 test txt REG 1,5 123 /usr/local/Cellar/molten-vk/1.4.2/lib/libMoltenVK.dylib\n",
            encoding="utf-8",
        )
        self.lsof_8090 = self.state / "lsof_8090.txt"
        self.lsof_8090.write_text(
            "COMMAND PID USER FD TYPE DEVICE SIZE/OFF NODE NAME\n"
            "python3 900 test 4u IPv4 0x2 0t0 TCP 127.0.0.1:8090 (LISTEN)\n",
            encoding="utf-8",
        )
        self.ioreg_plist = self.state / "ioreg.plist"
        self.ioreg_plist.write_bytes(make_ioreg_plist_bytes())

        self.fake_ps = write_exec(Path(self.tmp) / "fake_ps", f"#!/usr/bin/env bash\ncat '{self.ps_file}'\n")
        self.fake_lc = write_exec(
            Path(self.tmp) / "fake_lc",
            f"#!/usr/bin/env bash\n"
            f"if [ \"$1\" = 'list' ]; then cat '{self.lc_list}'; exit 0; fi\n"
            f"if [ \"$1\" = 'print-disabled' ]; then cat '{self.lc_dis}'; exit 0; fi\n"
            f"exit 1\n",
        )
        self.fake_lsof = write_exec(
            Path(self.tmp) / "fake_lsof",
            f"#!/usr/bin/env bash\n"
            f"if [[ \"$*\" == *8104* ]]; then cat '{self.lsof_8104}'; exit 0; fi\n"
            f"if [[ \"$*\" == *8090* ]]; then cat '{self.lsof_8090}'; exit 0; fi\n"
            f"if [[ \"$*\" == *-p* ]]; then cat '{self.lsof_mvk}'; exit 0; fi\n"
            f"exit 1\n",
        )
        self.fake_curl = write_exec(
            Path(self.tmp) / "fake_curl",
            f"#!/usr/bin/env bash\n"
            f"url=\"${{@: -1}}\"\n"
            f"if [[ \"$url\" == */health ]]; then cat '{self.health_body}'; exit 0; fi\n"
            f"if [[ \"$url\" == */v1/models ]]; then cat '{self.models_body}'; exit 0; fi\n"
            f"if [[ \"$url\" == */slots ]]; then cat '{self.slots_body}'; exit 0; fi\n"
            f"exit 7\n",
        )
        self.fake_ioreg = write_exec(Path(self.tmp) / "fake_ioreg", f"#!/usr/bin/env bash\ncat '{self.ioreg_plist}'\n")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _env(self):
        return {
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": self.tmp,
            "PYTHON_BIN": sys.executable,
            "NEUTRINO2_BIN_PATH": str(self.bin_file),
            "FERMION_MODEL_DIR": str(self.model_dir),
            "NEUTRINO2_GUARD_PY": str(REBASED_GUARD_PY),
            "NEUTRINO2_OPENCODE_CFG": str(self.oc_cfg),
            "NEUTRINO2_WRAPPER": self.wrapper,
            "NEUTRINO2_PS_CMD": self.fake_ps,
            "NEUTRINO2_LAUNCHCTL_CMD": self.fake_lc,
            "NEUTRINO2_LSOF_CMD": self.fake_lsof,
            "NEUTRINO2_CURL_CMD": self.fake_curl,
            "NEUTRINO2_IOREG_CMD": self.fake_ioreg,
        }

    def test_12_healthy_permanent_default_passes(self):
        p = subprocess.run([sys.executable, str(CHECK_PY), "--require-idle"], env=self._env(), capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, msg=p.stdout + p.stderr)
        self.assertIn("[OK]   Neutrino-2 /slots strict valid & idle", p.stdout)
        self.assertNotIn("[FAIL]", p.stdout)

    def test_reject_stale_build(self):
        self.lsof_mvk.write_text(self.lsof_mvk.read_text().replace(str(self.bin_file), "/old/llama-server"))
        p = subprocess.run([sys.executable, str(CHECK_PY)], env=self._env(), capture_output=True, text=True)
        self.assertEqual(p.returncode, 1)
        self.assertIn("expected executable", p.stdout)

    def test_13_rejects_empty_malformed_occupied_and_multi_slot(self):
        for label, body in [
            ("empty_list", "[]"),
            ("empty_obj", "[{}]"),
            ("null_proc", '[{"id":0,"is_processing":null}]'),
            ("dup_key", '[{"id":0,"is_processing":true,"is_processing":false}]'),
            ("multi_slot", '[{"id":0,"is_processing":false},{"id":1,"is_processing":false}]'),
        ]:
            with self.subTest(case=label):
                self.slots_body.write_text(body, encoding="utf-8")
                p = subprocess.run([sys.executable, str(CHECK_PY)], env=self._env(), capture_output=True, text=True)
                self.assertEqual(p.returncode, 1, msg=f"case={label} stdout={p.stdout}")
                self.assertIn("[FAIL] Neutrino-2 /slots failed strict check", p.stdout)

        # Occupied slot: informational OCCUPIED by default (not '[OK] ... idle'), FAIL under --require-idle
        self.slots_body.write_text('[{"id":0,"n_ctx":16384,"speculative":true,"is_processing":true}]', encoding="utf-8")
        p_def = subprocess.run([sys.executable, str(CHECK_PY)], env=self._env(), capture_output=True, text=True)
        self.assertEqual(p_def.returncode, 0, msg=p_def.stdout)
        self.assertIn("[INFO] Neutrino-2 /slots strict valid but OCCUPIED", p_def.stdout)

        p_req = subprocess.run([sys.executable, str(CHECK_PY), "--require-idle"], env=self._env(), capture_output=True, text=True)
        self.assertEqual(p_req.returncode, 1, msg=p_req.stdout)
        self.assertIn("state=occupied", p_req.stdout)

    def test_14_stopped_launchagent_no_double_fail_pid_mismatch_and_loaded_retired_gemma(self):
        # A. Stopped LaunchAgent emits exactly one failure (no contradictory "not loaded")
        self.lc_list.write_text("PID\tStatus\tLabel\n-\t1\tai.local.neutrino2-imac\n", encoding="utf-8")
        p_stop = subprocess.run([sys.executable, str(CHECK_PY)], env=self._env(), capture_output=True, text=True)
        self.assertEqual(p_stop.returncode, 1)
        self.assertIn("loaded but not running", p_stop.stdout)
        self.assertNotIn("not loaded", p_stop.stdout)

        # B. PID mismatch between LaunchAgent and :8104 listener
        self.lc_list.write_text("PID\tStatus\tLabel\n22222\t0\tai.local.neutrino2-imac\n", encoding="utf-8")
        p_pid = subprocess.run([sys.executable, str(CHECK_PY)], env=self._env(), capture_output=True, text=True)
        self.assertEqual(p_pid.returncode, 1)
        self.assertIn("PID mismatch", p_pid.stdout)

        # C. Retired Gemma still loaded in launchctl list even though disabled in print-disabled
        self.lc_list.write_text(
            "PID\tStatus\tLabel\n13602\t0\tai.local.neutrino2-imac\n777\t0\tai.local.llama-server\n",
            encoding="utf-8",
        )
        p_ret = subprocess.run([sys.executable, str(CHECK_PY)], env=self._env(), capture_output=True, text=True)
        self.assertEqual(p_ret.returncode, 1)
        self.assertIn("retired LaunchAgent ai.local.llama-server is still loaded", p_ret.stdout)


class TestN242PassthroughBypass(unittest.TestCase):
    """Offline mock tests for N2-242 closing EXTRA_ARGS post-preflight bypass in run-neutrino2-imac.sh."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="n2_242_test_")
        self.plist_path = Path(self.tmp) / "ioreg.plist"
        self.plist_path.write_bytes(make_ioreg_plist_bytes(in_use_mib=1800.0, free_mib=5900.0, orphan_reuse_mib=300.0))
        self.fake_ioreg = write_exec(Path(self.tmp) / "fake_ioreg", f"#!/usr/bin/env bash\ncat '{self.plist_path}'\n")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run_launcher(self, extra_cli):
        env = {
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": self.tmp,
            "PYTHON_BIN": sys.executable,
            "NEUTRINO2_IOREG_CMD": self.fake_ioreg,
        }
        cmd = [
            "/usr/bin/env", "bash", str(RUN_SH),
            "serve", "--route", "a", "--kv", "q4_0/q4_0", "--ctx", "16384",
            "--draft-n", "3", "--spec-type", "draft-dspark", "--draft-kv", "q4_0/q4_0",
            "--dry-run",
        ] + extra_cli
        return subprocess.run(cmd, env=env, capture_output=True, text=True)

    def test_15_refuses_all_passthrough_vram_and_invariant_bypasses(self):
        # The merged launcher rejects changes before estimating the resulting VRAM.
        bypass_cases = [
            ("np_space", ["--", "-np", "4"], "-np 4"),
            ("parallel_eq", ["--", "--parallel=4"], "-np 4"),
            ("f16_kv_space", ["--", "-ctk", "f16", "-ctv", "f16"], "ctk q4_0->f16"),
            ("f16_kv_eq", ["--", "--cache-type-k=f16", "--cache-type-v=f16"], "ctk q4_0->f16"),
            ("ctx_32k_q8", ["--", "-c", "32768", "--cache-type-k", "q8_0"], "ctx 16384->32768"),
            ("ub_4096", ["--", "-ub", "4096"], "ubatch 256->4096"),
            ("ngram_draft_ub", ["--", "--spec-type", "ngram-mod,draft-dspark", "--spec-draft-n-ubatch", "256"], "draft-ub 64->256"),
            ("no_mmap", ["--", "--no-mmap"], "--no-mmap"),
            ("load_mode_none_eq", ["--", "--load-mode=none"], "--load-mode=none"),
            ("load_mode_NONE_caps", ["--", "--load-mode", "NONE"], "--load-mode NONE"),
            ("mmap_0", ["--", "--mmap=0"], "--mmap=0"),
            ("fa_off", ["--", "-fa", "off"], "Flash Attention"),
            ("fa_0_eq", ["--", "--flash-attn=0"], "Flash Attention"),
            ("ngl_0", ["--", "-ngl", "0"], "Refused passthrough -ngl"),
            ("ot_override_plain", ["--", "-ot", "token_embd.weight=Vulkan0"], "Refused passthrough -ot"),
            ("ot_override_regex", ["--", "-ot", r"token_embd\.weight=Vulkan0"], "Refused passthrough -ot"),
            ("unknown_kv_type", ["--", "-ctk", "q2_k"], "ctk q4_0->q2_k"),
            ("dangling_flag", ["--", "-np"], "missing its required value"),
        ]
        for label, extra, exp_msg in bypass_cases:
            with self.subTest(case=label):
                p = self._run_launcher(extra)
                self.assertNotEqual(p.returncode, 0, msg=f"case={label} unexpectedly bypassed!\n{p.stderr}")
                self.assertIn(exp_msg, p.stderr, msg=f"case={label} stderr={p.stderr}")

    def test_16_allows_benign_passthrough_and_enforces_low_headroom_and_force_override(self):
        # Benign passthrough passes cleanly under safe headroom
        p_ok = self._run_launcher(["--", "--metrics", "--log-timestamps"])
        self.assertEqual(p_ok.returncode, 0, msg=p_ok.stderr)
        self.assertIn("Verdict:               PASS", p_ok.stderr)
        self.assertIn("--metrics", p_ok.stdout)

        # Low reclaimable headroom (< 256 MiB projected free) refused even without EXTRA_ARGS
        self.plist_path.write_bytes(make_ioreg_plist_bytes(in_use_mib=2800.0, free_mib=5000.0, orphan_reuse_mib=300.0))
        p_low = self._run_launcher([])
        self.assertNotEqual(p_low.returncode, 0)
        self.assertIn("Projected free dual-display VRAM headroom", p_low.stderr)

        # Force applies to VRAM refusals, never mandatory one-slot policy.
        p_budget = self._run_launcher(["--force"])
        self.assertEqual(p_budget.returncode, 0, p_budget.stderr)
        self.assertIn("--force/--force-unsafe ACTIVE", p_budget.stderr)
        self.plist_path.write_bytes(make_ioreg_plist_bytes(in_use_mib=1800.0, free_mib=5900.0, orphan_reuse_mib=300.0))
        p_force = self._run_launcher(["--force", "--", "-np", "2"])
        self.assertNotEqual(p_force.returncode, 0, msg=p_force.stderr)
        self.assertIn("mandatory -np 1", p_force.stderr)

        # check-vram mode also validates EXTRA_ARGS against final merged CMD
        env = {
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": self.tmp,
            "PYTHON_BIN": sys.executable,
            "NEUTRINO2_IOREG_CMD": self.fake_ioreg,
        }
        p_cv = subprocess.run(
            ["/usr/bin/env", "bash", str(RUN_SH), "check-vram", "--route", "a", "--kv", "q4_0/q4_0", "--ctx", "16384", "--", "-ctk", "f16", "-ctv", "f16"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p_cv.returncode, 0)
        self.assertIn("ctk q4_0->f16", p_cv.stderr)


class TestPermanentDefaultHygiene(unittest.TestCase):
    """Static verification that rebased launcher/check scripts contain ZERO Gemma restoration logic."""

    def test_17_zero_gemma_restoration_logic_in_rebased_scripts(self):
        start_txt = START_SH.read_text(encoding="utf-8")
        check_txt = CHECK_PY.read_text(encoding="utf-8")
        for forbidden in (
            "restore_gemma",
            "GEMMA_PLIST",
            "ai.local.llama-server.plist",
            "--host 0.0.0.0",
            "gemma_released_vram",
        ):
            self.assertNotIn(forbidden, start_txt, msg=f"forbidden legacy Gemma token in start script: {forbidden}")
            self.assertNotIn(forbidden, check_txt, msg=f"forbidden legacy Gemma token in check script: {forbidden}")
        self.assertNotIn("bootout", start_txt)
        self.assertIn("ai.local.neutrino2-imac", start_txt)
        self.assertIn("ai.local.neutrino2-imac", check_txt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
