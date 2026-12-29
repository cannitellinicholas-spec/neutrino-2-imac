#!/usr/bin/env python3
"""Offline verification of patched eval_kv_ab.py, watchdog run-binding, replay, and strict regrade."""
import ast
import collections
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import eval_kv_ab  # noqa: E402
import vram_watchdog  # noqa: E402


# Independent small-input reference implementations (never runs model output)
def merge_intervals_and_gaps(intervals):
    merged = []
    for a, b in sorted(intervals):
        if not merged or merged[-1][1] < a:
            merged.append((a, b))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
    return merged, [(a[1], b[0]) for a, b in zip(merged, merged[1:])]


def eval_expr(s):
    def solve(n):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -solve(n.operand)
        a, b = solve(n.left), solve(n.right)
        if isinstance(n.op, ast.Add):
            return a + b
        if isinstance(n.op, ast.Sub):
            return a - b
        if isinstance(n.op, ast.Mult):
            return a * b
        if isinstance(n.op, ast.Div):
            return (1 if a * b >= 0 else -1) * (abs(a) // abs(b))
        raise ValueError

    return solve(ast.parse(s.strip(), mode="eval").body)


def topo_sort(n, edges):
    assert n <= 5
    for p in itertools.permutations(range(n)):
        if all(p.index(i) < p.index(j) for i, j in edges):
            return list(p)
    return []


def wildcard_match(s, p):
    possible = {0}
    for item in p:
        if item == "*":
            possible = set(range(min(possible), len(s) + 1)) if possible else set()
        else:
            possible = {i + 1 for i in possible if i < len(s) and item in ("?", s[i])}
    return len(s) in possible


def longest_valid_parens(s):
    cands = [s[i:j] for i in range(len(s)) for j in range(i + 1, len(s) + 1)]

    def valid(z):
        while "()" in z:
            z = z.replace("()", "")
        return not z

    return max([len(z) for z in cands if valid(z)] + [0])


class LRUCache:
    def __init__(self, n):
        self.d = collections.OrderedDict()
        self.n = max(0, n)

    def put(self, k, v):
        self.d[k] = v
        self.d.move_to_end(k)
        if len(self.d) > self.n:
            self.d.popitem(last=False)

    def get(self, k):
        if k not in self.d:
            return -1
        self.d.move_to_end(k)
        return self.d[k]


def dijkstra(n, edges, src, dst):
    dist = [math.inf] * n
    dist[src] = 0
    for _ in range(n - 1):
        for a, b, v in edges:
            dist[b] = min(dist[b], dist[a] + v)
    return dist[dst] if dist[dst] != math.inf else -1


def search_rotated(nums, target):
    return any(num == target for num in nums)


def decode_nested(s):
    while "[" in s:
        s = re.sub(r"([0-9]+)\[([a-z]*)\]", lambda m: m[2] * int(m[1]), s)
    return s


def min_window_substr(s, t):
    need = collections.Counter(t)
    for w in range(len(t), len(s) + 1):
        for i in range(len(s) - w + 1):
            x = s[i:i + w]
            if not (need - collections.Counter(x)):
                return x
    return ""


def _make_sample_row(ts, in_use_mib=2000.0):
    mib = 1024 * 1024
    in_use = int(in_use_mib * mib)
    total = 8172 * mib
    return {
        "ts": ts,
        "io_class": "AMDRadeonX6000_AMDNavi14GraphicsAccelerator",
        "inUseVidMemoryBytes": in_use,
        "vramFreeBytes": total - in_use,
        "orphanedReusableVidMemoryBytes": 0,
        "orphanedNonReusableVidMemoryBytes": 0,
        "reclaimable_free_bytes": total - in_use,
        "reclaimable_free_mib": (total - in_use) / mib,
        "vram_total_bytes": total,
        "vram_total_mib": total / mib,
        "inUseSysMemoryBytes": 100 * mib,
        "gartUsedBytes": 100 * mib,
        "gartFreeBytes": 32768 * mib,
        "gartSizeBytes": 32868 * mib,
        "vramEvictionWaitTime": 0,
        "texturePageOutBytes": 0,
        "ioSurfacePageOutBytes": 0,
        "surfaceBufferPageOutBytes": 0,
        "recoveryCount": 0,
        "hardwareWaitTime": 0,
        "hardwareSubmitWaitTime": 0,
        "textureCount": 4000,
        "GPU Activity(%)": 50,
        "Device Utilization %": 50,
        "Temperature(C)": 70,
        "Total Power(W)": 40,
    }


class TestEvalAndReceipts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="n2_eval_test_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_valid_wd_pair(self, prefix, started_ts, ended_ts, run_id=None, rows=None):
        if rows is None:
            rows = [
                _make_sample_row(started_ts - 1.0, 1900.0),
                _make_sample_row(started_ts + 1.0, 6800.0),
                _make_sample_row(ended_ts + 1.0, 1950.0),
            ]
        jpath = Path(self.tmp) / f"{prefix}_vram.jsonl"
        spath = Path(self.tmp) / f"{prefix}_vram.json"
        jpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        summary = vram_watchdog.summarize(rows, logged_host_mib=210.0)
        if run_id is not None:
            summary["run_id"] = run_id
        spath.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        os.utime(spath, (ended_ts + 2.0, ended_ts + 2.0))
        return spath, jpath, summary

    def test_all_78_assertions_pass_reference(self):
        ns = {
            k: globals()[k]
            for k in (
                "merge_intervals_and_gaps", "eval_expr", "topo_sort",
                "wildcard_match", "longest_valid_parens", "LRUCache",
                "dijkstra", "search_rotated", "decode_nested", "min_window_substr",
            )
        }
        ns["__builtins__"] = {}
        count = 0
        for task in eval_kv_ab.CODING_TASKS:
            mod = ast.parse(task["tests"])
            for node in mod.body:
                count += int(isinstance(node, ast.Assert))
                exec(compile(ast.Module([node], type_ignores=[]), "<ref>", "exec"), ns)
        self.assertEqual(count, 78)

    def test_affected_only_selects_exact_three_cases(self):
        o_ids, c_tasks, run_lc = eval_kv_ab.select_tasks(affected_only=True)
        self.assertEqual(o_ids, ["p1_factual"])
        self.assertEqual([t["id"] for t in c_tasks], ["code_03_topo_sort", "code_09_decode_nested"])
        self.assertFalse(run_lc)

    def test_watchdog_replay_all_7_runs(self):
        folder = REPO / "docs/receipts/kv-q4-vs-q8q4-2026-12-27"
        logs = sorted(folder.glob("*_vram.jsonl"))
        self.assertEqual(len(logs), 7)
        for file in logs:
            tag = file.name.split("_vram.")[0]
            data = [json.loads(x) for x in file.read_text().splitlines()]
            expected = json.loads(file.with_suffix(".json").read_text())
            actual = vram_watchdog.summarize(data, logged_host_mib=expected["logged_host_mib"])
            self.assertEqual(actual, expected, msg=tag)
            self.assertEqual(actual["gates"]["G9"], "SKIP", msg=tag)
            above = sum(x["inUseVidMemoryBytes"] - data[0]["inUseVidMemoryBytes"] > 5450 * 2**20 for x in data)
            if tag == "q4_q4":
                self.assertEqual(actual["gate"], "PASS")
                self.assertEqual(above, 0)
            elif tag == "q8_q4":
                self.assertEqual(actual["gate"], "FAIL")
                self.assertEqual(above, 2031)
                self.assertEqual(len(data), 2962)
            else:
                self.assertEqual(actual["gate"], "FAIL", msg=tag)
                self.assertEqual(actual["gates"]["G7"], "FAIL", msg=tag)
                self.assertEqual(actual["gates"]["G8"], "FAIL", msg=tag)
                self.assertEqual(above, 0, msg=tag)

    def test_verify_watchdog_omitted_incomplete_wrongrun_stale_partial_failing_and_valid(self):
        folder = REPO / "docs/receipts/kv-q4-vs-q8q4-2026-12-27"
        now = 1798430000.0
        # 1. Valid post-exit finalized run (G0..G8 PASS, G9=SKIP preserved)
        sp, jp, _ = self._write_valid_wd_pair("good", now, now + 30.0, run_id="run-good")
        ok, msg = eval_kv_ab.verify_watchdog_summary(
            str(sp), jsonl_path=str(jp), run_started_ts=now, run_ended_ts=now + 30.0, expected_run_id="run-good"
        )
        self.assertTrue(ok, msg=msg)

        # 2. Missing/omitted summary fails
        ok_m, _ = eval_kv_ab.verify_watchdog_summary(str(Path(self.tmp) / "missing.json"))
        self.assertFalse(ok_m)

        # 3. Incomplete summary (missing G8 / missing numeric field / insufficient samples)
        for drop_key in ("gates", "logged_host_mib", "samples"):
            bad = json.loads(sp.read_text())
            del bad[drop_key]
            bp = Path(self.tmp) / f"inc_{drop_key}.json"
            bp.write_text(json.dumps(bad), encoding="utf-8")
            self.assertFalse(eval_kv_ab.verify_watchdog_summary(str(bp), jsonl_path=str(jp))[0])
        bad_g = json.loads(sp.read_text())
        del bad_g["gates"]["G9"]
        bgp = Path(self.tmp) / "inc_g9.json"
        bgp.write_text(json.dumps(bad_g), encoding="utf-8")
        self.assertFalse(eval_kv_ab.verify_watchdog_summary(str(bgp), jsonl_path=str(jp))[0])

        # 4. Wrong-run (run_id mismatch & later-run timestamps)
        self.assertFalse(eval_kv_ab.verify_watchdog_summary(
            str(sp), jsonl_path=str(jp), run_started_ts=now, run_ended_ts=now + 30.0, expected_run_id="run-other"
        )[0])
        self.assertFalse(eval_kv_ab.verify_watchdog_summary(
            str(sp), jsonl_path=str(jp), run_started_ts=now - 500.0, run_ended_ts=now - 400.0
        )[0])

        # 5. Stale prior-good file CANNOT certify a new run
        self.assertFalse(eval_kv_ab.verify_watchdog_summary(
            str(sp), jsonl_path=str(jp), run_started_ts=now + 100.0, run_ended_ts=now + 130.0
        )[0])
        # Also stale mtime on summary alone
        os.utime(sp, (now + 10.0, now + 10.0))
        self.assertFalse(eval_kv_ab.verify_watchdog_summary(
            str(sp), jsonl_path=str(jp), run_started_ts=now, run_ended_ts=now + 30.0
        )[0])
        os.utime(sp, (now + 32.0, now + 32.0))

        # 6. Partial / truncated / unfinalized JSONL
        trunc = Path(self.tmp) / "trunc.jsonl"
        trunc.write_text(jp.read_text() + '{"ts": 1234', encoding="utf-8")
        self.assertFalse(eval_kv_ab.verify_watchdog_summary(str(sp), jsonl_path=str(trunc))[0])
        sp_late, jp_late, _ = self._write_valid_wd_pair(
            "late", now, now + 30.0,
            rows=[_make_sample_row(now + 12.0, 1900.0), _make_sample_row(now + 31.0, 1900.0)],
        )
        self.assertFalse(eval_kv_ab.verify_watchdog_summary(
            str(sp_late), jsonl_path=str(jp_late), run_started_ts=now, run_ended_ts=now + 30.0
        )[0])
        sp_early, jp_early, _ = self._write_valid_wd_pair(
            "early", now, now + 30.0,
            rows=[_make_sample_row(now - 1.0, 1900.0), _make_sample_row(now + 20.0, 1900.0)],
        )
        self.assertFalse(eval_kv_ab.verify_watchdog_summary(
            str(sp_early), jsonl_path=str(jp_early), run_started_ts=now, run_ended_ts=now + 30.0
        )[0])

        # 7. Tampered summary & real failing receipts
        tamp = json.loads(sp.read_text())
        tamp["delta_peak_inuse_mib"] = 1.0
        tp = Path(self.tmp) / "tamp.json"
        tp.write_text(json.dumps(tamp), encoding="utf-8")
        self.assertFalse(eval_kv_ab.verify_watchdog_summary(str(tp), jsonl_path=str(jp))[0])
        self.assertFalse(eval_kv_ab.verify_watchdog_summary(str(folder / "q8_q4_vram.json"))[0])
        self.assertFalse(eval_kv_ab.verify_watchdog_summary(str(folder / "ppl_16k_q4_q4_vram.json"))[0])
        self.assertTrue(eval_kv_ab.verify_watchdog_summary(str(folder / "q4_q4_vram.json"))[0])

    def test_reject_ambiguous_or_swapped_observations(self):
        now = 1798430500.0
        sp, jp, _ = self._write_valid_wd_pair("strict", now, now + 20, run_id="test")
        original = jp.read_text()
        for delta in [{"ts": now + 100}, {"ts": True}, {"run_id": "swapped"}]:
            rows = [json.loads(x) for x in original.splitlines()]
            rows[1].update(delta)
            jp.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertFalse(eval_kv_ab.verify_watchdog_summary(sp)[0])
        jp.write_text(original)
        self.assertTrue(eval_kv_ab.verify_watchdog_summary(sp)[0])
        old = sp.read_text()
        sp.write_text('{"gate":"FAIL",' + old[1:])
        self.assertFalse(eval_kv_ab.verify_watchdog_summary(sp)[0])
        record = json.loads(old)
        record["min_reclaimable_headroom_mib"] += 10
        sp.write_text(json.dumps(record))
        self.assertFalse(eval_kv_ab.verify_watchdog_summary(sp)[0])
        self.assertFalse(eval_kv_ab.validate_longctx("multi_needle", ["A"], '{"KEY_1":"z","KEY_1":"A"}')[0])

    def test_midrun_events_cannot_be_erased_by_counter_resets(self):
        for key, gate in (("vramEvictionWaitTime", "G3"), ("texturePageOutBytes", "G4"),
                          ("ioSurfacePageOutBytes", "G5"), ("surfaceBufferPageOutBytes", "G5"),
                          ("recoveryCount", "G6")):
            with self.subTest(counter=key):
                sp, jp, _ = self._write_valid_wd_pair(key, 1000, 1020, run_id="r")
                rows = [json.loads(line) for line in jp.read_text().splitlines()]
                rows[1][key] = 1
                actual = vram_watchdog.summarize(rows)
                self.assertEqual(actual["gates"][gate], "FAIL")
                self.assertEqual(actual["gates"]["G0"], "FAIL")
                jp.write_text("".join(json.dumps(r) + "\n" for r in rows))
                self.assertFalse(eval_kv_ab.verify_watchdog_summary(sp)[0])
                rows[0][key] = 7
                rows[1][key] = 0
                self.assertEqual(vram_watchdog.summarize(rows)["gate"], "FAIL")
                for value in (False, 1.5, -1, float("nan")):
                    rows[0][key] = value
                    self.assertEqual(vram_watchdog.summarize(rows)["gates"]["G0"], "FAIL")

    def test_verify_watchdog_only_cli(self):
        now = 1798430500.0
        sp, jp, _ = self._write_valid_wd_pair("cli_good", now, now + 20.0, run_id="cli-1")
        meta = Path(self.tmp) / "cli_meta.json"
        meta.write_text(json.dumps({"run_id": "cli-1", "started_ts": now, "ended_ts": now + 20.0}), encoding="utf-8")
        ok_p = subprocess.run(
            [sys.executable, str(REPO / "tools/eval_kv_ab.py"),
             "--verify-watchdog-only", "--watchdog-summary", str(sp),
             "--watchdog-jsonl", str(jp), "--run-meta", str(meta)],
            capture_output=True, text=True,
        )
        self.assertEqual(ok_p.returncode, 0, msg=ok_p.stdout + ok_p.stderr)
        out = json.loads(ok_p.stdout)
        self.assertEqual(out["watchdog_state"], "VERIFIED_PASS")
        self.assertTrue(out["watchdog_verified"])

        # Stale meta for a later run must fail CLI with non-zero exit
        meta_new = Path(self.tmp) / "cli_meta_new.json"
        meta_new.write_text(json.dumps({"run_id": "cli-2", "started_ts": now + 50.0, "ended_ts": now + 70.0}), encoding="utf-8")
        bad_p = subprocess.run(
            [sys.executable, str(REPO / "tools/eval_kv_ab.py"),
             "--verify-watchdog-only", "--watchdog-summary", str(sp),
             "--watchdog-jsonl", str(jp), "--run-meta", str(meta_new)],
            capture_output=True, text=True,
        )
        self.assertNotEqual(bad_p.returncode, 0)
        self.assertEqual(json.loads(bad_p.stdout)["watchdog_state"], "FAILED")
        self.assertFalse(json.loads(bad_p.stdout)["watchdog_verified"])

    def test_strict_regrade_saved_longctx(self):
        folder = REPO / "docs/receipts/kv-q4-vs-q8q4-2026-12-27"
        expected_by_id = {
            "lc_mn_6k": ("multi_needle", ["CRIMSON-OTTER-4182", "SLATE-HERON-7059", "IVORY-LYNX-2934", "OCHRE-VIPER-8615", "JADE-FINCH-5471"]),
            "lc_mn_10k": ("multi_needle", ["INDIGO-WREN-6204", "COPPER-MOTH-1948", "BIRCH-CRANE-8372", "QUARTZ-SEAL-4509", "UMBER-LARK-9126"]),
            "lc_mn_14k": ("multi_needle", ["BASALT-KITE-3741", "SAFFRON-IBIS-6825", "PEWTER-STAG-9510", "CORAL-TERN-2468", "LICHEN-BOAR-7193"]),
            "lc_mhop_10k": ("multi_hop", ["ORION", "VECTRA", "KESTREL", "97"]),
            "lc_mhop_14k": ("multi_hop", ["BOREAL", "HELIOS", "CITADEL", "119"]),
            "lc_codebug_12k": ("code_bug", ["checksum_window", "len(arr) - k + 1"]),
        }
        for tag in ("q4_q4", "q8_q4"):
            rows = [json.loads(x) for x in (folder / f"{tag}_eval.jsonl").read_text().splitlines()]
            lc = [r for r in rows if r["part"] == "C_longctx"]
            self.assertEqual(len(lc), 6)
            for r in lc:
                kind, exp = expected_by_id[r["id"]]
                exact, hits, total, detail = eval_kv_ab.validate_longctx(kind, exp, r["content_snippet"])
                self.assertTrue(exact, msg=f"{tag} {r['id']} failed: {detail} snippet={r['content_snippet']!r}")
                self.assertEqual(hits, total)
        self.assertFalse(eval_kv_ab.validate_longctx("multi_hop", ["ORION", "VECTRA", "KESTREL", "97"], "KESTREL -> VECTRA -> ORION = 97")[0])
        self.assertFalse(eval_kv_ab.validate_longctx("multi_needle", ["A", "B"], '{"KEY_1": "B", "KEY_2": "A"}')[0])
        self.assertFalse(eval_kv_ab.validate_longctx("code_bug", ["checksum_window", "len(arr) - k + 1"], "checksum_window: for i in range(len(arr) - k):")[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
