#!/usr/bin/env python3
"""Replay archived KV evaluations. Never send prompts or execute generated code."""
import argparse
import json
import math
import os
import re
import sys

from identity.validate_run_identity import _strict_json

def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


CODING_TASKS = [
    {
        "id": "code_01_merge_intervals",
        "prompt": (
            "Write a Python function `merge_intervals_and_gaps(intervals)` that takes a list of "
            "`(start, end)` integer pairs (possibly unsorted, overlapping, or touching where `a[1] == b[0]`), "
            "merges overlapping or touching intervals into sorted disjoint `(start, end)` tuples, "
            "and returns `(merged, gaps)` where `gaps` is the list of `(g_start, g_end)` open gaps "
            "strictly between consecutive merged intervals. Return `([], [])` for empty input. "
            "Output a single fenced ```python``` code block."
        ),
        "tests": """
assert merge_intervals_and_gaps([]) == ([], [])
assert merge_intervals_and_gaps([(5, 7)]) == ([(5, 7)], [])
m, g = merge_intervals_and_gaps([(1, 3), (2, 4), (4, 6), (8, 10), (12, 15), (9, 11)])
assert m == [(1, 6), (8, 11), (12, 15)], (m, g)
assert g == [(6, 8), (11, 12)], (m, g)
m, g = merge_intervals_and_gaps([(10, 20), (1, 2), (2, 3), (20, 25)])
assert m == [(1, 3), (10, 25)] and g == [(3, 10)], (m, g)
m, g = merge_intervals_and_gaps([(-5, -2), (-3, 0), (3, 5)])
assert m == [(-5, 0), (3, 5)] and g == [(0, 3)], (m, g)
""",
    },
    {
        "id": "code_02_eval_expr",
        "prompt": (
            "Write a Python function `eval_expr(s)` (do NOT use `eval` or `exec` or `ast.literal_eval`) "
            "that evaluates an arithmetic expression string containing integers, spaces, `+`, `-`, `*`, `/` "
            "(integer division truncating toward zero), parentheses `(` `)`, and unary `-` (e.g. `-(3+4)` or `2*-3`). "
            "Output a single fenced ```python``` code block."
        ),
        "tests": """
assert eval_expr("3 + 2 * 2") == 7
assert eval_expr(" (1 + (4 + 5 + 2) - 3) + (6 + 8) ") == 23
assert eval_expr("-(3 + 4) * 2") == -14
assert eval_expr("2 * -3 + 10 / -3") == -9
assert eval_expr("14 - 3 / 2") == 13
assert eval_expr("-7 / 2") == -3
assert eval_expr("((10))") == 10
assert eval_expr("0 - (2 - (3 - 4))") == -3
""",
    },
    {
        "id": "code_03_topo_sort",
        "prompt": (
            "Write a Python function `topo_sort(n, edges)` that returns the lexicographically smallest "
            "topological ordering of vertices `0..n-1` given directed edges `(u, v)` meaning `u` must come "
            "before `v`. Return `[]` if the graph has a cycle. "
            "Output a single fenced ```python``` code block."
        ),
        "tests": """
assert topo_sort(0, []) == []
assert topo_sort(3, []) == [0, 1, 2]
assert topo_sort(4, [(1, 0), (2, 0), (3, 1), (3, 2)]) == [3, 1, 2, 0]
assert topo_sort(4, [(0, 1), (1, 2), (2, 3)]) == [0, 1, 2, 3]
assert topo_sort(3, [(0, 1), (1, 2), (2, 0)]) == []
assert topo_sort(2, [(0, 0)]) == []
assert topo_sort(5, [(2, 3), (3, 1), (4, 0), (4, 1), (0, 2)]) == [4, 0, 2, 3, 1]
assert topo_sort(5, [(2, 3), (3, 1), (4, 0), (4, 1)]) == [2, 3, 4, 0, 1]
""",
    },
    {
        "id": "code_04_wildcard_match",
        "prompt": (
            "Write a Python function `wildcard_match(s, p)` implementing glob matching where `?` matches "
            "any single character and `*` matches any sequence of characters (including empty). "
            "Must run in polynomial time (DP or greedy two-pointer; do NOT use exponential recursion or `fnmatch`/`re`). "
            "Output a single fenced ```python``` code block."
        ),
        "tests": """
assert wildcard_match("", "") is True
assert wildcard_match("", "*") is True
assert wildcard_match("", "?") is False
assert wildcard_match("aa", "a") is False
assert wildcard_match("aa", "*") is True
assert wildcard_match("cb", "?a") is False
assert wildcard_match("adceb", "*a*b") is True
assert wildcard_match("acdcb", "a*c?b") is False
assert wildcard_match("a" * 40 + "b", "a*a*a*a*a*a*c") is False
assert wildcard_match("a" * 40 + "c", "a*a*a*a*a*a*c") is True
""",
    },
    {
        "id": "code_05_longest_valid_parens",
        "prompt": (
            "Write a Python function `longest_valid_parens(s)` that returns the length of the longest "
            "contiguous valid (well-formed) parentheses substring in `s` (containing `(` and `)`). "
            "Output a single fenced ```python``` code block."
        ),
        "tests": """
assert longest_valid_parens("") == 0
assert longest_valid_parens("(()") == 2
assert longest_valid_parens(")()())") == 4
assert longest_valid_parens("()(()") == 2
assert longest_valid_parens("(()())") == 6
assert longest_valid_parens("((()))())(") == 8
assert longest_valid_parens(")()())()()(") == 4
assert longest_valid_parens("((((((") == 0
""",
    },
    {
        "id": "code_06_lru_cache",
        "prompt": (
            "Write a Python class `LRUCache` with `__init__(self, capacity: int)`, `get(self, key: int) -> int` "
            "(returning `-1` if absent), and `put(self, key: int, value: int) -> None`. "
            "Both `get` and `put` must be O(1) average time and handle `capacity <= 0` safely. "
            "Output a single fenced ```python``` code block."
        ),
        "tests": """
c = LRUCache(2)
c.put(1, 1)
c.put(2, 2)
assert c.get(1) == 1
c.put(3, 3)
assert c.get(2) == -1
c.put(4, 4)
assert c.get(1) == -1
assert c.get(3) == 3
assert c.get(4) == 4
c.put(3, 30)
assert c.get(3) == 30
c.put(5, 5)
assert c.get(4) == -1 and c.get(3) == 30 and c.get(5) == 5
c0 = LRUCache(0)
c0.put(1, 1)
assert c0.get(1) == -1
""",
    },
    {
        "id": "code_07_dijkstra",
        "prompt": (
            "Write a Python function `dijkstra(n, edges, src, dst)` returning the minimum total weight "
            "of a path from `src` to `dst` in a weighted directed graph with nodes `0..n-1` and "
            "non-negative edge tuples `(u, v, w)`. Return `-1` if `dst` is unreachable. "
            "Handle parallel edges and self-loops properly. Output a single fenced ```python``` code block."
        ),
        "tests": """
assert dijkstra(1, [], 0, 0) == 0
assert dijkstra(4, [(0, 1, 5), (0, 2, 1), (2, 1, 2), (1, 3, 1), (2, 3, 10)], 0, 3) == 4
assert dijkstra(3, [(0, 1, 2)], 0, 2) == -1
assert dijkstra(3, [(0, 1, 10), (0, 1, 3), (1, 2, 4)], 0, 2) == 7
assert dijkstra(3, [(0, 0, 0), (0, 1, 0), (1, 2, 5)], 0, 2) == 5
""",
    },
    {
        "id": "code_08_search_rotated",
        "prompt": (
            "Write a Python function `search_rotated(nums, target)` that returns `True` if `target` "
            "is in `nums` and `False` otherwise, where `nums` is a sorted list rotated at an unknown pivot "
            "and MAY contain duplicate values. Use binary search (not a plain `in` scan). "
            "Output a single fenced ```python``` code block."
        ),
        "tests": """
assert search_rotated([], 1) is False
assert search_rotated([1], 1) is True
assert search_rotated([1], 0) is False
assert search_rotated([2, 5, 6, 0, 0, 1, 2], 0) is True
assert search_rotated([2, 5, 6, 0, 0, 1, 2], 3) is False
assert search_rotated([1, 0, 1, 1, 1], 0) is True
assert search_rotated([1, 1, 1, 1, 2, 1, 1], 2) is True
assert search_rotated([3, 1, 2, 3, 3, 3, 3], 2) is True
assert search_rotated([1, 1, 1, 1], 2) is False
""",
    },
    {
        "id": "code_09_decode_nested",
        "prompt": (
            "Write a Python function `decode_nested(s)` that expands encoded strings like "
            '`"3[a2[bc]]"` -> `"abcbcabcbcabcbc"`, supporting multi-digit repetition counts '
            '(e.g. `"12[ab]"`), zero counts (`"0[abc]"` -> `""`), and deeply nested brackets. '
            "Output a single fenced ```python``` code block."
        ),
        "tests": """
assert decode_nested("") == ""
assert decode_nested("abc") == "abc"
assert decode_nested("3[a]2[bc]") == "aaabcbc"
assert decode_nested("3[a2[c]]") == "accaccacc"
assert decode_nested("2[abc]3[cd]ef") == "abcabccdcdcdef"
assert decode_nested("10[a]") == "aaaaaaaaaa"
assert decode_nested("x0[abc]y") == "xy"
assert decode_nested("2[a2[b1[c]]]") == "abcbcabcbc"
""",
    },
    {
        "id": "code_10_min_window_substr",
        "prompt": (
            "Write a Python function `min_window_substr(s, t)` that returns the shortest contiguous "
            "substring of `s` containing every character of `t` (including duplicate counts). "
            'Return `""` if no such substring exists or if `t` is empty. '
            "Output a single fenced ```python``` code block."
        ),
        "tests": """
assert min_window_substr("ADOBECODEBANC", "ABC") == "BANC"
assert min_window_substr("a", "a") == "a"
assert min_window_substr("a", "aa") == ""
assert min_window_substr("abc", "") == ""
assert min_window_substr("aaflslflsldkalskaaa", "aaa") == "aaa"
assert min_window_substr("ab", "b") == "b"
assert min_window_substr("bba", "ab") == "ba"
assert min_window_substr("xyz", "abc") == ""
""",
    },
]


def validate_longctx(kind, expected, content):
    """Structural validator for Part C (never substring-only exact_pass)."""
    txt = (content or "").strip()
    if kind == "multi_needle":
        raw = txt
        m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
        if m:
            raw = m.group(1)
        elif "{" in txt and "}" in txt:
            raw = txt[txt.index("{"):txt.rindex("}") + 1]
        try:
            obj = _strict_json(raw)
        except Exception as exc:
            return False, 0, len(expected), f"invalid_json: {exc}"
        if not isinstance(obj, dict):
            return False, 0, len(expected), "json_not_object"
        hits = 0
        expected_map = {f"KEY_{i + 1}": v for i, v in enumerate(expected)}
        missing_or_wrong = []
        for k, v in expected_map.items():
            if obj.get(k) == v:
                hits += 1
            else:
                missing_or_wrong.append(f"{k}:{obj.get(k)!r}!={v!r}")
        extra_keys = sorted(set(obj.keys()) - set(expected_map.keys()))
        exact = hits == len(expected_map) and not extra_keys
        detail = "" if exact else f"mismatch={missing_or_wrong} extra={extra_keys}"
        return exact, hits, len(expected_map), detail

    if kind == "multi_hop":
        # expected = [chain_1, chain_2, chain_3, exact_int_str]
        c1, c2, c3, ans_str = expected
        pos1 = txt.find(c1)
        pos2 = txt.find(c2)
        pos3 = txt.find(c3)
        ordered = (0 <= pos1 < pos2 < pos3)
        # Match final exact integer as a standalone number (not part of a larger digit run)
        nums = re.findall(r"(?<![0-9])-?\d+(?![0-9])", txt)
        ans_ok = (len(nums) > 0 and ans_str in nums)
        # Also verify the last bold/standalone integer matches if present
        final_int_ok = (len(nums) > 0 and nums[-1] == ans_str)
        hits = int(pos1 >= 0) + int(pos2 >= 0) + int(pos3 >= 0) + int(ans_ok)
        exact = ordered and final_int_ok
        detail = "" if exact else f"ordered={ordered} pos=({pos1},{pos2},{pos3}) last_num={nums[-1] if nums else None}"
        return exact, hits, 4, detail

    if kind == "code_bug":
        # expected = [func_name, corrected_range_expr]
        func_name, range_expr = expected
        func_ok = bool(re.search(rf"\b{re.escape(func_name)}\b", txt))
        line_ok = bool(re.search(r"for\s+i\s+in\s+range\(\s*len\(\s*arr\s*\)\s*-\s*k\s*\+\s*1\s*\)\s*:", txt))
        hits = int(func_ok) + int(line_ok)
        exact = func_ok and line_ok
        detail = "" if exact else f"func_ok={func_ok} line_ok={line_ok}"
        return exact, hits, 2, detail

    return False, 0, len(expected), f"unknown_kind={kind}"


def verify_watchdog_summary(
    path,
    jsonl_path=None,
    run_started_ts=None,
    run_ended_ts=None,
    expected_run_id=None,
    min_samples=2,
    require_jsonl=True,
    required_gates=("G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"),
):
    """Strictly validate watchdog summary & raw JSONL tied to one benchmark run.

    Preserves existing G0..G8 thresholds and G9=='SKIP' semantics.
    Returns (verified_pass: bool, status_msg: str).
    """
    if (run_started_ts is not None or run_ended_ts is not None) and not (
        finite(run_started_ts) and finite(run_ended_ts) and run_started_ts < run_ended_ts
    ):
        return False, "invalid time interval"
    if not path or not os.path.isfile(path):
        return False, f"watchdog summary missing: {path}"
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = _strict_json(f.read())
    except Exception as exc:
        return False, f"watchdog summary unreadable JSON: {exc}"
    if not isinstance(data, dict):
        return False, "watchdog summary is not a JSON object"

    # Required numeric/gate fields (incomplete summary rejection)
    req_fields = (
        "gate", "gates", "samples", "delta_peak_inuse_mib",
        "min_reclaimable_headroom_mib", "unexplained_gart_mib",
        "unexplained_sysmem_mib", "logged_host_mib",
    )
    missing_fields = [k for k in req_fields if k not in data]
    if missing_fields:
        return False, f"watchdog summary incomplete, missing fields: {missing_fields}"

    if not all(finite(data[key]) for key in req_fields[3:]) or data["logged_host_mib"] < 0:
        return False, "invalid summary number"
    gates = data.get("gates")
    if not isinstance(gates, dict):
        return False, "watchdog summary missing 'gates' object"
    missing_gates = [g for g in required_gates + ("G9",) if g not in gates]
    if missing_gates:
        return False, f"watchdog summary missing gate(s): {missing_gates}"

    samples = data.get("samples")
    if type(samples) is not int or samples < min_samples:
        return False, f"watchdog summary insufficient samples={samples!r} (< {min_samples})"

    # Preserve G9=='SKIP' semantics; G0..G8 must all be PASS.
    failed = [g for g in required_gates if gates.get(g) != "PASS"]
    if data.get("gate") != "PASS" or failed:
        return False, f"watchdog gate={data.get('gate')} failed_gates={failed} reasons={data.get('reasons', [])}"
    if gates.get("G9") not in ("PASS", "SKIP"):
        return False, f"watchdog unexpected G9 status: {gates.get('G9')!r}"

    # Optional run_id binding
    if expected_run_id is not None:
        got_run_id = data.get("run_id")
        if got_run_id != expected_run_id:
            return False, f"watchdog run_id mismatch: got={got_run_id!r} expected={expected_run_id!r}"

    # Infer raw JSONL adjacent to summary if not supplied
    if jsonl_path is None and require_jsonl:
        path = os.fspath(path)
        base = path[:-5] if path.endswith(".json") else path
        jsonl_path = base + ".jsonl"

    if jsonl_path:
        if not os.path.isfile(jsonl_path):
            return False, f"watchdog raw jsonl missing: {jsonl_path}"
        rows = []
        try:
            with open(jsonl_path, "r", encoding="utf-8") as jf:
                for ln_no, raw_ln in enumerate(jf, start=1):
                    s = raw_ln.strip()
                    if not s:
                        continue
                    row = _strict_json(s)
                    if not isinstance(row, dict) or "ts" not in row:
                        return False, f"watchdog jsonl malformed row at line {ln_no}"
                    if not finite(row["ts"]) or (rows and rows[-1]["ts"] >= row["ts"]):
                        return False, "invalid or unordered timestamp"
                    if "run_id" in row and row["run_id"] != data.get("run_id"):
                        return False, "raw sample belongs to a different run"
                    rows.append(row)
        except Exception as exc:
            return False, f"watchdog jsonl truncated/unreadable: {exc}"
        if len(rows) < min_samples:
            return False, f"watchdog jsonl too few rows={len(rows)} (< {min_samples})"
        if len(rows) != samples:
            return False, f"watchdog sample count mismatch: jsonl={len(rows)} summary={samples}"

        # Time-window binding (stale / partial / unfinalized / wrong-run)
        first_ts = float(rows[0]["ts"])
        last_ts = float(rows[-1]["ts"])
        if last_ts < first_ts:
            return False, f"watchdog jsonl timestamps non-monotonic: first={first_ts} last={last_ts}"
        if run_started_ts is not None and run_ended_ts is not None:
            sum_mtime = os.path.getmtime(path)
            if first_ts > run_ended_ts:
                return False, f"watchdog jsonl from later unrelated run: first_ts={first_ts} > ended_ts={run_ended_ts}"
            if last_ts <= run_started_ts:
                return False, f"watchdog jsonl stale (ended before run started): last_ts={last_ts} <= started_ts={run_started_ts}"
            if sum_mtime < run_ended_ts:
                return False, f"watchdog summary stale (mtime={sum_mtime:.2f} < ended_ts={run_ended_ts:.2f})"
            if first_ts > run_started_ts + 5.0:
                return False, f"watchdog jsonl partial start: first_ts={first_ts:.2f} > started_ts+5 ({run_started_ts + 5.0:.2f})"
            if last_ts < run_ended_ts:
                return False, f"watchdog jsonl unfinalized (stopped before run ended): last_ts={last_ts:.2f} < ended_ts={run_ended_ts:.2f}"

        # Recompute via pinned vram_watchdog.summarize to catch tampering/mismatch
        tools_dir = os.path.dirname(os.path.abspath(__file__))
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import vram_watchdog as _vw
        try:
            recomp = _vw.summarize(rows, logged_host_mib=data["logged_host_mib"])
        except (ValueError, KeyError, TypeError, IndexError, ArithmeticError) as exc:
            return False, f"invalid raw sample: {exc}"
        for key in req_fields:
            if recomp.get(key) != data.get(key):
                return False, f"watchdog summary mismatch on {key}: summary={data.get(key)!r} recomputed={recomp.get(key)!r}"

    return True, "VERIFIED_PASS"


def select_tasks(affected_only=False):
    """Return (oracle_ids, coding_tasks, run_longctx)."""
    oracle_ids = [
        "p1_factual",
        "p2_math",
        "p3_code",
        "p4_multiturn",
        "p5_needle_2k_swa",
        "p6_needle_8k_global",
        "p7_needle_16k_global",
    ]
    if affected_only:
        affected_coding = [
            t for t in CODING_TASKS if t["id"] in ("code_03_topo_sort", "code_09_decode_nested")
        ]
        return ["p1_factual"], affected_coding, False
    return oracle_ids, list(CODING_TASKS), True



def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify-watchdog-only", action="store_true", required=True)
    ap.add_argument("--run-meta", required=True)
    ap.add_argument("--watchdog-summary", required=True)
    ap.add_argument("--watchdog-jsonl", required=True)
    args = ap.parse_args()
    ok = False
    try:
        with open(args.run_meta, encoding="utf-8") as f:
            meta = _strict_json(f.read())
        if not isinstance(meta, dict) or not isinstance(meta.get("run_id"), str) or not meta["run_id"].strip():
            raise ValueError("missing run identity")
        if not finite(meta.get("started_ts")) or not finite(meta.get("ended_ts")):
            raise ValueError("missing time interval")
        ok, message = verify_watchdog_summary(args.watchdog_summary, args.watchdog_jsonl,
                                              meta["started_ts"], meta["ended_ts"], meta["run_id"])
    except (ValueError, OSError, OverflowError, TypeError) as exc:
        message = str(exc)
    print(json.dumps({"watchdog_state": "VERIFIED_PASS" if ok else "FAILED",
                      "watchdog_verified": ok, "watchdog_status": message}, indent=2))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
