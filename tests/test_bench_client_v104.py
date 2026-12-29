#!/usr/bin/env python3
"""Offline unit tests for bench_client_v104.py (synthetic + historical JSONLs).

CPU only. Historical receipts are optional and private. All HTTP is mocked.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from uuid import uuid4
from contextlib import redirect_stdout, redirect_stderr
from typing import Tuple

TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TEST_DIR.parent / "tools"))
import bench_client_v104 as bc

FIXTURES = TEST_DIR / "fixtures"
V102_DIR = FIXTURES / "v10-2-bench-2026-12-28"
V103_DIR = FIXTURES / "v10-3-bench-2026-12-28"

HISTORICAL_JSONLS = [
    V102_DIR / "armA_v101_out.jsonl",
    V102_DIR / "armB_v102_out.jsonl",
    V102_DIR / "armC_v102_bs_t1_out.jsonl",
    V103_DIR / "armA_v101_out.jsonl",
    V103_DIR / "armB_v103_w2_out.jsonl",
    V103_DIR / "armA_v101_cool_out.jsonl",
    V103_DIR / "armB2_v103_w2_ahead2_out.jsonl",
    V103_DIR / "armC_v103_w2_p4_out.jsonl",
]


class _ScratchTempMixin:
    def setUp(self) -> None:
        self._tmp_root = Path(tempfile.mkdtemp(prefix=".utmp_"))

    def tearDown(self) -> None:
        shutil.rmtree(self._tmp_root, ignore_errors=True)


class TestP1FactualValidator(unittest.TestCase):
    VALID_P1 = (
        "The Moon always shows roughly the same face to Earth because it is tidally locked: "
        "Earth's gravitational pull exerted tidal forces that slowed the Moon's spin until its "
        "rotation period on its axis matched its orbital period around Earth (about 27.3 days), "
        "keeping the same hemisphere facing us apart from slight libration."
    )

    def test_p1_valid_concise_paragraph_passes(self) -> None:
        res = bc.validate_p1_factual(self.VALID_P1, finish_reason="stop")
        self.assertTrue(res["passed"], res)
        self.assertEqual(res["reasons"], [])
        self.assertTrue(all(res["details"]["pillars"].values()))

    def test_p1_rejects_empty_and_whitespace_never_unconditional_true(self) -> None:
        for bad in ("", "   \n\t  "):
            res = bc.validate_p1_factual(bad, finish_reason="stop")
            self.assertFalse(res["passed"])
            self.assertIn("empty_content", res["reasons"])

    def test_p1_rejects_clipped_length_and_incomplete_sentence(self) -> None:
        clipped_mid = (
            "The Moon always shows roughly the same face to Earth because it is tidally locked: "
            "Earth's gravitational pull slowed its rotation period to match its orbital period around"
        )
        res_clip = bc.validate_p1_factual(clipped_mid, finish_reason="length")
        self.assertFalse(res_clip["passed"])
        self.assertIn("clipped_finish_reason_length", res_clip["reasons"])
        self.assertIn("p1_incomplete_sentence_ending", res_clip["reasons"])

        # Even if text ends with a period, finish_reason="length" must still fail
        res_len = bc.validate_p1_factual(self.VALID_P1, finish_reason="length")
        self.assertFalse(res_len["passed"])
        self.assertIn("clipped_finish_reason_length", res_len["reasons"])

        # Missing finish_reason in live mode must fail
        res_none = bc.validate_p1_factual(self.VALID_P1, finish_reason=None, require_finish_reason=True)
        self.assertFalse(res_none["passed"])
        self.assertIn("missing_finish_reason", res_none["reasons"])

    def test_p1_rejects_deceptive_short_or_offtopic_or_refusal(self) -> None:
        for bad in (
            "Tidally locked.",
            "I cannot answer why the Moon shows the same face to Earth because I am not sure.",
            "The ocean tides rise and fall twice each day near coastal observatories due to wind and weather patterns across the globe.",
        ):
            res = bc.validate_p1_factual(bad, finish_reason="stop")
            self.assertFalse(res["passed"], f"Expected failure for: {bad}")

    def test_p1_rejects_no_rotation_misconception_but_allows_negated_correction(self) -> None:
        wrong = (
            "The Moon always shows the same face to Earth because it is tidally locked by gravity "
            "and the Moon does not rotate at all while moving along its orbit in the same period."
        )
        res_wrong = bc.validate_p1_factual(wrong, finish_reason="stop")
        self.assertFalse(res_wrong["passed"])
        self.assertIn("p1_factual_misconception", res_wrong["reasons"])

        nuanced = (
            "The Moon shows the same face to Earth not because it does not rotate, but because it is "
            "tidally locked: Earth's gravitational tidal forces synchronized its axial rotation period "
            "to match its orbital period around Earth."
        )
        res_ok = bc.validate_p1_factual(nuanced, finish_reason="stop")
        self.assertTrue(res_ok["passed"], res_ok)

    def test_p1_rejects_missing_orbit_or_missing_tidal_mechanism_or_multi_paragraph(self) -> None:
        no_orbit = (
            "The Moon shows roughly the same face to Earth because it is tidally locked: "
            "Earth's gravitational pull slowed the Moon's rotation until the same hemisphere "
            "always stays pointed toward Earth over time."
        )
        r1 = bc.validate_p1_factual(no_orbit, finish_reason="stop")
        self.assertFalse(r1["passed"])
        self.assertIn("p1_missing_orbit_term", r1["reasons"])

        no_tidal = (
            "The Moon always shows the same face to Earth because its axial rotation period "
            "happens to equal its orbital period around Earth at roughly 27.3 days."
        )
        r2 = bc.validate_p1_factual(no_tidal, finish_reason="stop")
        self.assertFalse(r2["passed"])
        self.assertIn("p1_missing_tidal_gravitational_mechanism", r2["reasons"])

        multi_para = self.VALID_P1 + "\n\nSecond paragraph discussing libration in detail."
        r3 = bc.validate_p1_factual(multi_para, finish_reason="stop")
        self.assertFalse(r3["passed"])
        self.assertIn("p1_not_single_paragraph", r3["reasons"])


class TestP2MathValidator(unittest.TestCase):
    def test_p2_valid_latex_boxed_plain_tuple_and_chained_formats_pass(self) -> None:
        samples = [
            r"Multiply: $(abc)^2=57600 \implies V=240$. \[\boxed{a=6,\quad b=4,\quad c=10,\quad V=240}\]",
            "Given a*b=24, b*c=40, a*c=60. Therefore a = 6, b = 4, c = 10, and volume V = 240.",
            "Step 1: V = abc = sqrt(57600) = 240\nStep 2: c = 240/24 = 10\nStep 3: b = 240/60 = 4\nStep 4: a = 240/40 = 6",
            "The dimensions are (a, b, c) = (6, 4, 10) and the volume of the box is 240 cubic units.",
            "- a = 6.0\n- b = 4.0\n- c = 10.0\n- Volume: 240.0",
        ]
        for text in samples:
            res = bc.validate_p2_math(text, finish_reason="stop")
            self.assertTrue(res["passed"], f"Failed valid p2 sample: {text}\n{res}")

    def test_p2_rejects_deceptive_substring_240_alone_and_2400(self) -> None:
        for bad in (
            "240",
            "The answer involves 240.",
            "a = 6, b = 4, c = 10, V = 2400",
            "a = 60, b = 4, c = 10, V = 240",
            "V = 240",
        ):
            res = bc.validate_p2_math(bad, finish_reason="stop")
            self.assertFalse(res["passed"], f"Should reject deceptive p2: {bad}")

    def test_p2_rejects_swapped_sides_and_wrong_factorization(self) -> None:
        for bad in (
            "a = 4, b = 6, c = 10, V = 240",
            "a = 10, b = 4, c = 6, V = 240",
            "a = 2, b = 12, c = 10, V = 240",
            r"\boxed{a=4,\quad b=6,\quad c=10,\quad V=240}",
        ):
            res = bc.validate_p2_math(bad, finish_reason="stop")
            self.assertFalse(res["passed"], f"Should reject swapped/wrong sides: {bad}")

    def test_p2_rejects_negative_roots_and_negation(self) -> None:
        for bad in (
            "a = -6, b = -4, c = -10, V = 240",
            "a = 6, b = 4, c = 10, V != 240",
            "a = 6, b = 4, c = 10, volume is not 240",
            "Cannot solve: a = 6, b = 4, c = 10, V = 240",
        ):
            res = bc.validate_p2_math(bad, finish_reason="stop")
            self.assertFalse(res["passed"], f"Should reject negative/negated p2: {bad}")

    def test_p2_does_not_misparse_product_equations_ab_bc_ac(self) -> None:
        only_given = "Given a*b = 24, b*c = 40, a*c = 60, so (abc)^2 = 57600 and V = 240."
        res = bc.validate_p2_math(only_given, finish_reason="stop")
        self.assertFalse(res["passed"])
        self.assertEqual(res["details"]["all_assignments"]["a"], [])
        self.assertEqual(res["details"]["all_assignments"]["b"], [])
        self.assertEqual(res["details"]["all_assignments"]["c"], [])
        self.assertEqual(res["details"]["all_assignments"]["V"], ["240"])

    def test_p2_rejects_wrong_boxed_answer_even_if_earlier_text_had_correct_values(self) -> None:
        tricky = r"Earlier work gave a=6, b=4, c=10, V=240, so final answer is \boxed{a=5, b=4, c=12, V=240}."
        res = bc.validate_p2_math(tricky, finish_reason="stop")
        self.assertFalse(res["passed"])
        self.assertTrue(any("p2_wrong_boxed_" in r for r in res["reasons"]))

    def test_p2_rejects_empty_and_clipped_length_without_all_four_values(self) -> None:
        r_empty = bc.validate_p2_math("", finish_reason="length")
        self.assertFalse(r_empty["passed"])
        self.assertIn("empty_content", r_empty["reasons"])
        self.assertIn("clipped_length_empty", r_empty["reasons"])

        clipped = "Multiply: (abc)^2 = 57600, so V = 240. Next c = 240/24 = 10, b ="
        r_clip = bc.validate_p2_math(clipped, finish_reason="length")
        self.assertFalse(r_clip["passed"])
        self.assertIn("clipped_finish_reason_length", r_clip["reasons"])
        self.assertIn("p2_missing_a", r_clip["reasons"])
        self.assertIn("p2_missing_b", r_clip["reasons"])

    def test_p2_rejects_unclosed_boxed(self) -> None:
        unclosed = r"Final: \boxed{a=6, b=4, c=10, V=240"
        res = bc.validate_p2_math(unclosed, finish_reason="stop")
        self.assertFalse(res["passed"])
        self.assertIn("p2_unclosed_boxed", res["reasons"])


# Known literals only. No saved row, client response or external file supplies test code.
_FIXED_POSITIVES = (
    '```cpp\nuint32_t rotl32(uint32_t x, unsigned r) {\n    r &= 31u;\n    return r == 0u ? x : (x << r) | (x >> (32u - r));\n}\n```\n\nIt masks `r` to 0..31 and guards zero so no shift triggers UB.',
    '```cpp\nuint32_t rotl32(uint32_t x, unsigned r) {\n    r %= 32u;\n    if (r == 0u) return x;\n    return (x << r) | (x >> (32u - r));\n}\n```\n\nReduces `r` modulo 32 and returns `x` unchanged when `r == 0`.',
    '```cpp\n#include <bit>\n#include <cstdint>\nuint32_t rotl32(uint32_t x, unsigned r) {\n    return std::rotl(x, static_cast<int>(r & 31u));\n}\n```\n\nUses C++20 `std::rotl` with `r` masked modulo 32 to guarantee UB-free rotation.',
    '```cpp\nuint32_t rotl32(uint32_t x, unsigned r) {\n    unsigned s = r & 31u;\n    return (x << s) | (x >> ((-s) & 31u));\n}\n```\n\nMasking both shift amounts by 31 keeps every shift strictly in 0..31 without branches.',
)
_FIXED_NEGATIVES = (
    ('```cpp\nuint32_t rotl32(uint32_t x, unsigned r) {\n    r &= 31u;\n    return (x << r) | (x >> (32u - r));\n}\n```\n\nMasks r modulo 32 and combines both shifts.', 'undefined'),
    ('```cpp\nuint32_t rotl32(uint32_t x, unsigned r) {\n    if (r == 0u) return x;\n    return (x << r) | (x >> (32u - r));\n}\n```\n\nGuards zero but forgets to reduce r >= 32.', 'undefined'),
    ('```cpp\nuint32_t rotl32(uint32_t x, unsigned r) {\n    r &= 31u;\n    return r == 0u ? x : (x >> r) | (x << (32u - r));\n}\n```\n\nRotates the bits safely without undefined behavior.', 'wrong'),
    ('```cpp\nuint32_t rotl32(uint32_t x, unsigned r) { return x <<< r; }\n```\nBroken syntax.', 'compile'),
    ('```cpp\nint rotl32(uint32_t x, unsigned r) {\n    r &= 31u; return r ? int((x << r) | (x >> (32u - r))) : int(x);\n}\n```\nReturns int instead of uint32_t.', 'compile'),
    ('```cpp\n#define rotl32(x, r) (((r) & 31u) ? (((x) << ((r) & 31u)) | ((x) >> (32u - ((r) & 31u)))) : (x))\n```\nUses a macro instead of a C++ function.', 'compile'),
)
REQUIRED_ROTL32_SHIFTS: Tuple[int, ...] = (0, 1, 31, 32, 33, 64, 999)
ROTL32_TEST_VALUES: Tuple[int, ...] = (
    0x00000000,
    0x00000001,
    0x80000000,
    0x12345678,
    0xDEADBEEF,
    0xF00DCAFE,
    0xA5A55A5A,
    0xFFFFFFFF,
)

def _build_rotl32_harness_cpp(extracted_code: str) -> str:
    shifts_csv = ", ".join(f"{s}u" for s in REQUIRED_ROTL32_SHIFTS)
    vals_csv = ", ".join(f"0x{v:08X}u" for v in ROTL32_TEST_VALUES)
    return f"""#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>

// --- Fixed test implementation ---
{extracted_code}
// --- End fixed implementation ---

static uint32_t t069_ref_rotl32(uint32_t x, unsigned r) {{
    unsigned s = r & 31u;
    if (s == 0u) return x;
    return (x << s) | (x >> (32u - s));
}}

int main() {{
    // Enforce real C++ function signature rotl32(uint32_t, unsigned) -> uint32_t (rejects macros/wrong types)
    uint32_t (*t069_fn_ptr)(uint32_t, unsigned) = &rotl32;
    (void)t069_fn_ptr;
    using RetT = decltype(rotl32(uint32_t{{0}}, unsigned{{0}}));
    static_assert(std::is_same<RetT, uint32_t>::value, "rotl32 must return uint32_t");

    const unsigned shifts[] = {{{shifts_csv}}};
    const uint32_t vals[] = {{{vals_csv}}};

    int total = 0;
    for (uint32_t x : vals) {{
        for (unsigned r : shifts) {{
            volatile uint32_t vx = x;
            volatile unsigned vr = r;
            uint32_t got = rotl32(vx, vr);
            uint32_t exp = t069_ref_rotl32(x, r);
            if (got != exp) {{
                std::fprintf(stderr, "MISMATCH x=0x%08X r=%u got=0x%08X exp=0x%08X\\n",
                             x, r, got, exp);
                return 2;
            }}
            ++total;
        }}
    }}
    std::printf("OK %d\\n", total);
    return 0;
}}
"""


@unittest.skipUnless(os.environ.get("N2_TEST_TRUSTED_ROTATIONS") == "1",
                     "fixed C++ fixture self-test requires explicit opt-in")
class TestTrustedRotationFixtures(_ScratchTempMixin, unittest.TestCase):
    def test_reviewed_literals_with_ubsan(self):
        """Only these ten fixed strings enter this test-only compiler."""
        import subprocess

        compiler = shutil.which("clang++") or shutil.which("g++")
        if not compiler:
            self.skipTest("C++20 compiler with UBSan required")
        variants = [(x, "valid") for x in _FIXED_POSITIVES] + list(_FIXED_NEGATIVES)
        for i, (text, expected) in enumerate(variants):
            with self.subTest(case=i, expected=expected):
                # Select literal source from this test. Do not consult any answer parser.
                code = text.split("```cpp\n", 1)[1].split("```", 1)[0]
                src = self._tmp_root / f"fixed-{i}.cpp"
                binary = self._tmp_root / f"fixed-{i}"
                src.write_text(_build_rotl32_harness_cpp(code), encoding="utf-8")
                compiled = subprocess.run(
                    [compiler, "-std=c++20", "-O1", "-fsanitize=undefined",
                     "-fno-sanitize-recover=all", str(src), "-o", str(binary)],
                    cwd=self._tmp_root, capture_output=True, text=True, timeout=20,
                )
                if expected == "compile":
                    self.assertNotEqual(compiled.returncode, 0)
                    continue
                self.assertEqual(compiled.returncode, 0, compiled.stderr)
                checked = subprocess.run(
                    [str(binary)], env=dict(os.environ, UBSAN_OPTIONS="abort_on_error=0:halt_on_error=1:exitcode=42:print_stacktrace=0"),
                    cwd=self._tmp_root, capture_output=True, text=True, timeout=5,
                )
                if expected == "valid":
                    self.assertEqual(checked.returncode, 0)
                    self.assertEqual(checked.stdout.strip(), "OK 56")
                elif expected == "wrong":
                    self.assertEqual(checked.returncode, 2)
                    self.assertIn("MISMATCH", checked.stderr)
                else:
                    self.assertEqual(checked.returncode, 42)
                    self.assertIn("runtime error", checked.stderr)


class TestP3CodeValidator(_ScratchTempMixin, unittest.TestCase):
    def test_p3_valid_variants_remain_unscored(self):
        for text in _FIXED_POSITIVES:
            result = bc.validate_p3_code(text)
            self.assertFalse(result["scorable"] or result["passed"])
            self.assertTrue(result["details"]["extracted"])
            self.assertFalse(result["details"]["executed"])
            self.assertEqual(result["reasons"], ["p3_unscored_no_execution"])

    def test_p3_rejects_deceptive_substring_refusal_and_missing_definition(self) -> None:
        for bad in (
            "I cannot write rotl32 right now.",
            "rotl32 is a 32-bit rotate-left operation.",
            "```cpp\n// rotl32 placeholder\n```\nThis mentions rotl32 without defining it.",
        ):
            res = bc.validate_p3_code(bad, finish_reason="stop", tmp_dir=str(self._tmp_root))
            self.assertFalse(res["passed"], f"Should reject deceptive p3: {bad}")

    def test_p3_static_diagnostics(self):
        forbidden = (
            "```cpp\n#include <cstdlib>\nuint32_t rotl32(uint32_t x, unsigned r) {\n"
            "    std::system(\"echo nope\"); return x;\n"
            "}\n```\nDisallowed include and system call."
        )
        r3 = bc.validate_p3_code(forbidden, finish_reason="stop", tmp_dir=str(self._tmp_root))
        self.assertFalse(r3["passed"])
        self.assertIn("p3_disallowed_include:cstdlib", r3["reasons"])
        self.assertIn("p3_forbidden_cpp_construct", r3["reasons"])

    def test_p3_rejects_unclosed_fence_clipped_explanation_and_length_finish_reason(self) -> None:
        unclosed = (
            "```cpp\nuint32_t rotl32(uint32_t x, unsigned r) {\n"
            "    r &= 31u;\n    return r == 0u ? x : (x << r) | (x >> (32u - r));\n"
        )
        r1 = bc.validate_p3_code(unclosed, finish_reason="length", tmp_dir=str(self._tmp_root))
        self.assertFalse(r1["passed"])
        self.assertIn("clipped_finish_reason_length", r1["reasons"])
        self.assertIn("p3_unclosed_code_fence", r1["reasons"])

        clipped_expl = (
            "```cpp\nuint32_t rotl32(uint32_t x, unsigned r) {\n"
            "    r &= 31u;\n    return r == 0u ? x : (x << r) | (x >> (32u - r));\n}\n```\n"
            "It masks r modulo 32 so every shift is"
        )
        r2 = bc.validate_p3_code(clipped_expl, finish_reason="length", tmp_dir=str(self._tmp_root))
        self.assertFalse(r2["passed"])
        self.assertIn("clipped_finish_reason_length", r2["reasons"])
        self.assertIn("p3_clipped_explanation_sentence", r2["reasons"])

    def test_generated_code_never_runs_on_capture_or_replay(self):
        from unittest.mock import patch
        spec = next(sp for sp in bc.build_default_prompts() if sp.prompt_id == "p3_code")
        body = {"id": "opaque", "model": bc.DEFAULT_MODEL,
                "choices": [{"index": 0, "message": {"content": _FIXED_POSITIVES[0]},
                             "finish_reason": "stop"}],
                "timings": {"predicted_n": 42}}
        source = self._tmp_root / "capture.jsonl"
        report = self._tmp_root / "summary.json"
        # Even the test-only opt-in and a legacy compiler path cannot enable the client.
        with patch.dict(os.environ, N2_TEST_TRUSTED_ROTATIONS="1"), \
                patch("subprocess.Popen", side_effect=AssertionError("attempted code execution")) as popen, \
                patch("os.system", side_effect=AssertionError("attempted shell execution")) as system, \
                patch("shutil.which", side_effect=AssertionError("attempted compiler discovery")), \
                redirect_stdout(io.StringIO()):
            rows = bc.run_benchmark(
                port=18194, arm="test", skip_warmup=True, prompt_specs=[spec], out_path=source,
                opener=lambda *a, **kw: _FakeHTTPResponse(json.dumps(body).encode()),
                cpp_compiler="/usr/bin/c++",
            )
            self.assertFalse(rows[0]["pass"] or rows[0]["validation"]["scorable"])
            forged = dict(rows[0], validation={"passed": True, "scorable": True}, hit=True)
            forged["pass"] = True
            forged["cpp_compiler"] = "/usr/bin/c++"
            grade = bc.regrade_row(forged, cpp_compiler="/usr/bin/c++")
            self.assertFalse(grade["strict_pass"] or grade["fully_certified"] or grade["scorable"])
            self.assertFalse(grade["hit_vs_pass_disagreement"])
            self.assertTrue(grade["old_hit"])
            self.assertEqual(bc.main(["--regrade-json-out", str(report), "--regrade", str(source)]), 0)
            rep = json.loads(report.read_text())["reports"][0]
            self.assertEqual((rep["strict_pass_count"], rep["scorable_count"], rep["unscored_count"]), (0, 0, 1))
            self.assertFalse(popen.called or system.called)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                bc.parse_args(["--cpp-compiler", "/usr/bin/c++"])
            self.assertEqual(error.exception.code, 2)

    def test_private_output_does_not_truncate_existing_file(self):
        output = self._tmp_root / "rows.jsonl"
        with bc._open_private_output(output) as f:
            f.write("original")
        if os.name == "posix":
            self.assertEqual(output.stat().st_mode & 0o077, 0)
        with self.assertRaises(FileExistsError):
            bc._open_private_output(output)
        self.assertEqual(output.read_text(), "original")

    def test_ambiguous_saved_json_is_rejected(self):
        source = self._tmp_root / "bad.jsonl"
        for bad in ('{"content":"a","content":"b"}', '{"nested":{"id":1,"id":2}}', 'null',
                    '{"score":NaN}', '{"score":1e999}', '{"answer":"\\ud800"}'):
            source.write_text("\n" + bad + "\n")
            with self.assertRaisesRegex(ValueError, "Invalid JSONL object on line 2"):
                bc.regrade_jsonl(source)

    def test_bad_nonstream_measurements_cannot_pass(self):
        for extra in ({"timings": {"draft_n": 2, "draft_n_accepted": 3}},
                      {"usage": {"completion_tokens": 5, "prompt_tokens": 4, "total_tokens": 8}},
                      {"timings": {"predicted_n": True}}, {"timings": {"predicted_ms": -1}}):
            data = {"choices": [{"index": 0, "finish_reason": "stop",
                                  "message": {"content": "AMBER-FALCON-7319"}}], **extra}
            row = bc.call_completion("http://example.invalid", "fixture", opener=lambda *a, **kw:
                                     _FakeHTTPResponse(json.dumps(data).encode()))
            self.assertEqual(row["nonstream_status"], "invalid")
            self.assertEqual(row["error"], "invalid_nonstream_metadata")
            self.assertEqual(row["content"], "")


class TestNeedleValidators(unittest.TestCase):
    def test_needles_valid_exact_and_direct_sentence_pass(self) -> None:
        cases = [
            ("p5_2k", "AMBER-FALCON-7319"),
            ("p5_2k", "The archival code is AMBER-FALCON-7319."),
            ("p5_2k", "**AMBER-FALCON-7319**"),
            ("p6_8k", "COBALT-RIDGE-4826"),
            ("p6_8k", "Beacon ID: `COBALT-RIDGE-4826`."),
            ("p7_14.3k", "VERDIGRIS-PIER-9054"),
            ("p7_14.3k", "The harbor seal is VERDIGRIS-PIER-9054."),
        ]
        for pid, content in cases:
            res = bc.validate_response(pid, content, finish_reason="stop")
            self.assertTrue(res["passed"], f"Expected pass for {pid}: {content!r} -> {res}")

    def test_needles_reject_empty_and_clipped_length(self) -> None:
        r_empty = bc.validate_response("p7_14.3k", "", finish_reason="length")
        self.assertFalse(r_empty["passed"])
        self.assertIn("empty_content", r_empty["reasons"])
        self.assertIn("clipped_length_empty", r_empty["reasons"])

        r_partial = bc.validate_response("p7_14.3k", "VERDIGRIS-PIER-90", finish_reason="length")
        self.assertFalse(r_partial["passed"])
        self.assertIn("clipped_finish_reason_length", r_partial["reasons"])
        self.assertIn("needle_missing", r_partial["reasons"])

        r_len = bc.validate_response("p5_2k", "AMBER-FALCON-7319", finish_reason="length")
        self.assertFalse(r_len["passed"])
        self.assertIn("clipped_finish_reason_length", r_len["reasons"])

    def test_needles_reject_deceptive_substrings_extra_chars_and_case_mismatch(self) -> None:
        bad_cases = [
            ("p5_2k", "AMBER-FALCON-73190", "needle_deceptive_substring_boundary"),
            ("p5_2k", "XAMBER-FALCON-7319", "needle_deceptive_substring_boundary"),
            ("p5_2k", "AMBER-FALCON-7319-ALT", "needle_deceptive_substring_boundary"),
            ("p6_8k", "cobalt-ridge-4826", "needle_case_mismatch"),
            ("p7_14.3k", "VERDIGRIS-PIER-9055", "needle_missing"),
        ]
        for pid, content, expected_reason in bad_cases:
            res = bc.validate_response(pid, content, finish_reason="stop")
            self.assertFalse(res["passed"], f"Expected fail for {pid}: {content!r}")
            self.assertIn(expected_reason, res["reasons"])

    def test_needles_reject_negation_competing_codes_and_filler_echo(self) -> None:
        r_neg = bc.validate_response("p5_2k", "The archival code is not AMBER-FALCON-7319.", finish_reason="stop")
        self.assertFalse(r_neg["passed"])
        self.assertIn("needle_negation_or_refusal", r_neg["reasons"])

        r_multi = bc.validate_response(
            "p6_8k", "COBALT-RIDGE-4826 or COBALT-RIDGE-9999", finish_reason="stop"
        )
        self.assertFalse(r_multi["passed"])
        self.assertTrue(any(r.startswith("needle_competing_codes:") for r in r_multi["reasons"]))

        r_echo = bc.validate_response(
            "p7_14.3k",
            "The coastal observatory logs barometer readings. Note: harbor seal is VERDIGRIS-PIER-9054.",
            finish_reason="stop",
        )
        self.assertFalse(r_echo["passed"])
        self.assertIn("needle_prompt_filler_echo", r_echo["reasons"])


class _FakeHTTPResponse:
    def __init__(self, body_bytes: bytes) -> None:
        self._buf = io.BytesIO(body_bytes)

    def read(self) -> bytes:
        return self._buf.read()

    def __iter__(self):
        return iter(self._buf)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _StepClock:
    def __init__(self, times):
        self._times = list(times)
        self._idx = 0

    def __call__(self) -> float:
        val = self._times[min(self._idx, len(self._times) - 1)]
        self._idx += 1
        return val


class TestClientTransportDurabilityAndStreaming(_ScratchTempMixin, unittest.TestCase):
    def _sample_valid_answers(self) -> dict[str, tuple[str, str]]:
        # p1 content intentionally > 400 chars with a unique middle sentinel to verify NO truncation
        p1_full = (
            "The Moon always shows roughly the same face to Earth because it is tidally locked: "
            "Earth's strong gravitational pull raised tidal bulges in the young Moon and exerted "
            "persistent tidal torque over millions of years [UNIQUE-MIDDLE-SENTINEL-T069], "
            "gradually slowing the Moon's axial spin until its rotation period matched its orbital "
            "period around Earth (about 27.3 days), keeping the same hemisphere oriented toward us "
            "except for modest libration."
        )
        p2_full = (
            "Multiply the three pairwise equations: (abc)^2 = 24 * 40 * 60 = 57600. "
            "Since a, b, c > 0, V = abc = 240. Dividing gives c = 240/24 = 10, b = 240/60 = 4, "
            "and a = 240/40 = 6. Therefore \\boxed{a=6,\\quad b=4,\\quad c=10,\\quad V=240}."
        )
        p3_full = (
            "```cpp\nuint32_t rotl32(uint32_t x, unsigned r) {\n"
            "    r &= 31u;\n"
            "    return r == 0u ? x : (x << r) | (x >> (32u - r));\n"
            "}\n```\n\nIt masks `r` to 0..31 and special-cases `r == 0` so all shifts avoid UB."
        )
        return {
            "p1_factual": (p1_full, "Reasoning about Moon tidal locking and synchronous rotation."),
            "p2_math": (p2_full, "Reasoning: 24*40*60=57600, sqrt=240, sides 6,4,10."),
            "p3_code": (p3_full, "Reasoning: guard r==0 and mask r&31u to prevent shift UB."),
            "p5_2k": ("AMBER-FALCON-7319", "Found archival code AMBER-FALCON-7319."),
            "p6_8k": ("COBALT-RIDGE-4826", "Found beacon ID COBALT-RIDGE-4826."),
            "p7_14.3k": ("VERDIGRIS-PIER-9054", "Found harbor seal VERDIGRIS-PIER-9054."),
        }

    def test_non_streaming_captures_full_fields_and_durable_flush_fsync_per_row(self) -> None:
        answers = self._sample_valid_answers()
        prompts = bc.build_default_prompts()
        by_prompt_text = {sp.prompt: sp.prompt_id for sp in prompts}
        fsync_fds: list[int] = []
        seen_requests: list[dict] = []

        def fake_opener(req, timeout=300):
            payload = json.loads(req.data.decode("utf-8"))
            seen_requests.append(payload)
            msg_text = payload["messages"][0]["content"]
            if msg_text == "Say ok.":
                body = {
                    "id": "warm-1",
                    "model": "neutrino-2",
                    "choices": [{"index": 0, "message": {"content": "ok"}, "finish_reason": "stop"}],
                    "timings": {"prompt_n": 4, "predicted_n": 1},
                }
                return _FakeHTTPResponse(json.dumps(body).encode("utf-8"))

            pid = by_prompt_text[msg_text]
            content, reasoning = answers[pid]
            body = {
                "id": f"resp-{pid}",
                "model": "neutrino-2",
                "choices": [{
                    "index": 0,
                    "message": {"content": content, "reasoning_content": reasoning},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 50, "completion_tokens": 42, "total_tokens": 92},
                "timings": {
                    "prompt_n": 50,
                    "prompt_ms": 500.0,
                    "prompt_per_second": 100.0,
                    "predicted_n": 42,
                    "predicted_ms": 1400.0,
                    "predicted_per_second": 30.0,
                    "draft_n": 30,
                    "draft_n_accepted": 21,
                },
            }
            return _FakeHTTPResponse(json.dumps(body).encode("utf-8"))

        out_jsonl = self._tmp_root / "v104_nonstream.jsonl"
        rows = bc.run_benchmark(
            port=18194,
            out_path=out_jsonl,
            arm="arm_test_v104",
            stream=False,
            run_id="run-fixed-01",
            tmp_dir=str(self._tmp_root),
            opener=fake_opener,
            fsync_fn=lambda fd: (fsync_fds.append(fd), os.fsync(fd)),
        )

        # Warmup + 6 prompts = 7 HTTP calls; 6 durable JSONL rows -> 6 fsync calls
        self.assertEqual(len(seen_requests), 7)
        self.assertEqual(len(rows), 6)
        self.assertEqual(len(fsync_fds), 6)

        disk_rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(disk_rows), 6)
        for row, spec in zip(disk_rows, prompts):
            self.assertEqual(row["schema_version"], "bench_client_v104")
            self.assertEqual(row["run_id"], "run-fixed-01")
            self.assertEqual(row["prompt_id"], spec.prompt_id)
            self.assertEqual(row["name"], spec.prompt_id)
            self.assertEqual(row["prompt_sha256"], spec.prompt_sha256)
            self.assertEqual(row["max_tokens"], spec.max_tokens)
            self.assertEqual(row["finish_reason"], "stop")
            self.assertTrue(row["started_at_utc"].endswith("Z"))
            self.assertTrue(row["finished_at_utc"].endswith("Z"))
            self.assertFalse(row["stream"])
            self.assertIsNone(row["ttft_s"])
            self.assertIsNone(row["decode_wall_s"])
            self.assertEqual(row["content"], answers[spec.prompt_id][0])
            self.assertEqual(row["reasoning_content"], answers[spec.prompt_id][1])
            self.assertEqual(row["pass"], spec.prompt_id != "p3_code")
            if spec.prompt_id == "p3_code":
                self.assertFalse(row["validation"]["scorable"])
            self.assertNotIn("hit", row)  # v104 writes strict 'pass', never legacy 'hit'

        # Verify middle sentinel of p1 (>400 chars) survived untruncated!
        self.assertIn("UNIQUE-MIDDLE-SENTINEL-T069", disk_rows[0]["content"])
        self.assertGreater(len(disk_rows[0]["content"]), 380)

        # Only five text answers are automatically scorable.
        rep = bc.regrade_jsonl(out_jsonl, tmp_dir=str(self._tmp_root))
        self.assertIsNone(rep["old_hit_count"])
        self.assertEqual(rep["scorable_count"], 5)
        self.assertEqual(rep["unscored_count"], 1)
        self.assertEqual(rep["strict_pass_count"], 5)
        self.assertEqual(rep["fully_certified_count"], 5)

    def test_streaming_separates_ttft_reasoning_content_and_decode_wall(self) -> None:
        sse_lines = [
            "data: " + json.dumps({
                "id": "cmpl-sse-1",
                "model": "neutrino-2",
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }),
            "",
            "data: " + json.dumps({
                "id": "cmpl-sse-1",
                "model": "neutrino-2",
                "choices": [{"index": 0, "delta": {"reasoning_content": "Checking code... "}, "finish_reason": None}],
            }),
            "",
            "data: " + json.dumps({
                "id": "cmpl-sse-1",
                "model": "neutrino-2",
                "choices": [{"index": 0, "delta": {"content": "AMBER-"}, "finish_reason": None}],
            }),
            "",
            "data: " + json.dumps({
                "id": "cmpl-sse-1",
                "model": "neutrino-2",
                "choices": [{"index": 0, "delta": {"content": "FALCON-7319"}, "finish_reason": None}],
            }),
            "",
            "data: " + json.dumps({
                "id": "cmpl-sse-1",
                "model": "neutrino-2",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2336, "completion_tokens": 12, "total_tokens": 2348},
                "timings": {
                    "prompt_n": 2336,
                    "prompt_ms": 2500.0,
                    "prompt_per_second": 93.44,
                    "predicted_n": 12,
                    "predicted_ms": 500.0,
                    "predicted_per_second": 24.0,
                    "draft_n": 10,
                    "draft_n_accepted": 6,
                },
            }),
            "",
            "data: [DONE]",
            "",
        ]
        sse_bytes = ("\n".join(sse_lines) + "\n").encode("utf-8")

        # Monotonic clock ticks:
        # t0=100.0, role_chunk=101.0 (empty delta), reasoning_chunk=102.5 (TTFT=2.5s),
        # content1=103.0 (TTFT_content=3.0s), content2=103.4, stop_chunk=103.8, t_end=104.0
        clock = _StepClock([100.0, 101.0, 102.5, 103.0, 103.4, 103.8, 104.0])
        captured_payload = {}

        def fake_opener(req, timeout=300):
            captured_payload.update(json.loads(req.data.decode("utf-8")))
            return _FakeHTTPResponse(sse_bytes)

        res = bc.call_completion(
            "http://127.0.0.1:18194/v1/chat/completions",
            "prompt text",
            max_tokens=128,
            stream=True,
            opener=fake_opener,
            clock=clock,
        )

        self.assertTrue(captured_payload["stream"])
        self.assertEqual(captured_payload["stream_options"], {"include_usage": True})
        self.assertTrue(res["stream"])
        self.assertTrue(res["stream_done_seen"])
        self.assertEqual(res["stream_chunk_count"], 5)
        self.assertEqual(res["finish_reason"], "stop")
        self.assertEqual(res["content"], "AMBER-FALCON-7319")
        self.assertEqual(res["reasoning_content"], "Checking code... ")
        self.assertAlmostEqual(res["elapsed_s"], 4.0, places=4)
        self.assertAlmostEqual(res["ttft_s"], 2.5, places=4)
        self.assertAlmostEqual(res["ttft_reasoning_s"], 2.5, places=4)
        self.assertAlmostEqual(res["ttft_content_s"], 3.0, places=4)
        self.assertAlmostEqual(res["decode_wall_s"], 1.5, places=4)
        self.assertAlmostEqual(res["ttft_s"] + res["decode_wall_s"], res["elapsed_s"], places=4)

        val = bc.validate_response("p5_2k", res["content"], finish_reason=res["finish_reason"])
        self.assertTrue(val["passed"], val)

    def test_streaming_truncated_eof_without_done_fails_validation(self) -> None:
        sse_lines = [
            "data: " + json.dumps({
                "id": "cmpl-trunc",
                "model": "neutrino-2",
                "choices": [{"index": 0, "delta": {"content": "AMBER-FALCON-7319"}, "finish_reason": None}],
            }),
        ]
        clock = _StepClock([10.0, 11.0, 11.5])
        res = bc.call_completion(
            "http://127.0.0.1:18194/v1/chat/completions",
            "prompt text",
            max_tokens=128,
            stream=True,
            opener=lambda req, timeout=300: _FakeHTTPResponse(("\n".join(sse_lines) + "\n").encode("utf-8")),
            clock=clock,
        )
        self.assertFalse(res["stream_done_seen"])
        self.assertEqual(res["finish_reason"], "stream_truncated")
        val = bc.validate_response("p5_2k", res["content"], finish_reason=res["finish_reason"])
        self.assertFalse(val["passed"])
        self.assertIn("unexpected_finish_reason:stream_truncated", val["reasons"])

    def test_crash_mid_run_preserves_previously_fsynced_rows_and_writes_durable_error_row(self) -> None:
        specs = [
            bc.PromptSpec("p5_2k", "p5", 128, "AMBER-FALCON-7319"),
            bc.PromptSpec("p6_8k", "p6", 128, "COBALT-RIDGE-4826"),
            bc.PromptSpec("p7_14.3k", "p7", 192, "VERDIGRIS-PIER-9054"),
        ]
        call_idx = {"n": 0}
        fsync_count = {"n": 0}

        def flaky_opener(req, timeout=300):
            call_idx["n"] += 1
            if call_idx["n"] == 1:
                body = {"choices": [{"message": {"content": "AMBER-FALCON-7319"}, "finish_reason": "stop"}]}
                return _FakeHTTPResponse(json.dumps(body).encode("utf-8"))
            if call_idx["n"] == 2:
                body = {"choices": [{"message": {"content": "COBALT-RIDGE-4826"}, "finish_reason": "stop"}]}
                return _FakeHTTPResponse(json.dumps(body).encode("utf-8"))
            raise TimeoutError("simulated mid-benchmark GPU stall")

        out_jsonl = self._tmp_root / "crash_durability.jsonl"
        with self.assertRaises(TimeoutError):
            bc.run_benchmark(
                port=18194,
                out_path=out_jsonl,
                arm="arm_crash",
                skip_warmup=True,
                prompt_specs=specs,
                opener=flaky_opener,
                fsync_fn=lambda fd: (fsync_count.__setitem__("n", fsync_count["n"] + 1), os.fsync(fd)),
            )

        # Rows 1, 2, AND durable error row 3 must ALL be flushed & fsynced on disk!
        self.assertEqual(fsync_count["n"], 3)
        disk_rows = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["prompt_id"] for r in disk_rows], ["p5_2k", "p6_8k", "p7_14.3k"])
        self.assertTrue(disk_rows[0]["pass"])
        self.assertTrue(disk_rows[1]["pass"])
        self.assertFalse(disk_rows[2]["pass"])
        self.assertEqual(disk_rows[2]["finish_reason"], "error")
        self.assertIn("TimeoutError", disk_rows[2]["error"])

    def test_streaming_reasoning_exhaustion_length_miss_preserves_reasoning_and_fails(self) -> None:
        # Exact analog of armB_v103_w2 p7_14.3k: reasoning burns max_tokens, content stays empty!
        sse_lines = [
            "data: " + json.dumps({
                "id": "cmpl-reason-cap",
                "model": "neutrino-2",
                "choices": [{"index": 0, "delta": {"reasoning_content": "Searching... found VERDIGRIS-PIER-9054, verifying..."}, "finish_reason": None}],
            }),
            "",
            "data: " + json.dumps({
                "id": "cmpl-reason-cap",
                "model": "neutrino-2",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
                "timings": {"prompt_n": 14307, "predicted_n": 128, "prompt_per_second": 81.15, "predicted_per_second": 19.97},
            }),
            "",
            "data: [DONE]",
            "",
        ]
        # Ticks: run_benchmark fallback t0=0.0, call_completion t0=0.0,
        # reasoning chunk=176.3 (TTFT), finish chunk=182.6, stream end=182.7
        clock = _StepClock([0.0, 0.0, 176.3, 182.6, 182.7])
        out_jsonl = self._tmp_root / "stream_length_miss.jsonl"
        specs = [bc.PromptSpec("p7_14.3k", "p7 prompt", 128, "VERDIGRIS-PIER-9054")]
        rows = bc.run_benchmark(
            port=18194,
            out_path=out_jsonl,
            arm="arm_reason_exhausted",
            stream=True,
            skip_warmup=True,
            prompt_specs=specs,
            opener=lambda req, timeout=300: _FakeHTTPResponse(("\n".join(sse_lines) + "\n").encode("utf-8")),
            clock=clock,
        )
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["finish_reason"], "length")
        self.assertEqual(row["content"], "")
        self.assertIn("VERDIGRIS-PIER-9054", row["reasoning_content"])
        self.assertFalse(row["pass"])  # Answer hidden in reasoning_content MUST NOT pass!
        self.assertIn("empty_content", row["validation"]["reasons"])
        self.assertIn("clipped_length_empty", row["validation"]["reasons"])
        self.assertAlmostEqual(row["ttft_s"], 176.3, places=4)
        self.assertIsNone(row["ttft_content_s"])
        self.assertAlmostEqual(row["decode_wall_s"], 6.4, places=4)


class TestPayloadReceipts(_ScratchTempMixin, unittest.TestCase):
    def emit(self, events, steps, done=True):
        lines = ["data: " + json.dumps({"choices": [{"delta": delta, "finish_reason": reason}]})
                 for delta, reason in events]
        if done:
            lines.append("data: [DONE]")
        return bc._consume_sse_stream(lines, 0., _StepClock(steps))[0]

    def tool(self, i=0, ident="call_a", args='{"n":1}', name="check"):
        return {"index": i, "type": "function", "id": ident,
                "function": {"name": name, "arguments": args}}

    def test_numeric_drain(self):
        row = self.emit([({"tool_calls": [self.tool()]}, None),
                         ({"reasoning_content": "r"}, None),
                         ({"content": "c"}, None), ({}, "stop")], [.4, 2., 5., 7., 7.2])
        self.assertEqual(row.get("ttft_tool_s"), .4)
        self.assertEqual(row["ttft_s"], 2.)
        self.assertEqual(row["decode_wall_s"], 5.2)
        self.assertEqual(row["ttft_content_s"], 5.)
        self.assertEqual(row["first_payload_s"], .4)
        self.assertEqual(row["last_payload_s"], 5.)
        self.assertEqual(row["payload_span_s"], 4.6)
        self.assertEqual(row["post_payload_s"], 2.2)
        self.assertEqual(row["finish_s"], 7.)
        self.assertAlmostEqual(row["first_payload_s"]+row["payload_span_s"]+row["post_payload_s"], row["elapsed_s"])
        self.assertEqual((row["payload_chunks"], row["control_chunks"]), (3, 1))

    def test_interleaved_calls(self):
        row = self.emit([({"role": "assistant", "content": ""}, None),
                         ({"tool_calls": [self.tool(1, "id_b", '{}', "go"), self.tool(0, "id_", '{"n":', "ch")]}, None),
                         ({"tool_calls": [{"index": 0, "id": "a", "function": {"name": "eck", "arguments": "1}"}}]}, None),
                         ({}, "tool_calls")], [.1, .2, .3, .4, .8])
        self.assertEqual(row.get("ttft_tool_s"), .2)
        self.assertIsNone(row["ttft_s"])
        self.assertIsNone(row["ttft_content_s"])
        self.assertEqual(row["payload_span_s"], .1)
        self.assertEqual(row["tool_calls"][0]["id"], "id_a")
        self.assertTrue(bc.tool_receipt_matches(row, [("check", {"n": 1}), ("go", {})]))
        self.assertFalse(bc.tool_receipt_matches(row, [("go", {}), ("check", {"n": 1})]))

    def test_bad_calls(self):
        good = self.tool()
        for parts in [[self.tool(args=x)] for x in ('{}', '{"n":1', '{"n":true}', '{"n":2,"n":1}', '[]', '{"n":NaN}')]+[
                [self.tool(name="different")], [self.tool(1)], [self.tool(True)], [self.tool(ident="")],
                [good, good], [dict(good, type="anything")], [dict(good, function=[])],
                [dict(good, function={"name": "check", "arguments": 1})], [{}], "wrong"]:
            row = self.emit([({"tool_calls": parts}, "tool_calls")], [1., 2.])
            self.assertFalse(bc.tool_receipt_matches(row, [("check", {"n": 1})]))
        row = self.emit([({"tool_calls": [good, self.tool(1)]}, "tool_calls")], [1., 2.])
        self.assertFalse(bc.tool_receipt_matches(row, [("check", {"n": 1})]*2))

    def test_early_finish_or_eof(self):
        for events, done in [([({"tool_calls": [self.tool()]}, "tool_calls")], False),
                             ([({}, "tool_calls"), ({"tool_calls": [self.tool()]}, None)], True),
                             ([({}, "stop"), ({"tool_calls": [self.tool()]}, "tool_calls")], True)]:
            row = self.emit(events, list(range(len(events)+1)), done)
            self.assertFalse(bc.tool_receipt_matches(row, [("check", {"n": 1})]))
        self.assertFalse(bc.tool_receipt_matches({"finish_reason": "tool_calls"}, [("check", {"n": 1})]))

    def test_tool_in_text_fails(self):
        delta = {"content": "AMBER-FALCON-7319", "tool_calls": [self.tool()]}
        wire = "data: "+json.dumps({"choices": [{"delta": delta, "finish_reason": "stop"}]})+"\n\ndata: [DONE]\n\n"
        path = self._tmp_root / "mixed.jsonl"
        rows = bc.run_benchmark(
            port=18194, out_path=path, arm="mock", stream=True, skip_warmup=True,
            prompt_specs=[bc.PromptSpec("p5_2k", "needle", 128, "AMBER-FALCON-7319")],
            opener=lambda req, timeout=300: _FakeHTTPResponse(wire.encode("utf-8")),
            clock=_StepClock([0., 0., .1, .2]))
        self.assertFalse(rows[0]["pass"])
        self.assertEqual(rows[0]["payload_chunks"], 1)
        self.assertEqual(json.loads(path.read_text())["tool_calls"], [self.tool()])
        replay = bc.regrade_jsonl(path)["rows"][0]
        self.assertIn("unexpected_tool_calls", replay["validation"]["reasons"])
        self.assertFalse(replay["fully_certified"])

    def test_non_stream_receipt(self):
        part = self.tool()
        del part["index"]
        obj = {"choices": [{"message": {"tool_calls": [part]}, "finish_reason": "tool_calls"}]}
        row = bc._extract_non_stream_fields(obj, 2., "a", "b", 0., 2.)
        self.assertIsNone(row["first_payload_s"])
        self.assertTrue(bc.tool_receipt_matches(row, [("check", {"n": 1})]))
        self.assertFalse(bc.tool_receipt_matches(row, [("check", {"n": True})]))

    def test_missing_or_zero_payload(self):
        row = self.emit([({"role": "assistant"}, None), ({"content": ""}, "stop")], [.1, .2, .3])
        self.assertEqual(row["control_chunks"], 2)
        self.assertIsNone(row["payload_span_s"])
        self.assertIsNone(row["post_payload_s"])
        row = self.emit([({"reasoning_content": "r"}, "stop")], [0., 2.])
        self.assertEqual(row["first_payload_s"], 0.)
        self.assertEqual(row["payload_span_s"], 0.)
        self.assertEqual(row["post_payload_s"], 2.)
        self.assertIsNone(row["ttft_content_s"])


def _mock_receipt(root, *, stream=False, spec=None):
    spec = spec or next(p for p in bc.build_default_prompts() if p.prompt_id == "p5_2k")
    choice = {"index": 0, "finish_reason": "stop",
              ("delta" if stream else "message"): {"content": spec.expect_needle}}
    event = {"id": "resp-101", "model": bc.DEFAULT_MODEL, "choices": [choice],
             "timings": {"predicted_n": 8}, "usage": {"completion_tokens": 8}}
    payload = json.dumps(event)
    if stream:
        payload = "data: " + payload + "\n\ndata: [DONE]\n\n"
    path = root / f"provenance-{uuid4().hex}.jsonl"
    bc.run_benchmark(
        port=18194, out_path=path, arm="arm-test", stream=stream, skip_warmup=True,
        prompt_specs=[spec], opener=lambda req, timeout=300: _FakeHTTPResponse(payload.encode("utf-8")),
        clock=_StepClock([9., 10., 10.2, 10.3]),
    )
    return json.loads(path.read_text(encoding="utf-8").splitlines()[-1])


class TestStreamBounds(_ScratchTempMixin, unittest.TestCase):
    def wire(self):
        frames = TestStreamEnvelope("test_role_and_terminal").frames()
        return b"".join(b"data: " + json.dumps(x).encode() + b"\r\n\r\n" for x in frames) + b"data: [DONE]\r\n"

    def response(self, body, headers=None):
        from http.client import HTTPResponse
        if headers is None:
            headers = b"Content-Length: " + str(len(body)).encode() + b"\r\n"
        raw = b"HTTP/1.1 200 OK\r\n" + headers + b"\r\n" + body
        class Source:
            def makefile(self, mode):
                return io.BufferedReader(io.BytesIO(raw), buffer_size=17)
        resp = HTTPResponse(Source())
        resp.begin()
        return resp

    def consume(self, resp, budget=None):
        with resp:
            return bc._consume_sse_stream(resp, 0., _StepClock([.1, .2, .3, .4, .5]), budget=budget)

    def test_http_bodies(self):
        body = self.wire() + b": ping\r\n\r\n"
        for r in (self.response(body), self.response(body, b"")):
            row, end = self.consume(r)
            self.assertEqual((row["stream_status"], end, row["elapsed_s"]), ("checked", .5, .5))
            self.assertTrue(r.closed)

    def test_http_trailing_data(self):
        for suffix in (b"data: [DONE]\n", b": ping\rdata: hidden\n", b"x\n", b"\xff\n"):
            row, end = self.consume(self.response(self.wire() + suffix))
            self.assertEqual((row["stream_status"], end), ("invalid", .5))
        for suffix in (b": unterminated", b"data: ", b"\r"):
            with self.assertRaises(EOFError):
                self.consume(self.response(self.wire() + suffix))

    def test_http_length(self):
        body = self.wire()
        with self.assertRaises(EOFError):
            self.consume(self.response(body, b"Content-Length: %d\r\n" % (len(body) + 1)))
        for hdr in (b"Content-Length: 8\r\nContent-Length: 7\r\n", b"Content-Length: -1\r\n",
                    b"Transfer-Encoding: chunked\r\nContent-Length: 8\r\n",
                    b"Content-Length: 8388609\r\n", b"Transfer-Encoding: unknown\r\n"):
            with self.assertRaises(ValueError):
                self.consume(self.response(body, hdr))

    def test_http_chunked(self):
        from http.client import IncompleteRead
        h = b"Transfer-Encoding: chunked\r\n"
        def encode(data, n):
            return b"".join(b"%X\r\n" % len(data[i:i+n]) + data[i:i+n] + b"\r\n" for i in range(0,len(data),n))
        for n in (1, 13, 8192):
            a = encode(self.wire(), n)
            for extra, status in ((b"", "checked"), (b"data: [DONE]\r\n", "invalid")):
                row, end = self.consume(self.response(a + encode(extra, n) + b"0\r\n\r\n", h))
                self.assertEqual((row["stream_status"], end), (status, .5))
            for tail in (b"", b"100\r\n", b"bad-size\r\n"):
                with self.assertRaises((EOFError, IncompleteRead)):
                    self.consume(self.response(a + tail, h))

    def test_tail_caps(self):
        for exact, over in ((b":" + b"x" * (bc._TAIL_BYTES - 2) + b"\n", b"\n"),
                            (b"\n" * bc._TAIL_LINES, b"\n")):
            row, end = self.consume(self.response(self.wire() + exact))
            self.assertEqual(row["stream_status"], "checked")
            with self.assertRaises(ValueError):
                self.consume(self.response(self.wire() + exact + over + b"data: late\n"))

    def test_input_caps(self):
        def bounded(byte_cap, line_cap):
            budget = bc._StreamBudget(5)
            budget.remaining, budget.lines = byte_cap, line_cap
            return list(budget.read_lines(io.BytesIO(b": ping\n\n")))
        self.assertEqual(bounded(8, 2), [b": ping\n", b"\n"])
        for num, count in ((7, 2), (8, 1)):
            with self.assertRaises(ValueError):
                bounded(num, count)
        fp = io.BytesIO(b"x" * (bc._STREAM_LINE * 2))
        with self.assertRaises(ValueError):
            list(bc._StreamBudget(5).read_lines(fp))
        self.assertEqual(fp.tell(), bc._STREAM_LINE + 1)

    def test_trickle_and_timeout(self):
        ticks = [0]
        b = bc._StreamBudget(10, now=lambda: ticks[0])
        def slow():
            for _ in range(20):
                ticks[0] += 1
                yield b": ping\n"
        with self.assertRaises(TimeoutError):
            list(b.read_lines(slow()))
        self.assertEqual(ticks, [10])
        for value in (False, 0, -1, float("nan"), float("inf"), 86401):
            with self.assertRaises(ValueError):
                bc._StreamBudget(value)

    def test_eof_deadline(self):
        for budget, after, accept in ((10., 1.99, True), (10., 2., False), (3., 1.1, False)):
            now = [0.]
            b = bc._StreamBudget(budget, now=lambda: now[0])
            class Delayed(io.BytesIO):
                def readline(self, n):
                    line = super().readline(n)
                    if line.startswith(b"data: [DONE]"):
                        now[0] = 2.
                    if not line:
                        now[0] += after
                    return line
            r = Delayed(self.wire())
            if accept:
                self.assertEqual(self.consume(r, b)[1], .5)
            else:
                with self.assertRaises(TimeoutError):
                    self.consume(r, b)
            self.assertTrue(r.closed)

    def test_durable_error(self):
        path = self._tmp_root / "failure.jsonl"
        spec = next(p for p in bc.build_default_prompts() if p.prompt_id == "p5_2k")
        r = self.response(self.wire() + b"\n" * (bc._TAIL_LINES + 1))
        sync = []
        with self.assertRaises(ValueError):
            bc.run_benchmark(port=18194, arm="fixture", out_path=path, stream=True, skip_warmup=True,
                prompt_specs=[spec], opener=lambda req,timeout: r, fsync_fn=sync.append)
        row = json.loads(path.read_bytes())
        self.assertEqual(len(sync), 1)
        self.assertTrue(r.closed)
        self.assertFalse(row["pass"] or bc.regrade_row(row)["fully_certified"])
        self.assertEqual(row["finish_reason"], "error")


class TestStreamEnvelope(_ScratchTempMixin, unittest.TestCase):
    def event(self, delta, finish=None, **extras):
        return {"id": "mock-stream", "object": "chat.completion.chunk", "created": 1,
                "model": bc.DEFAULT_MODEL, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                **extras}

    def frames(self):
        spec = next(p for p in bc.build_default_prompts() if p.prompt_id == "p5_2k")
        return [self.event({"role": "assistant", "content": None}),
                self.event({"content": spec.expect_needle}, created=2),
                self.event({}, "stop", created=3),
                self.event({}, choices=[], usage={"completion_tokens": 8}, timings={"predicted_n": 8}, created=3)]

    def capture(self, frames):
        parts = [x if isinstance(x, bytes) else b"data: " + json.dumps(x).encode() for x in frames]
        raw = b"\n\n".join(parts) + b"\n\n"
        path = self._tmp_root / f"stream-{uuid4().hex}.jsonl"
        spec = next(p for p in bc.build_default_prompts() if p.prompt_id == "p5_2k")
        rows = bc.run_benchmark(port=18194, out_path=path, arm="fixture", stream=True, skip_warmup=True,
            prompt_specs=[spec], opener=lambda req, timeout=300: _FakeHTTPResponse(raw),
            clock=_StepClock([i * .01 for i in range(len(parts) + 5)]))
        row = json.loads(path.read_bytes())
        self.assertEqual(rows, [row])
        return row, bc.regrade_row(row)

    def reject(self, frames):
        row, grade = self.capture(frames)
        self.assertFalse(row["pass"])
        self.assertFalse(grade["fully_certified"])
        self.assertEqual(row["stream_status"], "invalid")

    def test_partial_usage(self):
        frames = self.frames()
        for extra in ({"total_tokens": 7}, {"total_tokens": 8}, {"prompt_tokens": False},
                      {"prompt_tokens": 1, "total_tokens": 8}, {"prompt_tokens": 2**63},
                      {"prompt_tokens_details": {"cached_tokens": 0}},
                      {"prompt_tokens": 3, "prompt_tokens_details": {"cached_tokens": 4}}):
            bad = dict(frames[-1], usage={"completion_tokens": 8, **extra})
            self.reject(frames[:-1] + [bad, b"data: [DONE]"])

    def test_saved_usage(self):
        frames = self.frames()
        frames[-1]["usage"].update(prompt_tokens=3, total_tokens=11, prompt_tokens_details={"cached_tokens": 2})
        row, grade = self.capture(frames + [b"data: [DONE]"])
        self.assertTrue(grade["fully_certified"])
        for value in (None, {"completion_tokens": 8}, {"completion_tokens": 8, "total_tokens": 7}):
            self.assertFalse(bc.regrade_row(dict(row, usage=value))["fully_certified"])
        row["usage"]["total_tokens"] = 7
        row["stream_sha256"] = bc._stream_fingerprint(row)
        self.assertFalse(bc.regrade_row(row)["fully_certified"])

    def test_role_and_terminal(self):
        frames = self.frames()
        frames.insert(0, self.event({"role": "assistant", "content": None}, prompt_progress={"total": 10}))
        row, grade = self.capture([b":"] + frames + [b"data: [DONE]"])
        self.assertTrue(row["pass"] and grade["fully_certified"])
        self.assertEqual((row["payload_chunks"], row["control_chunks"]), (1, 4))
        self.assertEqual(row["stream_role"], "assistant")
        self.assertLess(row["finish_s"], row["elapsed_s"])

    def test_without_usage(self):
        frames = self.frames()[:-1]
        frames[0]["choices"][0]["delta"].pop("content")
        frames[2]["timings"] = {"predicted_n": 8}
        frames.insert(1, self.event({"reasoning_content": "context"}))
        _, grade = self.capture(frames + [b"data: [DONE]"])
        self.assertTrue(grade["fully_certified"])

    def test_bad_json(self):
        for data in (b'{}', b'{"choices":[],"choices":[]}', b'{"x":NaN}', b'{"x":1e999}',
                     br'{"x":"\udfff"}', b'\xff', b'{', b'[]'):
            self.reject([b"data: " + data] + self.frames() + [b"data: [DONE]"])

    def test_bad_metadata(self):
        for fields in ({"refusal": ""}, {"error": None}, {"id": "another"}, {"model": "other"},
                       {"tool_calls": []}, {"stream": False}, {"created": True}, {"timings": []},
                       {"object": "chat.completion"}, {"timings": {"draft_n": "8"}}):
            frames = self.frames()
            frames[1].update(fields)
            self.reject(frames + [b"data: [DONE]"])

    def test_bad_delta(self):
        for change in ({"function_call": {}}, {"tool_call_id": "x"}, {"role": "user"},
                       {"refusal": "no"}, {"reasoning_content": []}, {"tool_calls": None},
                       {"finish_reason": "stop"}, {"content": 1}):
            frames = self.frames()
            frames[1]["choices"][0]["delta"].update(change)
            self.reject(frames + [b"data: [DONE]"])

    def test_bad_choice(self):
        for change in ({"message": {}}, {"index": True}, {"index": 1}, {"function_call": {}},
                       {"tool_calls": []}, {"delta": []}, {"finish_reason": False}):
            frames = self.frames()
            frames[1]["choices"][0].update(change)
            self.reject(frames + [b"data: [DONE]"])
        frames = self.frames()
        frames[1]["choices"].append({"index": 1, "delta": {}})
        self.reject(frames + [b"data: [DONE]"])

    def test_wrong_order(self):
        start, text, stop, usage = self.frames()
        done = b"data: [DONE]"
        for parts in ([start, text, stop, usage, usage, done], [start, text, usage, stop, done],
                      [start, text, stop, text, done], [start, text, stop, done, done],
                      [start, text, stop, done, text], [start, text, done], [start, text, stop]):
            self.reject(parts)

    def test_stale_answer(self):
        row, grade = self.capture(self.frames() + [b"data: [DONE]"])
        self.assertTrue(grade["fully_certified"])
        row.update(response_id="changed")
        self.assertFalse(bc.regrade_row(row)["fully_certified"])
        row["stream_sha256"] = bc._stream_fingerprint(row)
        self.assertTrue(bc.regrade_row(row)["fully_certified"])

    def test_prior_ingestion_unknown(self):
        row, _ = self.capture(self.frames() + [b"data: [DONE]"])
        for key in ("stream_status", "stream_role", "stream_sha256"):
            replay = bc.regrade_row({k:v for k,v in row.items() if k != key})
            self.assertTrue(replay["strict_pass"])
            self.assertFalse(replay["fully_certified"])
            self.assertIn("stream_evidence", replay["provenance_errors"])


class TestNonstreamEvidence(_ScratchTempMixin, unittest.TestCase):
    def parse(self, raw):
        return bc._decode_nonstream(raw, elapsed_s=.1, started_at_utc="a", finished_at_utc="b",
                                    started_mono_s=1., finished_mono_s=1.1)

    def test_invalid_encoding_or_duplicates(self):
        for raw in (b'\xff', b'{', b'{"choices":[],"choices":[]}', br'{"x":"\ud800"}',
                    b'{"x":NaN}', b'{"x":1e999}'):
            row = self.parse(raw)
            self.assertEqual(row["error"], "invalid_response_encoding")
            self.assertIsNone(row["finish_reason"])
            self.assertEqual(row["nonstream_status"], "invalid")

    def test_ambiguous_or_wrong_choice(self):
        choice = {"index": 0, "message": {"content": "ok"}, "finish_reason": "stop"}
        for choices in ([], [choice, choice], [dict(choice, index=False)], [dict(choice, delta={})],
                        [dict(choice, message={"role": "user"})]):
            row = self.parse(json.dumps({"choices": choices}).encode())
            self.assertEqual(row["nonstream_status"], "invalid")

    def test_invalid_payload(self):
        for bad in ({"function_call": {}}, {"tool_calls": {}}, {"content": []}, {"refusal": "no"},
                    {"error": {}}, {"tool_call_id": "inert"}, {"reasoning_content": 1}):
            choice = {"index": 0, "message": {"content": "ok", **bad}, "finish_reason": "stop"}
            row = self.parse(json.dumps({"choices": [choice]}).encode())
            self.assertEqual(row["nonstream_status"], "invalid")

    def test_old_receipt_unknown(self):
        row = _mock_receipt(self._tmp_root)
        self.assertTrue(bc.regrade_row(row)["fully_certified"])
        for key in ("nonstream_sha256", "nonstream_status"):
            grade = bc.regrade_row({k:v for k,v in row.items() if k != key})
            self.assertTrue(grade["strict_pass"])
            self.assertFalse(grade["fully_certified"])
            self.assertIn("nonstream_evidence", grade["provenance_errors"])

    def test_saved_role_disagreement(self):
        row = _mock_receipt(self._tmp_root)
        row["role"] = "user"
        row["nonstream_sha256"] = bc._nonstream_fingerprint(row)
        self.assertFalse(bc.regrade_row(row)["fully_certified"])

    def test_transport_contradictions(self):
        choice = {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
        for bad in ({"stream": True}, {"stream": 0}, {"ttft_tool_s": 0.}, {"refusal": ""},
                    {"tool_calls": []}, {"function_call": None}):
            row = self.parse(json.dumps({"choices": [choice], **bad}).encode())
            self.assertEqual(row["nonstream_status"], "invalid")
        for key in ("tool_calls", "content", "reasoning_content", "role"):
            edited = dict(choice, message={**choice["message"], key: None})
            row = self.parse(json.dumps({"choices": [edited]}).encode())
            self.assertEqual(row["nonstream_status"], "invalid")

    def test_stale_receipt(self):
        row = _mock_receipt(self._tmp_root)
        row.update(reasoning_content="edited", reasoning_len=6)
        self.assertFalse(bc.regrade_row(row)["fully_certified"])
        # A coordinated rewrite can recompute a local consistency digest.
        row["nonstream_sha256"] = bc._nonstream_fingerprint(row)
        self.assertTrue(bc.regrade_row(row)["fully_certified"])


class TestReplayProvenance(_ScratchTempMixin, unittest.TestCase):
    def test_text_and_stop_only(self):
        replay = bc.regrade_row(dict(prompt_id="p5_2k", content="AMBER-FALCON-7319", finish_reason="stop"))
        self.assertTrue(replay["strict_pass"])
        self.assertFalse(replay["fully_certified"])
        self.assertEqual(replay["content_completeness"], "unverified")
        self.assertIn("schema_version", replay["provenance_errors"])

    def test_wrong_prompt_hash(self):
        row = _mock_receipt(self._tmp_root)
        row["prompt_sha256"] = bc.build_default_prompts()[0].prompt_sha256
        replay = bc.regrade_row(row)
        self.assertTrue(replay["strict_pass"])
        self.assertFalse(replay["fully_certified"])
        self.assertIn("prompt_sha256", replay["provenance_errors"])

    def test_text_only_nonstream(self):
        row = dict(prompt_id="p5_2k", content="AMBER-FALCON-7319", finish_reason="stop",
                   stream=False, stream_done_seen=None, arm="mock", **{"pass": True})
        replay = bc.regrade_row(row)
        self.assertTrue(replay["strict_pass"])
        self.assertFalse(replay["fully_certified"])

    def test_default_roundtrips(self):
        for stream in (False, True):
            replay = bc.regrade_row(_mock_receipt(self._tmp_root, stream=stream))
            self.assertTrue(replay["strict_pass"])
            self.assertEqual(replay["provenance_errors"], [])
            self.assertTrue(replay["fully_certified"])

    def test_missing_fields(self):
        for stream in (False, True):
            row = _mock_receipt(self._tmp_root, stream=stream)
            required = ["schema_version", "run_id", "arm", "prompt_id", "prompt_sha256", "prompt_chars",
                        "max_tokens", "temperature", "requested_model", "response_model", "response_id",
                        "predicted_n", "stream", "stream_done_seen", "stream_chunk_count", "tool_calls",
                        "started_at_utc", "finished_at_utc", "started_mono_s", "finished_mono_s", "elapsed_s",
                        "content_len", "content_head", "content_tail", "reasoning_len", "reasoning_content"]
            if stream:
                required.append("stream_errors")
            for key in required:
                with self.subTest(stream=stream, field=key):
                    replay = bc.regrade_row({k:v for k,v in row.items() if k!=key})
                    self.assertFalse(replay["fully_certified"])
                    self.assertTrue(replay["provenance_errors"])

    def test_bad_metadata_preserves_text(self):
        row = _mock_receipt(self._tmp_root)
        for key, bad in [
                ("schema_version", "v103"), ("name", "p7_14.3k"), ("requested_model", "other"),
                ("response_model", " "), ("response_id", False), ("arm", ""), ("run_id", 1),
                ("prompt_chars", 1), ("temperature", False), ("max_tokens", 128.0),
                ("predicted_n", 129), ("predicted_n", True), ("predicted_n", 0),
                ("usage", {"completion_tokens": 7}), ("started_at_utc", "not-a-time"),
                ("finished_at_utc", "1970-01-01T00:00:00Z"), ("started_mono_s", float("nan")),
                ("finished_mono_s", 9.9), ("finished_mono_s", 10**350), ("elapsed_s", 3.), ("elapsed_s", True),
                ("reasoning_len", True), ("content_len", 1), ("content_head", "stale"),
                ("content_tail", "stale"), ("function_call", {}), ("error", "incomplete")]:
            with self.subTest(key=key, bad=bad):
                replay = bc.regrade_row({**row, key: bad})
                self.assertTrue(replay["strict_pass"])
                self.assertFalse(replay["fully_certified"])
                self.assertTrue(replay["provenance_errors"])

    def test_mislabeled_stream(self):
        row = _mock_receipt(self._tmp_root, stream=True)
        for change in ({"stream": 1}, {"stream": False},
                       {"stream": False, "stream_done_seen": None, "stream_chunk_count": None},
                       {"stream_errors": None}, {"stream_chunk_count": True}):
            with self.subTest(change=change):
                self.assertFalse(bc.regrade_row({**row, **change})["fully_certified"])

    def test_custom_capture_still_graded(self):
        spec = bc.PromptSpec("p5_2k", "needle", 128, "AMBER-FALCON-7319")
        row = _mock_receipt(self._tmp_root, stream=True, spec=spec)
        replay = bc.regrade_row(row)
        self.assertTrue(row["pass"] and replay["strict_pass"])
        self.assertFalse(replay["fully_certified"])
        self.assertIn("prompt_sha256", replay["provenance_errors"])

    def test_p7_wrong_cap_keeps_its_bucket(self):
        spec = next(p for p in bc.build_default_prompts() if p.prompt_id == "p7_14.3k")
        row = _mock_receipt(self._tmp_root, spec=spec)
        self.assertTrue(bc.regrade_row(row)["fully_certified"])
        replay = bc.regrade_row({**row, "max_tokens": 128})
        self.assertTrue(replay["strict_pass"])
        self.assertEqual(replay["p7_protocol"]["bucket"], "p7_128tok_cap_pass")
        self.assertFalse(replay["fully_certified"])
        self.assertIn("max_tokens", replay["provenance_errors"])

    def test_bad_text_stays_failed(self):
        row = _mock_receipt(self._tmp_root)
        replay = bc.regrade_row({**row, "content": "bad", "content_head": "bad",
                                 "content_tail": "bad", "content_len": 3})
        self.assertEqual(replay["provenance_errors"], [])
        self.assertFalse(replay["strict_pass"])
        self.assertFalse(replay["fully_certified"])


class TestStreamEvidence(_ScratchTempMixin, unittest.TestCase):
    def _mixed(self):
        row = _mock_receipt(self._tmp_root, stream=True)
        deltas = [
            {"tool_calls": [{"index": 0, "id": "inert", "type": "function",
                             "function": {"name": "fixture_only", "arguments": "{"}}]},
            {"reasoning_content": "r"}, {"content": row["content"]}]
        frames = ["data: " + json.dumps({"id": row["response_id"], "model": row["response_model"],
                  "timings": {"predicted_n": 8}, "choices": [{"index": 0, "delta": delta,
                  "finish_reason": "stop" if i == 2 else None}]}) for i, delta in enumerate(deltas)]
        captured, end = bc._consume_sse_stream(frames + ["data: [DONE]"], 0., _StepClock([.4, 2., 5., 5.2]))
        row.update(captured, started_mono_s=0., finished_mono_s=end,
                   started_at_utc="2000-01-01T00:00:00Z", finished_at_utc="2000-01-01T00:00:05.200000Z")
        self.assertTrue(row["tool_calls"])
        self.assertEqual(row["ttft_tool_s"], .4)
        self.assertEqual((row["payload_chunks"], row["control_chunks"]), (3, 0))
        self.assertFalse(bc.regrade_row(row)["strict_pass"])
        return row

    def _withhold(self, row, issue):
        replay = bc.regrade_row(row)
        self.assertTrue(replay["strict_pass"])
        self.assertFalse(replay["fully_certified"])
        self.assertIn(issue, replay["provenance_errors"])

    def test_erased_tool_fragment(self):
        self._withhold(dict(self._mixed(), tool_calls=[]), "stream_tool_timing")

    def test_count_mismatch(self):
        row = _mock_receipt(self._tmp_root, stream=True)
        self._withhold(dict(row, control_chunks=1), "stream_chunk_counts")

    def test_bad_or_missing_tool_time(self):
        row = _mock_receipt(self._tmp_root, stream=True)
        for value in (0., False, .4, -1, "0", float("nan")):
            with self.subTest(value=value):
                self._withhold(dict(row, ttft_tool_s=value), "stream_tool_timing")
        del row["ttft_tool_s"]
        self._withhold(row, "stream_tool_timing")

    def test_count_types_and_limits(self):
        row = _mock_receipt(self._tmp_root, stream=True)
        for p, c in [(0, 1), (-1, 2), (2, -1), (True, 0), (1, False), (1., 0), (1, 0.), (None, 1)]:
            with self.subTest(payload=p, control=c):
                self._withhold(dict(row, payload_chunks=p, control_chunks=c), "stream_chunk_counts")
        for key in ("payload_chunks", "control_chunks"):
            self._withhold({k: v for k, v in row.items() if k != key}, "stream_chunk_counts")

    def test_contradictory_nonstream_time(self):
        row = _mock_receipt(self._tmp_root)
        self._withhold(dict(row, ttft_tool_s=0.), "nonstream_receipt")
        self.assertTrue(bc.regrade_row(row)["fully_certified"])

    def test_complete_stream_with_control_and_reasoning(self):
        row = _mock_receipt(self._tmp_root, stream=True)
        frames = [{"choices": [{"index": 0, "delta": {"role": "assistant"}}]},
                  {"choices": [{"index": 0, "delta": {"reasoning_content": "r", "content": row["content"]},
                                "finish_reason": "stop"}]},
                  {"choices": [], "usage": {"completion_tokens": 8}}]
        for item in frames:
            item.update(id=row["response_id"], model=row["response_model"], timings={"predicted_n": 8})
        data, end = bc._consume_sse_stream(["data: " + json.dumps(x) for x in frames] + ["data: [DONE]"],
                                           10., _StepClock([10., 10., 10.2, 10.3]))
        row.update(data, started_mono_s=10., finished_mono_s=end)
        self.assertEqual((row["payload_chunks"], row["control_chunks"], row["stream_chunk_count"]), (1, 2, 3))
        self.assertTrue(bc.regrade_row(row)["fully_certified"])

    def test_legacy_short_text_keeps_its_grade(self):
        text = "AMBER-FALCON-7319"
        replay = bc.regrade_row(dict(name="p5_2k", content_head=text, content_tail=text, hit=True))
        self.assertTrue(replay["strict_pass"])
        self.assertFalse(replay["fully_certified"])
        self.assertEqual(replay["provenance_errors"], ["legacy_capture"])


class TestStreamTiming(_ScratchTempMixin, unittest.TestCase):
    def _withhold(self, row):
        replay = bc.regrade_row(row)
        self.assertTrue(replay["strict_pass"])
        self.assertFalse(replay["fully_certified"])
        self.assertIn("stream_timing", replay["provenance_errors"])

    def test_negative_offset(self):
        self._withhold(dict(_mock_receipt(self._tmp_root, stream=True), first_payload_s=-10.))

    def test_after_completion(self):
        self._withhold(dict(_mock_receipt(self._tmp_root, stream=True), first_payload_s=.4))

    def test_disagrees_with_ttft(self):
        row = _mock_receipt(self._tmp_root, stream=True)
        self.assertEqual(row["first_payload_s"], .2)
        for value in (0., .1):
            self._withhold(dict(row, first_payload_s=value))

    def test_missing_and_invalid(self):
        row = _mock_receipt(self._tmp_root, stream=True)
        for key in ("first_payload_s", "last_payload_s", "finish_s", "elapsed_s", "ttft_s",
                    "payload_span_s", "post_payload_s", "decode_wall_s", "ttft_content_s", "ttft_reasoning_s"):
            with self.subTest(missing=key):
                self._withhold({k: v for k, v in row.items() if k != key})
            for value in (True, False, "0", [], {}, -.1, .00001, float("nan"), float("inf"), 10**350):
                with self.subTest(key=key, value=value):
                    self._withhold(dict(row, **{key: value}))
            if key != "ttft_reasoning_s":
                self._withhold(dict(row, **{key: None}))

    def test_disagrees_with_payload(self):
        row = _mock_receipt(self._tmp_root, stream=True)
        for key, value in (("last_payload_s", .1), ("finish_s", .3), ("ttft_s", .15),
                           ("ttft_content_s", .1), ("ttft_reasoning_s", 0.),
                           ("payload_span_s", .0001), ("post_payload_s", .0998), ("decode_wall_s", .1002)):
            with self.subTest(key=key):
                self._withhold(dict(row, **{key: value}))

    def _rounded_stream(self, ticks):
        row = _mock_receipt(self._tmp_root, stream=True)
        events = [{"reasoning_content": "r"}, {"content": row["content"]}, {}]
        lines = ["data: " + json.dumps({"id": row["response_id"], "model": row["response_model"],
                 "timings": {"predicted_n": 8}, "choices": [{"index": 0, "delta": delta,
                 "finish_reason": "stop" if i == 2 else None}]}) for i, delta in enumerate(events)]
        data, end = bc._consume_sse_stream(lines + ["data: [DONE]"], 0.,
                                           _StepClock(ticks))
        row.update(data, started_mono_s=0., finished_mono_s=end)
        return row

    def test_independent_rounding(self):
        row = self._rounded_stream([.100049, .200051, .27, .300049])
        self.assertEqual((row["first_payload_s"], row["last_payload_s"], row["payload_span_s"]),
                         (.1, .2001, .1))
        self.assertTrue(bc.regrade_row(row)["fully_certified"])
        self._withhold(dict(row, ttft_reasoning_s=None))
        self._withhold(dict(row, ttft_content_s=.2002))
        self._withhold(dict(row, payload_span_s=.0999))

    def test_overstated_payload_total(self):
        row = self._rounded_stream([.100049, .200051, .27, .300049])
        self._withhold(dict(row, payload_span_s=.1001, decode_wall_s=.1999))

    def test_understated_payload_total(self):
        row = self._rounded_stream([.100049, .200051, .27, .300049])
        self._withhold(dict(row, post_payload_s=.0998))

    def test_monotonic_duration_contradiction(self):
        row = self._rounded_stream([.100049, .200051, .27, .300049])
        self._withhold(dict(row, decode_wall_s=.1999))
        self._withhold(dict(row, payload_span_s=.1001, post_payload_s=.0998))

    def test_three_interval_duration_contradiction(self):
        row = self._rounded_stream([.100049, .200051, .27, .3])
        self._withhold(dict(row, payload_span_s=.1002, post_payload_s=.1, decode_wall_s=.2001))
        self._withhold(dict(row, payload_span_s=.1, post_payload_s=.1, decode_wall_s=.2001))

    def test_independent_intervals_with_one_tick_error(self):
        for step, ticks in ((1, [.1, .200051, .27, .300102]), (-1, [.1, .200049, .27, .300098])):
            with self.subTest(step=step):
                row = self._rounded_stream(ticks)
                self.assertAlmostEqual(row["payload_span_s"] + row["post_payload_s"] - row["decode_wall_s"],
                                       step / 10000)
                self.assertTrue(bc.regrade_row(row)["fully_certified"])

    def test_impossible_stream_independent_of_clock_origin(self):
        row = self._rounded_stream([.100049, .200051, .27, .299898])
        for start in (0., 2., 10., 1_000_000.):
            with self.subTest(start=start):
                shifted = dict(row, started_mono_s=start, finished_mono_s=round(start + .299898, 6))
                self.assertTrue(bc.regrade_row(shifted)["fully_certified"])
                self._withhold(dict(shifted, payload_span_s=.1002, decode_wall_s=.2))

    def test_elapsed_clock_intersection(self):
        row = self._rounded_stream([.100049, .200051, .27, .3])
        self._withhold(dict(row, finished_mono_s=.299948))
        self._withhold(dict(row, finished_mono_s=.300052))

    def test_monotonic_clock_precision(self):
        row = self._rounded_stream([.100049, .200051, .27, .3])
        self._withhold(dict(row, started_mono_s=.0000001))
        self._withhold(dict(row, finished_mono_s=.3000001))

    def test_single_payload_same_interval(self):
        row = _mock_receipt(self._tmp_root, stream=True)
        self.assertEqual(row["payload_chunks"], 1)
        self.assertEqual(row["post_payload_s"], row["decode_wall_s"])
        self._withhold(dict(row, post_payload_s=.0999))

    def test_text_only_and_nonstream(self):
        for stream in (True, False):
            row = _mock_receipt(self._tmp_root, stream=stream)
            self.assertIsNone(row["ttft_reasoning_s"])
            self.assertTrue(bc.regrade_row(row)["fully_certified"])


class TestStreamCompletion(_ScratchTempMixin, unittest.TestCase):
    def _record(self, done):
        event = {"id": "cmpl-test", "model": bc.DEFAULT_MODEL, "timings": {"predicted_n": 8},
                 "choices": [{"index": 0, "delta": {"content": "AMBER-FALCON-7319"}, "finish_reason": "stop"}]}
        payload = "data: " + json.dumps(event) + "\n\n"
        if done:
            payload += "data: [DONE]\n\n"
        path = self._tmp_root / "receipt.jsonl"
        rows = bc.run_benchmark(
            port=18194, out_path=path, arm="mock", stream=True, skip_warmup=True,
            prompt_specs=[next(p for p in bc.build_default_prompts() if p.prompt_id == "p5_2k")],
            opener=lambda req, timeout=300: _FakeHTTPResponse(payload.encode("utf-8")),
            clock=_StepClock([0.0, 0.0, 0.1, 0.2]),
        )
        disk = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(rows, [disk])
        self.assertIs(disk["stream_done_seen"], done)
        self.assertEqual(disk["finish_reason"], "stop")
        return disk, bc.regrade_jsonl(path)["rows"][0]

    def test_stop_then_eof_fails_both_capture_and_replay(self):
        row, replay = self._record(False)
        self.assertFalse(row["pass"])
        self.assertIn("missing_stream_done", row["validation"]["reasons"])
        self.assertFalse(replay["strict_pass"])
        self.assertFalse(replay["fully_certified"])
        self.assertIn("missing_stream_done", replay["validation"]["reasons"])

    def test_stop_and_done_pass_both_capture_and_replay(self):
        row, replay = self._record(True)
        self.assertTrue(row["pass"])
        self.assertTrue(replay["strict_pass"])
        self.assertTrue(replay["fully_certified"])

    def test_saved_stream_requires_boolean_done_even_if_old_pass_is_true(self):
        row = dict(prompt_id="p5_2k", content="AMBER-FALCON-7319", finish_reason="stop", stream=True)
        row["pass"] = True
        for extra in ({}, *({"stream_done_seen": flag} for flag in (False, None, 1, "true"))):
            with self.subTest(extra=extra):
                replay = bc.regrade_row({**row, **extra})
                self.assertFalse(replay["strict_pass"])
                self.assertFalse(replay["fully_certified"])
                self.assertIn("missing_stream_done", replay["validation"]["reasons"])

    def test_nonstreaming_stop_does_not_require_done(self):
        row = _mock_receipt(self._tmp_root)
        self.assertIs(row["stream"], False)
        self.assertIsNone(row["stream_done_seen"])
        replay = bc.regrade_row(row)
        self.assertTrue(replay["strict_pass"])
        self.assertTrue(replay["fully_certified"])


@unittest.skipUnless(all(p.is_file() for p in HISTORICAL_JSONLS), "private historical receipts absent")
class TestHistoricalJsonlRegrading(_ScratchTempMixin, unittest.TestCase):
    def test_all_8_historical_jsonls_separate_old_hit_from_strict_pass_and_certification(self) -> None:
        for path in HISTORICAL_JSONLS:
            self.assertTrue(path.is_file(), f"Missing historical receipt: {path}")

        reports = {
            f"{p.parent.name}/{p.name}": bc.regrade_jsonl(p, tmp_dir=str(self._tmp_root))
            for p in HISTORICAL_JSONLS
        }

        total_rows = sum(r["row_count"] for r in reports.values())
        total_old_hit = sum(r["old_hit_count"] for r in reports.values())
        total_strict_pass = sum(r["strict_pass_count"] for r in reports.values())
        total_certified = sum(r["fully_certified_count"] for r in reports.values())

        # Exact verified accounting across all 8 historical JSONLs (48 rows)
        self.assertEqual(total_rows, 48)
        self.assertEqual(total_old_hit, 47)        # Legacy hit missed only armB_v103_w2 p7_14.3k
        self.assertEqual(total_strict_pass, 36)
        self.assertEqual(sum(r["scorable_count"] for r in reports.values()), 40)
        self.assertEqual(sum(r["unscored_count"] for r in reports.values()), 8)
        self.assertEqual(total_certified, 0)       # 0/48 legacy rows have finish_reason + full content

        # Verify old_hit vs strict_pass disagreement on all 3 armA_v101 runs (p1_factual)
        for key in (
            "v10-2-bench-2026-12-28/armA_v101_out.jsonl",
            "v10-3-bench-2026-12-28/armA_v101_out.jsonl",
            "v10-3-bench-2026-12-28/armA_v101_cool_out.jsonl",
        ):
            rep = reports[key]
            self.assertEqual(rep["old_hit_count"], 6)
            self.assertEqual(rep["strict_pass_count"], 4)
            p1 = next(r for r in rep["rows"] if r["prompt_id"] == "p1_factual")
            self.assertIs(p1["old_hit"], True)
            self.assertIs(p1["strict_pass"], False)
            self.assertTrue(p1["hit_vs_pass_disagreement"])
            self.assertEqual(p1["content_completeness"], "truncated_gap")
            self.assertIn("p1_missing_orbit_term", p1["validation"]["reasons"])
            self.assertIn("legacy_truncated_content", p1["validation"]["warnings"])

        # The original C++ answers must remain unscored on every replay.
        for key, rep in reports.items():
            p2 = next(r for r in rep["rows"] if r["prompt_id"] == "p2_math")
            self.assertTrue(p2["strict_pass"], f"p2 failed on {key}: {p2}")
            self.assertEqual(p2["validation"]["details"]["resolved"], {"a": "6", "b": "4", "c": "10", "V": "240"})

            p3 = next(r for r in rep["rows"] if r["prompt_id"] == "p3_code")
            self.assertFalse(p3["strict_pass"] or p3["scorable"] or p3["fully_certified"])
            self.assertEqual(p3["content_completeness"], "reconstructed_overlap")
            self.assertFalse(p3["validation"]["details"]["executed"])

    def test_p7_preserves_armB_v103_w2_128_token_miss_distinctly_from_192_token_passes(self) -> None:
        rep_b_w2 = bc.regrade_jsonl(V103_DIR / "armB_v103_w2_out.jsonl", tmp_dir=str(self._tmp_root))
        p7_b_w2 = next(r for r in rep_b_w2["rows"] if r["prompt_id"] == "p7_14.3k")
        self.assertIs(p7_b_w2["old_hit"], False)
        self.assertIs(p7_b_w2["strict_pass"], False)
        self.assertIn("empty_content", p7_b_w2["validation"]["reasons"])
        self.assertEqual(p7_b_w2["predicted_n"], 128)
        self.assertEqual(p7_b_w2["p7_protocol"]["max_tokens"], 128)
        self.assertEqual(p7_b_w2["p7_protocol"]["bucket"], "p7_128tok_cap_miss")

        # 192-token passes that exceeded 128 tokens (armB2=151, armC=130) MUST stay distinct!
        for fname, expected_pred in (
            ("armB2_v103_w2_ahead2_out.jsonl", 151),
            ("armC_v103_w2_p4_out.jsonl", 130),
        ):
            rep = bc.regrade_jsonl(V103_DIR / fname, tmp_dir=str(self._tmp_root))
            p7 = next(r for r in rep["rows"] if r["prompt_id"] == "p7_14.3k")
            self.assertIs(p7["old_hit"], True)
            self.assertIs(p7["strict_pass"], True)
            self.assertEqual(p7["predicted_n"], expected_pred)
            self.assertEqual(p7["p7_protocol"]["max_tokens"], 192)
            self.assertEqual(p7["p7_protocol"]["bucket"], "p7_192tok_cap_pass_exceeded_128")
            self.assertNotEqual(p7["p7_protocol"]["bucket"], p7_b_w2["p7_protocol"]["bucket"])

        # Cooled armA_v101 ran under 192 cap but finished within 128 tokens (predicted_n=118)
        rep_a_cool = bc.regrade_jsonl(V103_DIR / "armA_v101_cool_out.jsonl", tmp_dir=str(self._tmp_root))
        p7_a_cool = next(r for r in rep_a_cool["rows"] if r["prompt_id"] == "p7_14.3k")
        self.assertTrue(p7_a_cool["strict_pass"])
        self.assertEqual(p7_a_cool["predicted_n"], 118)
        self.assertEqual(p7_a_cool["p7_protocol"]["max_tokens"], 192)
        self.assertEqual(p7_a_cool["p7_protocol"]["bucket"], "p7_192tok_cap_pass_within_128")

        # v10-2 armB_v102 and armC_v102_bs_t1 hit predicted_n=128 exactly with unrecorded finish_reason
        for fname in ("armB_v102_out.jsonl", "armC_v102_bs_t1_out.jsonl"):
            rep = bc.regrade_jsonl(V102_DIR / fname, tmp_dir=str(self._tmp_root))
            p7 = next(r for r in rep["rows"] if r["prompt_id"] == "p7_14.3k")
            self.assertTrue(p7["strict_pass"])
            self.assertEqual(p7["predicted_n"], 128)
            self.assertIsNone(p7["finish_reason"])
            self.assertEqual(
                p7["p7_protocol"]["bucket"],
                "p7_128tok_cap_boundary_pass_unknown_finish_reason",
            )

    def test_cli_regrade_writes_json_report_cleanly(self) -> None:
        rep_out = self._tmp_root / "cli_regrade.json"
        rc = bc.main([
            "--tmp-dir", str(self._tmp_root),
            "--regrade-json-out", str(rep_out),
            "--regrade",
            str(V103_DIR / "armB_v103_w2_out.jsonl"),
            str(V103_DIR / "armB2_v103_w2_ahead2_out.jsonl"),
        ])
        self.assertEqual(rc, 0)
        payload = json.loads(rep_out.read_text(encoding="utf-8"))
        self.assertEqual(payload["schema_version"], "bench_client_v104")
        self.assertEqual(len(payload["reports"]), 2)
        self.assertEqual(payload["reports"][0]["strict_pass_count"], 4)
        self.assertEqual(payload["reports"][1]["strict_pass_count"], 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
