#!/usr/bin/env python3
"""N2-261 identity-bind tests: intact controls, same-length swaps, missing run_id."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from make_fixtures import FIXTURES, main as write_fixtures
from validate_run_identity import validate_run_identity

ROOT = Path(__file__).resolve().parent


def bundle(name: str) -> dict:
    folder = FIXTURES / name
    return {
        "answers_path": folder / "answers.jsonl",
        "watchdog_summary_path": folder / "watchdog.json",
        "watchdog_jsonl_path": folder / "watchdog.jsonl",
        "receipt_path": folder / "receipt.json",
    }


def check(name: str, *, totals_only: bool = False) -> dict:
    return validate_run_identity(**bundle(name), totals_only=totals_only)


class TestN261IdentityBind(unittest.TestCase):
    def test_duplicate_and_nonfinite(self):
        from validate_run_identity import _strict_json
        for line in ('{"run_id":"A","run_id":"B"}', '{"id":{"pid":1,"pid":2}}',
                     '{"ts":NaN}', '{"ts":Infinity}', '{"ts":1e999}'):
            with self.subTest(line=line), self.assertRaises(ValueError):
                _strict_json(line)

    @classmethod
    def setUpClass(cls):
        write_fixtures()

    def test_fixture_answers_are_same_length_across_runs(self):
        manifest = json.loads((FIXTURES / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(
            manifest["same_length_answers"]["alpha"],
            manifest["same_length_answers"]["beta"],
        )
        alpha = [
            json.loads(line)
            for line in (FIXTURES / "run_alpha" / "answers.jsonl").read_text().splitlines()
        ]
        beta = [
            json.loads(line)
            for line in (FIXTURES / "run_beta" / "answers.jsonl").read_text().splitlines()
        ]
        self.assertEqual([row["content_len"] for row in alpha], [row["content_len"] for row in beta])
        self.assertNotEqual([row["content"] for row in alpha], [row["content"] for row in beta])
        self.assertEqual(
            json.loads((FIXTURES / "run_alpha" / "receipt.json").read_text())["totals"],
            json.loads((FIXTURES / "run_beta" / "receipt.json").read_text())["totals"],
        )

    def test_intact_alpha_accepted(self):
        result = check("run_alpha")
        self.assertTrue(result["accepted"], result["errors"])

    def test_intact_beta_accepted(self):
        result = check("run_beta")
        self.assertTrue(result["accepted"], result["errors"])

    def test_swap_beta_answers_on_alpha_rejected(self):
        result = check("swap_beta_answers_on_alpha")
        self.assertFalse(result["accepted"])
        joined = " ".join(result["errors"])
        self.assertIn("run_id", joined)
        self.assertNotEqual(result["receipt_run_id"], result["answer_run_ids"][0])

    def test_swap_alpha_answers_on_beta_rejected(self):
        result = check("swap_alpha_answers_on_beta")
        self.assertFalse(result["accepted"])
        joined = " ".join(result["errors"])
        self.assertIn("run_id", joined)
        self.assertNotEqual(result["receipt_run_id"], result["answer_run_ids"][0])

    def test_swaps_keep_totals_valid(self):
        for name in (
            "run_alpha",
            "run_beta",
            "swap_beta_answers_on_alpha",
            "swap_alpha_answers_on_beta",
        ):
            result = check(name, totals_only=True)
            self.assertTrue(result["accepted"], f"{name}: {result['errors']}")

    def test_missing_run_id_on_answers_rejected(self):
        result = check("missing_run_id_answers")
        self.assertFalse(result["accepted"])
        self.assertTrue(any("missing run_id" in err for err in result["errors"]), result["errors"])

    def test_missing_run_id_on_receipt_rejected(self):
        result = check("missing_run_id_receipt")
        self.assertFalse(result["accepted"])
        self.assertTrue(any("receipt missing run_id" in err for err in result["errors"]), result["errors"])

    def test_missing_run_id_on_watchdog_rejected(self):
        result = check("missing_run_id_watchdog")
        self.assertFalse(result["accepted"])
        self.assertTrue(
            any("watchdog summary missing run_id" in err for err in result["errors"]),
            result["errors"],
        )

    def test_totals_only_accepts_missing_run_id_answers(self):
        result = check("missing_run_id_answers", totals_only=True)
        self.assertTrue(result["accepted"], result["errors"])

    def test_cli_intact_and_swap_exit_codes(self):
        import subprocess
        import sys

        validator = ROOT / "validate_run_identity.py"
        intact = bundle("run_alpha")
        swapped = bundle("swap_beta_answers_on_alpha")
        cmd_ok = [
            sys.executable,
            "-B",
            str(validator),
            "--answers",
            str(intact["answers_path"]),
            "--watchdog-summary",
            str(intact["watchdog_summary_path"]),
            "--watchdog-jsonl",
            str(intact["watchdog_jsonl_path"]),
            "--receipt",
            str(intact["receipt_path"]),
        ]
        cmd_swap = [
            sys.executable,
            "-B",
            str(validator),
            "--answers",
            str(swapped["answers_path"]),
            "--watchdog-summary",
            str(swapped["watchdog_summary_path"]),
            "--watchdog-jsonl",
            str(swapped["watchdog_jsonl_path"]),
            "--receipt",
            str(swapped["receipt_path"]),
        ]
        ok = subprocess.run(cmd_ok, capture_output=True, text=True, check=False)
        bad = subprocess.run(cmd_swap, capture_output=True, text=True, check=False)
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        self.assertEqual(bad.returncode, 2, bad.stdout + bad.stderr)
        self.assertTrue(json.loads(ok.stdout)["accepted"])
        self.assertFalse(json.loads(bad.stdout)["accepted"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
