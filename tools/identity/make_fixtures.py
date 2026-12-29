#!/usr/bin/env python3
"""Write intact, swapped, and missing-run_id fixtures for N2-261."""
from __future__ import annotations

import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from validate_run_identity import answer_totals

ROOT = Path(__file__).resolve().parent
_workspace = tempfile.TemporaryDirectory(prefix="neutrino-identity-")
FIXTURES = Path(_workspace.name) / "fixtures"

# Same-length answers: corresponding prompts share character counts across runs.
ALPHA_ANSWERS = (
    ("p1_factual", "NEEDLE-ALPHA-0000001"),
    ("p2_math", "ALPHA-SECOND-TOKEN-02"),
)
BETA_ANSWERS = (
    ("p1_factual", "NEEDLE-BETA-00000002"),
    ("p2_math", "BETA-SECOND-TOKEN-003"),
)

RUNS = {
    "run_alpha": {
        "run_id": "run-alpha-n2-261",
        "started_ts": 1798495800.0,  # 2026-12-28T22:10:00Z
        "ended_ts": 1798495830.0,
        "model_alias": "neutrino-2-v10.1",
        "pid": 41001,
        "answers": ALPHA_ANSWERS,
        "predicted_n": 8,
        "prompt_tokens": 68,
    },
    "run_beta": {
        "run_id": "run-beta-n2-261",
        "started_ts": 1798496400.0,  # 2026-12-28T22:20:00Z
        "ended_ts": 1798496430.0,
        "model_alias": "neutrino-2-v10.1",
        "pid": 41002,
        "answers": BETA_ANSWERS,
        "predicted_n": 8,
        "prompt_tokens": 68,
    },
}


def utc_stamp(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows) -> None:
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def answer_rows(spec: dict) -> list:
    rows = []
    for offset, (prompt_id, content) in enumerate(spec["answers"]):
        started = spec["started_ts"] + 2.0 + offset
        finished = started + 4.0
        predicted = spec["predicted_n"]
        prompt_tokens = spec["prompt_tokens"]
        rows.append(
            {
                "schema_version": "v104-fixture",
                "run_id": spec["run_id"],
                "arm": "n2-261-fixture",
                "prompt_id": prompt_id,
                "requested_model": spec["model_alias"],
                "response_model": spec["model_alias"],
                "pid": spec["pid"],
                "started_ts": started,
                "started_at_utc": utc_stamp(started),
                "finished_at_utc": utc_stamp(finished),
                "finish_reason": "stop",
                "content": content,
                "content_len": len(content),
                "content_head": content[:200],
                "content_tail": content[-140:],
                "predicted_n": predicted,
                "empty_content": False,
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": predicted,
                    "total_tokens": prompt_tokens + predicted,
                },
            }
        )
    return rows


def watchdog_rows(spec: dict) -> list:
    return [
        {
            "ts": spec["started_ts"] - 0.5,
            "run_id": spec["run_id"],
            "pid": spec["pid"],
            "model_alias": spec["model_alias"],
            "Temperature(C)": 70,
        },
        {
            "ts": spec["started_ts"] + 10.0,
            "run_id": spec["run_id"],
            "pid": spec["pid"],
            "model_alias": spec["model_alias"],
            "Temperature(C)": 74,
        },
        {
            "ts": spec["ended_ts"] + 0.5,
            "run_id": spec["run_id"],
            "pid": spec["pid"],
            "model_alias": spec["model_alias"],
            "Temperature(C)": 71,
        },
    ]


def write_run(folder: Path, spec: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    answers = answer_rows(spec)
    samples = watchdog_rows(spec)
    write_jsonl(folder / "answers.jsonl", answers)
    write_jsonl(folder / "watchdog.jsonl", samples)
    write_json(
        folder / "watchdog.json",
        {
            "gate": "PASS",
            "gates": {f"G{i}": "PASS" for i in range(9)} | {"G9": "SKIP"},
            "samples": len(samples),
            "run_id": spec["run_id"],
            "started_ts": spec["started_ts"],
            "model_alias": spec["model_alias"],
            "pid": spec["pid"],
        },
    )
    write_json(
        folder / "receipt.json",
        {
            "run_id": spec["run_id"],
            "started_ts": spec["started_ts"],
            "ended_ts": spec["ended_ts"],
            "started_at_utc": utc_stamp(spec["started_ts"]),
            "ended_at_utc": utc_stamp(spec["ended_ts"]),
            "model_alias": spec["model_alias"],
            "pid": spec["pid"],
            "totals": answer_totals(answers),
        },
    )


def copy_bundle(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def strip_run_id_answers(path: Path) -> None:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        row.pop("run_id", None)
    write_jsonl(path, rows)


def strip_run_id_json(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("run_id", None)
    write_json(path, data)


def main() -> None:
    alpha_lens = [len(text) for _, text in ALPHA_ANSWERS]
    beta_lens = [len(text) for _, text in BETA_ANSWERS]
    if alpha_lens != beta_lens:
        raise SystemExit(f"same-length fixture broken: {alpha_lens} vs {beta_lens}")

    if FIXTURES.exists():
        shutil.rmtree(FIXTURES)
    FIXTURES.mkdir(parents=True)

    for name, spec in RUNS.items():
        write_run(FIXTURES / name, spec)

    # Swap answer JSONL across runs; receipts and watchdog stay with the destination run.
    copy_bundle(FIXTURES / "run_alpha", FIXTURES / "swap_beta_answers_on_alpha")
    shutil.copy2(
        FIXTURES / "run_beta" / "answers.jsonl",
        FIXTURES / "swap_beta_answers_on_alpha" / "answers.jsonl",
    )
    copy_bundle(FIXTURES / "run_beta", FIXTURES / "swap_alpha_answers_on_beta")
    shutil.copy2(
        FIXTURES / "run_alpha" / "answers.jsonl",
        FIXTURES / "swap_alpha_answers_on_beta" / "answers.jsonl",
    )

    copy_bundle(FIXTURES / "run_alpha", FIXTURES / "missing_run_id_answers")
    strip_run_id_answers(FIXTURES / "missing_run_id_answers" / "answers.jsonl")

    copy_bundle(FIXTURES / "run_alpha", FIXTURES / "missing_run_id_receipt")
    strip_run_id_json(FIXTURES / "missing_run_id_receipt" / "receipt.json")

    copy_bundle(FIXTURES / "run_alpha", FIXTURES / "missing_run_id_watchdog")
    strip_run_id_json(FIXTURES / "missing_run_id_watchdog" / "watchdog.json")

    manifest = {
        "same_length_answers": {
            "alpha": {pid: len(text) for pid, text in ALPHA_ANSWERS},
            "beta": {pid: len(text) for pid, text in BETA_ANSWERS},
        },
        "runs": {
            name: {
                "run_id": spec["run_id"],
                "started_ts": spec["started_ts"],
                "pid": spec["pid"],
                "model_alias": spec["model_alias"],
            }
            for name, spec in RUNS.items()
        },
        "cases": sorted(p.name for p in FIXTURES.iterdir() if p.is_dir()),
    }
    write_json(FIXTURES / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
