#!/usr/bin/env python3
"""Bind answer JSONL validation to the originating run receipt and watchdog.

Certification of text, lengths, and usage totals cannot authenticate origin.
This checker requires matching run_id, and also start timestamp, model alias,
and pid when those fields are present on the receipt.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


IDENTITY_FIELDS = ("run_id", "started_ts", "model_alias", "pid")


def _strict_json(raw):
    def unique(pairs):
        fields = {}
        for name, value in pairs:
            if name in fields:
                raise ValueError("duplicate JSON key " + name)
            fields[name] = value
        return fields

    def reject(value):
        raise ValueError("non-finite value " + value)

    def finite(value):
        import math
        x = float(value)
        return x if math.isfinite(x) else reject(value)

    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject, parse_float=finite)


def _nonempty_str(value: Any) -> Optional[str]:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _as_int(value: Any) -> Optional[int]:
    if type(value) is int and not isinstance(value, bool):
        return value
    return None


def _as_float(value: Any) -> Optional[float]:
    if type(value) in (int, float) and not isinstance(value, bool):
        return float(value)
    return None


def parse_utc(value: Any) -> Optional[float]:
    text = _nonempty_str(value)
    if text is None:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def load_json(path: Path) -> Tuple[Optional[Any], Optional[str]]:
    try:
        data = _strict_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, f"missing file: {path}"
    except Exception as exc:
        return None, f"unreadable JSON {path}: {exc}"
    return data, None


def load_jsonl(path: Path) -> Tuple[Optional[List[Dict[str, Any]]], Optional[str]]:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None, f"missing file: {path}"
    except Exception as exc:
        return None, f"unreadable JSONL {path}: {exc}"
    rows: List[Dict[str, Any]] = []
    for line_no, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = _strict_json(line)
        except Exception as exc:
            return None, f"malformed JSONL {path} line {line_no}: {exc}"
        if not isinstance(row, dict):
            return None, f"JSONL {path} line {line_no} is not an object"
        rows.append(row)
    if not rows:
        return None, f"JSONL {path} has no rows"
    return rows, None


def answer_totals(rows: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    content_len_total = 0
    predicted_n_total = 0
    usage_completion_total = 0
    usage_prompt_total = 0
    usage_total_tokens = 0
    row_count = 0
    for row in rows:
        row_count += 1
        content = row.get("content")
        if isinstance(content, str):
            content_len_total += len(content)
        predicted = _as_int(row.get("predicted_n"))
        if predicted is not None:
            predicted_n_total += predicted
        usage = row.get("usage")
        if isinstance(usage, dict):
            completion = _as_int(usage.get("completion_tokens"))
            prompt = _as_int(usage.get("prompt_tokens"))
            total = _as_int(usage.get("total_tokens"))
            if completion is not None:
                usage_completion_total += completion
            if prompt is not None:
                usage_prompt_total += prompt
            if total is not None:
                usage_total_tokens += total
    return {
        "row_count": row_count,
        "content_len_total": content_len_total,
        "predicted_n_total": predicted_n_total,
        "usage_completion_total": usage_completion_total,
        "usage_prompt_total": usage_prompt_total,
        "usage_total_tokens": usage_total_tokens,
    }


def check_answer_totals(rows: List[Dict[str, Any]]) -> List[str]:
    """Length and usage consistency. Same-length swaps can still pass this."""
    errors: List[str] = []
    for index, row in enumerate(rows, start=1):
        content = row.get("content")
        if not isinstance(content, str):
            errors.append(f"row {index}: content missing or not a string")
            continue
        content_len = row.get("content_len")
        if type(content_len) is not int or content_len != len(content):
            errors.append(
                f"row {index}: content_len {content_len!r} != len(content) {len(content)}"
            )
        if row.get("content_head") != content[:200]:
            errors.append(f"row {index}: content_head mismatch")
        if row.get("content_tail") != content[-140:]:
            errors.append(f"row {index}: content_tail mismatch")
        predicted = _as_int(row.get("predicted_n"))
        if predicted is None or predicted < 0:
            errors.append(f"row {index}: predicted_n missing or invalid")
        usage = row.get("usage")
        if not isinstance(usage, dict):
            errors.append(f"row {index}: usage missing")
            continue
        completion = _as_int(usage.get("completion_tokens"))
        prompt = _as_int(usage.get("prompt_tokens"))
        total = _as_int(usage.get("total_tokens"))
        if completion is None or prompt is None or total is None:
            errors.append(f"row {index}: usage counts missing or invalid")
            continue
        if predicted is not None and completion != predicted:
            errors.append(
                f"row {index}: completion_tokens {completion} != predicted_n {predicted}"
            )
        if prompt + completion != total:
            errors.append(
                f"row {index}: usage total_tokens {total} != prompt+completion {prompt + completion}"
            )
        if row.get("finish_reason") != "stop":
            errors.append(f"row {index}: finish_reason {row.get('finish_reason')!r} is not stop")
        if row.get("empty_content") is True or content == "":
            errors.append(f"row {index}: empty content")
    return errors


def _receipt_identity(receipt: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    errors: List[str] = []
    identity: Dict[str, Any] = {}
    run_id = _nonempty_str(receipt.get("run_id"))
    if run_id is None:
        errors.append("receipt missing run_id")
    else:
        identity["run_id"] = run_id
    started = _as_float(receipt.get("started_ts"))
    if started is None:
        started = parse_utc(receipt.get("started_at_utc"))
    if started is None:
        errors.append("receipt missing started_ts")
    else:
        identity["started_ts"] = started
    ended = _as_float(receipt.get("ended_ts"))
    if ended is None:
        ended = parse_utc(receipt.get("ended_at_utc"))
    if ended is None:
        errors.append("receipt missing ended_ts")
    else:
        identity["ended_ts"] = ended
    if started is not None and ended is not None and ended < started:
        errors.append("receipt ended_ts precedes started_ts")
    model = _nonempty_str(receipt.get("model_alias") or receipt.get("model"))
    if model is None:
        errors.append("receipt missing model_alias")
    else:
        identity["model_alias"] = model
    pid = _as_int(receipt.get("pid"))
    if pid is None or pid <= 0:
        errors.append("receipt missing pid")
    else:
        identity["pid"] = pid
    return identity, errors


def _watchdog_identity(summary: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    errors: List[str] = []
    identity: Dict[str, Any] = {}
    run_id = _nonempty_str(summary.get("run_id"))
    if run_id is None:
        errors.append("watchdog summary missing run_id")
    else:
        identity["run_id"] = run_id
    started = _as_float(summary.get("started_ts"))
    if started is not None:
        identity["started_ts"] = started
    model = _nonempty_str(summary.get("model_alias") or summary.get("model"))
    if model is not None:
        identity["model_alias"] = model
    pid = _as_int(summary.get("pid"))
    if pid is not None:
        identity["pid"] = pid
    if summary.get("gate") != "PASS":
        errors.append(f"watchdog gate {summary.get('gate')!r} is not PASS")
    samples = _as_int(summary.get("samples"))
    if samples is None or samples < 2:
        errors.append(f"watchdog samples {summary.get('samples')!r} insufficient")
    else:
        identity["samples"] = samples
    return identity, errors


def _row_started_ts(row: Dict[str, Any]) -> Optional[float]:
    started = _as_float(row.get("started_ts"))
    if started is not None:
        return started
    return parse_utc(row.get("started_at_utc"))


def _row_model(row: Dict[str, Any]) -> Optional[str]:
    requested = _nonempty_str(row.get("requested_model"))
    returned = _nonempty_str(row.get("response_model"))
    alias = _nonempty_str(row.get("model_alias") or row.get("model"))
    if requested and returned and requested != returned:
        return None
    return requested or returned or alias


def validate_run_identity(
    answers_path: Path,
    watchdog_summary_path: Path,
    watchdog_jsonl_path: Path,
    receipt_path: Path,
    *,
    totals_only: bool = False,
) -> Dict[str, Any]:
    errors: List[str] = []
    answers, err = load_jsonl(answers_path)
    if err:
        errors.append(err)
        answers = []
    receipt, err = load_json(receipt_path)
    if err:
        errors.append(err)
        receipt = {}
    elif not isinstance(receipt, dict):
        errors.append("receipt is not a JSON object")
        receipt = {}
    summary, err = load_json(watchdog_summary_path)
    if err:
        errors.append(err)
        summary = {}
    elif not isinstance(summary, dict):
        errors.append("watchdog summary is not a JSON object")
        summary = {}
    wd_rows, err = load_jsonl(watchdog_jsonl_path)
    if err:
        errors.append(err)
        wd_rows = []

    totals = answer_totals(answers) if answers else {}
    if answers:
        errors.extend(check_answer_totals(answers))
        receipt_totals = receipt.get("totals") if isinstance(receipt, dict) else None
        if isinstance(receipt_totals, dict):
            for key in (
                "row_count",
                "content_len_total",
                "predicted_n_total",
                "usage_completion_total",
                "usage_total_tokens",
            ):
                if key in receipt_totals and receipt_totals[key] != totals.get(key):
                    errors.append(
                        f"receipt totals.{key} {receipt_totals[key]!r} != answers {totals.get(key)!r}"
                    )

    identity_errors: List[str] = []
    receipt_id: Dict[str, Any] = {}
    if not totals_only:
        receipt_id, rec_errs = _receipt_identity(receipt if isinstance(receipt, dict) else {})
        identity_errors.extend(rec_errs)
        wd_id, wd_errs = _watchdog_identity(summary if isinstance(summary, dict) else {})
        identity_errors.extend(wd_errs)

        expected_run = receipt_id.get("run_id")
        if expected_run is not None and wd_id.get("run_id") not in (None, expected_run):
            identity_errors.append(
                f"watchdog run_id {wd_id.get('run_id')!r} != receipt run_id {expected_run!r}"
            )
        if expected_run is not None and "started_ts" in wd_id and "started_ts" in receipt_id:
            if abs(wd_id["started_ts"] - receipt_id["started_ts"]) > 1e-6:
                identity_errors.append("watchdog started_ts != receipt started_ts")
        if expected_run is not None and "model_alias" in wd_id and "model_alias" in receipt_id:
            if wd_id["model_alias"] != receipt_id["model_alias"]:
                identity_errors.append("watchdog model_alias != receipt model_alias")
        if expected_run is not None and "pid" in wd_id and "pid" in receipt_id:
            if wd_id["pid"] != receipt_id["pid"]:
                identity_errors.append("watchdog pid != receipt pid")

        if wd_rows:
            samples = wd_id.get("samples")
            if samples is not None and len(wd_rows) != samples:
                identity_errors.append(
                    f"watchdog jsonl rows {len(wd_rows)} != summary samples {samples}"
                )
            first_ts = _as_float(wd_rows[0].get("ts"))
            last_ts = _as_float(wd_rows[-1].get("ts"))
            started = receipt_id.get("started_ts")
            ended = receipt_id.get("ended_ts")
            if first_ts is None or last_ts is None:
                identity_errors.append("watchdog jsonl missing ts")
            elif last_ts < first_ts:
                identity_errors.append("watchdog jsonl timestamps non-monotonic")
            elif started is not None and ended is not None:
                if last_ts <= started:
                    identity_errors.append("watchdog jsonl stale relative to receipt start")
                if first_ts > ended:
                    identity_errors.append("watchdog jsonl starts after receipt ended")
            for index, sample in enumerate(wd_rows, start=1):
                sample_run = sample.get("run_id")
                if sample_run is not None and expected_run is not None:
                    if _nonempty_str(sample_run) != expected_run:
                        identity_errors.append(
                            f"watchdog jsonl row {index} run_id {sample_run!r} != {expected_run!r}"
                        )
                sample_pid = sample.get("pid")
                if sample_pid is not None and "pid" in receipt_id:
                    if _as_int(sample_pid) != receipt_id["pid"]:
                        identity_errors.append(
                            f"watchdog jsonl row {index} pid {sample_pid!r} != receipt pid"
                        )

        seen_run_ids = set()
        for index, row in enumerate(answers, start=1):
            row_run = _nonempty_str(row.get("run_id"))
            if row_run is None:
                identity_errors.append(f"answer row {index} missing run_id")
            else:
                seen_run_ids.add(row_run)
                if expected_run is not None and row_run != expected_run:
                    identity_errors.append(
                        f"answer row {index} run_id {row_run!r} != receipt run_id {expected_run!r}"
                    )
            row_started = _row_started_ts(row)
            if row_started is None:
                identity_errors.append(f"answer row {index} missing started timestamp")
            elif "started_ts" in receipt_id and "ended_ts" in receipt_id:
                if row_started + 1e-6 < receipt_id["started_ts"] or row_started - 1e-6 > receipt_id["ended_ts"]:
                    identity_errors.append(
                        f"answer row {index} started timestamp outside receipt window"
                    )
            row_model = _row_model(row)
            if row_model is None:
                identity_errors.append(f"answer row {index} missing or conflicting model alias")
            elif "model_alias" in receipt_id and row_model != receipt_id["model_alias"]:
                identity_errors.append(
                    f"answer row {index} model {row_model!r} != receipt model_alias {receipt_id['model_alias']!r}"
                )
            row_pid = _as_int(row.get("pid"))
            if row_pid is None:
                identity_errors.append(f"answer row {index} missing pid")
            elif "pid" in receipt_id and row_pid != receipt_id["pid"]:
                identity_errors.append(
                    f"answer row {index} pid {row_pid} != receipt pid {receipt_id['pid']}"
                )
        if len(seen_run_ids) > 1:
            identity_errors.append(f"answer JSONL mixes run_id values: {sorted(seen_run_ids)}")

        errors.extend(identity_errors)

    accepted = not errors
    return {
        "accepted": accepted,
        "mode": "totals_only" if totals_only else "identity",
        "errors": errors,
        "totals": totals,
        "receipt_run_id": receipt.get("run_id") if isinstance(receipt, dict) else None,
        "answer_run_ids": sorted(
            {rid for rid in (_nonempty_str(r.get("run_id")) for r in answers) if rid}
        ),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", required=True, type=Path)
    parser.add_argument("--watchdog-summary", required=True, type=Path)
    parser.add_argument("--watchdog-jsonl", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument(
        "--totals-only",
        action="store_true",
        help="Check lengths and usage totals without binding run identity",
    )
    args = parser.parse_args(argv)
    result = validate_run_identity(
        args.answers,
        args.watchdog_summary,
        args.watchdog_jsonl,
        args.receipt,
        totals_only=args.totals_only,
    )
    json.dump(result, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0 if result["accepted"] else 2


if __name__ == "__main__":
    sys.exit(main())
