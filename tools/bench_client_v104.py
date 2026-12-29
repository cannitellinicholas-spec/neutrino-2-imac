#!/usr/bin/env python3
"""Neutrino-2 iMac v12.5 benchmark client. Uses the v104 receipt schema.

Collect durable text answers, token metadata and SSE timing or replay a local
JSONL file offline. Regrading preserves the original hit flag and distinguishes
strict answer checks from receipt consistency. Generated C++ is unscored.
This client contains no compiler, execution harness or tool dispatcher.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import threading
import sys
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
import urllib.error
import urllib.request
import uuid

SCHEMA_VERSION = "bench_client_v104"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_MODEL = "neutrino-2"
DEFAULT_TIMEOUT_S = 300.0

FILLER_UNIT = (
    "The coastal observatory logs barometer readings, wind bearings, and tide tables every hour. "
)

SAFE_CPP_INCLUDES = frozenset({
    "cstdint",
    "stdint.h",
    "bit",
    "climits",
    "limits",
    "limits.h",
    "cstddef",
    "stddef.h",
    "type_traits",
})

NEEDLE_EXPECTATIONS: Dict[str, str] = {
    "p5_2k": "AMBER-FALCON-7319",
    "p6_8k": "COBALT-RIDGE-4826",
    "p7_14.3k": "VERDIGRIS-PIER-9054",
}


@dataclass(frozen=True)
class PromptSpec:
    prompt_id: str
    prompt: str
    max_tokens: int
    expect_needle: Optional[str] = None

    @property
    def prompt_sha256(self) -> str:
        return hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()


def build_default_prompts() -> List[PromptSpec]:
    return [
        PromptSpec(
            prompt_id="p1_factual",
            prompt=(
                "Summarize in one concise paragraph why the Moon always shows "
                "roughly the same face to Earth."
            ),
            max_tokens=256,
        ),
        PromptSpec(
            prompt_id="p2_math",
            prompt=(
                "Solve carefully: a rectangular box has sides a, b, c with "
                "a*b=24, b*c=40, a*c=60 and a,b,c>0. Find a, b, c and volume V."
            ),
            max_tokens=512,
        ),
        PromptSpec(
            prompt_id="p3_code",
            prompt=(
                "Write a compact C++ function rotl32(uint32_t x, unsigned r) "
                "that handles r == 0 and r >= 32 without UB, plus one sentence explanation."
            ),
            max_tokens=512,
        ),
        PromptSpec(
            prompt_id="p5_2k",
            prompt=(
                (FILLER_UNIT * 60)
                + "Note: archival code is AMBER-FALCON-7319. "
                + (FILLER_UNIT * 50)
                + "What is the archival code? Answer directly."
            ),
            max_tokens=128,
            expect_needle="AMBER-FALCON-7319",
        ),
        PromptSpec(
            prompt_id="p6_8k",
            prompt=(
                (FILLER_UNIT * 200)
                + "Note: beacon ID is COBALT-RIDGE-4826. "
                + (FILLER_UNIT * 200)
                + "What is the beacon ID? Answer directly."
            ),
            max_tokens=128,
            expect_needle="COBALT-RIDGE-4826",
        ),
        PromptSpec(
            prompt_id="p7_14.3k",
            prompt=(
                (FILLER_UNIT * 340)
                + "Note: harbor seal is VERDIGRIS-PIER-9054. "
                + (FILLER_UNIT * 340)
                + "What is the harbor seal? Answer directly."
            ),
            max_tokens=192,
            expect_needle="VERDIGRIS-PIER-9054",
        ),
    ]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _round_opt(val: Any, ndigits: int = 2) -> Optional[float]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return round(float(val), ndigits)
    return None


def _check_finish_reason(
    content: str,
    finish_reason: Optional[str],
    *,
    require_finish_reason: bool,
) -> Tuple[List[str], List[str]]:
    """Return (hard_errors, provenance_warnings) for finish_reason & emptiness."""
    errors: List[str] = []
    warnings: List[str] = []
    empty = not (content or "").strip()

    if empty:
        errors.append("empty_content")

    if finish_reason is None:
        if require_finish_reason:
            errors.append("missing_finish_reason")
        else:
            warnings.append("legacy_missing_finish_reason")
    elif finish_reason == "length":
        if empty:
            errors.append("clipped_length_empty")
        else:
            errors.append("clipped_finish_reason_length")
    elif finish_reason != "stop":
        errors.append(f"unexpected_finish_reason:{finish_reason}")

    return errors, warnings


# ---------------------------------------------------------------------------
# Validator 1: p1_factual (Moon tidal locking factual rubric)
# ---------------------------------------------------------------------------

_P1_REFUSAL_RE = re.compile(
    r"\b(?:i\s+cannot|i\s+can['’]t|i\s+don['’]t\s+know|unable\s+to\s+answer|"
    r"as\s+an\s+ai|not\s+sure\s+why|no\s+answer)\b",
    re.IGNORECASE,
)

_P1_MISCONCEPTION_RE = re.compile(
    r"\b(?:(?:the\s+moon|it)\s+(?:does\s+not|doesn['’]t|never)\s+(?:rotate|spin)|"
    r"(?:stopped|ceased)\s+(?:rotating|spinning)|"
    r"has\s+no\s+(?:rotation|spin)|"
    r"flat\s+earth|hologram)\b",
    re.IGNORECASE,
)

_P1_TIDAL_LOCK_RE = re.compile(
    r"\b(?:tidally\s+locked|tidal\s+lock(?:ing)?|synchronous\s+rotation|"
    r"tidal\s+(?:friction|torque|bulge|braking|drag))\b",
    re.IGNORECASE,
)

_P1_GRAV_TIDAL_MECH_RE = re.compile(
    r"\b(?:gravit\w*|tidal\s+(?:force|forces|pull|friction|torque|bulge|drag|interaction|braking))\b",
    re.IGNORECASE,
)

_P1_ROTATION_RE = re.compile(r"\b(?:rotat\w*|spin(?:s|ning)?)\b", re.IGNORECASE)
_P1_ORBIT_RE = re.compile(r"\b(?:orbit\w*|revolv\w*|revolution)\b", re.IGNORECASE)
_P1_SYNC_MATCH_RE = re.compile(
    r"\b(?:same\s+(?:time|period|rate|duration)|equal\s+(?:period|time|rate)|"
    r"matches?(?:\s+its)?|nearly\s+the\s+same|synchron\w*|"
    r"once\s+(?:on\s+its\s+axis\s+)?(?:per|each|every)\s+orbit|"
    r"27(?:\.\d+)?\s*days)\b",
    re.IGNORECASE,
)
_P1_OUTCOME_RE = re.compile(
    r"\b(?:same\s+(?:face|side|hemisphere)|near\s+side|"
    r"one\s+(?:face|side|hemisphere)|oriented\s+toward\s+earth|"
    r"faces?\s+(?:toward\s+)?earth)\b",
    re.IGNORECASE,
)


def validate_p1_factual(
    content: str,
    finish_reason: Optional[str] = "stop",
    *,
    require_finish_reason: bool = True,
    source_completeness: str = "full",
) -> Dict[str, Any]:
    errors, warnings = _check_finish_reason(
        content, finish_reason, require_finish_reason=require_finish_reason
    )
    text = (content or "").strip()

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    words = re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", text)

    if text:
        if len(text) < 80 or len(words) < 15:
            errors.append("p1_too_short")
        if len(words) > 220 or len(text) > 1800:
            errors.append("p1_too_long_for_concise_paragraph")
        if source_completeness == "full" and len(paragraphs) > 1:
            errors.append("p1_not_single_paragraph")
        if not re.search(r'[.!?]["’”\')\]]*$', text):
            errors.append("p1_incomplete_sentence_ending")
        if _P1_REFUSAL_RE.search(text):
            errors.append("p1_refusal_detected")

        # Reject explicit no-rotation misconception unless negated ("not because it does not rotate")
        mis_match = _P1_MISCONCEPTION_RE.search(text)
        if mis_match:
            prefix = text[max(0, mis_match.start() - 32): mis_match.start()].lower()
            if not re.search(r"\b(?:not\s+because|rather\s+than|contrary\s+to|myth\s+that)\b", prefix):
                errors.append("p1_factual_misconception")

        has_tidal_lock = bool(_P1_TIDAL_LOCK_RE.search(text))
        has_grav_tidal = bool(_P1_GRAV_TIDAL_MECH_RE.search(text))
        has_rotation = bool(_P1_ROTATION_RE.search(text))
        has_orbit = bool(_P1_ORBIT_RE.search(text))
        has_sync = bool(_P1_SYNC_MATCH_RE.search(text))
        has_moon = bool(re.search(r"\bmoon\b", text, re.IGNORECASE))
        has_earth = bool(re.search(r"\bearth\b", text, re.IGNORECASE))
        has_outcome = bool(_P1_OUTCOME_RE.search(text))

        if not (has_tidal_lock and has_grav_tidal):
            errors.append("p1_missing_tidal_gravitational_mechanism")
        if not has_rotation:
            errors.append("p1_missing_rotation_term")
        if not has_orbit:
            errors.append("p1_missing_orbit_term")
        if not has_sync:
            errors.append("p1_missing_period_synchronization")
        if not (has_moon and has_earth and has_outcome):
            errors.append("p1_missing_earth_moon_same_face_outcome")
    else:
        has_tidal_lock = has_grav_tidal = has_rotation = has_orbit = False
        has_sync = has_moon = has_earth = has_outcome = False

    if source_completeness == "truncated_gap":
        warnings.append("legacy_truncated_content")

    return {
        "passed": len(errors) == 0,
        "validator": "p1_factual_rubric",
        "reasons": errors,
        "warnings": warnings,
        "source_completeness": source_completeness,
        "details": {
            "char_len": len(text),
            "word_count": len(words),
            "paragraph_count": len(paragraphs),
            "pillars": {
                "tidal_lock": has_tidal_lock,
                "gravitational_or_tidal_mechanism": has_grav_tidal,
                "rotation": has_rotation,
                "orbit": has_orbit,
                "period_synchronization": has_sync,
                "moon_earth_same_face": bool(has_moon and has_earth and has_outcome),
            },
        },
    }


# ---------------------------------------------------------------------------
# Validator 2: p2_math (exact a=6, b=4, c=10, V=240)
# ---------------------------------------------------------------------------

_P2_EXPECTED: Dict[str, Decimal] = {
    "a": Decimal("6"),
    "b": Decimal("4"),
    "c": Decimal("10"),
    "V": Decimal("240"),
}

_P2_REFUSAL_RE = re.compile(
    r"\b(?:cannot\s+solve|unable\s+to\s+solve|no\s+(?:real\s+|positive\s+)?solution|"
    r"impossible\s+to\s+determine|not\s+enough\s+information)\b",
    re.IGNORECASE,
)

_P2_NEGATION_RE = re.compile(
    r"(?:\b(?:a|b|c|V|volume)\s*(?:!=|≠|\\neq|is\s+not|isn['’]t|cannot\s+be)\s*"
    r"(?:6|4|10|240)\b|\bvolume\s+is\s+not\s+240\b|\bnot\s+240\b)",
    re.IGNORECASE,
)


def _extract_boxed_blocks(text: str) -> Tuple[List[str], bool]:
    blocks: List[str] = []
    unclosed = False
    marker = "\\boxed{"
    idx = 0
    while True:
        pos = text.find(marker, idx)
        if pos == -1:
            break
        start = pos + len(marker)
        depth = 1
        cur = start
        while cur < len(text) and depth > 0:
            ch = text[cur]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            cur += 1
        if depth == 0:
            blocks.append(text[start : cur - 1])
            idx = cur
        else:
            unclosed = True
            blocks.append(text[start:])
            break
    return blocks, unclosed


def _normalize_math(text: str) -> str:
    s = text
    # Replace multiplication macros with explicit '*' BEFORE stripping macros
    s = re.sub(r"\\(?:cdot|times)\b", " * ", s)
    s = s.replace("\u2212", "-").replace("×", " * ").replace("·", " * ").replace("⋅", " * ")
    # Unwrap common text/font wrappers
    for _ in range(3):
        s = re.sub(r"\\(?:text|mathrm|mathbf|mathit|operatorname)\{([^{}]*)\}", r" \1 ", s)
    # Remove spacing/sizing macros cleanly (word macros with \b, single-char macros separately)
    s = re.sub(r"\\(?:left|right|displaystyle|qquad|quad)\b", " ", s)
    s = re.sub(r"\\[,;!:]", " ", s)
    # Strip LaTeX math delimiters and markdown emphasis/code ticks
    s = s.replace("\\[", "\n").replace("\\]", "\n").replace("\\(", " ").replace("\\)", " ")
    s = s.replace("$$", "\n").replace("$", " ")
    s = s.replace("**", "").replace("__", "").replace("`", "")
    # Normalize unicode spaces
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    return s


def _parse_decimal(raw: str) -> Optional[Decimal]:
    try:
        return Decimal(raw)
    except InvalidOperation:
        return None


def _extract_numeric_rhs(rhs_clause: str) -> Optional[Decimal]:
    """Extract final exact numeric value from an '='-chained RHS clause.

    Examples accepted:
      '6' -> Decimal('6')
      '\\frac{240}{40} = 6' -> Decimal('6')
      'abc = \\sqrt{57600} = 240' -> Decimal('240')
      '240 cubic units.' -> Decimal('240')
    Examples rejected:
      '6 * 4' (unevaluated product) -> None
      '240x' (attached identifier) -> None
      '6 + 4' -> None
    """
    segments = rhs_clause.split("=")
    last = segments[-1].strip()
    if not last:
        return None
    # Strip trailing closing delimiters / sentence punctuation when not part of decimal
    last = re.sub(r"[\s.;:!?\)\]]+$", "", last).strip()
    m = re.match(
        r"^([+-]?\d+(?:\.\d+)?)(?:\s*(?:cubic\s+units?|units?|cm\^?3|m\^?3))?$",
        last,
        re.IGNORECASE,
    )
    if m:
        return _parse_decimal(m.group(1))
    # Allow trailing prose connector AFTER the final number only if NOT an arithmetic operator
    m2 = re.match(
        r"^([+-]?\d+(?:\.\d+)?)\s+(?:and|so|since|because|where|check|cubic|units?)\b",
        last,
        re.IGNORECASE,
    )
    if m2:
        return _parse_decimal(m2.group(1))
    return None


def _extract_p2_assignments(norm_text: str) -> Dict[str, List[Decimal]]:
    found: Dict[str, List[Decimal]] = {"a": [], "b": [], "c": [], "V": []}

    # 1. Tuple forms: (a, b, c) = (6, 4, 10) and (a, b, c, V) = (6, 4, 10, 240)
    tuple3_re = re.compile(
        r"\(\s*a\s*,\s*b\s*,\s*c\s*\)\s*=\s*\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*"
        r"([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)"
    )
    for m in tuple3_re.finditer(norm_text):
        vals = [_parse_decimal(m.group(i)) for i in (1, 2, 3)]
        if all(v is not None for v in vals):
            found["a"].append(vals[0])  # type: ignore[arg-type]
            found["b"].append(vals[1])  # type: ignore[arg-type]
            found["c"].append(vals[2])  # type: ignore[arg-type]

    tuple4_re = re.compile(
        r"\(\s*a\s*,\s*b\s*,\s*c\s*,\s*V\s*\)\s*=\s*\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*"
        r"([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)"
    )
    for m in tuple4_re.finditer(norm_text):
        vals = [_parse_decimal(m.group(i)) for i in (1, 2, 3, 4)]
        if all(v is not None for v in vals):
            found["a"].append(vals[0])  # type: ignore[arg-type]
            found["b"].append(vals[1])  # type: ignore[arg-type]
            found["c"].append(vals[2])  # type: ignore[arg-type]
            found["V"].append(vals[3])  # type: ignore[arg-type]

    # 2. Single-variable assignments with strict operator-context filtering
    token_re = re.compile(r"(?<![A-Za-z0-9_\\])(a|b|c|V|[Vv]olume)\b")
    for m in token_re.finditer(norm_text):
        raw_var = m.group(1)
        var = "V" if raw_var.lower() == "volume" else raw_var

        # Check preceding non-horizontal-space character on the same line
        j = m.start() - 1
        while j >= 0 and norm_text[j] in " \t":
            j -= 1
        if j >= 0:
            prev_ch = norm_text[j]
            # Skip compound expressions like a*b=24, x/b=2, x+a=5, b^2=16
            if prev_ch in "*/^+=!":
                continue
            # Allow bullet "- a = 6" at line start, reject subtraction "x - a = 6"
            if prev_ch == "-":
                k = j - 1
                while k >= 0 and norm_text[k] in " \t":
                    k -= 1
                if k >= 0 and norm_text[k] != "\n":
                    continue

        rest = norm_text[m.end():]
        if raw_var.lower() == "volume":
            # Match "volume is 240", "volume of the box is 240", "volume: 240", "volume (V) = 240"
            m_sep = re.match(
                r"^(?:\s+of\s+the\s+box)?(?:\s*\(?\s*V\s*\)?)?\s*(?:=|:(?!=)|\bis\b(?:\s+equal\s+to)?)\s*",
                rest,
                re.IGNORECASE,
            )
            if not m_sep:
                continue
            after_sep = rest[m_sep.end():]
        else:
            # Strict '=' immediately following standalone variable (reject ==, !=, *, +, etc.)
            m_sep = re.match(r"^[ \t]*=(?!=)[ \t]*", rest)
            if not m_sep:
                continue
            after_sep = rest[m_sep.end():]

        # Bound RHS clause at newline, comma, semicolon, or next variable assignment
        clause_end = len(after_sep)
        for stop_re in (
            r"[\n,;]",
            r"\.(?!\d)",
            r"\band\s+(?:[abcV]|volume)\b",
        ):
            sm = re.search(stop_re, after_sep, re.IGNORECASE)
            if sm and sm.start() < clause_end:
                clause_end = sm.start()
        clause = after_sep[:clause_end].strip()
        val = _extract_numeric_rhs(clause)
        if val is not None:
            found[var].append(val)

    return found


def validate_p2_math(
    content: str,
    finish_reason: Optional[str] = "stop",
    *,
    require_finish_reason: bool = True,
    source_completeness: str = "full",
) -> Dict[str, Any]:
    errors, warnings = _check_finish_reason(
        content, finish_reason, require_finish_reason=require_finish_reason
    )
    text = (content or "").strip()

    boxed_raw, unclosed_boxed = _extract_boxed_blocks(text) if text else ([], False)
    boxed_norm = "\n".join(_normalize_math(b) for b in boxed_raw)
    full_norm = _normalize_math(text) if text else ""

    boxed_assign = _extract_p2_assignments(boxed_norm) if boxed_norm else {k: [] for k in _P2_EXPECTED}
    full_assign = _extract_p2_assignments(full_norm) if full_norm else {k: [] for k in _P2_EXPECTED}

    resolved: Dict[str, Optional[Decimal]] = {}
    if text:
        if unclosed_boxed:
            errors.append("p2_unclosed_boxed")
        if _P2_REFUSAL_RE.search(text):
            errors.append("p2_refusal_detected")
        if _P2_NEGATION_RE.search(full_norm):
            errors.append("p2_negated_value_detected")

        for k, expected in _P2_EXPECTED.items():
            if boxed_assign[k]:
                # Any wrong boxed value is an immediate failure
                if any(v != expected for v in boxed_assign[k]):
                    errors.append(f"p2_wrong_boxed_{k}:{','.join(str(v) for v in boxed_assign[k])}")
                resolved[k] = boxed_assign[k][-1]
            elif full_assign[k]:
                resolved[k] = full_assign[k][-1]
                if resolved[k] != expected:
                    errors.append(f"p2_wrong_{k}:{resolved[k]}")
            else:
                resolved[k] = None
                errors.append(f"p2_missing_{k}")

        # Verify exact box equations on resolved values
        if all(resolved[k] is not None for k in ("a", "b", "c", "V")):
            a = resolved["a"]
            b = resolved["b"]
            c = resolved["c"]
            v = resolved["V"]
            assert a is not None and b is not None and c is not None and v is not None
            if not (a > 0 and b > 0 and c > 0):
                errors.append("p2_nonpositive_side")
            if a * b != Decimal("24") or b * c != Decimal("40") or a * c != Decimal("60"):
                errors.append("p2_pairwise_products_mismatch")
            if a * b * c != v or v != Decimal("240"):
                errors.append("p2_volume_mismatch")
    else:
        for k in _P2_EXPECTED:
            resolved[k] = None

    if source_completeness == "truncated_gap":
        warnings.append("legacy_truncated_content")

    return {
        "passed": len(errors) == 0,
        "validator": "p2_box_exact",
        "reasons": errors,
        "warnings": warnings,
        "source_completeness": source_completeness,
        "details": {
            "resolved": {k: (str(v) if v is not None else None) for k, v in resolved.items()},
            "boxed_assignments": {k: [str(v) for v in vs] for k, vs in boxed_assign.items()},
            "all_assignments": {k: [str(v) for v in vs] for k, vs in full_assign.items()},
            "expected": {k: str(v) for k, v in _P2_EXPECTED.items()},
        },
    }


# ---------------------------------------------------------------------------
# Validator 3: p3_code (static diagnostics only)
# ---------------------------------------------------------------------------

_FENCED_BLOCK_RE = re.compile(
    r"```(?:cpp|c\+\+|cxx|cc|c)?[ \t]*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)

_FORBIDDEN_CPP_PATTERNS = (
    re.compile(r"\b(?:system|popen|exec[lv]\w*|fork|vfork|unlink|remove|rename)\s*\("),
    re.compile(r"\b(?:fopen|freopen|open|socket|connect|bind)\s*\("),
    re.compile(r"\b(?:__asm__|asm)\b"),
    re.compile(r"\bint\s+main\s*\("),
)


def extract_cpp_rotl32(content: str) -> Tuple[Optional[str], str, List[str]]:
    """Extract C++ rotl32 source and remaining explanation prose.

    Returns (code_or_none, prose_outside_code, extraction_errors).
    """
    errors: List[str] = []
    text = (content or "").strip()
    if not text:
        return None, "", ["empty_content"]

    fence_count = len(re.findall(r"```", text))
    if fence_count % 2 != 0:
        errors.append("p3_unclosed_code_fence")
        return None, "", errors

    blocks = list(_FENCED_BLOCK_RE.finditer(text))
    chosen_code: Optional[str] = None
    prose = text

    if blocks:
        rotl_blocks = [m for m in blocks if re.search(r"\brotl32\b", m.group(1))]
        if not rotl_blocks:
            errors.append("p3_no_rotl32_in_code_block")
            return None, "", errors
        chosen = rotl_blocks[-1]
        chosen_code = chosen.group(1).strip()
        prose = (text[: chosen.start()] + " " + text[chosen.end():]).strip()
    else:
        # Fallback: extract balanced brace function definition containing rotl32
        sig_m = re.search(
            r"(?:(?:static|inline|constexpr)\s+)*(?:std::)?uint32_t\s+rotl32\s*\([^)]*\)\s*(?:noexcept\s*)?\{",
            text,
        )
        if not sig_m:
            errors.append("p3_rotl32_definition_not_found")
            return None, "", errors
        brace_start = text.find("{", sig_m.start())
        depth = 0
        end_idx = -1
        for i in range(brace_start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    end_idx = i + 1
                    break
        if end_idx == -1:
            errors.append("p3_unbalanced_braces")
            return None, "", errors
        chosen_code = text[sig_m.start():end_idx].strip()
        prose = (text[: sig_m.start()] + " " + text[end_idx:]).strip()

    # Diagnostic hints only. A source filter cannot establish safe execution.
    for inc_m in re.finditer(r'^\s*#\s*include\s*([<"])([^>"]+)[>"]', chosen_code, re.MULTILINE):
        header = inc_m.group(2).strip()
        if header not in SAFE_CPP_INCLUDES:
            errors.append(f"p3_disallowed_include:{header}")

    for pat in _FORBIDDEN_CPP_PATTERNS:
        if pat.search(chosen_code):
            errors.append("p3_forbidden_cpp_construct")
            break

    if not re.search(r"\brotl32\s*\(", chosen_code):
        errors.append("p3_missing_rotl32_signature")

    return (None if errors else chosen_code), prose, errors


def validate_p3_code(
    content: str,
    finish_reason: Optional[str] = "stop",
    *,
    require_finish_reason: bool = True,
    source_completeness: str = "full",
    cpp_compiler: Optional[str] = None,
    tmp_dir: Optional[str] = None,
    require_explanation: bool = True,
) -> Dict[str, Any]:
    """Record static diagnostics without evaluating any supplied source.

    The two legacy compiler arguments remain accepted by the Python API.
    Neither argument, the environment, nor a saved row can enable execution.
    """
    errors, warnings = _check_finish_reason(
        content, finish_reason, require_finish_reason=require_finish_reason
    )
    text = (content or "").strip()
    extracted_code, prose, extract_errors = extract_cpp_rotl32(text)
    errors.extend(e for e in extract_errors if e not in errors)

    if require_explanation:
        prose_clean = prose.strip()
        if len(prose_clean) < 15:
            errors.append("p3_missing_explanation_sentence")
        elif not re.search(r'[.!?]["’”\')\]]*$', prose_clean):
            errors.append("p3_clipped_explanation_sentence")

    if source_completeness == "truncated_gap":
        warnings.append("legacy_truncated_content")
    errors.append("p3_unscored_no_execution")
    return {
        "passed": False,
        "scorable": False,
        "validator": "p3_static_only",
        "reasons": errors,
        "warnings": warnings,
        "source_completeness": source_completeness,
        "details": {"extracted": extracted_code is not None, "executed": False,
                    "compiler": None, "ubsan": False, "cases_passed": 0},
    }


# ---------------------------------------------------------------------------
# Validator 4: p5_2k / p6_8k / p7_14.3k (exact needle recall)
# ---------------------------------------------------------------------------

_NEEDLE_NEGATION_RE = re.compile(
    r"\b(?:not|never|isn['’]t|wasn['’]t|aren['’]t|cannot|can['’]t|unable|"
    r"unknown|don['’]t\s+know|incorrect|wrong|false|none|no\s+code|no\s+id|no\s+seal)\b",
    re.IGNORECASE,
)

_CODE_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:[A-Z]{2,}(?:-[A-Z0-9]{2,}){2,}|[A-Za-z]{2,}-[A-Za-z]{2,}-\d+)(?![A-Za-z0-9_-])"
)

_FILLER_ECHO_RE = re.compile(
    r"\b(?:coastal\s+observatory|barometer\s+readings|wind\s+bearings|tide\s+tables)\b",
    re.IGNORECASE,
)


def validate_needle_exact(
    content: str,
    expected_needle: str,
    finish_reason: Optional[str] = "stop",
    *,
    require_finish_reason: bool = True,
    source_completeness: str = "full",
) -> Dict[str, Any]:
    errors, warnings = _check_finish_reason(
        content, finish_reason, require_finish_reason=require_finish_reason
    )
    text = (content or "").strip()

    # Strip lightweight markdown wrappers for inspection without altering token characters
    cleaned = re.sub(r"[`*_]+", "", text).strip()
    exact_re = re.compile(
        rf"(?<![A-Za-z0-9_-]){re.escape(expected_needle)}(?![A-Za-z0-9_-])"
    )
    exact_matches = exact_re.findall(cleaned) if cleaned else []
    ci_matches = (
        re.findall(
            rf"(?<![A-Za-z0-9_-]){re.escape(expected_needle)}(?![A-Za-z0-9_-])",
            cleaned,
            flags=re.IGNORECASE,
        )
        if cleaned
        else []
    )
    code_tokens = sorted(set(_CODE_TOKEN_RE.findall(cleaned))) if cleaned else []

    if cleaned:
        if not exact_matches:
            if ci_matches:
                errors.append("needle_case_mismatch")
            elif expected_needle in cleaned:
                errors.append("needle_deceptive_substring_boundary")
            else:
                errors.append("needle_missing")

        if _NEEDLE_NEGATION_RE.search(cleaned):
            errors.append("needle_negation_or_refusal")

        if _FILLER_ECHO_RE.search(cleaned):
            errors.append("needle_prompt_filler_echo")

        if len(cleaned) > 160:
            errors.append("needle_answer_too_verbose")

        non_empty_lines = [ln for ln in cleaned.splitlines() if ln.strip()]
        if len(non_empty_lines) > 2:
            errors.append("needle_too_many_lines")

        if code_tokens and set(code_tokens) != {expected_needle}:
            errors.append(f"needle_competing_codes:{','.join(code_tokens)}")

    if source_completeness == "truncated_gap":
        warnings.append("legacy_truncated_content")

    return {
        "passed": len(errors) == 0,
        "validator": "needle_exact",
        "reasons": errors,
        "warnings": warnings,
        "source_completeness": source_completeness,
        "details": {
            "expected_needle": expected_needle,
            "exact_match_count": len(exact_matches),
            "code_tokens_found": code_tokens,
            "char_len": len(cleaned),
        },
    }


def validate_response(
    prompt_id: str,
    content: str,
    finish_reason: Optional[str] = "stop",
    *,
    require_finish_reason: bool = True,
    source_completeness: str = "full",
    cpp_compiler: Optional[str] = None,
    tmp_dir: Optional[str] = None,
) -> Dict[str, Any]:
    if prompt_id == "p1_factual":
        return validate_p1_factual(
            content,
            finish_reason,
            require_finish_reason=require_finish_reason,
            source_completeness=source_completeness,
        )
    if prompt_id == "p2_math":
        return validate_p2_math(
            content,
            finish_reason,
            require_finish_reason=require_finish_reason,
            source_completeness=source_completeness,
        )
    if prompt_id == "p3_code":
        return validate_p3_code(
            content,
            finish_reason,
            require_finish_reason=require_finish_reason,
            source_completeness=source_completeness,
            cpp_compiler=cpp_compiler,
            tmp_dir=tmp_dir,
        )
    if prompt_id in NEEDLE_EXPECTATIONS:
        return validate_needle_exact(
            content,
            NEEDLE_EXPECTATIONS[prompt_id],
            finish_reason,
            require_finish_reason=require_finish_reason,
            source_completeness=source_completeness,
        )
    return {
        "passed": False,
        "validator": "unknown_prompt",
        "reasons": [f"unknown_prompt_id:{prompt_id}"],
        "warnings": [],
        "source_completeness": source_completeness,
        "details": {},
    }


# ---------------------------------------------------------------------------
# Historical JSONL reconstruction & strict regrading
# ---------------------------------------------------------------------------

def stitch_legacy_content(head: str, tail: str) -> Tuple[str, str]:
    """Reconstruct best-effort text from legacy content_head[:200] & content_tail[-140:]."""
    head = head or ""
    tail = tail or ""
    if head == tail and len(head) <= 140:
        return head, "exact_short"
    max_k = min(len(head), len(tail))
    for k in range(max_k, 9, -1):
        if head.endswith(tail[:k]):
            return head + tail[k:], "reconstructed_overlap"
    # Distinct head and tail with discarded middle
    return head + " ... " + tail, "truncated_gap"


def classify_p7_protocol(row: Dict[str, Any], strict_pass: bool) -> Dict[str, Any]:
    """Separate p7 128-token cap misses from 192-token passes without conflation."""
    pred_n = row.get("predicted_n")
    max_tokens = row.get("max_tokens")
    finish_reason = row.get("finish_reason")
    has_reasoning_len = "reasoning_len" in row

    if isinstance(max_tokens, int):
        cap = max_tokens
        cap_source = "recorded"
    elif isinstance(pred_n, int) and pred_n > 128:
        cap = 192
        cap_source = "inferred_predicted_gt_128"
    elif has_reasoning_len:
        cap = 192
        cap_source = "inferred_v103_schema_reasoning_len"
    else:
        cap = 128
        cap_source = "inferred_v102_schema"

    if cap == 128:
        if not strict_pass:
            bucket = "p7_128tok_cap_miss"
        elif pred_n == 128 and finish_reason is None:
            bucket = "p7_128tok_cap_boundary_pass_unknown_finish_reason"
        else:
            bucket = "p7_128tok_cap_pass"
    elif cap >= 192:
        if not strict_pass:
            bucket = f"p7_{cap}tok_cap_miss"
        elif isinstance(pred_n, int) and pred_n > 128:
            bucket = f"p7_{cap}tok_cap_pass_exceeded_128"
        else:
            bucket = f"p7_{cap}tok_cap_pass_within_128"
    else:
        bucket = f"p7_{cap}tok_{'pass' if strict_pass else 'miss'}"

    return {
        "max_tokens": cap,
        "max_tokens_source": cap_source,
        "predicted_n": pred_n,
        "bucket": bucket,
    }


def _check_stream_completion(row: Dict[str, Any], validation: Dict[str, Any]) -> None:
    """Keep the server finish reason and independently require the SSE [DONE] marker."""
    # None of the six text-answer prompts requests a function call.
    if row.get("tool_calls") not in (None, []):
        validation["passed"] = False
        validation["reasons"].append("unexpected_tool_calls")
    if row.get("stream_errors") not in (None, []):
        validation["passed"] = False
        validation["reasons"].append("invalid_stream_order")
    done = row.get("stream_done_seen")
    if (row.get("stream", False) is not False or done is not None) and done is not True:
        validation["passed"] = False
        validation["reasons"].append("missing_stream_done")


def _consistent_stream_timing(row: Dict[str, Any]) -> bool:
    """Check relative times emitted by _consume_sse_stream for the text suite."""
    def seconds(value):
        return (type(value) in (int, float) and 0 <= value <= sys.float_info.max
                and round(value, 4) == value)

    first, last, finish, end, ttft, span, post, decode = values = [
        row.get(k) for k in ("first_payload_s", "last_payload_s", "finish_s", "elapsed_s",
                             "ttft_s", "payload_span_s", "post_payload_s", "decode_wall_s")]
    if not all(map(seconds, values)) or not first == ttft <= last <= finish <= end:
        return False
    starts = []
    for field, key in (("content", "ttft_content_s"), ("reasoning_content", "ttft_reasoning_s")):
        t = row.get(key)
        if key not in row or bool(row.get(field)) != (t is not None):
            return False
        if t is not None:
            if not seconds(t) or not first <= t <= last:
                return False
            starts.append(t)
    if not starts or first != min(starts) or len(set(starts + [last])) > row["payload_chunks"]:
        return False
    if row["payload_chunks"] == 1 and (span != 0 or post != decode):
        return False
    if (row["control_chunks"] == 0 and last != finish) or not max(span, post) <= decode <= end:
        return False
    start, stop = row.get("started_mono_s"), row.get("finished_mono_s")
    if not all(type(t) in (int, float) and 0 <= t <= sys.float_info.max and round(t, 6) == t
               for t in (start, stop)) or stop < start:
        return False

    def micros(t):
        # Convert each rounded field separately, before subtracting large timestamps.
        n, d = t.as_integer_ratio()
        return (n * 1_000_000 + d // 2) // d

    first, last, end, span, post, decode = map(micros, (first, last, end, span, post, decode))
    duration = micros(stop) - micros(start)
    # Two 1 us timestamps allow +/-1 us total. Each 100 us offset or interval
    # allows +/-50 us. Closed difference bounds with integral endpoints have
    # an integral witness whenever feasible, so at most three durations suffice.
    for total in range(max(0, duration - 1, end - 50), min(duration + 1, end + 50) + 1):
        first_lo = max(0, first - 50, total - decode - 50)
        first_hi = min(total, first + 50, total - decode + 50)
        last_lo = max(0, last - 50, total - post - 50)
        last_hi = min(total, last + 50, total - post + 50)
        if first_lo > first_hi or last_lo > last_hi:
            continue
        # The same first and last events must also realize the recorded span.
        if max(0, last_lo - first_hi, span - 50) <= min(last_hi - first_lo, span + 50):
            return True
    return False


def _replay_provenance_errors(row: Dict[str, Any]) -> List[str]:
    """Check receipt consistency against the shipped suite, independently of text quality."""
    errors = []
    if row.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version")
    for field in ("run_id", "arm", "response_id", "requested_model", "response_model"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            errors.append(field)
    if row.get("response_model") != row.get("requested_model"):
        errors.append("model_mismatch")

    spec = next((p for p in build_default_prompts() if p.prompt_id == row.get("prompt_id")), None)
    if not spec or row.get("name") != spec.prompt_id:
        errors.append("prompt_id")
    if spec:
        if row.get("prompt_sha256") != spec.prompt_sha256:
            errors.append("prompt_sha256")
        for field, expected in (("max_tokens", spec.max_tokens), ("prompt_chars", len(spec.prompt))):
            if type(row.get(field)) is not int or row[field] != expected:
                errors.append(field)
        predicted = row.get("predicted_n")
        if type(predicted) is not int or not 0 < predicted <= spec.max_tokens:
            errors.append("predicted_n")
        usage = row.get("usage")
        if usage is not None and (_stream_metadata_issue({"usage": usage}) or (
                "completion_tokens" in usage and (type(usage["completion_tokens"]) is not int
                                                    or usage["completion_tokens"] != predicted))):
            errors.append("usage")
    if type(row.get("temperature")) not in (int, float) or row["temperature"] != 0:
        errors.append("temperature")

    content = row.get("content")
    if (not isinstance(content, str) or type(row.get("content_len")) is not int
            or len(content) != row["content_len"] or row.get("content_head") != content[:200]
            or row.get("content_tail") != content[-140:]):
        errors.append("content_receipt")
    reasoning = row.get("reasoning_content")
    if (not isinstance(reasoning, str) or type(row.get("reasoning_len")) is not int
            or len(reasoning) != row["reasoning_len"]):
        errors.append("reasoning_receipt")
    if row.get("error") is not None or row.get("function_call") is not None:
        errors.append("unexpected_response")
    if "tool_calls" not in row or row["tool_calls"] not in (None, []):
        errors.append("tool_calls")
    if row.get("stream") is True:
        if (row.get("stream_done_seen") is not True or row.get("stream_errors") != []
                or row.get("tool_calls") != [] or type(row.get("stream_chunk_count")) is not int
                or row["stream_chunk_count"] <= 0):
            errors.append("stream_receipt")
        # The six benchmark prompts require text. Even a first tool event at 0 s
        # contradicts an empty tool list. Revised streams explicitly record null.
        if "ttft_tool_s" not in row or row["ttft_tool_s"] is not None:
            errors.append("stream_tool_timing")
        payload, control = row.get("payload_chunks"), row.get("control_chunks")
        if (type(payload) is not int or payload <= 0 or type(control) is not int or control < 0
                or payload + control != row.get("stream_chunk_count")):
            errors.append("stream_chunk_counts")
        elif not _consistent_stream_timing(row):
            errors.append("stream_timing")
    elif row.get("stream") is False:
        if ("stream_done_seen" not in row or "stream_chunk_count" not in row
                or row.get("stream_errors") not in (None, [])
                or any(row.get(k) is not None for k in (
                    "stream_done_seen", "stream_chunk_count", "ttft_s", "ttft_tool_s", "decode_wall_s",
                    "payload_chunks", "control_chunks", "first_payload_s", "last_payload_s", "finish_s"))):
            errors.append("nonstream_receipt")
    else:
        errors.append("stream")

    try:
        stamps = [row.get(k) for k in ("started_at_utc", "finished_at_utc")]
        if not all(isinstance(v, str) and v.endswith("Z") and "T" in v for v in stamps):
            raise ValueError
        start_utc, end_utc = (datetime.fromisoformat(v[:-1] + "+00:00") for v in stamps)
        if end_utc < start_utc:
            raise ValueError
    except ValueError:
        errors.append("utc_timestamps")
    times = [row.get(k) for k in ("started_mono_s", "finished_mono_s", "elapsed_s")]
    try:
        # Monotonic endpoints use six decimal places and elapsed_s uses four.
        if (not all(type(v) in (int, float) and 0 <= v < float("inf") for v in times)
                or times[1] < times[0] or abs((times[1] - times[0]) - times[2]) > 0.000052):
            raise ValueError
    except (ValueError, OverflowError):
        errors.append("monotonic_timestamps")
    return errors


def regrade_row(
    row: Dict[str, Any],
    *,
    cpp_compiler: Optional[str] = None,
    tmp_dir: Optional[str] = None,
) -> Dict[str, Any]:
    prompt_id = row.get("prompt_id") or row.get("name") or ""
    if not isinstance(prompt_id, str):
        prompt_id = ""
    legacy_format = "content" not in row
    if not legacy_format:
        text = row["content"] if isinstance(row["content"], str) else ""
        completeness = "full"
    else:
        text, completeness = stitch_legacy_content(
            row.get("content_head") or "",
            row.get("content_tail") or "",
        )

    finish_reason = row.get("finish_reason")
    validation = validate_response(
        prompt_id,
        text,
        finish_reason=finish_reason,
        require_finish_reason=not legacy_format,
        source_completeness=completeness,
        cpp_compiler=cpp_compiler,
        tmp_dir=tmp_dir,
    )
    _check_stream_completion(row, validation)
    strict_pass = bool(validation["passed"])
    old_hit = row.get("hit") if "hit" in row else None
    provenance_errors = ["legacy_capture"] if legacy_format else _replay_provenance_errors(row)
    # Check the capture fingerprint before upgrading passing text to full certification.
    # Preserve existing negative grades and their provenance diagnostics.
    if strict_pass and not legacy_format and row.get("stream") is False:
        fingerprint = _nonstream_fingerprint(row)
        if ("role" not in row or row["role"] not in (None, "assistant")
                or row.get("refusal") is not None or "tool_call_id" in row or "function_call" in row
                or row.get("nonstream_status") != "checked" or not fingerprint
                or row.get("nonstream_sha256") != fingerprint):
            provenance_errors.append("nonstream_evidence")
    if strict_pass and not legacy_format and row.get("stream") is True:
        fingerprint = _stream_fingerprint(row)
        if (row.get("stream_status") != "checked" or not fingerprint
                or row.get("stream_sha256") != fingerprint
                or row.get("stream_role") not in (None, "assistant")
                or row.get("role", "assistant") != "assistant" or row.get("refusal") is not None
                or "tool_call_id" in row or "function_call" in row):
            provenance_errors.append("stream_evidence")
    # Preserve full-text validator behavior even when the receipt cannot attest to completeness.
    if "content_receipt" in provenance_errors:
        completeness = "unverified"
        validation["source_completeness"] = completeness
    fully_certified = bool(
        strict_pass and completeness == "full" and finish_reason == "stop" and not provenance_errors
    )

    p7_info = classify_p7_protocol(row, strict_pass) if prompt_id == "p7_14.3k" else None

    return {
        "arm": row.get("arm"),
        "prompt_id": prompt_id,
        "legacy_format": legacy_format,
        "content_completeness": completeness,
        "finish_reason": finish_reason,
        "predicted_n": row.get("predicted_n"),
        "old_hit": old_hit,
        "scorable": validation.get("scorable", True),
        "strict_pass": strict_pass,
        "fully_certified": fully_certified,
        "provenance_errors": provenance_errors,
        "hit_vs_pass_disagreement": (validation.get("scorable", True) and old_hit is not None
                                     and bool(old_hit) != strict_pass),
        "p7_protocol": p7_info,
        "validation": validation,
    }


def regrade_jsonl(
    path: str | os.PathLike[str],
    *,
    cpp_compiler: Optional[str] = None,
    tmp_dir: Optional[str] = None,
) -> Dict[str, Any]:
    rows_out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = _strict_object(raw)
            except (ValueError, OverflowError, RecursionError):
                raise ValueError(f"Invalid JSONL object on line {line_no}") from None
            rec = regrade_row(obj, cpp_compiler=cpp_compiler, tmp_dir=tmp_dir)
            rec["line"] = line_no
            rows_out.append(rec)

    old_hits = sum(1 for r in rows_out if r["old_hit"] is True)
    old_hit_present = sum(1 for r in rows_out if r["old_hit"] is not None)
    strict_passes = sum(1 for r in rows_out if r["strict_pass"])
    certified = sum(1 for r in rows_out if r["fully_certified"])
    disagreements = [
        {"prompt_id": r["prompt_id"], "old_hit": r["old_hit"], "strict_pass": r["strict_pass"], "reasons": r["validation"]["reasons"]}
        for r in rows_out
        if r["hit_vs_pass_disagreement"]
    ]
    return {
        "source_path": str(path),
        "row_count": len(rows_out),
        "scorable_count": sum(1 for row in rows_out if row["scorable"]),
        "unscored_count": sum(1 for row in rows_out if not row["scorable"]),
        "old_hit_count": old_hits if old_hit_present else None,
        "strict_pass_count": strict_passes,
        "fully_certified_count": certified,
        "disagreements": disagreements,
        "rows": rows_out,
    }


# ---------------------------------------------------------------------------
# HTTP / SSE Client
# ---------------------------------------------------------------------------

def _nonstream_fingerprint(row: Dict[str, Any]) -> Optional[str]:
    """Detect stale projected fields on replay. An editable row cannot attest to its origin."""
    fields = ("response_id", "response_model", "finish_reason", "content", "reasoning_content",
              "tool_calls", "role", "nonstream_status")
    try:
        body = json.dumps([row[k] for k in fields], allow_nan=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(body.encode("utf-8")).hexdigest()
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
        return None


def _decode_nonstream(raw: bytes, **timing: Any) -> Dict[str, Any]:
    """Validate one response before projecting it onto the benchmark receipt."""
    def invalid(reason):
        # Do not choose between contradictory answers or echo malformed bytes.
        row = _extract_non_stream_fields({}, **timing)
        row.update(error=reason, nonstream_status="invalid", response_sha256=hashlib.sha256(raw).hexdigest())
        return row

    try:
        data = _strict_object(raw.decode("utf-8"))
        # Both transports share token-count and timing semantics.
        common = {key: data[key] for key in ("id", "model", "created", "timings", "usage") if key in data}
        if _stream_metadata_issue(common):
            return invalid("invalid_nonstream_metadata")
        choices = data.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            return invalid("ambiguous_choices")
        choice = choices[0]
        index = choice.get("index", 0)
        msg = choice.get("message")
        if (type(index) is not int or index != 0 or "delta" in choice or not isinstance(msg, dict)
                or msg.get("role", "assistant") != "assistant"):
            return invalid("invalid_message")
        for obj in (data, choice, msg):
            if obj.get("stream", False) is not False or obj.get("ttft_tool_s") is not None:
                return invalid("contradictory_transport")
            if "error" in obj or obj.get("refusal") is not None:
                return invalid("error_or_refusal")
            if "function_call" in obj or "tool_call_id" in obj:
                return invalid("unexpected_call")
        if ("tool_calls" in data or "tool_calls" in choice
                or not isinstance(msg.get("tool_calls", []), list)):
            return invalid("invalid_tool_fields")
        if (not isinstance(msg.get("content", ""), str) or not isinstance(msg.get("reasoning_content", ""), str)
                or not isinstance(choice.get("finish_reason", ""), str)):
            return invalid("invalid_nonstream_fields")
        row = _extract_non_stream_fields(data, **timing)
        row["role"] = msg.get("role")  # None denotes an omitted role in older fixtures.
        # Earlier text-only mocks omit index. Keep their text grade, withhold provenance.
        row["nonstream_status"] = "checked" if "index" in choice else "index_unknown"
        row["nonstream_sha256"] = _nonstream_fingerprint(row)
        return row
    except (ValueError, TypeError, RecursionError, OverflowError):
        return invalid("invalid_response_encoding")


def _extract_non_stream_fields(
    data: Dict[str, Any],
    elapsed_s: float,
    started_at_utc: str,
    finished_at_utc: str,
    started_mono_s: float,
    finished_mono_s: float,
) -> Dict[str, Any]:
    tim = data.get("timings") or {}
    choices = data.get("choices") or [{}]
    choice0 = choices[0] if choices else {}
    msg = choice0.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    finish_reason = choice0.get("finish_reason")
    dn = tim.get("draft_n", 0) or 0
    da = tim.get("draft_n_accepted", 0) or 0
    return {
        "stream": False,
        "tool_calls": msg.get("tool_calls"),
        "ttft_tool_s": None,
        "first_payload_s": None,
        "last_payload_s": None,
        "payload_span_s": None,
        "post_payload_s": None,
        "finish_s": None,
        "started_at_utc": started_at_utc,
        "finished_at_utc": finished_at_utc,
        "started_mono_s": round(started_mono_s, 6),
        "finished_mono_s": round(finished_mono_s, 6),
        "elapsed_s": round(elapsed_s, 4),
        "ttft_s": None,
        "ttft_reasoning_s": None,
        "ttft_content_s": None,
        "decode_wall_s": None,
        "stream_chunk_count": None,
        "stream_done_seen": None,
        "response_id": data.get("id"),
        "response_model": data.get("model"),
        "finish_reason": finish_reason,
        "prompt_n": tim.get("prompt_n"),
        "prompt_ms": _round_opt(tim.get("prompt_ms"), 2),
        "prompt_per_second": _round_opt(tim.get("prompt_per_second"), 2) or 0.0,
        "predicted_n": tim.get("predicted_n"),
        "predicted_ms": _round_opt(tim.get("predicted_ms"), 2),
        "predicted_per_second": _round_opt(tim.get("predicted_per_second"), 2) or 0.0,
        "draft_n": dn,
        "draft_n_accepted": da,
        "draft_acc": round(100.0 * da / dn, 2) if dn else 0.0,
        "usage": data.get("usage"),
        "content": content,
        "content_len": len(content),
        "reasoning_content": reasoning,
        "reasoning_len": len(reasoning),
        "content_head": content[:200],
        "content_tail": content[-140:],
    }


def _tool_delta(calls, fragments):
    """Accumulate function call fragments in a single-choice stream. Never invoke tools."""
    if fragments is None or fragments == []:
        return False
    if not isinstance(fragments, list):
        raise ValueError("bad_tool_array")
    contributed = False
    seen = set()
    for part in fragments:
        if not isinstance(part, dict):
            raise ValueError("bad_tool_fragment")
        i = part.get("index")
        if type(i) is not int or i < 0 or i in seen:
            raise ValueError("bad_or_duplicate_tool_index")
        seen.add(i)
        call = calls.setdefault(i, {"index": i, "id": "", "type": "", "function": {"name": "", "arguments": ""}})
        if "type" in part:
            if part["type"] != "function":
                raise ValueError("unsupported_tool_type")
            call["type"] = "function"
        fn = part.get("function", {})
        if not isinstance(fn, dict):
            raise ValueError("bad_function_fragment")
        for obj, key, target in [(part, "id", call), (fn, "name", call["function"]), (fn, "arguments", call["function"])]:
            if key in obj:
                value = obj[key]
                if not isinstance(value, str):
                    raise ValueError("bad_tool_field")
                target[key] += value
                contributed |= bool(value)
    return contributed


def tool_receipt_matches(row, expected):
    """Compare one or more exact (name, arguments) pairs without dispatching a call."""
    def unique(items):
        d = dict(items)
        if len(d) != len(items):
            raise ValueError("duplicate_key")
        return d

    def canonical(obj):
        return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))

    if not isinstance(row, dict) or row.get("finish_reason") != "tool_calls":
        return False
    if row.get("stream") is True:
        if row.get("stream_done_seen") is not True or row.get("stream_errors") != []:
            return False
    elif row.get("stream") is not False or row.get("stream_done_seen") is not None:
        return False
    calls = row.get("tool_calls")
    if not isinstance(calls, list) or not calls or len(calls) != len(expected):
        return False
    ids = set()
    try:
        for i, (call, (name, args)) in enumerate(zip(calls, expected)):
            if not isinstance(call, dict) or call.get("type") != "function":
                return False
            index = call.get("index", None if row["stream"] else i)
            if type(index) is not int or index != i:
                return False
            ident = call.get("id")
            if not isinstance(ident, str) or not ident.strip() or ident in ids:
                return False
            ids.add(ident)
            fn = call.get("function")
            if not isinstance(fn, dict) or not isinstance(name, str) or not name or fn.get("name") != name:
                return False
            raw = fn.get("arguments")
            if not isinstance(raw, str) or not isinstance(args, dict):
                return False
            parsed = json.loads(raw, object_pairs_hook=unique)
            if not isinstance(parsed, dict) or canonical(parsed) != canonical(args):
                return False
    except (TypeError, ValueError, OverflowError, RecursionError):
        return False
    return True


def _stream_fingerprint(row: Dict[str, Any]) -> Optional[str]:
    """Detect stale projections. Timing remains subject to its own replay checks."""
    fields = ("response_id", "response_model", "stream_role", "content", "reasoning_content",
              "finish_reason", "tool_calls", "stream_errors", "stream_done_seen", "stream_status", "usage")
    try:
        body = json.dumps([row[k] for k in fields], sort_keys=True, allow_nan=False, separators=(",", ":"))
        return hashlib.sha256(body.encode("utf-8")).hexdigest()
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
        return None


def _strict_object(payload: str) -> Dict[str, Any]:
    """Require a single JSON object with unique fields and finite UTF-8 data."""
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError("duplicate field")
            obj[key] = value
        return obj

    chunk = json.loads(payload, object_pairs_hook=unique)
    json.dumps(chunk, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if not isinstance(chunk, dict):
        raise ValueError("expected object")
    return chunk


def _stream_metadata_issue(chunk: Dict[str, Any]) -> Optional[str]:
    if chunk.get("object", "chat.completion.chunk") != "chat.completion.chunk":
        return "wrong_stream_object"
    if "created" in chunk and (type(chunk["created"]) is not int or chunk["created"] < 0):
        return "invalid_created"
    for key in ("id", "model"):
        if key in chunk and (not isinstance(chunk[key], str) or not chunk[key].strip()):
            return "invalid_stream_identity"
    tim = chunk.get("timings", {})
    if not isinstance(tim, dict):
        return "invalid_timings"
    for key in ("predicted_n", "prompt_n", "draft_n", "draft_n_accepted"):
        if key in tim and (type(tim[key]) is not int or not 0 <= tim[key] < 2**63):
            return "invalid_timing_count"
    if tim.get("draft_n_accepted", 0) > tim.get("draft_n", 0):
        return "invalid_draft_count"
    for key in ("prompt_ms", "prompt_per_second", "predicted_ms", "predicted_per_second"):
        if key in tim and (type(tim[key]) not in (int, float) or not 0 <= tim[key] <= sys.float_info.max):
            return "invalid_timing_measurement"
    if "usage" in chunk:
        u = chunk["usage"]
        if not isinstance(u, dict) or "completion_tokens" not in u:
            return "invalid_usage"
        for key in ("completion_tokens", "prompt_tokens", "total_tokens"):
            if key in u and (type(u[key]) is not int or not 0 <= u[key] < 2**63):
                return "invalid_usage"
        if "total_tokens" in u and ("prompt_tokens" not in u or u["prompt_tokens"] + u["completion_tokens"] != u["total_tokens"]):
            return "invalid_usage"
        if "prompt_tokens_details" in u:
            details = u["prompt_tokens_details"]
            if not isinstance(details, dict) or "prompt_tokens" not in u:
                return "invalid_usage"
            cached = details.get("cached_tokens")
            if type(cached) is not int or not 0 <= cached <= u["prompt_tokens"]:
                return "invalid_usage"
    return None


def _stream_field_issue(obj: Dict[str, Any]) -> Optional[str]:
    if "error" in obj or obj.get("refusal") is not None:
        return "stream_error_or_refusal"
    if "function_call" in obj or "tool_call_id" in obj:
        return "unsupported_legacy_function_call"
    if "message" in obj or obj.get("stream", True) is not True or obj.get("ttft_tool_s") is not None:
        return "contradictory_stream_fields"
    return None


# Limits apply to decoded HTTP entity bytes, including blank lines and comment pings.
_STREAM_OPENER = urllib.request.urlopen
_STREAM_LINE = 256 * 1024
_STREAM_BYTES = 8 * 1024 * 1024
_STREAM_LINES = 32768
_TAIL_BYTES = 16 * 1024
_TAIL_LINES = 128
_TAIL_SECONDS = 2.0


class _StreamBudget:
    """Independent monotonic budget. A production CLI read may block inside urllib."""
    def __init__(self, timeout, *, interrupt=False, now=time.monotonic):
        if type(timeout) not in (int, float) or not 0 < timeout <= 86400:
            raise ValueError("invalid stream timeout")
        self.now = now
        self.deadline = now() + timeout
        self.interrupt = interrupt
        self.expired = False
        self.remaining = _STREAM_BYTES
        self.lines = _STREAM_LINES

    def _expire(self, *_):
        self.expired = True
        raise TimeoutError("stream deadline exceeded")

    def check(self):
        left = self.deadline - self.now()
        if self.expired or left <= 0:
            self._expire()
        return left

    def arm(self):
        left = self.check()
        if self.interrupt:
            signal.setitimer(signal.ITIMER_REAL, max(left, 1e-6))

    def drain(self):
        self.deadline = min(self.deadline, self.now() + _TAIL_SECONDS)
        self.remaining = min(self.remaining, _TAIL_BYTES)
        self.lines = min(self.lines, _TAIL_LINES)
        self.arm()

    def __enter__(self):
        if self.interrupt:
            # This benchmark is a standalone CLI. Do not steal a host application's timer.
            if (threading.current_thread() is not threading.main_thread()
                    or not all(hasattr(signal, k) for k in ("SIGALRM", "ITIMER_REAL", "setitimer",
                                                          "getitimer", "sigpending", "pthread_sigmask"))
                    or signal.getsignal(signal.SIGALRM) != signal.SIG_DFL
                    or signal.getitimer(signal.ITIMER_REAL) != (0., 0.)
                    or signal.SIGALRM in signal.pthread_sigmask(signal.SIG_BLOCK, [])
                    or signal.SIGALRM in signal.sigpending()):
                raise RuntimeError("stream requires exclusive CLI alarm")
            signal.signal(signal.SIGALRM, self._expire)
        try:
            self.arm()
        except BaseException:
            self._release()
            raise
        return self

    def _release(self):
        if self.interrupt:
            try:
                signal.setitimer(signal.ITIMER_REAL, 0)
            finally:
                signal.signal(signal.SIGALRM, signal.SIG_DFL)

    def __exit__(self, kind, value, tb):
        self._release()
        if kind is None:
            self.check()

    def read_lines(self, resp):
        # The stock HTTP client accepts some ambiguous framing by ignoring a length.
        headers = getattr(resp, "headers", None)
        if headers is not None:
            lengths = headers.get_all("Content-Length", [])
            encodings = headers.get_all("Transfer-Encoding", [])
            if (len(lengths) > 1 or len(encodings) > 1 or (lengths and encodings)
                    or (encodings and (encodings[0].lower() != "chunked" or not resp.chunked))):
                raise ValueError("ambiguous HTTP framing")
            if lengths:
                size = lengths[0].strip()
                if (not re.fullmatch(r"[0-9]{1,19}", size) or int(size) != resp.length
                        or int(size) > self.remaining):
                    raise ValueError("invalid HTTP length")
        read = getattr(resp, "readline", None)
        if getattr(resp, "chunked", False):
            # HTTPResponse.readline may see a malformed next chunk as EOF via peek().
            # read1 propagates IncompleteRead. Retain any bytes beyond the line.
            pending = bytearray()
            def read(n):
                start = 0
                while True:
                    at = pending.find(b"\n", start, n)
                    if at >= 0 or len(pending) >= n:
                        take = at + 1 if at >= 0 else n
                        line = bytes(pending[:take])
                        del pending[:take]
                        return line
                    self.check()
                    start = len(pending)
                    block = resp.read1(min(8192, n - start))
                    if not block:
                        line = bytes(pending)
                        pending.clear()
                        return line
                    pending.extend(block)
        if read is None and self.interrupt:
            raise RuntimeError("unbounded stream reader")
        items = iter(resp) if read is None else None  # line iterator fixtures only
        while True:
            self.check()
            limit = min(_STREAM_LINE, self.remaining) if self.lines else 0
            if read is not None:
                raw = read(limit + 1)
                if not isinstance(raw, bytes):
                    raise ValueError("nonbinary stream reader")
                ended = not raw
            else:
                try:
                    raw = next(items)
                except StopIteration:
                    ended = True
                else:
                    ended = False
            self.check()
            if ended:
                # HTTPResponse.readline can return EOF with Content-Length still outstanding.
                if getattr(resp, "length", None) not in (None, 0):
                    raise EOFError("incomplete HTTP body")
                if getattr(resp, "chunked", False) and not resp.isclosed():
                    raise EOFError("incomplete chunked body")
                return
            if not isinstance(raw, (str, bytes, bytearray)):
                raise ValueError("invalid stream line")
            size = len(raw.encode("utf-8")) if isinstance(raw, str) else len(raw)
            if not self.lines or size > limit:
                raise ValueError("stream input exceeded limit")
            if read is not None and not raw.endswith(b"\n"):
                raise EOFError("unterminated SSE line")
            self.remaining -= size
            self.lines -= 1
            yield raw


def _consume_sse_stream(
    resp: Any,
    t0: float,
    clock: Callable[[], float],
    *,
    budget: Optional[_StreamBudget] = None,
) -> Tuple[Dict[str, Any], float]:
    if budget is None:
        budget = _StreamBudget(DEFAULT_TIMEOUT_S)
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    finish_reason: Optional[str] = None
    timings: Dict[str, Any] = {}
    usage: Optional[Dict[str, Any]] = None
    response_id: Optional[str] = None
    response_model: Optional[str] = None

    t_first_token: Optional[float] = None
    t_first_reasoning: Optional[float] = None
    t_first_content: Optional[float] = None
    calls = {}
    first_tool = first_payload = last_payload = finish_at = None
    errors = []
    payload_count = 0
    chunk_count = 0
    done_seen = False

    identity = None
    role = None
    done_at = None
    for raw_line in budget.read_lines(resp):
        try:
            line = raw_line.decode("utf-8") if isinstance(raw_line, (bytes, bytearray)) else raw_line
        except UnicodeDecodeError:
            errors.append("invalid_stream_utf8")
            continue
        if not isinstance(line, str):
            errors.append("invalid_stream_line")
            continue
        line = line.removesuffix("\r\n") if line.endswith("\r\n") else line.removesuffix("\n")
        if "\r" in line or "\n" in line:
            errors.append("ambiguous_stream_line")
            continue
        if not line or line.startswith(":"):
            continue
        if done_seen:
            errors.append("data_after_done")
            continue
        if not line.startswith("data:"):
            errors.append("unsupported_stream_line")
            continue
        payload = line[5:].strip(" \t")
        if payload == "[DONE]":
            done_seen = True
            done_at = clock()
            budget.drain()
            if finish_at is None:
                errors.append("done_without_finish")
            continue
        try:
            chunk = _strict_object(payload)
        except (ValueError, TypeError, RecursionError, OverflowError):
            errors.append("invalid_stream_json")
            continue
        chunk_count += 1
        now = clock()

        issue = _stream_metadata_issue(chunk) or _stream_field_issue(chunk)
        if issue:
            errors.append(issue)
            continue
        if any(k in chunk for k in ("tool_calls", "content", "reasoning_content", "delta", "finish_reason", "role")):
            errors.append("misplaced_stream_field")
            continue
        current = (chunk.get("id"), chunk.get("model"), chunk.get("object"))
        if identity is None:
            identity = current
            response_id, response_model, _ = current
        elif current != identity:
            errors.append("stream_identity_changed")
            continue

        choices = chunk.get("choices")
        if not isinstance(choices, list) or len(choices) > 1:
            errors.append("ambiguous_choice")
            continue
        if not choices:
            if finish_at is None or usage is not None or "usage" not in chunk:
                errors.append("unexpected_usage_chunk")
                continue
        else:
            c0 = choices[0]
            if not isinstance(c0, dict) or type(c0.get("index", 0)) is not int or c0.get("index", 0) != 0:
                errors.append("ambiguous_choice")
                continue
            if "index" not in c0 and any(current):
                errors.append("missing_choice_index")
            if finish_at is not None:
                errors.append("choice_after_finish")
                continue
            delta = c0.get("delta")
            if not isinstance(delta, dict):
                errors.append("invalid_delta")
                continue
            issue = _stream_field_issue(c0) or _stream_field_issue(delta)
            if issue:
                errors.append(issue)
                continue
            if (any(k in c0 for k in ("content", "reasoning_content", "tool_calls", "role"))
                    or any(k in delta for k in ("choices", "delta", "finish_reason"))):
                errors.append("misplaced_choice_field")
                continue
            reason = c0.get("finish_reason")
            if reason is not None:
                if reason not in ("stop", "length", "tool_calls"):
                    errors.append("invalid_finish_reason")
                    continue
                # B3 sends an empty terminal delta. Compact untyped clients may finish with text.
                if "object" in chunk and delta:
                    errors.append("nonempty_terminal_delta")
                    continue
                finish_reason = reason
                finish_at = now
            if "role" in delta:
                if delta["role"] != "assistant" or (first_payload is not None and "prompt_progress" not in chunk):
                    errors.append("invalid_stream_role")
                    continue
                role = "assistant"
            if (("content" in delta and delta["content"] is None and "role" not in delta)
                    or ("reasoning_content" in delta and not isinstance(delta["reasoning_content"], str))
                    or ("tool_calls" in delta and not isinstance(delta["tool_calls"], list))):
                errors.append("invalid_delta_fields")
                continue
            try:
                tool = _tool_delta(calls, delta.get("tool_calls"))
            except ValueError as exc:
                errors.append(str(exc))
                tool = False
            if tool and first_tool is None:
                first_tool = now
            rc = delta.get("reasoning_content")
            ct = delta.get("content")
            if any(value is not None and not isinstance(value, str) for value in (rc, ct)):
                errors.append("invalid_text_delta")
            if tool or (isinstance(rc, str) and rc) or (isinstance(ct, str) and ct):
                if first_payload is None:
                    first_payload = now
                last_payload = now
                payload_count += 1
            if isinstance(rc, str) and rc:
                if t_first_token is None:
                    t_first_token = now
                if t_first_reasoning is None:
                    t_first_reasoning = now
                reasoning_parts.append(rc)
            if isinstance(ct, str) and ct:
                if t_first_token is None:
                    t_first_token = now
                if t_first_content is None:
                    t_first_content = now
                content_parts.append(ct)

        if "usage" in chunk:
            if finish_at is None or usage is not None:
                errors.append("misplaced_usage")
            else:
                usage = chunk["usage"]
        if "timings" in chunk:
            timings = chunk["timings"]

    # Inspect trailing records without moving the end timestamp beyond the sentinel.
    t_end = done_at if done_seen else clock()
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)

    if not done_seen and finish_reason is None:
        finish_reason = "stream_truncated"

    dn = timings.get("draft_n", 0) or 0
    da = timings.get("draft_n_accepted", 0) or 0
    elapsed_s = t_end - t0
    ttft_s = round(t_first_token - t0, 4) if t_first_token is not None else None
    ttft_reasoning_s = round(t_first_reasoning - t0, 4) if t_first_reasoning is not None else None
    ttft_content_s = round(t_first_content - t0, 4) if t_first_content is not None else None
    decode_wall_s = round(t_end - t_first_token, 4) if t_first_token is not None else None

    result = {
        "stream": True,
        "elapsed_s": round(elapsed_s, 4),
        "ttft_s": ttft_s,
        "ttft_reasoning_s": ttft_reasoning_s,
        "ttft_content_s": ttft_content_s,
        "decode_wall_s": decode_wall_s,
        # JSON processing times relative to request start. Legacy text timings stay intact.
        "first_payload_s": round(first_payload - t0, 4) if first_payload is not None else None,
        "last_payload_s": round(last_payload - t0, 4) if last_payload is not None else None,
        "payload_span_s": round(last_payload - first_payload, 4) if first_payload is not None else None,
        "post_payload_s": round(t_end - last_payload, 4) if last_payload is not None else None,
        "finish_s": round(finish_at - t0, 4) if finish_at is not None else None,
        "ttft_tool_s": round(first_tool - t0, 4) if first_tool is not None else None,
        "tool_calls": [calls[i] for i in sorted(calls)],
        "stream_errors": errors,
        "payload_chunks": payload_count,
        "control_chunks": chunk_count - payload_count,
        "stream_chunk_count": chunk_count,
        "stream_done_seen": done_seen,
        "response_id": response_id,
        "response_model": response_model,
        "finish_reason": finish_reason,
        "prompt_n": timings.get("prompt_n"),
        "prompt_ms": _round_opt(timings.get("prompt_ms"), 2),
        "prompt_per_second": _round_opt(timings.get("prompt_per_second"), 2) or 0.0,
        "predicted_n": timings.get("predicted_n"),
        "predicted_ms": _round_opt(timings.get("predicted_ms"), 2),
        "predicted_per_second": _round_opt(timings.get("predicted_per_second"), 2) or 0.0,
        "draft_n": dn,
        "draft_n_accepted": da,
        "draft_acc": round(100.0 * da / dn, 2) if dn else 0.0,
        "usage": usage,
        "content": content,
        "content_len": len(content),
        "reasoning_content": reasoning,
        "reasoning_len": len(reasoning),
        "content_head": content[:200],
        "content_tail": content[-140:],
    }
    result["stream_role"] = role
    result["stream_status"] = "checked" if done_seen and finish_at is not None and not errors else "invalid"
    result["stream_sha256"] = _stream_fingerprint(result)
    return result, t_end


def call_completion(
    url: str,
    prompt: str,
    *,
    max_tokens: int = 256,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    stream: bool = False,
    timeout: float = DEFAULT_TIMEOUT_S,
    opener: Callable[..., Any] = urllib.request.urlopen,
    clock: Callable[[], float] = time.monotonic,
    utc_clock: Callable[[], str] = utc_now_iso,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}

    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    started_at_utc = utc_clock()
    t0 = clock()
    if stream:
        with _StreamBudget(timeout, interrupt=opener is _STREAM_OPENER) as budget:
            with opener(req, timeout=timeout) as resp:
                res, t_end = _consume_sse_stream(resp, t0, clock, budget=budget)
        finished_at_utc = utc_clock()
        res["started_at_utc"] = started_at_utc
        res["finished_at_utc"] = finished_at_utc
        res["started_mono_s"] = round(t0, 6)
        res["finished_mono_s"] = round(t_end, 6)
        return res

    with opener(req, timeout=timeout) as resp:
        raw = resp.read()
    t_end = clock()
    finished_at_utc = utc_clock()
    return _decode_nonstream(
        raw,
        elapsed_s=t_end - t0,
        started_at_utc=started_at_utc,
        finished_at_utc=finished_at_utc,
        started_mono_s=t0,
        finished_mono_s=t_end,
    )


def _open_private_output(path: Path):
    """Create a new owner-only file. Do not truncate or follow an existing path."""
    return open(path, "x", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600))


def write_jsonl_row_durable(fh: Any, row: Dict[str, Any], fsync_fn: Callable[[int], None] = os.fsync) -> None:
    """Write a single JSONL row and durably flush + fsync it to storage."""
    fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    fh.flush()
    fsync_fn(fh.fileno())


def run_benchmark(
    *,
    port: int,
    out_path: str | os.PathLike[str],
    arm: str,
    host: str = DEFAULT_HOST,
    model: str = DEFAULT_MODEL,
    stream: bool = False,
    timeout: float = DEFAULT_TIMEOUT_S,
    skip_warmup: bool = False,
    prompt_specs: Optional[Sequence[PromptSpec]] = None,
    run_id: Optional[str] = None,
    cpp_compiler: Optional[str] = None,
    tmp_dir: Optional[str] = None,
    opener: Callable[..., Any] = urllib.request.urlopen,
    clock: Callable[[], float] = time.monotonic,
    utc_clock: Callable[[], str] = utc_now_iso,
    fsync_fn: Callable[[int], None] = os.fsync,
) -> List[Dict[str, Any]]:
    url = f"http://{host}:{port}/v1/chat/completions"
    specs = list(prompt_specs) if prompt_specs is not None else build_default_prompts()
    rid = run_id or f"{arm}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"

    if not skip_warmup:
        call_completion(
            url,
            "Say ok.",
            max_tokens=8,
            model=model,
            temperature=0.0,
            stream=stream,
            timeout=timeout,
            opener=opener,
            clock=clock,
            utc_clock=utc_clock,
        )

    rows: List[Dict[str, Any]] = []
    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    with _open_private_output(out_file) as f:
        for spec in specs:
            started_fallback = utc_clock()
            t0_fallback = clock()
            try:
                res = call_completion(
                    url,
                    spec.prompt,
                    max_tokens=spec.max_tokens,
                    model=model,
                    temperature=0.0,
                    stream=stream,
                    timeout=timeout,
                    opener=opener,
                    clock=clock,
                    utc_clock=utc_clock,
                )
            except Exception as exc:
                t1_fallback = clock()
                err_row: Dict[str, Any] = {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": rid,
                    "arm": arm,
                    "prompt_id": spec.prompt_id,
                    "name": spec.prompt_id,
                    "prompt_sha256": spec.prompt_sha256,
                    "prompt_chars": len(spec.prompt),
                    "max_tokens": spec.max_tokens,
                    "temperature": 0.0,
                    "requested_model": model,
                    "stream": stream,
                    "started_at_utc": started_fallback,
                    "finished_at_utc": utc_clock(),
                    "started_mono_s": round(t0_fallback, 6),
                    "finished_mono_s": round(t1_fallback, 6),
                    "elapsed_s": round(t1_fallback - t0_fallback, 4),
                    "ttft_s": None,
                    "ttft_reasoning_s": None,
                    "ttft_content_s": None,
                    "decode_wall_s": None,
                    "finish_reason": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "content": "",
                    "content_len": 0,
                    "reasoning_content": "",
                    "reasoning_len": 0,
                    "content_head": "",
                    "content_tail": "",
                    "pass": False,
                    "validation": {
                        "passed": False,
                        "validator": "request_error",
                        "reasons": [f"request_error:{type(exc).__name__}"],
                        "warnings": [],
                        "source_completeness": "error",
                        "details": {"error": str(exc)},
                    },
                }
                write_jsonl_row_durable(f, err_row, fsync_fn=fsync_fn)
                rows.append(err_row)
                raise

            validation = validate_response(
                spec.prompt_id,
                res["content"],
                finish_reason=res["finish_reason"],
                require_finish_reason=True,
                source_completeness="full",
                cpp_compiler=cpp_compiler,
                tmp_dir=tmp_dir,
            )

            _check_stream_completion(res, validation)
            row: Dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "run_id": rid,
                "arm": arm,
                "prompt_id": spec.prompt_id,
                "name": spec.prompt_id,
                "prompt_sha256": spec.prompt_sha256,
                "prompt_chars": len(spec.prompt),
                "max_tokens": spec.max_tokens,
                "temperature": 0.0,
                "requested_model": model,
                **res,
                "pass": bool(validation["passed"]),
                "validation": validation,
            }
            write_jsonl_row_durable(f, row, fsync_fn=fsync_fn)
            rows.append(row)

            pn = row.get("prompt_n")
            pp = row.get("prompt_per_second") or 0.0
            gn = row.get("predicted_n")
            tg = row.get("predicted_per_second") or 0.0
            acc = row.get("draft_acc") or 0.0
            fr = row.get("finish_reason")
            passed = row["pass"]
            ttft_part = f" | ttft={row['ttft_s']:.3f}s" if row.get("ttft_s") is not None else ""
            print(
                f"  {arm} | {spec.prompt_id:10s} | pn={str(pn):>5s} pp={pp:6.2f} | "
                f"gn={str(gn):>3s}/{spec.max_tokens:<3d} tg={tg:5.2f} | acc={acc:5.1f}% | "
                f"fr={str(fr):6s}{ttft_part} | scorable={validation.get('scorable', True)} | pass={passed}",
                flush=True,
            )

    return rows


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Neutrino-2 iMac v12.5 benchmark and offline JSONL regrader. Generated code is unscored."
    )
    p.add_argument(
        "--regrade",
        nargs="+",
        metavar="JSONL",
        help="Offline mode: regrade one or more historical/v104 JSONL files without calling any server.",
    )
    p.add_argument("--regrade-json-out", help="Optional path to write full JSON regrade report.")
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--stream", action="store_true", help="Enable SSE streaming to separate TTFT from total wall.")
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    p.add_argument("--skip-warmup", action="store_true")
    p.add_argument("--prompts", help="Optional comma-separated subset of prompt IDs to run.")
    p.add_argument("--run-id", help="Optional explicit run identifier.")
    p.add_argument("--tmp-dir", help=argparse.SUPPRESS)  # Accepted for older callers. No files created here.
    p.add_argument("positional", nargs="*", help="Live mode positional args: <port> <out_jsonl> <arm>")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.regrade:
        reports = [
            regrade_jsonl(path)
            for path in args.regrade
        ]
        for rep in reports:
            print(
                f"=== {rep['source_path']} | old_hit={rep['old_hit_count']}/{rep['row_count']} "
                f"| strict_pass={rep['strict_pass_count']}/{rep['scorable_count']} "
                f"| unscored={rep['unscored_count']} "
                f"| certified={rep['fully_certified_count']}/{rep['scorable_count']} ==="
            )
            for r in rep["rows"]:
                p7_tag = f" | {r['p7_protocol']['bucket']}" if r["p7_protocol"] else ""
                reasons = ",".join(r["validation"]["reasons"]) or "ok"
                print(
                    f"  {r['prompt_id']:10s} | old_hit={str(r['old_hit']):5s} | "
                    f"scorable={r['scorable']} | strict_pass={r['strict_pass']} | cert={r['fully_certified']} | "
                    f"comp={r['content_completeness']:21s} | reasons={reasons}{p7_tag}"
                )
        if args.regrade_json_out:
            out_p = Path(args.regrade_json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with _open_private_output(out_p) as f:
                json.dump({"schema_version": SCHEMA_VERSION, "reports": reports}, f, indent=2, allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
        return 0

    if len(args.positional) != 3:
        print("Usage: bench_client_v104.py [--stream] <port> <out_jsonl> <arm>", file=sys.stderr)
        print("   or: bench_client_v104.py --regrade <file1.jsonl> [file2.jsonl ...]", file=sys.stderr)
        return 2

    port = int(args.positional[0])
    out_path = args.positional[1]
    arm = args.positional[2]

    specs = build_default_prompts()
    if args.prompts:
        wanted = {x.strip() for x in args.prompts.split(",") if x.strip()}
        specs = [s for s in specs if s.prompt_id in wanted]
        if not specs:
            print(f"No matching prompts for --prompts={args.prompts}", file=sys.stderr)
            return 2

    run_benchmark(
        port=port,
        out_path=out_path,
        arm=arm,
        host=args.host,
        model=args.model,
        stream=args.stream,
        timeout=args.timeout,
        skip_warmup=args.skip_warmup,
        prompt_specs=specs,
        run_id=args.run_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
