#!/usr/bin/env python3
"""Generate deterministic Neutrino-2 oracle prompts (short, reasoning, code, multi-turn, 8K/16K needle-in-a-haystack)."""
import argparse
import json
from pathlib import Path

FILLER_SENTENCES = [
    "The coastal observatory logs barometric pressure, sea-surface temperature, and tidal height every fifteen minutes.",
    "During maintenance windows, technicians calibrate optical sensors and verify redundant telemetry relays along the pier.",
    "Archival records from the harbor station preserve seasonal fog density measurements alongside wind-vector histograms.",
    "Engineers review differential checksums across distributed storage nodes before rotating cold backup tapes overnight.",
    "Botanical surveys track dune-grass root depth and salt-spray resilience along the outer barrier islands each autumn.",
    "Regional transit timetables synchronize commuter ferry departures with express rail arrivals during peak weekdays.",
    "Acoustic monitoring buoys record low-frequency ambient drift patterns to separate vessel traffic from weather fronts.",
    "Metallurgical inspectors test coastal steel fasteners for micro-pitting after prolonged exposure to humid marine air.",
]

def build_haystack(approx_tokens: int, needle: str, position_frac: float = 0.52) -> str:
    # Calibrate for inkling2 tokenizer (~4.6 chars/token measured by AUD-07 -> bump +15% to guarantee >= target)
    target_chars = int(approx_tokens * 4.65)
    avg_len = sum(len(s) + 14 for s in FILLER_SENTENCES) // len(FILLER_SENTENCES)
    target_sents = max(20, target_chars // avg_len)
    insert_at = int(target_sents * position_frac)
    lines = []
    for i in range(target_sents):
        if i == insert_at:
            lines.append(f"IMPORTANT ARCHIVAL NOTE: {needle}")
        s = FILLER_SENTENCES[i % len(FILLER_SENTENCES)]
        lines.append(f"[Entry {i+1:04d}] {s}")
    lines.append("\nQuestion: Based solely on the entries above, what is the exact archival code mentioned in the IMPORTANT ARCHIVAL NOTE? Reply with the code only.")
    return "\n".join(lines)

prompts = [
    {
        "id": "p1_factual",
        "kind": "short",
        "max_tokens": 128,
        "prompt": "State the capital of Japan, the chemical symbol for tungsten, and the year the first TCP/IP specification (RFC 675) was published. Be concise.",
    },
    {
        "id": "p2_math",
        "kind": "reasoning",
        "max_tokens": 256,
        "prompt": "A rectangular prism has integer edge lengths a, b, c such that a*b = 24, b*c = 40, and a*c = 60. Find a, b, c and the volume of the prism. Show concise steps.",
    },
    {
        "id": "p3_code",
        "kind": "code",
        "max_tokens": 256,
        "prompt": "Write a concise C++17 function `uint32_t rotl32(uint32_t x, uint32_t r)` that safely handles r == 0 and r >= 32 without undefined behavior, plus a brief 3-line unit test using assert.",
    },
    {
        "id": "p4_multiturn",
        "kind": "chat",
        "max_tokens": 192,
        "prompt": "User: Remember the codename QUARTZ-914 and the budget cap $5,450.\nAssistant: Got it — codename QUARTZ-914 and budget cap $5,450.\nUser: Subtract $4,510 from the budget cap and repeat the codename along with the remaining amount in one sentence.",
    },
    {
        "id": "p5_needle_2k_swa",
        "kind": "needle_swa_boundary",
        "max_tokens": 64,
        "expected_needle": "AMBER-FALCON-7319",
        "prompt": build_haystack(2048, "The archival code for Sector North is AMBER-FALCON-7319.", 0.15),
    },
    {
        "id": "p6_needle_8k_global",
        "kind": "needle_global_8k",
        "max_tokens": 64,
        "expected_needle": "COBALT-RIDGE-4826",
        "prompt": build_haystack(8192, "The archival code for Sector Harbor is COBALT-RIDGE-4826.", 0.31),
    },
    {
        "id": "p7_needle_16k_global",
        "kind": "needle_global_16k",
        "max_tokens": 64,
        "expected_needle": "VERDIGRIS-PIER-9054",
        # Previously 16384 yielded 17161 real tokens (> 16384 ctx); target ~14750 real tokens for clean margin in -c 16384
        "prompt": build_haystack(14080, "The archival code for Sector Meridian is VERDIGRIS-PIER-9054.", 0.42),
    },
]

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic Neutrino-2 oracle & needle prompts.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "artifacts" / "oracle_prompts.json",
        help="Output JSON path (default: <repo>/artifacts/oracle_prompts.json)",
    )
    args = parser.parse_args()
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(prompts, indent=2), encoding="utf-8")
    for p in prompts:
        print(f"{p['id']}: {len(p['prompt'])} chars (~{len(p['prompt'])//4} tok est), needle={p.get('expected_needle')}")


if __name__ == "__main__":
    main()
