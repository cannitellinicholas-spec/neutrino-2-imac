"""Recompute the checkpoint microbenchmark evidence from exact saved logs."""
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Re-run without -O")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(entry):
    # Enumerate every actual acceptance outcome, including the bonus token.
    grid = [(mode, cap, length, n)
            for mode in ("full", "partial", "rs") for cap in range(1, 9)
            for length in range(1, 9) for n in range(1, length + 2)]
    saved = [(length, n) for mode, cap, length, n in grid
             if mode == "full" or (mode == "rs" and length > cap)]
    restores = sum(n <= length for length, n in saved)
    expected = {"cases": len(grid), "baseline_saves": len(grid), "candidate_saves": len(saved),
                "restores_each": restores, "rejected_controls": 10, "item_bytes": 12,
                "continuations": 8 * len(grid)}
    assert set(entry) == set(expected) | {"sizes"}
    assert all(type(entry[k]) is int and entry[k] == v for k, v in expected.items())
    assert len(entry["sizes"]) == 2
    results = []
    for data, (rows, batch) in zip(entry["sizes"], [(8, 512), (200058, 32)]):
        assert data["rows"] == rows and data["batch"] == batch
        assert data["bytes_per_verification"] == [12 * rows, 0]
        assert data["saves"] == [12 * batch, 0]
        samples = data["paired_batch_ns"]
        assert len(samples) == 12 and all(len(pair) == 2 for pair in samples)
        assert all(type(t) is int and t > 0 for pair in samples for t in pair)
        deltas = [(a-b)/batch for a, b in samples]
        results.append({
            "rows": rows,
            "baseline_median_ns": round(statistics.median(a for a, b in samples)/batch, 3),
            "candidate_median_ns": round(statistics.median(b for a, b in samples)/batch, 3),
            "paired_ns_saved_median": round(statistics.median(deltas), 3),
            "paired_ns_saved_range": [round(min(deltas), 3), round(max(deltas), 3)],
            "candidate_faster_pairs": sum(t > 0 for t in deltas),
            "candidate_bytes_avoided_per_save": 12*rows,
        })
    return dict(expected, skipped=len(grid)-len(saved), timings=results)


def replay(manifest):
    inputs = manifest["source_inputs"]
    assert set(inputs) == {"benchmark.cpp", "prepare.py", "run.sh", "sources.json"}
    assert all(digest(ROOT/k) == v for k, v in inputs.items())
    assert set(manifest["runs"]) == {"imac", "box", "server"}
    result = {}
    for name, run in manifest["runs"].items():
        log = ROOT / "logs" / (name+".json")
        assert digest(log) == run["log_sha256"]
        assert run["cpu_model"] and run["compiler"]
        result[name] = summarize(json.loads(log.read_bytes()))
    return result


if __name__ == "__main__":
    actual = replay(json.loads((ROOT/"evidence.json").read_bytes()))
    assert actual == json.loads((ROOT/"results.json").read_bytes())
    print("PASS", len(actual), "sampler runs verified")
