"""Recompute paired CPU Vulkan results from the preserved command logs."""
import hashlib
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Re-run without -O")

# columns, tokens, vectors per token, grouped, split, padded
SHAPES = {
    "broadcast": (2304, 1, 1, 0, 4, False),
    "packed": (576, 1, 8, 0, 1, False),
    "padded": (576, 3, 8, 0, 1, True),
    "permuted": (576, 3, 8, 1, 1, True),
    "zero_stride": (2304, 3, 1, 1, 1, True),
    "multi_packed": (576, 4, 8, 1, 1, False),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(lines):
    it = iter(lines)
    for entry in (ROOT/"modules.sha256").read_text().splitlines():
        assert next(it) == entry.split()[1]+": OK"
    assert next(it).startswith("CPU driver llvmpipe")
    results = {}
    checks = padding = 0
    for name, (cols, tokens, nb, grouped, split, pad) in SHAPES.items():
        base, new, changes = [], [], []
        for i in range(6):
            fields = next(it).split()
            assert len(fields) == 9
            assert fields[:5] == ["SAMPLE", name, "1", str(i), str(i%2)]
            times = list(map(int, fields[5:]))
            assert min(times) > 0
            ends = (times[0] + times[3])/2
            middle = (times[1] + times[2])/2
            a, b = (middle, ends) if i%2 else (ends, middle)
            base.append(a)
            new.append(b)
            changes.append(100*(b-a)/a)
        rot = nb*tokens*(cols+1)
        dst = 8*tokens*2304
        gaps = nb*tokens*(23 if pad else 15)+(67*tokens if pad else 0)
        assert next(it) == (f"PASS {name} columns={cols} tokens={tokens} nb={nb} grouped={grouped} "
                            f"split={split} rot={rot} dst={dst} padding={gaps}")
        n = 28+int(name == "padded")  # two warmups per arm, 24 timed, plus one restored control
        checks += n*(rot+dst)
        padding += n*(gaps+64)
        results[name] = {
            "baseline_median_ms": round(statistics.median(base)/1e6, 4),
            "candidate_median_ms": round(statistics.median(new)/1e6, 4),
            "paired_delta_pct": [round(f, 3) for f in changes],
            "paired_median_delta_pct": round(statistics.median(changes), 3),
            "candidate_faster_blocks": sum(f < 0 for f in changes),
        }
    assert next(it) == "cases=6 dispatches=342 rejected_controls=2 failures=0"
    assert next(it, None) is None
    return {"fp32_comparisons": checks, "padding_and_guard_words_checked": padding,
            "chains_checked": 169, "rejected_controls": 2, "timings": results}


def replay(manifest):
    inputs = manifest["source_inputs"]
    assert set(inputs) == {"compare.cpp", "run.sh", "modules.sha256"}
    assert all(digest(ROOT/k) == v for k, v in inputs.items())
    assert set(manifest["runs"]) == {"box", "server"}
    result = {}
    for name, run in manifest["runs"].items():
        log = ROOT / "logs" / (name+".txt")
        assert digest(log) == run["log_sha256"]
        assert run["cpu_model"] and run["compiler"] and run["driver_sha256"]
        result[name] = summarize(log.read_text().splitlines())
    return result


if __name__ == "__main__":
    actual = replay(json.loads((ROOT/"evidence.json").read_bytes()))
    assert actual == json.loads((ROOT/"results.json").read_bytes())
    print("PASS", len(actual), "CPU Vulkan runs verified")
