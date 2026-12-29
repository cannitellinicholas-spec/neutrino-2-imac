"""Replay paired MoltenVK address results. Check the exported guard summary and trace."""
import sys
import re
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


def summarize(text,shaders):
    assert text.endswith("\n") and text.isascii()
    lines=text.splitlines()
    it = iter(lines)
    assert len(shaders)==4
    for file,digest_ in sorted(shaders.items()):
        assert next(it)==f"N2_MODULE {file} {digest_}"
    assert next(it)=="N2_DEVICE AMD Radeon Pro 5500 XT vendor=4098 wave=32"
    allocations={}
    results = {}
    checks = padding = 0
    for name, (cols, tokens, nb, grouped, split, pad) in SHAPES.items():
        base, new, changes = [], [], []
        for i in range(6):
            fields = next(it).split()
            assert len(fields) == 9
            assert fields[:5] == ["SAMPLE", name, "1", str(i), str(i%2)]
            assert all(re.fullmatch("[1-9][0-9]{0,10}",x) for x in fields[5:])
            times = list(map(int, fields[5:]))
            assert 0 < min(times) <= max(times) < 30_000_000_000
            ends = (times[0] + times[3])/2
            middle = (times[1] + times[2])/2
            a, b = (middle, ends) if i%2 else (ends, middle)
            base.append(a)
            new.append(b)
            changes.append(100*(b-a)/a)
        cap=re.fullmatch("N2_BOUND "+name+" ([1-9][0-9]{0,7})",next(it))
        assert cap and 0<int(cap[1])<=16*1024**2
        allocations[name]=int(cap[1])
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
    return {"explicit_vulkan_capacity_bytes":allocations,"fp32_comparisons": checks, "padding_and_guard_words_checked": padding,
            "chains_checked": 169, "rejected_controls": 2, "timings": results}


def shader_pins():
    path=ROOT/'modules.sha256'
    return {f:h for h,f in [line.split() for line in path.read_text().splitlines()]}
def replay():
    proof=json.loads((ROOT/'evidence.json').read_bytes())
    assert set(proof['source_sha256'])=={'compare.cpp','modules.sha256'}
    for file,h in proof['source_sha256'].items():
        assert digest(ROOT/file)==h
    assert proof['device']=='AMD Radeon Pro 5500 XT' and proof['implementation']=='MoltenVK'
    assert proof['managed_identity_unchanged'] is True
    g=proof['guard']
    assert g['gates']=={**{'G'+str(i):'PASS' for i in range(9)},'G9':'SKIP'}
    assert 15<=g['max_temp_c']<94 and g['samples']>=3 and g['logged_host_mib']==0
    assert 0<=g['delta_peak_gart_mib']<=64 and 0<=g['delta_peak_sysmem_mib']<=64
    assert all(g[k]==0 for k in ('recovery_count_delta','eviction_wait_delta',
        'surface_buffer_pageout_delta','iosurface_pageout_delta','texture_pageout_delta'))
    raw=ROOT/'trace.txt'
    assert digest(raw)==proof['trace_sha256']
    result=summarize(raw.read_bytes().decode('ascii'),shader_pins())
    assert result==json.loads((ROOT/'results.json').read_bytes())
    assert result['fp32_comparisons']==9490472 and result['padding_and_guard_words_checked']==78517
    return result

if __name__=='__main__':
    rows=replay()
    for name,row in rows['timings'].items():
        print(f"{name:14} {row['baseline_median_ms']:.4f} -> {row['candidate_median_ms']:.4f} ms, "
              f"{row['paired_median_delta_pct']:+.3f}% paired time change, candidate faster in {row['candidate_faster_blocks']}/6 blocks")
    print("PASS 36 paired blocks and 169 checked chains")
