"""Offline T078 evidence replay. No device, model, network, or external packages."""
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
DEVICE = 'N2_DEVICE AMD Radeon Pro 5500 XT vendor=4098 wave=32'
EXPECTED = dict(first='PASS', repeat='PASS', memory='PASS', skew='WARN', retime='FAIL')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(name):
    return json.loads((HERE / name).read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    manifest = load('digests.json')
    names = {'guard_gates.py', 'first.txt', 'repeat.txt', 'results.json', 'replication.json',
             'evidence.json', 'counters.json', 'memory.json'}
    names.update('source/' + name for name in ('compare.cpp', 'timed.inc', 'tb.inc',
                                               'module-pins.inc', 'grid.json', 'modules.json'))
    require(manifest.keys() == names, 'manifest incomplete')
    for name in names:
        path = HERE / name
        require(path.is_file() and not path.is_symlink() and digest(path) == manifest[name], name)
    return manifest


def measure(raw):
    lines = raw.decode('ascii').split('\n')
    require(len(lines) == 19 and lines[0] == DEVICE and lines[15:] == [
        'T078 ROWS PASS cases=2 mapped=1024 bit_equal_f32=1179648 scalar_checks=2359296',
        'paired=2 actual_dispatches=128 samples=12', 'failures=0', ''], 'wrong device or incomplete run')
    scores = {}
    for offset, width in ((1, 1152), (8, 2304)):
        key = f'T32-K8-C{width}'
        require(lines[offset+6] == f'CASE {key} groups32=8 groups8=32', 'wrong expert groups')
        controls, candidates, deltas = [], [], []
        for i in range(6):
            # Sample order alternates ABBA / BAAB. Times are in nanoseconds.
            match = re.fullmatch(f'SAMPLE {key} 1 {i} {i%2}' + r' ([1-9][0-9]{0,18})'*4, lines[offset+i])
            require(match, f'{key} block {i}')
            a, b, c, d = map(int, match.groups())
            require(max(a, b, c, d) < 2**63, 'elapsed time outside int64')
            x, y = (a+d)/2000, (b+c)/2000
            if i % 2:
                x, y = y, x
            controls.append(x)
            candidates.append(y)
            deltas.append(100*(y/x-1))
        scores[key] = dict(control_us=median(controls), candidate_us=median(candidates),
                           paired_median_pct=median(deltas), paired_deltas_pct=deltas,
                           faster=sum(y < x for x, y in zip(controls, candidates)))
    return scores


def check_guards(evidence, counters):
    sys.path.insert(0, str(HERE))
    try:
        import guard_gates as gates
    finally:
        sys.path.pop(0)
    fields = counters['fields']
    require(fields == list(gates.REQUIRED_KEYS) + ['orphanedNonReusableVidMemoryBytes'], 'fields')
    require(evidence.keys() == counters['samples'].keys() == EXPECTED.keys(), 'missing run')
    samples = {}
    for key, verdict in EXPECTED.items():
        item = evidence[key]
        require(item['baseline_verified'] is True and item['joined'] is True, 'baseline or child')
        require(item['status'] == ('COMPLETE' if verdict == 'PASS' else 'ABORT'), 'status')
        rows = counters['samples'][key]
        require(all(len(r) == len(fields) for r in rows), 'incomplete sample')
        samples[key] = [dict(zip(fields, r)) for r in rows]
        result = gates.summarize(samples[key], logged_host_mib=0, check_unload=False)
        require(result == item['guard'] and result['gate'] == verdict, key + ' guard')
        require(result['gates'] == {**{f'G{i}': 'PASS' for i in range(7)},
                                    'G7': verdict, 'G8': verdict, 'G9': 'SKIP'}, key + ' gate vector')
    return samples['memory']


def check_memory(trace, samples):
    events, spans, stats = trace['events'], trace['spans_ns'], trace['stats']
    require(len(samples) == len(spans) == 8 and len(events) == 262, 'diagnostic length')
    require(events[0][1] == 'begin' and events[-1][1] == 'end', 'diagnostic boundary')
    live, aliases, peaks, changes = {}, set(), [], []
    counts = {'alloc': 0, 'free': 0, 'verified': 0, 'submit': 0, 'idle': 0}
    previous = -1
    for i, (ns, event, key, size, total) in enumerate(events):
        require(previous <= ns, 'event order')
        previous = ns
        if event in counts:
            counts[event] += 1
        if event in ('alloc', 'free'):
            start, marker, slot, _, _ = events[i-1]
            require(i and marker == event + '_begin' and key == slot and size > 0, 'allocation bracket')
            if event == 'alloc':
                require(key not in live and key not in aliases, 'double allocation')
                live[key] = size
            else:
                require(key + 8 not in aliases and live.pop(key, None) == size, 'unmatched release')
            changes.append((start, ns, total))
        else:
            require(size == 0, 'bytes on marker')
            if event == 'alias':
                require(key - 8 in live and key not in aliases and key not in live, 'invalid alias')
                aliases.add(key)
            if event == 'detach':
                require(key in aliases and key - 8 in live, 'invalid detach')
                aliases.remove(key)
            if event == 'ready':
                require(len(live) == 10 and len(aliases) == 6 and key == len(peaks), 'case ownership')
                peaks.append(total)
            if event == 'case_end':
                require(not live and not aliases, 'case leak')
        require(total == sum(live.values()), 'live bytes')
    require(not live and not aliases and counts == dict(alloc=40, free=40, verified=8, submit=8, idle=8),
            'allocation or verification count')
    keys = [f'T32-K16-C{width}-{route}' for width in (1152, 2304) for route in ('even', 'skew')]
    require(peaks == [14753432]*2 + [21466776]*2, 'allocation peaks')
    require(stats == dict(samples=0, actual_dispatches=16, cases=4, paired=4, mapped=2048,
                          bit_equal_f32=2359296, scalar_checks=4718592, events=262, allocations=40,
                          releases=40, peak_bytes=dict(zip(keys, peaks))), 'untimed diagnostic')
    # Every allocation or release can linearize anywhere within its marker pair.
    require(all(0 <= a <= b and (i == 0 or spans[i-1][1] < a) for i, (a, b) in enumerate(spans)),
            'invalid acquisition spans')
    peak = max(range(len(samples)), key=lambda i: samples[i]['gartUsedBytes'])
    a, b = spans[peak]
    before = next(e for e in reversed(events) if e[0] < a)
    after = next(e for e in events if e[0] > b)
    possible = [0]
    for start, end, total in changes:
        if end < a:
            possible = [total]
        elif start <= b:
            possible.append(total)
    def delta(k):
        return samples[peak][k] - samples[0][k]
    observed = dict(before=f'{before[1]}-{before[2]}', after=f'{after[1]}-{after[2]}',
                    live_min=min(possible), live_max=max(possible), delta_gart=delta('gartUsedBytes'),
                    delta_sysmem=delta('inUseSysMemoryBytes'))
    require(observed == trace['peak'], 'sample alignment')


def replay():
    manifest = inputs()
    evidence = load('evidence.json')
    check_memory(load('memory.json'), check_guards(evidence, load('counters.json')))
    require(evidence['first']['binary_sha256'] == evidence['repeat']['binary_sha256'], 'different binaries')
    results = {}
    for label, summary in (('first', 'results.json'), ('repeat', 'replication.json')):
        name = label + '.txt'
        require(manifest[name] == evidence[label]['log_sha256'], 'log mismatch')
        scores = measure((HERE / name).read_bytes())
        require(scores == load(summary), 'paired values disagree with archived results')
        results[label] = scores
    return results


if __name__ == '__main__':
    for label, scores in replay().items():
        for key, s in scores.items():
            print(f"{label:6} {key} NV32 {s['control_us']:.2f} us  NV8 {s['candidate_us']:.2f} us  "
                  f"paired median {s['paired_median_pct']:+.2f}%  faster {s['faster']}/6")
    print("T078 memory gates replayed. K16 untimed PASS. Excluded attempts WARN and FAIL.")
