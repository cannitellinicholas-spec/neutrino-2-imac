"""Device-free tests with in-memory mutations of the published fixtures."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay


class TestExpertReplay(unittest.TestCase):
    def test_originals(self):
        results = replay.replay()
        self.assertEqual(sum(row['faster'] for run in results.values() for row in run.values()), 24)

    def test_alternating_order(self):
        raw = (replay.HERE / 'first.txt').read_bytes().splitlines(keepends=True)
        for i in range(6):
            times = b'1000 2000 2000 1000' if not i % 2 else b'2000 1000 1000 2000'
            raw[i+1] = f'SAMPLE T32-K8-C1152 1 {i} {i%2} '.encode() + times + b'\n'
        score = replay.measure(b''.join(raw))['T32-K8-C1152']
        self.assertEqual(score['paired_deltas_pct'], [100.0]*6)
        self.assertEqual((score['control_us'], score['candidate_us'], score['faster']), (1, 2, 0))

    def test_reject_invalid_timings(self):
        raw = (replay.HERE / 'first.txt').read_bytes()
        for old, new in [(b'5976109', b'0'), (b'5976109', b'9223372036854775808'),
                         (b'1 1 1 ', b'1 1 0 '), (b'failures=0', b'failures=1'),
                         (b'wave=32', b'wave=64'), (raw.splitlines(keepends=True)[4], b'')]:
            with self.subTest(old=old), self.assertRaises(ValueError):
                replay.measure(raw.replace(old, new, 1))

    def test_exclude_aborted_runs(self):
        evidence = replay.load('evidence.json')
        evidence['retime']['status'] = 'COMPLETE'
        with self.assertRaises(ValueError):
            replay.check_guards(evidence, replay.load('counters.json'))

    def test_reject_changed_gart(self):
        counters = replay.load('counters.json')
        counters['samples']['first'][1][counters['fields'].index('gartUsedBytes')] += 256*2**20
        with self.assertRaises(ValueError):
            replay.check_guards(replay.load('evidence.json'), counters)

    def test_reject_bad_diagnostic(self):
        samples = replay.check_guards(replay.load('evidence.json'), replay.load('counters.json'))
        for key in ('events', 'peak', 'stats'):
            trace = replay.load('memory.json')
            if key == 'events':
                next(e for e in trace['events'] if e[1] == 'free')[3] += 1
            elif key == 'peak':
                trace['peak']['live_max'] += 1
            else:
                trace['stats']['samples'] = 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay.check_memory(trace, samples)


if __name__ == '__main__':
    unittest.main()
