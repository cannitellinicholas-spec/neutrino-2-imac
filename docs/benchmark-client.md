# Neutrino-2 iMac v12.5 benchmark client

The client keeps the `bench_client_v104` file and schema names for compatibility. It combines the eleven verified client patches and adds private output files, strict JSONL parsing and explicit scoring limits.

**Generated C++ is unscored.** The client captures the answer and records static diagnostics. It never compiles code, runs a model answer or dispatches a tool call. The `p3_code` result carries `p3_unscored_no_execution`, `scorable=false` and a false pass flag. Regrading reports `row_count`, `scorable_count` and `unscored_count` separately. In the six-prompt suite, five prompts can earn automatic passes. A saved pass flag cannot override this rule.

**A strict text pass and a certified receipt answer different questions.** Certification also requires consistent identity, prompt, finish, timing and response evidence. The client rejects duplicate JSON keys and nonfinite values. Streams require a valid terminal event, one `[DONE]` and a bounded clean drain. Elapsed time ends at the sentinel. The stream deadline uses a POSIX timer in the standalone CLI. Injected mock openers have cooperative clock checks. The local digest detects stale fields but cannot authenticate a rewritten receipt.

## Offline use

Run these commands from the repository root with Python 3.9 or later. The first exercises mock HTTP and synthetic answers. The second reads an existing local capture without contacting a model.

```sh
python3 -I -S -B -m unittest discover -s tests -p test_bench_client_v104.py
python3 -I -S -B tools/bench_client_v104.py --regrade /path/to/private-capture.jsonl
```

Captures include full answers and reasoning. Keep them private. The client requires fresh output paths and requests owner-only permissions on creation. A successful CLI exit means processing finished. Read the pass and certification counts in the report.

Three history tests skip when private fixtures are absent. The optional compiler self-test accepts only ten fixed literals embedded in the test file. It requires C++20 and UBSan. Run it separately on an approved CPU worker.

```sh
N2_TEST_TRUSTED_ROTATIONS=1 python3 -I -S -B tests/test_bench_client_v104.py TestTrustedRotationFixtures
```

## Verification

On Python 3.9.6 and 3.15.2, 102 offline tests passed and four skipped in each default run. The separate trusted fixture test passed under the CPU guard. Timing and transport regressions also passed against the original patch history. See [client125-tests.json](client125-tests.json) for source hashes, counts and limits. These checks used no live model or historical answer files.
