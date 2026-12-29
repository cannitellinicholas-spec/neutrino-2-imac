# T078 on Radeon Pro 5500 XT

NV8 completed the synthetic expert count and grouped multiply in less time than NV32 in all 24 paired blocks. These two earlier MoltenVK runs cover **32 tokens, eight active experts and two widths**. The measurement excludes model inference, token generation, rotation, pipeline setup and client time. It supports no end-to-end throughput estimate or conclusion about other routing distributions.

| Run | Columns | NV32 median µs | NV8 median µs | Median paired time change | Faster blocks |
|---|---:|---:|---:|---:|---:|
| First | 1,152 | 6,063.61 | 3,199.67 | −46.20% | 6/6 |
| First | 2,304 | 8,260.84 | 4,904.64 | −40.63% | 6/6 |
| Repeat | 1,152 | 6,155.04 | 4,055.47 | −31.43% | 6/6 |
| Repeat | 2,304 | 8,897.71 | 5,201.48 | −42.78% | 6/6 |

## Replay offline

Run these commands from this directory with Python 3.9 or newer. The replay needs no device access or external packages.

```sh
python3 -I -S -B replay.py
python3 -I -S -B test_replay.py
```

The replay checks input digests, reads both complete timing logs, compares every derived delta and median with the archived scores, and recomputes memory gates for five runs. It also checks the untimed allocation trace. The test suite includes changed durations, reversed order, failed status, omitted data, changed memory counters and damaged allocation records.

## What was measured

Both runs used the same binary on a wave32 GPU. A uses NV32 with block size 4 and B uses NV8 with block size 2. Both use split 1. The comparison includes both specialization changes. Each case has 2,304 output rows, 128 possible experts and 256 evenly distributed routes. All 32 tokens select the same eight experts. The 1,152-column case uses separate vectors per selected slot. The 2,304-column case broadcasts across slots. Inputs are synthetic post-rotation vectors with exactly representable values.

Each submission records the host steady-clock interval from queue submission through wait-for-idle. One command buffer counts experts, inserts a barrier and performs the grouped multiply. Each side gets two initial validation passes. Four more untimed submissions run in ABBA order. Six timed blocks alternate ABBA and BAAB, followed by final validation. Checks cover input integrity, route ownership, guard bytes and output bits against an independent scalar reference. Validation brackets the timed series. Each run reports 1,179,648 output positions, 2,359,296 scalar checks and 128 dispatches including warmup and validation.

Each SAMPLE line in [first.txt](first.txt) and [repeat.txt](repeat.txt) records case, repetitions per submission, zero-based block index, leading side (0 for A, 1 for B), then four positive durations in nanoseconds. Within each block average each side's two durations and convert to microseconds. The percentage column is the median of six values of `100 × (B/A − 1)`. The two duration columns are independent medians. Adjacent blocks share a queue and hardware state.

## Memory and aborted runs

| Workload | Outcome | GART and GPU system-memory peak growth, each | Minimum reclaimable headroom |
|---|---|---:|---:|
| Timed first | Pass | 30.68 MiB | 875.18 MiB |
| Timed repeat | Pass | 35.58 MiB | 827.18 MiB |
| Earlier 16-expert skew | Aborted on a monitoring timeout, memory warning | 85.07 MiB | 353.77 MiB |
| Earlier 16-expert retime | Aborted on memory failure | 136.19 MiB | 768.71 MiB |
| Separate 16-expert diagnostic | Pass, untimed | 9.58 MiB | 6,145.38 MiB |

The 16-expert diagnostic checked four even and skewed cases, 16 dispatches and **zero timing samples**. It shared six input buffers across sides, released all 40 owned allocations and checked 2,359,296 output positions. Peak explicit allocation totaled 14,753,432 bytes at 1,152 columns and 21,466,776 bytes at 2,304 columns. The largest sampled GART increase fell between the reference markers for case index 1, when tracked live bytes were zero. The counters are device-wide and may lag. The cause of that growth remains unresolved. The untimed pass provides no timing credit for the aborted runs.

The original gate scorer uses a 350 MiB minimum reclaimable headroom and 5,450 MiB maximum VRAM increase. GART and GPU system-memory growth each warn above 64 MiB and fail above 128 MiB with zero host-memory credit. The post-unload gate was skipped because there was no managed model unload. This bundle cannot authorize or launch a new device run.

## Evidence boundaries

Before export, the private dispatch copies, execution windows, original log digests, build inputs, executable hashes, process completion and unchanged managed baseline were checked for the three completed runs. The original scorer reproduced both archived JSON summaries. Private session details and absolute timestamps stay outside this package. Public digests detect input drift within the archive. They do not independently authenticate the original device or rerun the shader.

- [Timing source](source/compare.cpp), [fixture](source/tb.inc), [schedule](source/timed.inc) and [shader identifiers](source/modules.json) preserve the earlier timed harness for inspection. No binaries or live launcher are included.
- [Evidence](evidence.json) records closed outcomes and gate summaries. [Counters](counters.json) contains every memory-scoring sample, beginning at the last prelaunch baseline. Each vector follows the shared field list.
- [Memory trace](memory.json) gives relative acquisition spans and event tuples of elapsed nanoseconds, event name, key, allocation or release bytes, and live bytes. Time zero is the start of the first acquisition span. The peak check allows each allocation change anywhere between its paired markers.
