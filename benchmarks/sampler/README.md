# Conditional sampler checkpoints

This experiment compares an unconditional sampler clone with a clone limited to cases that can require a restore. It exercises the server decision, CPU sampler chain and state restoration using generated logits. Real model accuracy, token throughput, draft acceptance rates, device graphs and grammar samplers remain unmeasured.

## Results

All three processors matched the baseline through 1,056 cases, 456 restores and 8,448 continuation tokens per run. The conditional path created 548 checkpoints and skipped the other 508. Each run detected all ten injected faults. In the separate timing loop, the conditional path saved time in all 12 pairs at each size on every processor.

| CPU | 8 entries, median μs saved | 200,058 entries, median μs saved |
|---|---:|---:|
| i9-10910 | 3.255 | 251.702 |
| i9-13900KF | 3.106 | 90.959 |
| i9-10900 | 2.023 | 71.865 |

Skipping one clone of the large synthetic vector avoids copying 2,400,696 candidate bytes. Actual benefit depends on how often a checkpoint can be skipped and how large the active candidate vector is. These results support the conditional checkpoint for the tested CPU sampler configuration.

## Coverage

The fixture enumerates full removal, partial removal and recurrent snapshots. It tests snapshot depths and draft lengths from one through eight, including the equality boundary. For every cell it supplies each possible accepted length from one token through the full draft plus its bonus token. An independent sampler follows the expected state, omitting speculative steps on a rollback. The test compares all three samplers after the branch and after each of eight further tokens.

The checks cover candidate identity, floating point logits and probabilities, selected index, candidate pointer ownership, token histories, penalty counts, and random generator states. Ten injected corruptions exercise these checks. The comparator uses values within a process because standard library random distributions can differ across platforms.

The source generator pins the original files, applies and reverses the server patch, and verifies the exact branch excerpts used in each arm. It extracts CPU chain, penalties, distribution, copy and clone functions. The two source files define separate ring buffers, so one internal class is renamed. Unused graph callbacks are null. Unused reasoning, disabled penalties and timer paths abort. The fixture supplies a context depth, draft result and logits. It does not instantiate an inference server or model.

## Method

Timing isolates only the checkpoint decision, clone and destruction with three recurrent snapshots, three draft tokens and full acceptance. Both arms use the same warmed sampler. The test alternates baseline-first and candidate-first for twelve paired batches. The small synthetic candidate vector has 8 entries and 512 calls per batch. The large one has 200,058 entries and 32 calls per batch. Each entry occupies 12 bytes. The bytes avoided count includes just the candidate vector. The candidate skip path is close to timer and loop overhead, so the reported comparison uses paired time saved per call. Neither the grid nor these row counts represent a production distribution.

## Replay

Run `python3 -I -S -B replay.py` to verify the archived measurements, then `python3 -I -S -B test_replay.py` to check rejection of altered traces. The [logs](logs/) record each pair of raw baseline and candidate batch times in nanoseconds. [Evidence](evidence.json) records the compiler, CPU, digests and generated inputs. [Results](results.json) lists the per-call medians.

To rerun, set `BASE` to an unmodified checkout of the pinned runtime used before the sampler patch, `PATCH` to the corresponding sampler patch and `OUT` to a fresh directory path outside the checkout. Use a C++17 compiler, Git and Python 3. Run on an idle CPU with thermal and memory monitoring.

```sh
python3 -I -S -B prepare.py "$BASE" "$PATCH" "$OUT"
cd "$OUT"
bash run.sh sampler
```

The Linux runs pin a single logical processor. Use `taskset -c "$CPU" nice -n 19 bash run.sh sampler` in place of the final command there.
