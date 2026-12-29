# Radeon address comparison

These measurements cover the rotation and routed multiply shaders used by the N2-070 and N2-098 experiment. The device was an AMD Radeon Pro 5500 XT running MoltenVK. Both arms used the exact SPIR-V modules listed in [modules.sha256](modules.sha256).

Each arm warmed up twice. Six alternating ABBA and BAAB blocks followed per shape. A uses the original shader, B uses the address shortcut. A timed sample includes CPU submission, rotation, the compute barrier, routed multiplication and the queue wait. The comparison uses the mean of each arm’s two durations within a block. A positive paired change means the candidate took longer.

| Fixture | Baseline median (ms) | Candidate median (ms) | Paired change | Faster blocks |
|---|---:|---:|---:|---:|
| broadcast | 2.1325 | 2.2030 | +6.137% | 3/6 |
| packed | 0.6736 | 0.6158 | -5.703% | 4/6 |
| padded | 1.3720 | 1.2301 | -6.773% | 4/6 |
| permuted | 0.8669 | 0.8720 | -1.212% | 3/6 |
| zero_stride | 2.3318 | 2.2865 | +1.846% | 3/6 |
| multi_packed | 0.9126 | 0.7995 | +5.160% | 2/6 |

All six cases use 2,304 output rows and deterministic synthetic data. The padded case forces the fallback for later tokens. The grouped cases use a precomputed map. The timings exclude map construction and the model. Different arm orders and repeated measurements share the same inputs. One window cannot establish a sustained throughput improvement.

The host reference checked 9,490,472 FP32 values and 78,517 padding and guard words across 169 chains. Two deliberately incorrect input substitutions changed results and a restored submission passed. The 16 MiB allocation bound covers explicit Vulkan buffers per shape. Driver allocations and other system activity remain outside that bound.

Run `python3 -I -S -B replay.py` to recompute the table from [trace.txt](trace.txt). Each SAMPLE contains four nanosecond durations in execution order. The private replay separately checked process identity, exclusive reservation, build, fresh idle capture, closed worker, unchanged service and raw sensor samples. [Evidence](evidence.json) contains hashes and the guard summary. The process ID line was removed from the public trace. The G9 unload check was skipped because the managed server stayed running.
