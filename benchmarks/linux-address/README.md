# Vulkan address calculations in rotation and routed multiply

The test exercises four exact runtime SPIR-V modules on Mesa Lavapipe. It compares the baseline addressing with the proposed single-token shortcut in the routed multiply and the single-vector and dense-stride shortcuts in rotation. This is a CPU implementation of Vulkan. It gives no Radeon timings or end-to-end model measurements.

## Results

The two Linux runs checked 338 complete rotation and multiply chains against the scalar references. All 18,980,944 FP32 comparisons and 157,034 padding and guard checks passed, including repeat observations. Both hosts rejected both deliberately changed inputs. The i9-10900 showed shorter elapsed times for the two single-token cases, while the i9-13900KF efficiency core measured slight increases. These results support correctness on the tested inputs. A performance decision for the iMac requires measurements on its own GPU.

| Layout | i9-13900KF elapsed change | Candidate wins / 6 | i9-10900 elapsed change | Candidate wins / 6 |
|---|---:|---:|---:|---:|
| broadcast | +0.190% | 1 | -2.489% | 5 |
| packed | +0.306% | 0 | -3.194% | 6 |
| padded | +0.276% | 0 | -3.410% | 6 |
| permuted | +0.085% | 1 | +0.239% | 2 |
| zero_stride | -0.094% | 5 | +0.284% | 3 |
| multi_packed | +0.074% | 1 | +0.096% | 3 |

Both runs used matching executable and Mesa driver hashes. The i9-13900KF used logical CPU 31. The i9-10900 used logical CPU 19 with its sibling idle at admission. The managed model slots on each machine were idle at both preflight and completion.

## Method

Each arm binds the same immutable inputs. Each owns its rotation and destination buffers. A command buffer dispatches the rotation, inserts a compute barrier and dispatches the multiply, which reads that rotation directly. The wide case has 2,304 columns and four subgroups per output strip. The narrow cases have 576 columns. Every case has 2,304 output rows and eight distinct experts per token. Grouped cases use a precomputed valid NV4 map. Counting and host route selection are outside this measurement.

| Fixture | Tokens | Vectors per token | Coverage |
|---|---:|---:|---|
| broadcast | 1 | 1 | Zero used-vector stride and shared rotation, split 4 |
| packed | 1 | 8 | Dense vectors and the first token shortcut |
| padded | 3 | 8 | Padded inputs and outputs, forced ungrouped fallback for tokens after zero |
| permuted | 3 | 8 | Transposed, padded token and vector axes, grouped partial tiles |
| zero_stride | 3 | 1 | One vector and padded token stride, grouped partial tiles |
| multi_packed | 4 | 8 | Dense vectors across tokens, grouped full tiles |

The multi-token ungrouped case deliberately probes a fallback. The normal host selects grouped execution for multiple tokens. The fixture uses a signed permutation for Q and three nonzero dyadic inputs per Hadamard block. A scalar oracle computes rotation via parity, decodes each packed tile with independent bit extraction, and accumulates integer dot products. The chosen ranges keep the biased sum exactly representable in FP32. Validation includes the header, both outputs, all padding, 128-byte tails and unchanged inputs after each submission. Two negative controls swap actual routed IDs and input vectors. Each must change its corresponding result. Another submission checks restoration.

The harness warms each arm twice per case and times six blocks in alternating ABBA and BAAB order. A is the baseline. B is the candidate. The timer includes queue submission, both shaders, the barrier and the queue wait. Allocation, compilation, poisoning and reference checks are outside the timer. [Raw traces](logs/) give nanoseconds in execution order. Block times use the mean of each arm's two observations. [Results](results.json) reports the median of those means and the median paired percentage change in elapsed time. Positive values mean the candidate took longer.

## Replay

Run `python3 -I -S -B replay.py` for archived inputs and results, and `python3 -I -S -B test_replay.py` for negative log tests. [Evidence](evidence.json) records binary, driver and harness hashes.

For a fresh run, use a disposable copy of this directory on Linux with Vulkan headers, a C++17 compiler, libvulkan.so.1, libcrypto.so.3 and Mesa Lavapipe at `/usr/share/vulkan/icd.d/lvp_icd.json`. Set `BASE` and `CANDIDATE` to the two build directories containing the unmodified and patched shader modules. The script verifies the exact four hashes before copying. Choose an idle, monitored logical CPU and set `CPU` accordingly.

```sh
python3 -I -S -B modules.py "$BASE" "$CANDIDATE"
taskset -c "$CPU" nice -n 19 bash run.sh address
```

The standalone harness requires external monitoring. The Linux wrapper applied an 85-second deadline, stopped on any swap use or under 4 GiB available memory, and required 6 GiB at admission. It sampled CPU temperature every 200 ms with limits of 85 °C on the i9-13900KF and 80 °C on the i9-10900.
