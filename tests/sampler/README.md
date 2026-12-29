# T072 sampler checkpoint regression

This CPU test compares the server checkpoint decisions from two source trees using the same shared sampler libraries. It verifies the library paths at runtime, records SHA-256 digests and checks that the source and library files stay unchanged during the run.

## Reproduce

Use a C++17 compiler, Python 3, and a CMake build with shared `llama`, `llama-common` and `ggml-base` libraries in `bin`. Keep the matching source tree at its configured location. The test reads the private sampler type definitions from that tree. Build on the same platform with a compatible C++ standard library.

Set `CTRL_SRC` to the patched v12.0 llama.cpp tree before T072, `TEST_SRC` to the patched v12.5 tree, and `BUILD` to the v12.5 CMake build directory. Both source paths must contain `tools/server/server-context.cpp`. Run from this test directory.

```sh
python3 -B test_clone_skip.py "$CTRL_SRC" "$TEST_SRC" "$BUILD" \
    --require-window-fix --json final.json
```

Use the same source pair and a v12.0 build to reproduce the earlier sampler behavior. Without `--require-window-fix`, the checkpoint controls are reported separately so the original defect can be observed.

```sh
python3 -B test_clone_skip.py "$CTRL_SRC" "$TEST_SRC" "$BUILD_120" \
    --json baseline-run.json
```

The fixture calls the sampler APIs directly. It sets `GGML_DISABLE_VULKAN=1` before starting the process and does not enumerate backends, initialize a device, open a model or start a server. The iMac shared libraries have Vulkan link dependencies. CPU-only shared builds can also be used.

## Coverage

The test extracts the actual save, rollback and restore decisions from each server. It supplies generated logits, fixed acceptance lengths and a synthetic context depth. The library executes sampling, penalties, distribution draws, token acceptance, cloning and restoration. An independent replay keeps only committed steps. It checks each generated token and every candidate ID, logit and probability over eight continuation steps.

Across full checkpoints, partial removal and recurrent rollback, the grid includes capacities and draft lengths 1–8 and every possible acceptance length. The original saved 1,056 times, the updated branch saved 548 times, and both restored 456 times. All 8,448 continuation steps matched independent replay in each library run. A separate three-token fixture with a rollback capacity of three avoided cloning 200,058 candidate rows.

## Isolated library comparison

The baseline used the original v12 shared libraries. The isolated candidate recompiled the two sampler translation units and relinked them with 107 unchanged v12 support objects and archives. The final release build can produce different binary hashes. Rerun the first command to verify that build directly.

| Check | Original library | Candidate library |
| --- | ---: | ---: |
| Incorrect copied selections across 495 contiguous windows | 330 | 0 |
| Copied XTC selection, expected 22 | 11 | 22 |
| Sorting a clone preserved the original selection | No | Yes |
| Clone owned its filtered candidates | No | Yes |
| Common and nested counters survived clone and restore | No | Yes |

The timing checks use injected counters with clock accumulation disabled. Restoring a checkpoint discards provisional work from those counters. Use an independent timer for elapsed time. Copies of filtered candidates can change host allocation behavior. These synthetic tests establish no model throughput, GPU placement or answer quality result.
