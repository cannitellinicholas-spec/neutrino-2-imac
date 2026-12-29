# N2-113 paired controller CPU fallback

Build the patched source with shared libraries. Set `SRC` to the patched llama.cpp checkout and `BUILD` to its CMake build directory. Run this from the directory containing both test files.

```sh
python3 -B test_controller_cpu.py "$SRC" "$BUILD" --json controller-cpu-result.json
```

The test compiles the model's controller selection code and internal operator constructor into a temporary C++17 fixture. It links directly to `libggml-base` and `libggml-cpu`, verifies their runtime locations against the build, and checks the hashes before and after execution. The test uses synthetic tensors and GGML's CPU scheduler. It needs no model weights or backend discovery.

## v12.0 results

Every case uses 2,304 channels, rank 64 and Q8_0 weights. The reference is the original two-node projection and gate running on one CPU thread. Each token count runs with 1, 3 and 8 threads, down epsilon 1e-6, and gate epsilon 1e-6 or 1e-5.

| Comparison to the reference | Tokens | Cases | Bitwise-equal finite F32 outputs |
| --- | --- | ---: | ---: |
| Repeat original two-node graph | 1–16 | 96 | 1,880,064 |
| Enable paired graph | 1–15 | 90 | 1,658,880 |
| Request pair at the first unsupported size | 16 | 6 | 221,184 |

Changing each epsilon independently produced an observable difference in all 60 controls. The selector stayed on the original split path for 160 invalid or disabled switch values and declined the optimized path in 32 adapter checks. Those adapter checks end at the generic path boundary. Each computation checked output guards, poisoned unwritten locations and required finite results. Input bytes were identical after each group.

These checks establish CPU equivalence for the synthetic fixtures. GPU arithmetic and placement, full model output quality, and inference throughput require separate measurements.
