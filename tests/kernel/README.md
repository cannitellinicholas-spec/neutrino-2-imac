# Neutrino-2 iMac • v12.0 host and shader checks

Run these scripts in this directory. Set `SRC` and `BUILD` to the patched llama.cpp source and its CMake build tree. Use a clean build of all Vulkan objects because both patches change the device structure. The host recorders do not open a Vulkan device or use model weights.

```sh
python3 -B test_tb.py "$SRC"
python3 -B test_controller.py "$SRC" "$BUILD"
python3 -B test_shaders.py "$BUILD"
```

The TB recorder needs a C++17 compiler. The controller recorder additionally links the built `bin/libggml-base` shared library. The shader check needs `spirv-val`, `spirv-dis` and the generated CMake intermediates. Recompiling with another shader toolchain can produce different binary hashes. Treat a mismatch as a new candidate requiring fresh verification.

## Grouped experts • N2-055 and N2-056

The default keeps every original route. To opt in, set `GGML_VK_TB_MID8=1` before Vulkan initialization. Registration requires the AMD Radeon Pro 5500 XT (0x7340), MoltenVK 1.4.2 or newer, 32-lane subgroups, the ordinary count path and sufficient workgroup and shared memory limits. A missing or uninitialized optional pipeline keeps the original path.

Selection requires 32 tokens, eight slots per token, 128 available experts, a 128-word ID stride, a dense 2,304-row output and one of two input layouts. Down uses 1,152 columns with eight activations per token. Gate/up uses 2,304 columns with a broadcast activation. Decode and other layouts keep their previous selection. For 256 routed rows the new count map allows 159 groups of eight. Packed IDs start at word 319, and the map reserves 6,364 bytes. The producer, consumer and memory request use the same width.

The device checks used synthetic post-rotation inputs with eight active experts. The host sees the number of available experts and routes per token. It cannot know the actual number of active experts without reading GPU data. Real routing distributions can differ. The failed 16-expert timing attempts are excluded. No full-model speed gain follows from these host tests.

## Paired controller • N2-113

Set `LLAMA_INKLING2_CTRL_PAIR=1` before model initialization to request the paired graph. Eligible inputs have 1–15 tokens, dense 2,304-wide FP32 activations, dense Q8_0 rank-64 controller weights, a dense norm vector and no LoRA adapters. Other shapes retain the original graph. An unsupported Vulkan placement can fall back to the CPU implementation. The two epsilons occupy distinct offsets in a 24-byte push block. Six input bindings and one output binding use the original scalar gate reduction. Workgroups of 256 and 768 require 17,920 and 19,968 shared bytes respectively.

Leave both switches unset for the baseline routes. To remove the code, reverse the release patches in reverse order in an isolated source checkout, then rebuild cleanly.

## What was verified

The grouped host recorder exercised 3,672 cases. Two selected the new route, 3,670 retained their original selection, and 13 unsupported device profiles declined registration. The controller recorder checked 24 mock dispatches, 441 rejection controls and 28 adapter controls. Both real shader sources in the grouped comparison stayed unchanged. The generated count, TB and paired controller binaries matched the hashes in `test_shaders.py`, passed SPIR-V validation and matched their embedded arrays. The controller had seven bindings, four barriers and no subgroup shuffle. CPU and Vulkan C++ objects compiled. The model graph passed a syntax check. All patch reversals restored the starting bytes.

The isolated controller test linked a newly built CPU operations object with cached supporting GGML objects. Its setup included the original Grok 3 ordering experiment. The separate release build uses an optional revision of that ordering. The included controller script uses the shared GGML base library for portability. These tests do not verify full-model GPU placement, numerical quality or throughput.

## Relative attention bias • N2-117

Run `python3 -B test_early_bias.py "$SRC" --lib-dir "$BUILD/bin"`. The [captured graph orders](graph.json) cover 20 synthetic shapes and seven environment settings. One full-attention token moved bias from node 104 to node 8, ahead of the two convolutions. Removing the explicit expansion failed the ordering check. The fixture uses the extracted model graph code and GGML nodes, with synthetic projections and a synthetic consumer. It checks ordering only.

See the [paired CPU check](CONTROLLER-CPU.md) and [recorded result](controller-cpu-result.json). The release libraries matched all 1,658,880 paired FP32 outputs bit for bit, covering 1–15 tokens with 1, 3 and 8 CPU workers.
