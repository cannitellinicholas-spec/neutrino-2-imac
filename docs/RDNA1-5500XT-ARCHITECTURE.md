# Vulkan / MoltenVK & AMD Radeon Pro 5500 XT (RDNA1 / `gfx1012`) Architecture Notes

## 1. Is Vulkan Running on This?

**Yes.** On macOS, our default runtime (`Route A`) runs **Vulkan 1.3.357 over MoltenVK 1.4.2**, translating `llama.cpp`'s Vulkan compute SPIR-V pipelines into Metal shaders at startup.

Verified `tools/probe_vk_5500xt` capabilities on the 2020 27" iMac (`AMD Radeon Pro 5500 XT`, PCI `0x1002:0x7340`):
- **Wavefront width:** native **Wave32** (`subgroupSize = 32`, `min = 32`, `max = 32`), `computeFullSubgroups = true`
- **Compute units:** **22 CUs**
- **Shared memory (LDS):** `65,536 B` (`64 KiB`) per workgroup
- **Max storage buffer range:** `3.76 GB` (`minStorageBufferOffsetAlignment = 16 B`)
- **Integer dot product (`VK_KHR_shader_integer_dot_product`):** reported present, **but all `4x8BitPacked*Accelerated` flags are `false`** (RDNA1 lacks hardware `v_dot4_i32_i8` / DP4A — that instruction arrived in RDNA2/RDNA3).
- **VRAM budget reporting:** MoltenVK reports a fake `8,176 MiB` free (`usage = 0`); actual free dual-display VRAM must be queried via **IOKit** (`AMDRadeonX6000_AMDNavi14GraphicsAccelerator`).

We also evaluated a **native AMD Metal runtime (`Route B`)** built on top of `engeldlgado/toshllm` (GPLv3 — not included in this MIT repo). Native Metal bypassed MoltenVK and ran faster **undrafted** (`+10.8%`) and on **long-context prefill** (`+13.9%` to `+20.2%` at `8.6K–14.7K`), with a smaller staging ring (`155.8` vs `206.3 MiB`). Vulkan/MoltenVK (`Route A`) still won overall for interactive drafted usage because of `opt-10` small-batch verification (`+14.6%` to `+24.3%` faster with `DRAFT=3`), `0/0` graph reallocations, and passing all 16/16 dual-display smoothness checks.

---

## 2. 5500 XT (RDNA1 / MoltenVK) Optimizations Already in `patches/imac-rdna1-moltenvk.patch`

| Area | RDNA1 / MoltenVK Constraint | Implemented Solution |
| --- | --- | --- |
| **No HW DP4A (`v_dot4_i32_i8`)** | Calling `dotPacked4x8EXT` fails or emits bad/unaccelerated SPIR-V on RDNA1 (`signed4x8_accel = false`) | Dual SPIR-V builds (`*_dot` vs fallback pure-GLSL `dot4_i8()` using signed `bitfieldExtract`). Fallback SPIR-V declares strictly `Shader` + `GroupNonUniform` (zero `DotProduct` leakage). |
| **Sparse draft-verify batches (`n ∈ [2, 8]`)** | Emulated `dot4_i8` costs ~15 integer ops each, making wasted lanes in a 32-vector tile brutally expensive | **`opt-10` Path A (`tb_few`, `NV=8, BLOCK=1`)** + multi-size `inkling2_nf` (`NV ∈ {1,2,3,4,8,16}`). Checking `if (b < n)` per vector skips up to `7/8` of wasted emulated dot products (`3.3×–3.7×` speedup over Stage 1!). |
| **MoltenVK subgroup-arithmetic crash (`#15846`)** | `device->subgroup_arithmetic = false` disables unsafe subgroup arithmetic reductions | Stage 2 `opt-4/6/7` (`inkling2_mix`, `inkling2_clip`, `inkling2_ctrl_down`/`down1` at `WG_SIZE=96`, `inkling2_ctrl_gate`) use pure **shared-memory reductions** (`OpCapability Shader` only — zero `GroupNonUniform` leakage). |
| **Flash Attention shuffle & `Q4_0`/`Q8_0` KV** | Stock upstream disabled `subgroup_shuffle` on macOS AMD | Enabled `subgroup_shuffle` by default on **MoltenVK >= 1.4.2 (`driverVersion >= 0x000028a2`)** with `GGML_VK_DISABLE_AMD_MOLTENVK_SHUFFLE=1` escape hatch + race-free shmem `D_split` fallback when `SubGroupSize == 0` + `dequant_q4_0_transpose` (`773/773` PASS). |
| **CU count heuristic** | Navi 14 lacks AMD shader-core property extension on MoltenVK | Hard-coded `device->shader_core_count = 22` so occupancy/split heuristics match the 5500 XT's real 22 CUs. |
| **Dual-display 60 Hz preemption** | Long Vulkan command buffers can stall macOS WindowServer on the shared 5K+1080p dGPU | `opt-9` is held out; `run-neutrino2-imac.sh` caps `GGML_VK_MAX_NODES_PER_SUBMIT=100` (giving `0.30 ms/s` 5K hitch and `9.17 ms` WS RTT p99). |
| **8 GB dual-display VRAM ceiling** | WindowServer reserves `~1.7–2.3 GiB` driving 5K + 1080p | `-ot token_embd.weight=CPU` saves `467.05 MiB`; `--spec-draft-n-ubatch 64` cuts drafter compute buffer by `~174 MiB`; `macos_amd_vram_helper.h` queries real Navi 14 free VRAM via IOKit. |
| **Draft `TOP_K` alignment** | Draft head views could violate `minStorageBufferOffsetAlignment` in `ggml_vk_topk` | `supports_op(GGML_OP_TOP_K)` rejects misaligned `view_offs` cleanly instead of crashing. |
| **Trellis decoder safety** | `rotate_right(x, 0)` invokes shift-by-32 UB on 25% of steps; `NV == 1` doubled dot cost | Keeps `s == 0 ? x : ((x << (32 - s)) | (x >> s))`, single carryless `w_i` on `NV == 1`, and `opt-5` `prealloc_y_need_sync` / `prealloc_split_k_need_sync` WAR barriers. |

*(Bonus finding for anyone building a native Metal runtime on Intel Mac AMD: `AMDRadeonX6000MTLDriver` silently miscompiles `as_type<char4>` in Metal kernels — always use explicit `extract_bits(a, off, 8u)` instead.)*

---

## 3. Further 5500 XT-Specific Optimizations Worth Trying Next

If you want to push beyond `23.35 tok/s` drafted / `18.35 tok/s` undrafted on the 5500 XT:

1. **Benchmark `opt-8` cache-line tiling carefully (VGPR tradeoff):**
   - We deferred `opt-8-cache-lines.patch` (Path A) because `HEAD 16` + `STEPS 16` raises VGPR pressure on `tb_grouped` (RDNA1 has 256 VGPRs/lane; exceeding ~112 VGPRs cuts wave occupancy sharply). However, `opt-8`'s **`inkling2_nf.comp`** change (`STEP=64`, `shared uint table[]`) is independent of `mul_mat_id_tb.comp`'s `HEAD=16` and can be A/B benchmarked safely for prefill gains.
2. **Test `split_few = split` (`SPLIT = 4`) on `tb_few[2]` (`k = 2304`):**
   - Right now `split_few = min(split, 2u)` launches only 4 Wave32s/workgroup (`8 KiB` LDS total). On 22 CUs with `n_tokens ∈ {2, 3, 4}`, `SPLIT = 4` (`12 KiB` LDS, still `< 20%` of 64 KiB) can increase CU saturation during draft verification.
3. **Skip `v >= n` LDS partial writes in `tb_few`:**
   - Currently `tb_few` writes and reduces all 8 `partial[v]` slots even when `n < 8`. Guarding the `partial` store/load loops with a workgroup-uniform `if (v < n)` cuts LDS traffic when `DRAFT=3` (`n = 4`).
4. **Tune `GGML_VK_MAX_NODES_PER_SUBMIT` (and test `opt-9`) against `display_smoothness_probe.py`:**
   - Our 5K hitch rate is `0.30 ms/s` (`16×` below the `5.0 ms/s` threshold!). Increasing `GGML_VK_MAX_NODES_PER_SUBMIT` from `100` to `150–250` (or enabling `opt-9`'s growing chunks) should recover ~2–4% decode/prefill throughput while likely staying well under `5.0 ms/s` hitch.
5. **Explore a fast native Metal runtime (eliminating MoltenVK overhead):**
   - Native Metal already beat Vulkan by **`+10.8%` undrafted** (`20.34` vs `18.35 tok/s`) and **`+20.2%` on `14.7K` prefill** (`50.97` vs `42.39 tok/s`), with `50–97 MiB` less staging GART. It only lost on `DRAFT=3` because it lacked Vulkan's **`tb_few` (`NV=8, BLOCK=1`)** and **`opt-4/6/7` fused kernels**. Porting those + native indexed bias inside `fa.metal` (`HAS_BIAS` specialization, auditing `pf_amd` `maxTotalThreadsPerThreadgroup >= 256`!) could combine Metal's `20+ tok/s` base + `51 tok/s` prefill with `opt-10`'s `26–30+ tok/s` drafted decode and zero dense-bias-mask scratch (`-96 MiB` more VRAM at `16K/ub=128`).
