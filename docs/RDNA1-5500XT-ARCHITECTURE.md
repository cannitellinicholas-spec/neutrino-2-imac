# Vulkan / MoltenVK & AMD Radeon Pro 5500 XT (RDNA1 / `gfx1012`) Architecture Notes

## 1. Is Vulkan Running on This?

**Yes.** On macOS, our default runtime (`Route A`) runs **Vulkan 1.3.357 over MoltenVK 1.4.2**, translating `llama.cpp`'s Vulkan compute SPIR-V pipelines into Metal shaders at startup.

Verified `tools/probe_vk_5500xt` capabilities on the 2020 27" iMac (`AMD Radeon Pro 5500 XT`, PCI `0x1002:0x7340`):
- **Wavefront width:** native **Wave32** (`subgroupSize = 32`, `min = 32`, `max = 32`), `computeFullSubgroups = true`
- **Compute units on this iMac:** **24 CUs** (two shader arrays of 12, reported by IORegistry)
- **Shared memory (LDS):** `65,536 B` (`64 KiB`) per workgroup
- **Max storage buffer range:** `3.76 GB` (`minStorageBufferOffsetAlignment = 16 B`)
- **Integer dot product (`VK_KHR_shader_integer_dot_product`):** reported present, **but all `4x8BitPacked*Accelerated` flags are `false`** (RDNA1 lacks hardware `v_dot4_i32_i8` / DP4A — that instruction arrived in RDNA2/RDNA3).
- **32-bit integer multiply (`v_mul_lo_u32`):** **quarter-rate** (4 cycles/Wave32) on RDNA1; `v_mul_lo_u16` and `v_fma_f32` are **full-rate**.
- **VRAM budget reporting:** MoltenVK reports a fake `8,176 MiB` free (`usage = 0`); actual free dual-display VRAM must be queried via **IOKit** (`AMDRadeonX6000_AMDNavi14GraphicsAccelerator`).

We also benchmarked an external **native AMD Metal runtime (`Route B`)** built on top of `engeldlgado/toshllm` (GPLv3 — excluded from this MIT repo). Prior to our RDNA1 V9 pass, native Metal beat Vulkan undrafted (`20.34` vs `18.35 tok/s`) and on long-context prefill (`50.97` vs `42.39 tok/s`). After landing the RDNA1 optimizations below, **Vulkan/MoltenVK (`Route A`) now matches or beats native Metal across the board** — `20.86 tok/s` undrafted, `29.48 tok/s` math / `24.65` code / `24.26` multi-turn drafted, `62.91 / 56.50 / 50.93 tok/s` prefill at `2.2K / 8.6K / 14.7K`, and `0/0` graph reallocations.

---

## 2. 5500 XT (RDNA1 / MoltenVK) Optimizations in `patches/imac-rdna1-moltenvk.patch`

| Area | RDNA1 / MoltenVK Constraint | Implemented Solution |
| --- | --- | --- |
| **Quarter-rate `v_mul_lo_u32` (7/step)** | Trellis hash (3 muls) + emulated `dot4_i8` (4 muls) bottlenecked `MUL_MAT_ID_TB` (44–70% of runtime) at `151–282 GFLOPS` and `INKLING2_nf` (11–12%) | Pure `uint16_t` trellis hash (`v_mul_lo_u16`, full-rate) + `unpackSnorm4x8(y)` (exact `== y / 127.0` since `mul_mat_id_tb_rot.comp` scales by `127.0/peak`) + FP32 `dot()` (`v_fma_f32`, exact integer sums up to `2^24 = 16.7M > 9.4M`), multiplied once per tile by `127.0`. |
| **`V9` hybrid LDS/VGPR codebook (`mul_mat_id_tb.comp`)** | `NV <= 8` (`tb`/`tb_few`) is latency-sensitive; `NV = 32` (`tb_grouped`) is VGPR-pressure sensitive | Split on `NV <= 8` vs `NV > 8`: **`8 KiB` `uvec2 codebook_u2`** with branchless XOR sign-flip + hoisted `vec4 wf[4]` for `NV <= 8` (`325 GFLOPS` @ `n=1`); **`8 KiB` `f16vec4 codebook_h16`** halving `wf` VGPRs for `NV > 8` (`741.1 GFLOPS` @ `n=512`, **`+22.9%`**). |
| **`opt-8` `inkling2_nf.comp`** | Global `data_table` reads + quarter-rate integer dot held NF back on decode & prefill | `STEP=64, BLOCK=4`, **`4 KiB` LDS `table_h`** (pre-unpacked `fp16x2` pairs), `vec4 cv[16]` reused across 16 vectors + `unpackSnorm4x8(y)` + FP32 `dot()` → **`1.52 TFLOPS` (`1.97×–2.01×` faster)** @ `n=512`, **`+37–54%`** @ `n=1`. |
| **Guarded LDS reductions (`tb_few`)** | `partial[v]` stored/reduced all 8 slots even when `DRAFT=3` (`n = 4`) | Workgroup-uniform `if (v < n)` guards both `partial` store and reduce loops in `mul_mat_id_tb.comp`. |
| **`split_few` occupancy tuning** | `SPLIT=4` vs `SPLIT=2` on `tb_few[2]` (`k = 2304`) on this iMac with `n ∈ {2,3,4}` | Kept **`split_few = std::min(split, 2u)`** after controlled A/B beat `split_few = split` by **`+2.65%` geomean** (`24.611 → 25.264 tok/s`, `p2_math` `27.30 → 29.48 tok/s`). |
| **`opt-9` growing submissions** | Static `max_nodes=100` added submit overhead; static `max_nodes=500/2000` starved initial GPU overlap | `nodes_per_submit` starts at `25` and doubles each submit up to `GGML_VK_MAX_NODES_PER_SUBMIT=400`. Verified **`0.209 ms/s` 5K hitch**, **`0.140 ms/s` 1080p hitch**, **`8.19 ms` WS RTT p99**, **`0.060 ms` cmdbuf**. |
| **Sparse draft-verify batches (`n ∈ [2, 8]`)** | Wasted lanes in a 32-vector tile multiply emulated dot cost | **`opt-10` Path A (`tb_few`, `NV=8, BLOCK=1`)** + multi-size `inkling2_nf` (`NV ∈ {1,2,3,4,8,16}`). Checking `if (b < n)` skips up to `7/8` of wasted dot products (`3.3×–3.7×` over Stage 1). |
| **No HW DP4A (`v_dot4_i32_i8`)** | Calling `dotPacked4x8EXT` fails or emits unaccelerated SPIR-V (`signed4x8_accel = false`) | Dual SPIR-V builds (`*_dot` vs pure-GLSL fallback declaring strictly `Shader` + `GroupNonUniform`, zero `DotProduct` leakage). |
| **MoltenVK subgroup-arithmetic crash (`#15846`)** | `device->subgroup_arithmetic = false` disables unsafe subgroup arithmetic reductions | Stage 2 `opt-4/6/7` (`inkling2_mix`, `inkling2_clip`, `inkling2_ctrl_down`/`down1` at `WG_SIZE=96`, `inkling2_ctrl_gate`) use pure **shared-memory reductions**. |
| **Flash Attention shuffle & `Q4_0`/`Q8_0` KV** | Stock upstream disabled `subgroup_shuffle` on macOS AMD | Enabled `subgroup_shuffle` by default on **MoltenVK >= 1.4.2 (`driverVersion >= 0x000028a2`)** with `GGML_VK_DISABLE_AMD_MOLTENVK_SHUFFLE=1` escape hatch + race-free shmem `D_split` fallback + `dequant_q4_0_transpose` (`773/773` PASS). |
| **CU count heuristic** | Navi 14 lacks AMD shader-core property extension on MoltenVK | For AMD device `0x7340` on MoltenVK the fallback sets `device->shader_core_count = 24`. Drivers reporting the active count use that value first. |
| **8 GB dual-display VRAM ceiling** | WindowServer reserves `~1.7–2.3+ GiB` driving 5K + 1080p | `-ot token_embd.weight=CPU` saves `467.05 MiB`; `--spec-draft-n-ubatch 64` cuts drafter compute buffer by `~174 MiB`; `macos_amd_vram_helper.h` queries real Navi 14 free VRAM via IOKit. |
| **Draft `TOP_K` alignment & trellis safety** | Misaligned `view_offs` fell back to CPU splits; `topk_argsort.comp` `b.y > a.y` broke negative `-inf` ordering; `rotate_right(x, 0)` hit shift-by-32 UB | Added 8-byte `a_offset`/`d_offset` across `topk_nary_search.comp`, `topk_argsort.comp`, `topk_radix_select.comp` + `intBitsToFloat` fix (`534/534` PASS); `s == 0 ? x : ((x << (32 - s)) | (x >> s))` + `opt-5` WAR barriers. |
| **V10 F32 activations + `FORCE_UNIFORM` (`mul_mat_id_tb`, `inkling2_nf`)** | V9 repeated `unpackSnorm4x8` per lane on subgroup-uniform activations | Switched `mul_mat_id_tb_rot`, `mul_mat_id_tb`, `inkling2_nf`, and `inkling2_nf_eora` to F32 activations + biased `uint8` codebook + `FORCE_UNIFORM=1` scalar broadcast (`STEP=32`, `BLOCK=min(nv, 4)`, no `T32`). `MUL_MAT_ID_TB` hit **`1.03 TFLOPS`** @ `n=512` (**`1.42×`**), **`1.87×`** @ `n=32`, **`199.71 us`** @ `n=1` (**`1.33×`**); `INKLING2_nf` hit **`1.60 TFLOPS`** @ `n=512` (**`1.06×`**) and **`23.40 us`** @ `n=1, b=4`. |
| **EoRA-in-NF fusion + Tier-1 graph fixes** | Separate EoRA `MUL_MAT`+`ADD` dispatches; `ggml_cumsum` CPU splits; `topk_moe` MoltenVK ban; `MALLOC_HUGE` churn in `relative_pos` | Fused rank-32 EoRA directly into `inkling2_nf_eora` (`4/4` OK); replaced draft `cumsum` with `ggml_tri`+`ggml_mul_mat`; fixed `topk_moe` (`694/694` OK); hoisted `conv_slot_rev`; `thread_local` `relative_pos` buffer; reordered `build_layer_inp_dev()` above `build_logits()`. |
| **V10.1 `tb_few` (`NV=4, SPLIT_FEW=1, BLOCK=2`) + pure `opt-9`** | V10's `tb_few` (`NV=8, SPLIT=2, BLOCK=1`) hit an RDNA1 VGPR/LDS spill cliff (`94.65 ms` / `71.6%` of verify step; `n=4` `1,392.66 / 927.29 us`, `6.95×–8.51×` slower than `n=1`) plus `partial[]` barrier overhead; `MUL_MAT_ID_TB` in `ggml_vk_get_node_flops()` also interfered with `opt-9` chunking | Set `GGML_VK_TB_GROUP_FEW = 4`, `split_few = 1u`, `BLOCK = 2`, `grouped = n_tokens > 1`, and returned `0` for `GGML_OP_MUL_MAT_ID_TB` in `ggml_vk_get_node_flops()`. Eliminates the spill cliff and `partial[]` reduction barrier while reusing unpacked weights across 2 shared-expert tokens — beating ungrouped `NV=1` live (`35.33` vs `31.80` math, `29.16` vs `26.73` code). Full V10.1 suite: **`34.68 tok/s` math / `29.95` code / `29.05` multi-turn / `28.61` factual / `15.16` @ 14.7K**. |
| **UsualKettle dual-mode coexistence (`coexist` / `coop-boost`)** | Neutrino-2 should leave CPU/RAM free for UsualKettle (`:18082`) and/or accept lock-free pre-drafts via `kettle-coopd` | Pure-MIT `kettle_vk_gate_macos.hpp` (`KettleGpuGateShm` 256 B producer, XNU `fstat`-before-`ftruncate`, `QOS_CLASS_USER_INTERACTIVE` + Mach tag `0x1`, live verified) + `common/kettle_coop_client.hpp` ABI v2 (`1,221,248 B`, `262,144` vocab, `/kettle_coop_n2`, `--kettle-coop-shm`/`--kettle-coop-hb-ms`/`--kettle-coop-enforce`, default OFF). |

*(Bonus finding for anyone building a native Metal runtime on Intel Mac AMD: `AMDRadeonX6000MTLDriver` silently miscompiles `as_type<char4>` in Metal kernels — always use explicit `extract_bits(a, off, 8u)` instead.)*

---

## 3. Measured RDNA1 Dead-Ends (Avoid Re-Testing)

Every variant below was compiled and benchmarked on the 5500 XT and **rejected** as slower than `V9`:

| Variant | Measured Result | Why It Lost on RDNA1 (`gfx1012`) |
| --- | --- | --- |
| `mul_mat_id_tb`: `16 KiB` `shared vec4 codebook_f[1024]` (`AHEAD=2/3`) | `385–388 us` (**`-52%`** vs `255 us`) | 4-word LDS bank conflicts & double LDS traffic |
| `mul_mat_id_tb`: `uvec2 codebook_h` + `AHEAD=4` | `261.9 us` (vs `255.2 us` @ `AHEAD=2`) | Higher VGPR pressure with no latency gain |
| `mul_mat_id_tb`: `uint codebook[1024]` + shift-only neg + `unpackSnorm4x8` | `319.5 us` (**`-25%`**) | Extra carryless negate & rotate shifts |
| `mul_mat_id_tb`: `0 KiB` LDS (direct `data_codebook` L1 reads) | `311.7 us` (**`-22%`**) | L1 miss/serialization overhead while tile streams |
| `mul_mat_id_tb`: `f16vec4` for all `NV > 1` (including `tb_few`) | `p2_math` `26.53` vs `29.30` | `f16vec4` only wins when VGPR-bound (`NV > 8`); hurts `tb_few` |
| `inkling2_nf`: `f16vec4 cv[16]` | `827 GFLOPS` vs **`1.52 TFLOPS`** | Repeated `f16 → f32` widening inside `NV=16` loop halves throughput |
| `V10 tb_few`: `NV=8, SPLIT=2, BLOCK=1` | `1,392.66 / 927.29 us` @ `n=4` (`p2` `24.15–24.61 tok/s`) | RDNA1 VGPR/LDS spill cliff + `partial[]` barrier overhead (`71.6%` of verify step) |
| `V10.1 tb_few`: `NV=4, SPLIT=1, BLOCK=4` | `1,019.87 / 531.67 us` @ `n=4` (`p2` `34.26` vs `35.33 tok/s`) | Higher VGPR pressure regressed past `BLOCK=2` sweet spot |
| Static `GGML_VK_MAX_NODES_PER_SUBMIT=2000` | `16.95` vs `18.68 tok/s` (**`-9.3%`**) | Starves initial GPU overlap on decode; use `opt-9` growing chunks |

---

## 4. Remaining Architectural Frontier

At **`34.68 tok/s` math / `29.95` code / `29.05` multi-turn / `28.61` factual / `21.77–22.20` undrafted / `96.22` 2.2K pp / `90.02` 8.6K pp / `80.45` 14.7K pp / `15.16` 14.7K tg** (with **`1.62 TFLOPS` NF** and **`1.03 TFLOPS` TB**), MoltenVK + RDNA1 has decisively surpassed our external native-Metal baseline across the board. The only remaining major headroom is:
1. **Native Metal with `tb_few` + `opt-4/6/7` + native indexed `HAS_BIAS` Flash Attention:** Would eliminate MoltenVK dispatch/translation overhead and the `~50–60 MiB` larger GART ring (`156` vs `206–216 MiB`), potentially pushing drafted decode into the mid-`30s tok/s` while saving `~96 MiB` VRAM at `16K/ub=128`.
2. **Subgroup-wide tile prefetch / `packed_half` experimentation on `tb_grouped` (`n=32..512`):** `741 GFLOPS` on trellis experts leaves headroom against `1.52 TFLOPS` on `INKLING2_nf`, though `n=512` is already partially bottlenecked by bit-stream unpacking and `16`-bit hash serial dependencies rather than GDDR6 bandwidth (`224 GB/s`).
3. **Custom native `dot`/ISA exploration (HIP / ROCm / GCN-RDNA1 MSL):** Apple's macOS driver locks out bare-metal HIP, leaving Vulkan/MoltenVK or hand-tuned Metal Shading Language as the practical targets on Intel Macs.
