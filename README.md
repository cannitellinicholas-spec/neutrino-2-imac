# neutrino-2-imac

Run [Fermion Neutrino-2](https://www.fermionresearch.com/research/neutrino-2/) (`inkling2_loop`) **fully on an Intel iMac's AMD Radeon Pro 5500 XT 8 GB (RDNA1 / `gfx1012`)** — with **zero VRAM→RAM weight/KV spillover**, the **DFlash speculative drafter enabled by default (`DRAFT=3`)**, and **smooth 60 Hz output on both the internal 5K (`5120×2880`) and an external 1080p (`1920×1080`) display**.

This repository is a fork of [`danslo/neutrino2-vulkan`](https://github.com/danslo/neutrino2-vulkan) (MIT License) with macOS / MoltenVK 1.4.2 / RDNA1 patches, IOKit VRAM telemetry, dual-display smoothness probing, and a pre-flight-guarded launcher.

> Unofficial port, not affiliated with Fermion Research. No model weights are included in this repository.

---

## Highlights (2020 27" iMac · Radeon Pro 5500 XT 8 GB · Dual 5K + 1080p)

- **Speed (`16K` context, `q4_0/q4_0`, `DRAFT=3`, `ub=256`, `ub_d=64`, `GGML_VK_MAX_NODES_PER_SUBMIT=400`):**
  - **Math / reasoning:** **`29.48 tok/s`** (`84.3%` draft acceptance, **`+26.3%`** over Stage 2 baseline `23.35`, **`+60.7%`** over baseline undrafted `18.35`)
  - **Factual:** **`23.39 tok/s`** (`+39.9%` over baseline `16.72`)
  - **Code:** **`24.65 tok/s`** (`+27.3%` over baseline `19.37`)
  - **Multi-turn:** **`24.26 tok/s`** (`+26.3%` over baseline `19.21`)
  - **Undrafted (`DRAFT=0`):** **`19.99–20.86 tok/s`** (`+9–14%` over baseline `18.32–18.39`)
  - **Prefill / long-context (`3/3` needle hits):** `2.2K` **`62.91` / `19.80 tok/s`** (`+33.5%` pp / `+31.6%` tg), `8.6K` **`56.50` / `11.16 tok/s`** (`+26.3%` pp / `+29.9%` tg), `14.7K` **`50.93` / `9.25 tok/s`** (`+20.1%` pp / `+10.5%` tg)
  - **V10 RDNA1 kernel breakthroughs (verified on `Vulkan0`, `1,349/1,349` op tests PASS, `0` warnings):** `MUL_MAT_ID_TB` **`1.03 TFLOPS`** (`1.42×` vs V9 @ `n=512`, **`1.87×`** @ `n=32`, **`1.33×` / `199.71 us`** @ `n=1`), `INKLING2_nf` **`1.60 TFLOPS`** (`1.06–1.10×` vs V9 @ `n=512`, **`23.40 us` / `604.9 GFLOPS`** @ `n=1, b=4`), `TOP_K` **`534/534` PASS**, `TOPK_MOE` **`694/694` PASS**, `INKLING2_nf_eora` **`4/4` PASS**.
  - **V10 end-to-end (`llama-server`, raw receipts in [`docs/receipts/v10-2026-12-26/`](docs/receipts/v10-2026-12-26/)):**
    - **Undrafted (`DRAFT=0`):** **`22.64 / 22.56 / 22.82 tok/s`** (**`+8.5%` to `+12.9%`** vs V9 `20.86 / 19.99 / 20.57`).
    - **Prefill (`DRAFT=3`):** **`+49%` to `+113%`** vs V9 (`p2` `78.44`, `p3` `78.05`, `p4` `82.83`, `p5_2k` `93.87`, `p6_8k` `91.23`, `p7_14.7k` **`80.94 tok/s`**).
    - **14.7K decode (`p7`):** **`11.18 tok/s`** (**`+20.9%`** vs V9 `9.25`), `3/3` needles HIT, `0/0` graph reallocs, `1,401.9 MiB` min headroom, `0` evictions/page-outs/recoveries.
    - **Short-prompt `DRAFT=3` regression (honest finding):** V10 `DRAFT=3` (`p2` `24.29`, `p3` `20.78`, `p4` `19.62`) trailed V9 (`29.48 / 24.65 / 24.26`) due to lower draft acceptance on the updated draft path — V9 remains the fastest verified short-prompt drafted baseline, while V10 leads on undrafted decode, all prefill lengths, and `14.7K` decode.
  - **UsualKettle coexistence & `coop-boost`:** Pure-MIT `KettleGpuGateShm` (`/kettle_gpu_gate_v1`, live `producer_epochs=25186`) + `KettleCoopShm` ABI v2 (`557/557` hit rate, `2.01 us` verify p50, `0` torn reads). **`--kettle-coop-enforce` stays OFF by default:** live OFF vs ON showed `-3.6%` to `-15.7%` decode (`masks=208, pruned=351, bypass=0`) plus a `QUARTZ-914` → `QU-914` mutation from over-aggressive prose pruning.
- **VRAM & zero-spillover proof:**
  - `49/49` compute layers + `16K` `q4_0/q4_0` KV + `222 MiB` Q4_0 draft head resident in VRAM; only `token_embd.weight` (`467.05 MiB`) is pinned to CPU (`-ot token_embd.weight=CPU`).
  - Peak server delta **`5,217.5 MiB`** (`<= 5,450 MiB` hard ceiling), **`0/0` graph reallocs**, **`0`** evictions, **`0`** texture/IOSurface/surface-buffer page-outs, **`0`** GPU recoveries.
  - GART staging ring flat (`+0.3 MiB` from `68` tokens to **`14,742` tokens**); **`562–673 MiB`** reclaimable headroom at normal `~2.3 GiB` desktop baseline.
- **Dual-display smoothness gate (`0.21 ms/s` 5K / `0.14 ms/s` 1080p):**
  - Internal 5K (`5120×2880 @ 60 Hz`): **`0.2092 ms/s` hitch**, **`99.96%` on-time** (7,168 frames, max gap `33.35 ms`)
  - External 1080p (`1920×1080 @ 60 Hz`): **`0.1395 ms/s` hitch**, **`99.97%` on-time** (7,171 frames, max gap `33.34 ms`)
  - WindowServer RTT p99: **`8.19 ms`**, max GPU command buffer: **`0.060 ms`**, new DiagnosticReports: **`0`**
  - *(Note: all 15 display/spillover/delta/eviction/pageout/recovery checks PASS on the final `V9 + split_few=2` build; `min_reclaimable_headroom_mib` logged a `208.0 MiB` WARN during that run solely because idle desktop VRAM was elevated at `2,750 MiB` instead of `~2,355 MiB`, where the `V9` `split_few=4` build passed 16/16 with `562.4 MiB` headroom.)*

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for full tables (Stage 1 → Stage 2 → RDNA1 V9 before/after, `DRAFT=0..6` sweep, op microbenchmarks, oracle results, and comparison against an external GPLv3 native-Metal ToshLLM runner).

---

## Does It Run on Vulkan?

**Yes.** The winning default runtime (`Route A`) runs **Vulkan 1.3.357 over MoltenVK 1.4.2**, which translates our patched `llama.cpp` Vulkan compute SPIR-V shaders into Metal on macOS. Because the 5500 XT is **RDNA1 (`gfx1012`)** — lacking hardware `v_dot4_i32_i8` (DP4A) and executing 32-bit `v_mul_lo_u32` at quarter rate — our `patches/imac-rdna1-moltenvk.patch` replaces the hot trellis hash and dot paths with full-rate `uint16_t` (`v_mul_lo_u16`) + `unpackSnorm4x8(y)` + FP32 `dot()` (`v_fma_f32`), adds a hybrid `uvec2`/`f16vec4` LDS codebook (`V9`), `opt-8` `inkling2_nf` (`1.52 TFLOPS`), `split_few = min(split, 2)`, and `opt-9` growing submissions (`25 → 400`).

For full details on what is optimized for the 5500 XT, measured dead-ends to avoid, and what remains, read [docs/RDNA1-5500XT-ARCHITECTURE.md](docs/RDNA1-5500XT-ARCHITECTURE.md).

---

## Quick Start (Intel macOS + AMD dGPU)

### Prerequisites
- macOS on Intel x86_64 with AMD Radeon Pro 5500 XT 8 GB (or other Navi 14 / RDNA1 dGPU)
- [LunarG Vulkan SDK](https://vulkan.lunarg.com/) with **MoltenVK >= 1.4.2** (`source ~/VulkanSDK/<ver>/setup-env.sh`)
- `cmake`, `ninja` (`brew install cmake ninja`), and Xcode Command Line Tools
- Python 3 + `fermion-research` wheel (for `convert_neutrino2_to_gguf.py`)

### 1. Build Patched `llama.cpp` (Vulkan / MoltenVK)
```sh
./scripts/build-imac-vulkan.sh
```
This clones `ggml-org/llama.cpp` at `v1.1.1` (`1579b0254`), applies [`patches/imac-rdna1-moltenvk.patch`](patches/imac-rdna1-moltenvk.patch), and builds `llama-server`, `llama-cli`, `llama-completion`, `llama-bench`, and `test-backend-ops` into `build/llama.cpp-vulkan/bin`.

*(Upstream Linux/Nix patch series and converter remain intact in `patches/`, `flake.nix`, `justfile`, and `FORMAT.md`.)*

### 2. Download & Convert Official Weights
```sh
# Download neutrino-2-server.weights (4.8 GB) and neutrino-2-draft-server.weights (0.1 GB)
just download   # or curl from HuggingFace FermionResearch/Neutrino-2 & Neutrino-2-Draft

# Convert packed main model (4.9 GB) and Q4_0 draft head (222 MiB)
python3 convert_neutrino2_to_gguf.py ~/.fermion/models/neutrino-2-server.weights \
  --mode packed --out ~/.fermion/models/neutrino-2-packed.gguf
python3 convert_neutrino2_to_gguf.py ~/.fermion/models/neutrino-2-server.weights \
  --draft ~/.fermion/models/neutrino-2-draft-server.weights \
  --out ~/.fermion/models/neutrino-2-draft.gguf
```
Verified SHA-256 hashes of the source weights are documented in `justfile`. Override the model directory with `FERMION_MODEL_DIR`.

### 3. Pre-Flight VRAM Check & Launch
```sh
./run-neutrino2-imac.sh check-vram
./run-neutrino2-imac.sh serve --watchdog
```
Recommended chat sampling flags (matching Fermion's defaults; append after `--`):
```sh
./run-neutrino2-imac.sh serve --watchdog -- --temp 0.6 --top-p 0.95 --reasoning-budget 4096
```

Default settings enforced by `run-neutrino2-imac.sh`:
- `-c 16384 -b 512 -ub 256 -ctk q4_0 -ctv q4_0 -ot token_embd.weight=CPU -ngl 99 -fa on`
- `-md neutrino-2-draft.gguf -ngld 99 --spec-type ngram-mod,draft-dspark --spec-draft-n-max 3 --spec-draft-n-ubatch 64 --spec-draft-p-min 0 -ctkd q4_0 -ctvd q4_0`
- `GGML_VK_MAX_NODES_PER_SUBMIT=400` (`opt-9` growing chunks `25 → 400`, verified `0.21 ms/s` 5K hitch / `8.19 ms` WS RTT p99)

### 4. Verification Tools
```sh
# Op unit tests (expect MUL_MAT_ID_TB 32/32, INKLING2.* 463/463, FLASH_ATTN_EXT 773/773)
./build/llama.cpp-vulkan/bin/test-backend-ops test -b Vulkan0 -o MUL_MAT_ID_TB
./build/llama.cpp-vulkan/bin/test-backend-ops test -b Vulkan0 -o "INKLING2.*"
./build/llama.cpp-vulkan/bin/test-backend-ops test -b Vulkan0 -o FLASH_ATTN_EXT -p "q4_0.*q4_0|q8_0.*q4_0|q8_0.*q8_0"

# Live IOKit Navi 14 VRAM/GART/page-out watchdog
python3 tools/vram_watchdog.py --once

# Dual-display CAMetalLayer + WindowServer RTT smoothness probe
python3 tools/display_smoothness_probe.py --once

# Generate deterministic oracle & needle prompts (2K, 8K+, ~14.7K)
python3 tools/make_oracle_prompts.py
```

---

## Repository Contents

| Path | Description |
| --- | --- |
| `patches/imac-rdna1-moltenvk.patch` | Complete MIT patch against `llama.cpp v1.1.1` (`1579b0254`): upstream `neutrino2` Stage 2 + `opt-10` Path A + RDNA1 `V9` hybrid trellis + `opt-8` `inkling2_nf` (`1.52 TFLOPS`) + `opt-9` growing submits + `split_few=2` + MoltenVK 1.4.2 + IOKit VRAM helper + `TOP_K` alignment guard |
| `patches/*.patch` | Original upstream `danslo/neutrino2-vulkan` patch series (Linux/RDNA3.5 reference) |
| `scripts/build-imac-vulkan.sh` | Reproducible macOS Vulkan/MoltenVK build script |
| `run-neutrino2-imac.sh` | Pre-flight-guarded launcher with IOKit VRAM check, drafter ON by default, and `--watchdog` |
| `tools/vram_watchdog.py` | Pure-stdlib `ioreg` plistlib Navi 14 VRAM/GART/eviction/page-out watchdog (G0–G9 gates) |
| `tools/display_smoothness_probe.py` | Dual-display smoothness probe (Apple Tech Talk 10855 `5/10 ms/s` hitch bands + WS RTT) |
| `tools/display_metal_probe.swift` | Native `CAMetalLayer` + `CVDisplayLink` frame-timing helper |
| `tools/probe_vk_5500xt.cpp` | Vulkan capability probe (`subgroupSize`, `integerDotProduct`, shared memory, alignment) |
| `tools/make_oracle_prompts.py` | Deterministic short/math/code/multi-turn/2K/8K+/14.7K needle prompt generator |
| `convert_neutrino2_to_gguf.py` & `FORMAT.md` | Upstream weight converter and `FERMV510` format spec |
| `docs/BENCHMARKS.md` | Full verified iMac benchmark, before/after speedup, needle, GART, and smoothness receipts |
| `docs/RDNA1-5500XT-ARCHITECTURE.md` | Vulkan/MoltenVK breakdown, RDNA1 optimizations implemented, dead-ends, and next steps |

---

## Credits & Licensing

- **Code in this repository:** [MIT License](LICENSE), preserving upstream copyrights of Daniel Oliveira (`danslo/neutrino2-vulkan`) and the `ggml` / `llama.cpp` authors, plus iMac RDNA1/MoltenVK additions by Nicholas Cannitelli.
- **Note on Route B (Native Metal / ToshLLM):** For benchmark completeness, `docs/BENCHMARKS.md` also records comparison numbers against a separate local build based on [`engeldlgado/toshllm`](https://github.com/engeldlgado/toshllm) (licensed under **GPL-3.0-or-later**). **No ToshLLM source code or patches are included in this MIT repository.**
- **Model weights:** Not included. Neutrino-2 and Neutrino-2-Draft weights (and converted GGUF files) are governed by the **Fermion Community License 1.1** — review it before commercial use or redistribution of converted weights.
