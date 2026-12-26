# neutrino-2-imac

Run [Fermion Neutrino-2](https://www.fermionresearch.com/research/neutrino-2/) (`inkling2_loop`) **fully on an Intel iMac's AMD Radeon Pro 5500 XT 8 GB (RDNA1 / `gfx1012`)** — with **zero VRAM→RAM weight/KV spillover**, the **DFlash speculative drafter enabled by default (`DRAFT=3`)**, and **smooth 60 Hz output on both the internal 5K (`5120×2880`) and an external 1080p (`1920×1080`) display**.

This repository is a fork of [`danslo/neutrino2-vulkan`](https://github.com/danslo/neutrino2-vulkan) (MIT License) with macOS / MoltenVK 1.4.2 / RDNA1 patches, IOKit VRAM telemetry, dual-display smoothness probing, and a pre-flight-guarded launcher.

> Unofficial port, not affiliated with Fermion Research. No model weights are included in this repository.

---

## Highlights (2020 27" iMac · Radeon Pro 5500 XT 8 GB · Dual 5K + 1080p)

- **Speed (`16K` context, `q4_0/q4_0`, `DRAFT=3`, `ub=256`, `ub_d=64`):**
  - Math / reasoning: **`23.35 tok/s`** (`80%` draft acceptance, `+27.5%` over undrafted `18.32 tok/s`)
  - Code / multi-turn: **`19.21–19.37 tok/s`** (`61–62%` draft acceptance)
  - Sustained `512`-token decode: **`17.93 tok/s`**
  - `2.2K` / `8.6K` / `14.7K` prefill: **`47.14` / `44.72` / `42.39 tok/s`** (`3/3` needle-in-a-haystack hits)
- **VRAM & zero-spillover proof:**
  - `49/49` compute layers + `16K` `q4_0/q4_0` KV + `222 MiB` Q4_0 draft head resident in VRAM; only `token_embd.weight` (`467.05 MiB`) is pinned to CPU (`-ot token_embd.weight=CPU`).
  - Peak delta **`5,272.6 MiB`** (`<= 5,450 MiB` hard ceiling), **`603.2–673.1 MiB`** reclaimable headroom, **`0/0` graph reallocs**.
  - **`0`** VRAM evictions, **`0`** texture/IOSurface/surface-buffer page-outs, **`0`** GPU recoveries.
  - GART staging ring completely flat (`+0.3 MiB` from `68` tokens to **`14,742` tokens**).
- **Dual-display smoothness gate (`PASS 16/16`):**
  - Internal 5K (`5120×2880 @ 60 Hz`): **`0.3007 ms/s` hitch**, **`99.94%` on-time** (6,645 frames)
  - External 1080p (`1920×1080 @ 60 Hz`): **`0.0751 ms/s` hitch**, **`99.99%` on-time** (6,649 frames)
  - WindowServer RTT p99: **`9.172 ms`**, max GPU command buffer: **`0.8364 ms`**, new DiagnosticReports: **`0`**

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for full tables (including Stage 1 vs Stage 2, `DRAFT=0..6` sweep, oracle results, and a comparison against an external GPLv3 native-Metal ToshLLM runner).

---

## Does It Run on Vulkan?

**Yes.** The winning default runtime (`Route A`) runs **Vulkan 1.3.357 over MoltenVK 1.4.2**, which translates our patched `llama.cpp` Vulkan compute SPIR-V shaders into Metal on macOS. Because the 5500 XT is **RDNA1 (`gfx1012`)** — lacking hardware `v_dot4_i32_i8` (DP4A) and hitting a MoltenVK subgroup-arithmetic issue — we added targeted RDNA1/MoltenVK patches in `patches/imac-rdna1-moltenvk.patch`.

For full details on what is already optimized for the 5500 XT and what additional RDNA1-specific optimizations remain, read [docs/RDNA1-5500XT-ARCHITECTURE.md](docs/RDNA1-5500XT-ARCHITECTURE.md).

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
- `GGML_VK_MAX_NODES_PER_SUBMIT=100` (prevents long GPU submissions from stalling WindowServer at 60 Hz)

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
| `patches/imac-rdna1-moltenvk.patch` | Complete MIT patch against `llama.cpp v1.1.1` (`1579b0254`): upstream `neutrino2` Stage 2 + `opt-10` Path A + RDNA1/MoltenVK 1.4.2 + IOKit VRAM helper + `TOP_K` alignment guard |
| `patches/*.patch` | Original upstream `danslo/neutrino2-vulkan` patch series (Linux/RDNA3.5 reference) |
| `scripts/build-imac-vulkan.sh` | Reproducible macOS Vulkan/MoltenVK build script |
| `run-neutrino2-imac.sh` | Pre-flight-guarded launcher with IOKit VRAM check, drafter ON by default, and `--watchdog` |
| `tools/vram_watchdog.py` | Pure-stdlib `ioreg` plistlib Navi 14 VRAM/GART/eviction/page-out watchdog (G0–G9 gates) |
| `tools/display_smoothness_probe.py` | Dual-display smoothness probe (Apple Tech Talk 10855 `5/10 ms/s` hitch bands + WS RTT) |
| `tools/display_metal_probe.swift` | Native `CAMetalLayer` + `CVDisplayLink` frame-timing helper |
| `tools/probe_vk_5500xt.cpp` | Vulkan capability probe (`subgroupSize`, `integerDotProduct`, shared memory, alignment) |
| `tools/make_oracle_prompts.py` | Deterministic short/math/code/multi-turn/2K/8K+/14.7K needle prompt generator |
| `convert_neutrino2_to_gguf.py` & `FORMAT.md` | Upstream weight converter and `FERMV510` format spec |
| `docs/BENCHMARKS.md` | Full verified iMac benchmark, needle, GART, and smoothness receipts |
| `docs/RDNA1-5500XT-ARCHITECTURE.md` | Vulkan/MoltenVK breakdown, RDNA1 optimizations implemented, and next-step tuning guide |

---

## Credits & Licensing

- **Code in this repository:** [MIT License](LICENSE), preserving upstream copyrights of Daniel Oliveira (`danslo/neutrino2-vulkan`) and the `ggml` / `llama.cpp` authors, plus iMac RDNA1/MoltenVK additions by Nicholas Cannitelli.
- **Note on Route B (Native Metal / ToshLLM):** For benchmark completeness, `docs/BENCHMARKS.md` also records comparison numbers against a separate local build based on [`engeldlgado/toshllm`](https://github.com/engeldlgado/toshllm) (licensed under **GPL-3.0-or-later**). **No ToshLLM source code or patches are included in this MIT repository.**
- **Model weights:** Not included. Neutrino-2 and Neutrino-2-Draft weights (and converted GGUF files) are governed by the **Fermion Community License 1.1** — review it before commercial use or redistribution of converted weights.
