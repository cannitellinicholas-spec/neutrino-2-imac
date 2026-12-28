# iMac Radeon Pro 5500 XT 8 GB — Verified Benchmarks & Gate Receipts

**Test system:** 2020 27" Intel iMac · **AMD Radeon Pro 5500 XT 8 GB** (Navi 14 / RDNA1 / `gfx1012`, PCI `0x1002:0x7340`, 22 CUs, `8,176 MiB` VRAM) · 96 GB system RAM · **Dual displays active:** internal Retina 5K (`5120×2880 @ 60 Hz`) + external `2460G5` (`1920×1080 @ 60 Hz`).

**Model artifacts (not included in repo):**
- `neutrino-2-packed.gguf`: `4,976.9 MiB` total — `token_embd.weight` `467.05 MiB` (CPU-pinned via `-ot token_embd.weight=CPU`), GPU-resident weights **`4,509.85 MiB` (`4.40 GiB`)**.
- `neutrino-2-draft.gguf`: `222.02 MiB` Q4_0 DFlash draft head (`32,826` tokens).

---

## 0. RDNA1 V10.1 Winner — `tb_few` `NV=4, SPLIT_FEW=1, BLOCK=2` (Latest, Verified on `Vulkan0`)

In V10, `MUL_MAT_ID_TB` (`tb_few`, `NV=8, SPLIT=2, BLOCK=1`) consumed **`94.65 ms` of the `132.20 ms` target verify step (`71.6%`)**: `n=4, k=2304` took **`1,392.66 us`** (`6.95×` slower than `n=1` `200.39 us`) and `n=4, k=1152` took **`927.29 us`** (`8.51×` slower than `n=1` `108.91 us`), hitting an RDNA1 VGPR/LDS spill cliff inside the `NV=8` inner loop plus an extra `partial[]` reduction barrier. Zero CPU splits occurred (`GGML_SCHED_DEBUG=1`), and the draft head was only `0.66 ms`.

**V10.1 locks in:**
- `GGML_VK_TB_GROUP_FEW = 4` (`ggml-vulkan-common.h`)
- `split_few = 1u`, `BLOCK = 2` for `pipeline_mul_mat_id_tb_few[i]` (`ggml-vulkan.cpp`)
- `grouped = n_tokens > 1` (`ggml-vulkan.cpp`)
- `GGML_OP_MUL_MAT_ID_TB` returns `0` in `ggml_vk_get_node_flops()` so pure `opt-9` (`25 → 400`) controls decode chunking cleanly
- `for (int bs : {1, 4, 32, 512})` in `tests/test-backend-ops.cpp`

### Controlled 6-Point `tb_few` Ablation (`n=4` Micro + Live `p2_math` / `p3_code`, `max_tokens=384`)

| Candidate | `tb_few` Config | `SPEC_TYPE` | `n=4, k=2304` | `n=4, k=1152` | `p2_math` (`acc%`) | `p3_code` (`acc%`) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| V10 orig | `NV=8, SPLIT=2, BLK=1` | `ngram-mod,draft-dspark` | `1,392.66 us` (`243.95 G`) | `927.29 us` (`183.19 G`) | `24.15` (`79.88%`) | `21.52` (`66.41%`) |
| V10 draft-only | `NV=8, SPLIT=2, BLK=1` | `draft-dspark` | `1,392.66 us` (`243.95 G`) | `927.29 us` (`183.19 G`) | `24.61` (`79.88%`) | `21.77` (`66.41%`) |
| C1 | `NV=4, SPLIT=1, BLK=1` | `draft-dspark` | `899.76 us` (`377.59 G`) | `500.05 us` (`339.71 G`) | `32.00` (`80.90%`) | `26.62` (`61.14%`) |
| C2 | `NV=4, SPLIT=2, BLK=1` | `draft-dspark` | `929.43 us` (`365.54 G`) | `624.23 us` (`272.13 G`) | `31.15` (`79.88%`) | `27.63` (`66.41%`) |
| C3 | Ungrouped `NV=1` (`n<=4`) | `draft-dspark` | **`732.31 us`** (`463.93 G`) | **`378.07 us`** (`449.31 G`) | `31.79` (`81.45%`) | `26.73` (`63.13%`) |
| C4 | C3 + pure `opt-9` | `draft-dspark` | `732.31 us` (`463.93 G`) | `378.07 us` (`449.31 G`) | `31.80` (`81.45%`) | `26.64` (`63.13%`) |
| **V10.1 Winner** | **`NV=4, SPLIT=1, BLK=2` + pure `opt-9`** | **`draft-dspark`** | `853.85 us` (`397.89 G`) | `452.80 us` (`375.15 G`) | **`35.33`** (`80.90%`) | **`29.16`** (`61.14%`) |
| C6 | `NV=4, SPLIT=1, BLK=4` + pure `opt-9` | `draft-dspark` | `1,019.87 us` (`333.12 G`) | `531.67 us` (`319.50 G`) | `34.26` (`80.90%`) | `28.01` (`61.14%`) |

Real-text draft tokens share experts more often than random `test-backend-ops` IDs, which is why `NV=4, SPLIT=1, BLOCK=2` beat ungrouped `NV=1` live (`35.33` vs `31.80 tok/s` math, `29.16` vs `26.73 tok/s` code) even though `NV=1` was faster on random synthetic IDs; `BLOCK=4` dipped back from VGPR pressure, forming a clean convex curve.

### V10.1 Full Verification Suite (`docs/receipts/v10-1-2026-12-27/`)

- **Op Tests (`v10_1_tests.log`):** **`1,349/1,349` PASS (`0 warn, 0 fail, 0 invalid, 0 not_supported`)** — `MUL_MAT_ID_TB` `32/32`, `INKLING2_nf` `85/85`, `INKLING2_nf_eora` `4/4`, `TOPK_MOE` `694/694`, `TOP_K` `534/534`.
- **Microbenchmarks (`v10_1_perf.log`, `Vulkan0`):**

| Kernel & Shape | V10.1 Time | Throughput | Note |
| --- | ---: | ---: | --- |
| `MUL_MAT_ID_TB` `n=1, k=2304` | `201.13 us` | `422.29 GFLOPS` | decode |
| `MUL_MAT_ID_TB` `n=1, k=1152` | `108.82 us` | `390.25 GFLOPS` | decode |
| `MUL_MAT_ID_TB` `n=4, k=2304` | **`854.64 us`** | **`397.52 GFLOPS`** | **`1.63×` vs V10 `1,392.66 us`** |
| `MUL_MAT_ID_TB` `n=4, k=1152` | **`450.99 us`** | **`376.65 GFLOPS`** | **`2.06×` vs V10 `927.29 us`** |
| `MUL_MAT_ID_TB` `n=32, k=2304` | `8,974.18 us` | `302.86 GFLOPS` | draft/verify |
| `MUL_MAT_ID_TB` `n=32, k=1152` | `4,586.94 us` | `296.27 GFLOPS` | draft/verify |
| `MUL_MAT_ID_TB` `n=512, k=2304` | **`42,252.88 us`** | **`1.03 TFLOPS`** | prefill |
| `MUL_MAT_ID_TB` `n=512, k=1152` | **`21,521.90 us`** | **`1.01 TFLOPS`** | prefill |
| `INKLING2_nf` `m=3072, n=1, k=2304, b=4` | `24.40 us` | `580.24 GFLOPS` | decode |
| `INKLING2_nf` `m=1024, n=1, k=2304, b=5` | `14.56 us` | `324.04 GFLOPS` | decode |
| `INKLING2_nf` `m=2304, n=1, k=3072, b=4` | `26.41 us` | `536.02 GFLOPS` | decode |
| `INKLING2_nf` `m=3072, n=4, k=2304, b=4` | **`44.91 us`** | **`1.26 TFLOPS`** | verify |
| `INKLING2_nf` `m=1024, n=4, k=2304, b=5` | `31.89 us` | `591.87 GFLOPS` | verify |
| `INKLING2_nf` `m=2304, n=4, k=3072, b=4` | `57.20 us` | `989.92 GFLOPS` | verify |
| `INKLING2_nf` `m=3072, n=32, k=2304, b=4` | `500.35 us` | `905.34 GFLOPS` | draft/verify |
| `INKLING2_nf` `m=1024, n=32, k=2304, b=5` | `413.39 us` | `365.26 GFLOPS` | draft/verify |
| `INKLING2_nf` `m=2304, n=32, k=3072, b=4` | `682.19 us` | `664.01 GFLOPS` | draft/verify |
| `INKLING2_nf` `m=3072, n=512, k=2304, b=4` | **`4,487.04 us`** | **`1.62 TFLOPS`** | prefill |
| `INKLING2_nf` `m=1024, n=512, k=2304, b=5` | `1,607.85 us` | `1.50 TFLOPS` | prefill |
| `INKLING2_nf` `m=2304, n=512, k=3072, b=4` | `4,730.34 us` | `1.53 TFLOPS` | prefill |

### End-to-End Comparison: V9 → V10 → **V10.1** (`16K, q4_0/q4_0, ub=256, ub_d=64, -ctkd q4_0 -ctvd q4_0, GGML_VK_MAX_NODES_PER_SUBMIT=400`)

V10.1 used an 8-token warmup request and `--spec-type draft-dspark` (`v10_1_d3_out.jsonl`, `v10_1_d0_out.jsonl`).

**Drafted (`DRAFT=3`):**

| Prompt (`prompt_n`) | V9 `pp` / `tg` (`acc%`) | V10 `pp` / `tg` (`acc%`) | **V10.1 `pp` / `tg` (`acc%`)** | V10.1 `tg` vs V9 / V10 | Parity / Needle |
| --- | ---: | ---: | ---: | ---: | --- |
| `p1_factual` (`68`) | `29.03` / `23.39` (`63.7%`) | `10.98`\* / `13.72`\* (`51.0%`) | `66.47` / **`28.61`** (`62.9%`) | **`+22.3%`** / warm | OK (`0/0` reallocs) |
| `p2_math` (`88`) | `37.10` / `29.48` (`84.3%`) | `78.44` / `24.29` (`80.1%`) | `76.55` / **`34.68`** (`80.12%`) | **`+17.6%` / `+42.8%`** | Exact (`a=6,b=4,c=10,V=240`) |
| `p3_code` (`92`) | `36.64` / `24.65` (`64.4%`) | `78.05` / `20.78` (`62.3%`) | `76.99` / **`29.95`** (`65.5%`) | **`+21.5%` / `+44.1%`** | Clean `rotl32` C++ |
| `p4_multiturn` (`105`) | `41.54` / `24.26` (`64.9%`) | `82.83` / `19.62` (`62.4%`) | `82.08` / **`29.05`** (`62.35%`) | **`+19.7%` / `+48.1%`** | Exact (`QUARTZ-914`, `$940`) |
| `p5_needle_2k_swa` (`2,219`) | `62.91` / `19.80` (`60.9%`) | `93.87` / `17.51` (`55.2%`) | **`96.22` / `24.58`** (`55.56%`) | **`+24.1%` / `+40.4%`** | **HIT** (`AMBER-FALCON-7319`) |
| `p6_needle_8k_global` (`8,626`) | `56.50` / `11.16` (`40.2%`) | `91.23` / `10.87` (`31.5%`) | **`90.02` / `28.48`** (`76.54%`)† | **`+155.2%` / `+162.0%`**† | **HIT** (`COBALT-RIDGE-4826`) |
| `p7_needle_16k_global` (`14,742`) | `50.93` / `9.25` (`34.5%`) | `80.94` / `11.18` (`33.8%`) | **`80.45` / `15.16`** (`40.74%`) | **`+63.9%` / `+35.6%`** | **HIT** (`VERDIGRIS-PIER-9054`) |

*†`p6_needle_8k_global` achieved `76.54%` draft acceptance on V10.1 (vs `40.2%` V9 / `31.5%` V10), which substantially boosted `p6` decode speed alongside the `tb_few` kernel fix.*

**Undrafted (`DRAFT=0`):**

| Prompt | V9 `tg` | V10 `tg` | **V10.1 `pp` / `tg`** | V10.1 vs V9 |
| --- | ---: | ---: | ---: | ---: |
| `p1_factual` (`68` → `512`) | `20.86` | `22.64` | `65.60` / **`21.98`** | **`+5.4%`** |
| `p2_math` (`88` → `370`) | `19.99` | `22.56` | `68.90` / **`21.77`** | **`+8.9%`** |
| `p3_code` (`92` → `512`) | `20.57` | `22.82` | `69.52` / **`22.20`** | **`+7.9%`** |

**V10.1 VRAM Watchdog & Stability (`v10_1_d3_vram.json`, 695 samples, `--hz 2 --logged-host-mib 210 --duration 0`):**
- **`gate: "PASS"`, `reasons: []`, `warnings: []` — `G0..G8` ALL `PASS` (`G9: SKIP`)**
- `baseline_inuse_mib`: `1,905.0 MiB` | `peak_inuse_mib`: `7,188.37 MiB` | **`delta_peak_inuse_mib`: `5,283.37 MiB`** (`<= 5,450 MiB`)
- **`min_reclaimable_headroom_mib`: `984.75 MiB`** (`>= 256 MiB`) | `min_vram_free_mib`: `60.48 MiB`
- `baseline_gart_mib`: `85.57 MiB` | `peak_gart_mib`: `275.36 MiB` | **`unexplained_gart_mib`: `0.0 MiB`** | **`unexplained_sysmem_mib`: `0.0 MiB`**
- `eviction_wait_delta`: **`0`** | `texture/ioSurface/surfaceBufferPageOut`: **`0 / 0 / 0`** | `recovery_count_delta`: **`0`**
- `unload_leak_mib`: `103.37 MiB` | `max_temp_c`: `104°C` | `max_power_w`: `89 W` | `max_gpu_util_pct`: `99%`
- `graph reallocs`: **`0 / 0`** across all prompts (`v10_1_d3_srv.log`).
- Zero new `.gpuRestart` reports (count remained **`11`**).

---

### Q4/Q4 vs Q8/Q4 KV Cache Quality, Speed & VRAM A/B (`docs/receipts/kv-q4-vs-q8q4-2026-12-27/`)

Full sequential A/B on clean Homebrew MoltenVK 1.4.2 (`16K`, `DRAFT=3`, `draft-dspark`, `ub=256`, `ub_d=64`, `-ctkd q4_0 -ctvd q4_0`, `GGML_VK_MAX_NODES_PER_SUBMIT=400`, `vram_watchdog.py --hz 2 --logged-host-mib 210`).

**Perplexity (`llama-perplexity`, 316 KB technical spec corpus, disjoint from coding & recall prompts):**

| Context (`--chunks`) | `f16/f16` (4K Anchor) | `q4_0/q4_0` | **`q8_0/q4_0`** | Delta (`q8/q4` vs `q4/q4`) |
| --- | ---: | ---: | ---: | ---: |
| `4K` (`--chunks 3`, 12,288 tok) | `2.6811 ± 0.07085` (`46.10 s/pass`) | `2.7012 ± 0.07162` (`46.49 s/pass`) | **`2.6798 ± 0.07078`** (`46.40 s/pass`) | **`-0.0214` (`-0.79%`)**, matches FP16 |
| `16K` (`--chunks 2`, 32,768 tok) | N/A (>VRAM) | **`2.4283 ± 0.03643`** (`206.83 s/pass`) | `2.4309 ± 0.03655` (`204.15 s/pass`) | `+0.0026` (`+0.11%`, within `±0.036` SE) |

**Live `llama-server` Quality, Throughput & Actual Peak VRAM (`G0..G8` Watchdog):**

| Metric | **`q4_0/q4_0` (Default — Retained)** | `q8_0/q4_0` | Delta |
| --- | ---: | ---: | --- |
| Oracle `p1..p4` geomean `tg` (`tok/s`) | `30.45` (`p2` `34.84`, `p3` `29.93`, `p4` `28.85`, `p1` `28.59`) | **`31.13`** (`p2` `36.44`, `p3` `28.66`, `p4` `30.16`, `p1` `29.81`) | `+2.2%` |
| `p5` 2.2K `pp` / `tg` | **`96.90` / `24.42`** (HIT) | `97.09` / `22.73` (HIT) | `tg -6.9%` |
| `p6` 8.6K `pp` / `tg` | **`90.78` / `28.15`** (HIT) | `90.28` / `22.70` (HIT) | `tg -19.4%` (`acc` `67.7%` vs `76.5%`) |
| `p7` 14.7K `pp` / `tg` | **`86.33` / `18.03`** (HIT) | `83.94` / `17.91` (HIT) | `tg -0.7%` |
| Coding accuracy (10 Python unit tests, `max_tokens=2048`) | `5/10` (`29.67 tok/s` mean) | **`6/10`** (`27.56 tok/s` mean) | `+1` task / **`-7.1%` speed** |
| Hard long-context recall (6 prompts: 6K/10K/14K multi-needle, 10K/14K multi-hop, 12K code bug) | **`25/25` items (`6/6` exact)** | **`25/25` items (`6/6` exact)** | **tie (100%)** |
| Graph reallocs | **`0 / 0`** | **`0 / 0`** | tie |
| **`delta_peak_inuse_mib`** (ceiling `5,450 MiB`) | **`5,285.36 MiB` (PASS)** | **`5,817.77 MiB` (FAIL `+367.8`)** | **`+532.4 MiB`** |
| `min_reclaimable_headroom_mib` | **`1,040.96 MiB`** | `539.11 MiB` | `-501.9 MiB` |
| `unexplained_gart_mib` / `sysmem_mib` (limit `128 MiB`) | **`32.46 MiB` (PASS)** | **`176.09 MiB` (FAIL)** | **`+143.6 MiB`** |
| `unload_leak_mib` | **`23.13 MiB`** | `208.45 MiB` | `+185.3 MiB` |
| Evictions / page-outs / recoveries | **`0 / 0 / 0`** | **`0 / 0 / 0`** | tie |
| **Watchdog gate (`G0..G8`)** | **`PASS` (`0` warnings)** | **`FAIL` (`G1, G7, G8`)** | — |

**Decision: Retain `q4_0/q4_0` as default.** `q8_0/q4_0` eliminated the tiny `0.75%` `4K` FP16→Q4/Q4 PPL gap and scored `+1` on 10 coding tasks (at `-7.1%` mean coding tok/s), but tied on `16K` PPL (`+0.11%`) and long-context recall (`25/25` vs `25/25`) while **failing** the VRAM ceiling (`G1: 5,817.77 MiB > 5,450 MiB`) and host GART/SysMem limits (`G7/G8: 176.09 MiB > 128 MiB`). Zero new `.gpuRestart` files occurred (count remained `11`).

**Critical environment fix discovered during A/B:** `/usr/local/bin/start-neutrino2-imac` was previously prepending an older July 29 `libMoltenVK.dylib` from `nicholas-local-ai/opt/VulkanSDK/1.4.357.0/macOS/lib` to `DYLD_LIBRARY_PATH`, which triggered `4/32` `MUL_MAT_ID_TB` (`n=1`) NaNs and `42/85` `INKLING2_nf` failures (garbled repeated output). Fixed to use Homebrew's linked MoltenVK 1.4.2 directly (`32/32` TB, `85/85` NF).

---

## 0.1 RDNA1 V10 Kernel & Coexistence Pass (Baseline Before V10.1 Fix)

V10 switches rotated activation buffers (`mul_mat_id_tb_rot`, `mul_mat_id_tb`, `inkling2_nf`, `inkling2_nf_eora`) from int8 (`unpackSnorm4x8` per lane) to **F32 with biased `uint8` codebook + scalar-broadcast `FORCE_UNIFORM=1`**, fuses EoRA rank-32 directly into `inkling2_nf_eora`, adds 8-byte odd-row `TOP_K` `a_offset`/`d_offset` + `intBitsToFloat` fix (`534/534` PASS), and integrates **UsualKettle** dual-mode coexistence (`KettleGpuGateShm` 256 B producer + `KettleCoopShm` ABI v2 client, `1,221,248 B`).

### V10 vs V9 Op Microbenchmarks (`test-backend-ops perf -b Vulkan0`)

**`MUL_MAT_ID_TB` (`n_mats=128, n_used=8, m=2304`, `FORCE_UNIFORM=1`):**

| Shape | V9 Baseline | **V10 Winner (`FORCE_UNIFORM=1`)** | Speedup |
| --- | ---: | ---: | ---: |
| `n=1, k=2304` (decode) | `264.67 us` (`320.91 GFLOPS`) | **`199.71 us` (`425.28 GFLOPS`)** | **`1.33×`** |
| `n=1, k=1152` (decode) | `134.60 us` (`315.52 GFLOPS`) | **`107.49 us` (`395.10 GFLOPS`)** | **`1.25×`** |
| `n=32, k=2304` (draft/verify) | `17,007.78 us` (`159.80 GFLOPS`) | **`9,115.72 us` (`298.16 GFLOPS`)** | **`1.87×`** |
| `n=32, k=1152` (draft/verify) | `8,570.86 us` (`158.56 GFLOPS`) | **`4,594.16 us` (`295.80 GFLOPS`)** | **`1.87×`** |
| `n=512, k=2304` (prefill) | `60,021.00 us` (`724.52 GFLOPS`) | **`42,178.67 us` (`1.03 TFLOPS`)** | **`1.42×`** |
| `n=512, k=1152` (prefill) | `30,272.97 us` (`718.24 GFLOPS`) | **`21,454.10 us` (`1.01 TFLOPS`)** | **`1.41×`** |

**`INKLING2_nf` (`STEP=32, FORCE_UNIFORM=1, no T32, BLOCK=min(nv, 4)`):**

| Shape | V9 Baseline | **V10 Winner** | Delta |
| --- | ---: | ---: | ---: |
| `m=3072, n=1, k=2304, b=4` | `24.50 us` (`577.70 GFLOPS`) | **`23.40 us` (`604.86 GFLOPS`)** | **`1.05×` faster** |
| `m=1024, n=1, k=2304, b=5` | **`12.22 us` (`386.16 GFLOPS`)** | `15.79 us` (`298.86 GFLOPS`) | `0.77×` |
| `m=2304, n=1, k=3072, b=4` | **`24.90 us` (`568.59 GFLOPS`)** | `27.19 us` (`520.68 GFLOPS`) | `0.92×` |
| `m=3072, n=32, k=2304, b=4` | **`409.51 us` (`1.11 TFLOPS`)** | `498.90 us` (`907.97 GFLOPS`) | `0.82×` |
| `m=1024, n=32, k=2304, b=5` | **`314.32 us` (`480.39 GFLOPS`)** | `400.27 us` (`377.23 GFLOPS`) | `0.79×` |
| `m=2304, n=32, k=3072, b=4` | **`523.47 us` (`865.35 GFLOPS`)** | `690.12 us` (`656.39 GFLOPS`) | `0.76×` |
| `m=3072, n=512, k=2304, b=4` | `4,802.48 us` (`1.51 TFLOPS`) | **`4,527.21 us` (`1.60 TFLOPS`)** | **`1.06×` faster** |
| `m=1024, n=512, k=2304, b=5` | `1,758.77 us` (`1.37 TFLOPS`) | **`1,599.92 us` (`1.51 TFLOPS`)** | **`1.10×` faster** |
| `m=2304, n=512, k=3072, b=4` | `4,922.41 us` (`1.47 TFLOPS`) | **`4,660.14 us` (`1.56 TFLOPS`)** | **`1.06×` faster** |

**V10 Ablation Rejected (`INKLING2_nf`):**
- `STEP=64 + FORCE_UNIFORM + T32 + BLOCK=4`: faster `n=1` (`23.59 us` b=4, `13.29 us` b=5), **rejected** because `n=512` regressed to `6,275.18 us` (`1.15 TFLOPS`) from doubled VGPR pressure (`cv[16]`).
- `STEP=32 + FORCE_UNIFORM + T32 + BLOCK=2`: fastest `n=32` (`483.99 us` b=4, `372.18 us` b=5), **rejected** because doubled `T32` LDS table slowed `n=512` to `4,994.83 us` (`1.45 TFLOPS`) and `n=1` to `25.04 us`.

**V10 Op Tests (`test-backend-ops test -b Vulkan0` — `1,349/1,349` = 100% PASS):**
- `MUL_MAT_ID_TB`: **32/32 OK** (`0 warn, 0 fail, 0 invalid`; F32 activations reduced GPU-vs-CPU NMSE to `2.93e-13..4.50e-12`, `cos=1.000000`)
- `INKLING2_nf`: **85/85 OK** (`0 warn, 0 fail, 0 invalid`)
- `INKLING2_nf_eora`: **4/4 OK** (`0 warn, 0 fail, 0 invalid`)
- `TOPK_MOE`: **694/694 OK** (`0 warn, 0 fail, 0 invalid`)
- `TOP_K`: **534/534 OK** (`0 warn, 0 fail, 0 invalid` — includes `k=1, inf=1` fix and 8-byte odd-row `a_offset`/`d_offset`)
- `/kettle_gpu_gate_v1` POSIX shm verified live (`magic=0x4B4554544C474154`, `tsc_hz=3600000000`, `producer_epochs=4163`).

*All raw V10 receipts (JSONL outputs, server logs, `kettle-coopd` log, VRAM watchdog summary/samples, and crash forensics) are committed under [`docs/receipts/v10-2026-12-26/`](receipts/v10-2026-12-26/).*

### Verified End-to-End V10 vs V9 (`llama-server`, Identical Settings, `16K, q4_0/q4_0, ub=256, GGML_VK_MAX_NODES_PER_SUBMIT=400`)

**Undrafted target (`DRAFT=0`) — unambiguous V10 win:**

| Prompt | V9 `tg` (`tok/s`) | **V10 `tg` (`tok/s`)** | V10 `pp` (`tok/s`) | Gain |
| --- | ---: | ---: | ---: | ---: |
| `p1_factual` (`68` → `512`) | `20.86` | **`22.64`** | `66.14` | **`+8.5%`** |
| `p2_math` (`88` → `370`) | `19.99` | **`22.56`** | `69.25` | **`+12.9%`** |
| `p3_code` (`92` → `512`) | `20.57` | **`22.82`** | `72.86` | **`+10.9%`** |

**Drafted (`DRAFT=3, ub_d=64, -ctkd q4_0 -ctvd q4_0, ngram-mod,draft-dspark`) — huge prefill + 16K win; draft-path regression on short prompts:**

| Prompt (`prompt_n`) | V9 `pp` | **V10 `pp`** | `pp` Gain | V9 `tg` (`acc%`) | **V10 `tg` (`acc%`)** | `tg` Delta | Parity / Needle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `p1_factual` (`68`) | `29.03` | `10.98`\* | cold\* | **`23.39`** (`63.7%`) | `13.72` (`51.0%`) | `-41.3%`\* | OK (`0/0` reallocs) |
| `p2_math` (`88`) | `37.10` | **`78.44`** | **`+111.4%`** | **`29.48`** (`84.3%`) | `24.29` (`80.1%`) | `-17.6%` | Exact (`a=6,b=4,c=10,V=240`) |
| `p3_code` (`92`) | `36.64` | **`78.05`** | **`+113.0%`** | **`24.65`** (`64.4%`) | `20.78` (`62.3%`) | `-15.7%` | OK (`0/0` reallocs) |
| `p4_multiturn` (`105`) | `41.54` | **`82.83`** | **`+99.4%`** | **`24.26`** (`64.9%`) | `19.62` (`62.4%`) | `-19.1%` | Exact (`QUARTZ-914`, `$940`) |
| `p5_needle_2k_swa` (`2,219`) | `62.91` | **`93.87`** | **`+49.2%`** | **`19.80`** (`60.9%`) | `17.51` (`55.2%`) | `-11.6%` | **HIT** (`AMBER-FALCON-7319`) |
| `p6_needle_8k_global` (`8,626`) | `56.50` | **`91.23`** | **`+61.5%`** | **`11.16`** (`40.2%`) | `10.87` (`31.5%`) | `-2.6%` | **HIT** (`COBALT-RIDGE-4826`) |
| `p7_needle_16k_global` (`14,742`) | `50.93` | **`80.94`** | **`+58.9%`** | `9.25` (`34.5%`) | **`11.18`** (`33.8%`) | **`+20.9%`** | **HIT** (`VERDIGRIS-PIER-9054`) |

*\*`p1_factual` was the first request after server start (cold Metal/MoltenVK shader/pipeline warmup). V10 target `DRAFT=0` (`22.64 / 22.56 / 22.82 tok/s`) beat V10 `DRAFT=3` on `p1`/`p3`/`p4`, isolating the short-prompt `DRAFT=3` regression strictly to the draft/verify path (lower `draft_acc_pct` on V10 vs V9) rather than the target kernels.*

**V10 VRAM & thermal telemetry (`vram_watchdog.py`, observe-only, 551 samples, `p1..p7`):**
- `baseline_inuse_mib`: `1,448.7 MiB` (standalone, `:8104` stopped) | `peak_inuse_mib`: `6,773.95 MiB` | **`delta_peak_inuse_mib`: `5,325.25 MiB`** (`<= 5,450 MiB` PASS)
- **`min_reclaimable_headroom_mib`: `1,401.93 MiB`** (`>= 256 MiB` PASS)
- `eviction_wait_delta: 0` | `texture/ioSurface/surfaceBufferPageOut`: **`0 / 0 / 0`** | `recovery_count_delta: 0`
- `max_temp_c: 104°C`, `max_power_w: 92 W`, `max_gpu_util_pct: 99%`, `graph reallocs: 0 / 0`
- `/kettle_gpu_gate_v1` POSIX shm advanced live to **`producer_epochs=25186`**.
- **Note on `v10_d3_vram.json`:** `logged_host_mib` defaulted to `0.0` (so `G7`/`G8` logged `WARN` at `71.38 MiB` total GART delta, well under the `210 MiB` ring logged on V9), and the watchdog exited at `--duration 300` while `p7` was still running (so `unload_leak_mib` reflects an active server, not a leak).

### UsualKettle Cooperative Execution: Live OFF vs ON (`--profile coexist`, `V10`)

Both runs used identical settings (`-c 16384 -b 128 -ub 128 -t 1 -tb 2 --poll 0 --ctx-checkpoints 0 --cache-ram 0 --spec-type draft-dspark --spec-draft-n-ubatch 32 --spec-draft-n-max 3 -ctkd f16 -ctvd f16`, `max_tokens=256`). Run 3B added `--kettle-coop-shm /kettle_coop_n2 --kettle-coop-hb-ms 50 --kettle-coop-enforce` with `kettle-coopd --mode auto` attached (`vocab=200058`, `1,221,248 B`, ABI v2, `PAUSE/YIELD-fallback`, `avx2=on`).

| Prompt | Coop OFF `tg` (`acc%`) | Coop ON `tg` (`acc%`) | Delta | Parity Note |
| --- | ---: | ---: | ---: | --- |
| `p1_factual` | **`20.03`** (`61.1%`) | `17.58` (`57.4%`) | `-12.2%` | — |
| `p2_math` | **`23.66`** (`75.2%`) | `21.91` (`71.2%`) | `-7.4%` | — |
| `p3_code` | **`21.74`** (`66.9%`) | `18.32` (`54.7%`) | `-15.7%` | — |
| `p4_multiturn` | **`19.63`** (`60.6%`) | `18.92` (`60.3%`) | `-3.6%` | **FAIL:** `QUARTZ-914` → `QU-914` |
| `p5_needle_2k_swa` | **`17.20`** (`52.2%`, HIT) | `14.71` (`41.8%`, HIT) | `-14.5%` | HIT |
| `p_json_repeat` | **`19.06`** (`56.3%`) | `17.54` (`54.6%`) | `-8.0%` | — |

- **IPC transport verdict: PASS.** `hook_b=826`, `hook_a_probes=557`, **`hits=557 (100%)`**, `stale=0`, `odd_seqlock=0`, `epoch_miss=0`, `torn=0`, `ring_skips=0`, `verify_p50_us=2.01 us`, `verify_p95_us=5.39 us`, `verify_p99_us=7.15 us`.
- **Enforcement speedup verdict: NEGATIVE (`-3.6%` to `-15.7%`, plus `QUARTZ-914` → `QU-914` corruption).** Telemetry explains why: `bypass=0`, `masks=208`, **`pruned=351`** — `--mode auto` over-aggressively masked/pruned valid prose and reasoning tokens. **Keep `--kettle-coop-enforce` OFF by default** until `--mode auto` respects `<think>`/prose boundaries.

### 2026-12-26 GPU Reset / `CATERR` Diagnostic Summary

Investigated prior to V10 sign-off — full evidence in [`docs/receipts/v10-2026-12-26/CRASH-FORENSICS-2026-12-26.md`](receipts/v10-2026-12-26/CRASH-FORENSICS-2026-12-26.md):
- `17:32:12` EST: `GPU Reset` on `Channel 5 ComputeUQ2` triggered by **`test-backend-ops` (`PID 78952`)** running concurrently against a VRAM-saturated card hosting 3 live Vulkan `llama-server` processes (`RSMU Timeout Events Recorded: 1`).
- `17:32:33` EST: 10 cascading resets on `SDMA0` (`Antigravity Helper`), `SDMA0_PAGE` (`WindowServer`), and `VMPT`, followed at `17:33:30` by a T2 BridgeOS `x86 CPU CATERR detected` panic (`Shutdown Cause: 0x5`) and reboot at `17:35`.
- **Zero new `.gpuRestart` files** occurred across all isolated V10 validation runs (Order 2A, 2B, 3A, 3B — count remained `11`).

### Independent Review Clarifications (Addressing Hardening Findings)

- **Watchdog behavior:** `tools/vram_watchdog.py` is **observe-only** (logs ioreg metrics and returns non-zero exit codes on breaches; it does not automatically terminate inference).
- **Launcher passthrough args:** `run-neutrino2-imac.sh` appends user `-- ...` flags after pre-flight VRAM estimation, so manual overrides can bypass validated limits.
- **Display-probe command-buffer metric:** The `0.060 ms` / `0.042 ms` `max GPU command buffer` value in Section 6 measures the **`display_metal_probe` rendering probe's** Metal command buffers, not `llama-server`'s compute buffers.
- **`MUL_MAT_ID_TB` warnings:** V9 reported `6/32` warnings (`26 ok, 6 warn`); **V10 reports `0/32` warnings (`32 ok, 0 warn, 0 fail, 0 invalid`)**.

---

## 1. Stage 2 Baseline → RDNA1 V9 Optimization Pass (`+10–40%` End-to-End)

All runs: `16K` context, `q4_0/q4_0` KV, `DRAFT=3`, `q4_0/q4_0` draft KV, `-ngl 99 -ngld 99 -fa on -ot token_embd.weight=CPU -b 512 -ub 256 --spec-draft-n-ubatch 64`.

| Metric | Stage 2 Baseline (`max_nodes=100`) | RDNA1 V9 (`split_few=4`, `opt-9=400`) | **RDNA1 V9 Winner (`split_few=2`, `opt-9=400`)** | Gain vs Baseline |
| --- | ---: | ---: | ---: | ---: |
| `DRAFT=0` undrafted (`p1 / p2 / p3`) | `18.32–18.39 tok/s` | — | **`20.86 / 19.99 / 20.57 tok/s`** | **`+9% to +14%`** |
| `p1_factual` (`tg` / `acc`) | `16.72 tok/s` | `22.22` (`61.8%`) | **`23.39 tok/s`** (`63.7%`) | **`+39.9%`** |
| `p2_math` (`tg` / `acc`) | `23.35 tok/s` (`80%`) | `27.30` (`82.2%`) | **`29.48 tok/s`** (`84.3%`) | **`+26.3%`** |
| `p3_code` (`tg` / `acc`) | `19.37 tok/s` (`62%`) | `24.31` (`68.1%`) | **`24.65 tok/s`** (`64.4%`) | **`+27.3%`** |
| `p4_multiturn` (`tg` / `acc`) | `19.21 tok/s` (`61%`) | `24.88` (`71.6%`) | **`24.26 tok/s`** (`64.9%`) | **`+26.3%`** |
| `p5_needle_2k_swa` (`2,219` tok, `pp` / `tg`) | `47.14` / `15.05` (HIT) | `62.76` / `17.58` (HIT) | **`62.91` / `19.80`** (HIT) | **`+33.5%` / `+31.6%`** |
| `p6_needle_8k_global` (`8,626` tok, `pp` / `tg`) | `44.72` / `8.59` (HIT) | `56.23` / `11.03` (HIT) | **`56.50` / `11.16`** (HIT) | **`+26.3%` / `+29.9%`** |
| `p7_needle_16k_global` (`14,742` tok, `pp` / `tg`) | `42.39` / `8.37` (HIT) | `51.33` / `9.15` (HIT) | **`50.93` / `9.25`** (HIT) | **`+20.1%` / `+10.5%`** |
| `graph reallocs` | `0 / 0` | `0 / 0` | **`0 / 0`** | — |

**Controlled `split_few` A/B (`p1..p4` geometric mean, identical V9 + `opt-9=400` build):**
- `split_few = 4`: `24.611 tok/s` (`22.22`, `27.30`, `24.31`, `24.88`)
- **`split_few = min(split, 2)`**: **`25.264 tok/s`** (`23.25`, `29.33`, `24.60`, `24.28`) — **`+2.65%` geomean** (kept as final default).

*(Historical context: Stage 1 `ub_d=128` ran at `4.80` factual / `6.20` math / `4.79` code; Stage 2 + `opt-10` unlocked `3.3×–3.7×`, and the RDNA1 V9 pass stacked another `+10–40%` on top. Packed CPU baseline was `0.65 tok/s`.)*

---

## 2. Op Microbenchmarks (`test-backend-ops`, `Vulkan0`)

| Kernel & Shape | Stage 2 Baseline | **RDNA1 V9 Winner** | Speedup |
| --- | ---: | ---: | ---: |
| `MUL_MAT_ID_TB` (`n=1, k=2304`) | `300.67 us` (`282.5 GFLOPS`) | **`261.10 us` (`325.29 GFLOPS`)** | **`+15.2%`** |
| `MUL_MAT_ID_TB` (`n=1, k=1152`) | `158.40 us` (`268.1 GFLOPS`) | **`134.66 us` (`315.36 GFLOPS`)** | **`+17.7%`** |
| `MUL_MAT_ID_TB` (`n=32, k=2304`) | `17,974 us` (`151.3 GFLOPS`) | **`16,789.97 us` (`161.88 GFLOPS`)** | **`+7.1%`** |
| `MUL_MAT_ID_TB` (`n=32, k=1152`) | — | **`8,485.61 us` (`160.15 GFLOPS`)** | — |
| `MUL_MAT_ID_TB` (`n=512, k=2304`) | `72,098 us` (`603.2 GFLOPS`) | **`58,676.56 us` (`741.12 GFLOPS`)** | **`+22.9%`** |
| `MUL_MAT_ID_TB` (`n=512, k=1152`) | `36,561 us` (`594.6 GFLOPS`) | **`29,738.03 us` (`731.16 GFLOPS`)** | **`+23.0%`** |
| `INKLING2_nf` (`3072×2304, 4b, n=1`) | `31.07 us` | **`22.75 us` (`622.15 GFLOPS`)** | **`+36.6%`** |
| `INKLING2_nf` (`1024×2304, 5b, n=1`) | `17.84 us` | **`11.60 us` (`406.86 GFLOPS`)** | **`+53.8%`** |
| `INKLING2_nf` (`2304×3072, 4b, n=1`) | `37.89 us` | **`25.46 us` (`556.05 GFLOPS`)** | **`+48.8%`** |
| `INKLING2_nf` (`3072×2304, 4b, n=512`) | `9,410 us` | **`4,765.32 us` (`1.52 TFLOPS`)** | **`1.97×`** |
| `INKLING2_nf` (`1024×2304, 5b, n=512`) | `3,414 us` | **`1,701.28 us` (`1.42 TFLOPS`)** | **`2.01×`** |
| `INKLING2_nf` (`2304×3072, 4b, n=512`) | — | **`4,838.34 us` (`1.50 TFLOPS`)** | — |

---

## 3. Route A (MIT, in this repo) vs Route B (External GPLv3 ToshLLM Metal Reference)

*No ToshLLM code is included in this MIT repository. Numbers below are recorded purely for architectural comparison on the same iMac and weights.*

| Metric (`16K, q4_0/q4_0, DRAFT=3, ub_d=64`) | **Route A V9 (`Vulkan0`, `ub=256`)** | Route B Opt (`MTL0`, `ub=128`) |
| --- | ---: | ---: |
| `DRAFT=0` undrafted (`p1–p3`) | **`19.99–20.86 tok/s`** | `20.33–20.34 tok/s` |
| `p1_factual` (`tg`) | **`23.39 tok/s`** | `13.06 tok/s` |
| `p2_math` (`tg` / `acc`) | **`29.48 tok/s`** (`84.3%`) | `20.38 tok/s` (`84.7%`) |
| `p3_code` (`tg`) | **`24.65 tok/s`** | `15.58 tok/s` |
| `p4_multiturn` (`tg`) | **`24.26 tok/s`** | `16.14 tok/s` |
| `p5_needle_2k_swa` (`2,219` tok) | **`pp 62.91` / `tg 19.80`** (HIT) | `pp 50.78` / `tg 13.75` (HIT) |
| `p6_needle_8k_global` (`8,626` tok) | **`pp 56.50` / `tg 11.16`** (HIT) | `pp 50.95` / `tg 9.44` (HIT) |
| `p7_needle_16k_global` (`14,742` tok) | `pp 50.93` / **`tg 9.25`** (HIT) | **`pp 50.97`** / `tg 7.64` (HIT) |
| `turbo4/turbo4` (`p2` / `p3`) | N/A | `19.19` / `15.44 tok/s` (`5,219.1 MiB` delta) |
| `32K` undrafted (`q4_0/q4_0`, `ub=128`) | — | `5,121.9 MiB` total GPU self |
| `graph reallocs` | **`0 / 0`** | `19 / 0` (+ `60 MiB` CPU compute warning) |
| Fixed GART/SysMem staging ring | `206–216 MiB` (`+0.3 MiB` `68→14.7K`) | **`155.8 MiB`** (`+0.7 MiB` `68→14.7K`) |
| Evictions / page-outs / recoveries | **`0 / 0 / 0`** | **`0 / 0 / 0`** |

After the RDNA1 V9 pass, Route A beats the external native-Metal runner across drafted decode (`+44.7%` to `+79.1%`), 2K/8.6K prefill (`+10.9%` to `+23.9%`), and 2K/8.6K/14.7K decode (`+18.2%` to `+44.0%`), matches it on undrafted decode and `14.7K` prefill, and keeps `0/0` graph reallocations.

---

## 4. Draft-Depth Sweep (`ub_d=64`, `16K`, Stage 2 Baseline)

| Config | `p2_math` | `p3_code` | `p4_multiturn` | Peak VRAM (`inUse`) | Min Headroom |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`A_d3_ud64_q4_0`** | **`23.35` (`80%`)** | **`19.37` (`62%`)** | **`19.21` (`61%`)** | **`7,556.9 MiB`** | **`619.0 MiB`** |
| `A_d4_ud64_q4_0` | `18.89` (`74%`) | `16.83` (`55%`) | `16.74` (`54%`) | `7,560.8 MiB` | `615.1 MiB` |
| `A_d5_ud64_q4_0` | `19.11` (`67%`) | `16.80` (`51%`) | `16.01` (`47%`) | `7,564.6 MiB` | `611.4 MiB` |
| `A_d6_ud64_q4_0` | `18.25` (`63%`) | `15.93` (`45%`) | `15.35` (`42%`) | `7,580.5 MiB` | `595.5 MiB` |
| `B_d4_ud64_q4_0` | `12.67` (`75%`) | `9.57` (`53%`) | `9.46` (`55%`) | `7,579.3 MiB` | `596.6 MiB` |
| `B_d5_ud64_q4_0` | `13.60` (`70%`) | `9.61` (`47%`) | `9.38` (`47%`) | `7,533.5 MiB` | `642.4 MiB` |
| `B_d4_ud64_turbo4` | `12.83` (`76%`) | `10.05` (`58%`) | `9.16` (`52%`) | `7,521.7 MiB` | `654.2 MiB` |
| `B_d5_ud64_turbo4` | `13.65` (`70%`) | `10.49` (`54%`) | `9.31` (`47%`) | `7,525.3 MiB` | `650.6 MiB` |

`DRAFT=3` remained optimal when re-checked on the RDNA1 `opt-9` build (`DRAFT=4` dipped to `22.73 / 19.79 / 23.34`).

---

## 5. Op Tests & Parity (RDNA1 V9 + `split_few=2`)

- `spirv-val`: `mul_mat_id_tb.spv` OK, `mul_mat_id_tb_dot.spv` OK, `inkling2_nf.spv` OK.
- `MUL_MAT_ID_TB`: **32/32 OK** (`26 ok, 6 warn, 0 fail, 0 not_supported`) — covers `tb`, `tb_few` (`n=2,5,8`), and `tb_grouped` (`n=33,200,300,512`).
- `INKLING2.*`: **463/463 OK** (`0 warn, 0 fail, 0 not_supported`) — covers `mix`, `situ`, `conv`, `gate`, `bias`, `clip`, `ctrl_down`/`down1`, `ctrl_gate`, `nf` `{1,2,3,4,7,8,9,16,17}`, `unsort`, `nf_eora`.
- `FLASH_ATTN_EXT` (`q4_0/q8_0`, default `subgroup_shuffle` ON): **773/773 OK** (`0 warn, 0 fail, 0 not_supported`).
- **Oracle & needles (`p1..p7`):** `7/7` coherent, zero NaN, zero repetition collapse; `3/3` needles hit (`AMBER-FALCON-7319` @ `2,219` tok, `COBALT-RIDGE-4826` @ `8,626` tok past the `8,192` log-scale boundary, `VERDIGRIS-PIER-9054` @ `14,742` tok). `p2_math` (`a=6, b=4, c=10, V=240`) and `p4_multiturn` (`Codename QUARTZ-914, remaining budget $940.`) matched exactly.

---

## 6. Dual-Display Smoothness & Zero-Spillover Gate (`opt-9`, `GGML_VK_MAX_NODES_PER_SUBMIT=400`)

Measured with `tools/display_smoothness_probe.py` (`CAMetalLayer` + `CVDisplayLink` + `CGWindowListCopyWindowInfo` + `ioreg` plistlib) under live `DRAFT=3` workloads (`p1..p5`, including `2.2K` prefill at `63.20 tok/s`):

| Check | `V9` (`sf4`, `2,355 MiB` idle) | **`V9 + sf2` Winner (`2,750 MiB` idle)** | Threshold | Status |
| --- | ---: | ---: | ---: | --- |
| Active displays (`5K` + `1080p` @ 60 Hz) | `2` | `2` | `>= 2` | PASS |
| 5K hitch rate | `0.2975 ms/s` | **`0.2092 ms/s`** | `<= 5.0 ms/s` | PASS |
| 5K frames on-time | `99.9404%` (8,384 fr) | **`99.9581%`** (7,168 fr, max `33.35 ms`) | `>= 99.5%` | PASS |
| 1080p hitch rate | `0.2379 ms/s` | **`0.1395 ms/s`** | `<= 5.0 ms/s` | PASS |
| 1080p frames on-time | `99.9523%` (8,387 fr) | **`99.9721%`** (7,171 fr, max `33.34 ms`) | `>= 99.5%` | PASS |
| WindowServer RTT p99 | `7.2041 ms` | **`8.1921 ms`** | `<= 16.7 ms` | PASS |
| Max GPU command buffer | `0.0419 ms` | **`0.0602 ms`** | `<= 8.0 ms` | PASS |
| New DiagnosticReports | `0` | **`0`** | `0` | PASS |
| `delta_peak_inuse_mib` | `5,258.16 MiB` | **`5,217.49 MiB`** | `<= 5,450 MiB` | PASS |
| `min_reclaimable_headroom_mib` | **`562.40 MiB`** | `207.99 MiB`\* | `>= 256 MiB` | PASS / WARN\* |
| Unexplained GART / SysMem (above `210 MiB` ring) | `0.0 MiB` | **`5.89 MiB`** | `<= 64 MiB` | PASS |
| `vramEvictionWaitTime` delta | `0` | **`0`** | `0` | PASS |
| `texture/ioSurface/surfaceBufferPageOutBytes` delta | `0 / 0 / 0` | **`0 / 0 / 0`** | `0` | PASS |
| `recoveryCount` delta | `0` | **`0`** | `0` | PASS |

*\*During the `V9 + sf2` smoothness run, external desktop/WindowServer VRAM was elevated at `2,750.1 MiB` (vs `2,355.2 MiB` during `V9 sf4` and `2,310.9 MiB` at baseline), lowering reclaimable headroom to `207.99 MiB` (`WARN`, `>= 128 MiB`) while `llama-server`'s own delta dropped to `5,217.49 MiB` and VRAM returned `-120.7 MiB` below baseline on exit (`0` evictions, `0` page-outs, `0` recoveries). An earlier `sf2` gate run saw one transient `216–283 ms` stall right at server teardown under tight VRAM that did not reproduce on repeat.*

**Stage 2 baseline receipt (`GGML_VK_MAX_NODES_PER_SUBMIT=100`):** PASS 16/16 (`5K hitch 0.3007 ms/s`, `1080p 0.0751 ms/s`, `ws_rtt_p99 9.172 ms`, `cmdbuf 0.8364 ms`, `delta 5,272.64 MiB`, `headroom 603.21 MiB`, GART `+0.3 MiB` across `68 → 14,742` tokens).
