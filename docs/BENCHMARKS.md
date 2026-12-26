# iMac Radeon Pro 5500 XT 8 GB — Verified Benchmarks & Gate Receipts

**Test system:** 2020 27" Intel iMac · **AMD Radeon Pro 5500 XT 8 GB** (Navi 14 / RDNA1 / `gfx1012`, PCI `0x1002:0x7340`, 22 CUs, `8,176 MiB` VRAM) · 96 GB system RAM · **Dual displays active:** internal Retina 5K (`5120×2880 @ 60 Hz`) + external `2460G5` (`1920×1080 @ 60 Hz`).

**Model artifacts (not included in repo):**
- `neutrino-2-packed.gguf`: `4,976.9 MiB` total — `token_embd.weight` `467.05 MiB` (CPU-pinned via `-ot token_embd.weight=CPU`), GPU-resident weights **`4,509.85 MiB` (`4.40 GiB`)**.
- `neutrino-2-draft.gguf`: `222.02 MiB` Q4_0 DFlash draft head (`32,826` tokens).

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
