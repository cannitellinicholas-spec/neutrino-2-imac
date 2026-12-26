# iMac Radeon Pro 5500 XT 8 GB — Verified Benchmarks & Gate Receipts

**Test system:** 2020 27" Intel iMac · **AMD Radeon Pro 5500 XT 8 GB** (Navi 14 / RDNA1 / `gfx1012`, PCI `0x1002:0x7340`, 22 CUs, `8,176 MiB` VRAM) · 96 GB system RAM · **Dual displays active:** internal Retina 5K (`5120×2880 @ 60 Hz`) + external `2460G5` (`1920×1080 @ 60 Hz`).

**Model artifacts (not included in repo):**
- `neutrino-2-packed.gguf`: `4,976.9 MiB` total — `token_embd.weight` `467.05 MiB` (CPU-pinned via `-ot token_embd.weight=CPU`), GPU-resident weights **`4,509.85 MiB` (`4.40 GiB`)**.
- `neutrino-2-draft.gguf`: `222.02 MiB` Q4_0 DFlash draft head (`32,826` tokens).

---

## 1. Route A (Vulkan / MoltenVK 1.4.2) Stage 1 → Stage 2 + `opt-10`

All runs: `16K` context, `q4_0/q4_0` KV, `DRAFT=3`, `q4_0/q4_0` draft KV, `-ngl 99 -ngld 99 -fa on -ot token_embd.weight=CPU`.

| Metric | Packed CPU | Route A Stage 1 (`ub_d=128`) | Route A Stage 2 (`ub_d=128`) | **Route A Stage 2 Winner (`ub_d=64`)** |
| --- | ---: | ---: | ---: | ---: |
| `p1_factual` (`tg`) | `0.65 tok/s` | `4.80 tok/s` | `16.72 tok/s` | — |
| `p2_math` (`tg` / `acc`) | — | `6.20 tok/s` (`78.7%`) | `23.26 tok/s` (`79.8%`) | **`23.35 tok/s` (`80%`)** |
| `p3_code` (`tg` / `acc`) | — | `4.79 tok/s` (`62.0%`) | `19.52 tok/s` (`63.1%`) | **`19.37 tok/s` (`62%`)** |
| `p4_multiturn` (`tg` / `acc`) | — | — | `19.12 tok/s` (`60.6%`) | **`19.21 tok/s` (`61%`)** |
| `p5_needle_2k_swa` (`pp` / `tg`) | — | `46.75` / `4.43` (HIT) | `50.98` / `15.14` (HIT) | **`47.14` / `15.05` (HIT)** |
| `p6_needle_8k_global` (`pp` / `tg`) | — | `43.99` / `4.24` (HIT) | **`44.72` / `8.59` (HIT)** | — |
| `p7_needle_16k_global` (`14,742` tok) | — | HTTP 400 (overshot 16K) | **`42.39` / `8.37` (HIT)** | — |
| `graph reallocs` | — | `0 / 0` | `0 / 0` | **`0 / 0`** |
| Delta peak VRAM (above ~2.3 GiB WS) | — | `5,412.1 MiB` | `5,424.0 MiB` | **`5,272.6 MiB`** |
| Min reclaimable headroom | — | `452.6 MiB` | `441.2 MiB` | **`603.2–673.1 MiB`** |

*Note: Undrafted Route A Stage 2 (`DRAFT=0`) ran at `18.32–18.39 tok/s` (`p1–p3`, `4,819.4 MiB` delta, `1,045.8 MiB` headroom). Adding `opt-10` small-batch `tb_few` (`NV=8`) + `inkling2_nf` `{1,2,3,4,8,16}` unlocked a **`3.3×–3.7×` drafted speedup** over Stage 1.*

---

## 2. Route A (MIT, in this repo) vs Route B (External GPLv3 ToshLLM Metal Reference)

*No ToshLLM code is included in this MIT repository. Numbers below are recorded purely for architectural comparison on the same iMac and weights.*

| Metric (`16K, q4_0/q4_0, DRAFT=3, ub_d=64`) | **Route A Stage 2 (`Vulkan0`, `ub=256`)** | Route B Opt (`MTL0`, `ub=128`) |
| --- | ---: | ---: |
| `DRAFT=0` undrafted (`p1–p3`) | `18.32–18.39 tok/s` | **`20.33–20.34 tok/s`** (`+10.8%`) |
| `p2_math` (`tg` / `acc`) | **`23.35 tok/s`** (`80%`) | `20.38 tok/s` (`84.7%`) |
| `p3_code` (`tg`) | **`19.37 tok/s`** | `15.58 tok/s` |
| `p4_multiturn` (`tg`) | **`19.21 tok/s`** | `16.14 tok/s` |
| `p5_needle_2k_swa` (`2,219` tok) | `pp 47.14` / **`tg 15.05`** (HIT) | **`pp 50.78`** / `tg 13.75` (HIT) |
| `p6_needle_8k_global` (`8,626` tok) | `pp 44.72` / `tg 8.59` (HIT) | **`pp 50.95`** / **`tg 9.44`** (HIT) |
| `p7_needle_16k_global` (`14,742` tok) | `pp 42.39` / **`tg 8.37`** (HIT) | **`pp 50.97`** / `tg 7.64` (HIT) |
| `turbo4/turbo4` (`p2` / `p3`) | N/A | `19.19` / `15.44 tok/s` (`5,219.1 MiB` delta) |
| `32K` undrafted (`q4_0/q4_0`, `ub=128`) | — | `5,121.9 MiB` total GPU self |
| `graph reallocs` | **`0 / 0`** | `19 / 0` (+ `60 MiB` CPU compute warning) |
| Fixed GART/SysMem staging ring | `206.3 MiB` (`+0.3 MiB` `68→14.7K`) | **`155.8 MiB`** (`+0.7 MiB` `68→14.7K`) |
| Evictions / page-outs / recoveries | **`0 / 0 / 0`** | **`0 / 0 / 0`** |

Route B's fused `dense_bias_mask` + `extra_kv_f16` gate cut `MTL0_Private compute` from `341.86 MiB` to **`197.04 MiB`** (`-144.82 MiB` live). Route A wins overall on drafted short/medium decode (`+14.6%` to `+24.3%`), zero graph reallocations, and passing the full 16/16 dual-display smoothness gate.

---

## 3. Draft-Depth Sweep (`ub_d=64`, `16K`)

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

`DRAFT=3` is the clear optimum on both routes.

---

## 4. Op Tests & Parity

- **Route A Stage 2 (`Vulkan0`):**
  - `MUL_MAT_ID_TB`: **32/32 OK** (`26 ok, 6 warn, 0 fail, 0 not_supported`) — includes `tb`, `tb_few` (`n=2,5,8`), and `tb_grouped` (`n=33,200,300,512`).
  - `INKLING2.*`: **463/463 OK** (`0 warn, 0 fail, 0 not_supported`) — includes `mix`, `situ`, `conv`, `gate`, `bias`, `clip`, `ctrl_down`/`down1`, `ctrl_gate`, `nf` `{1,2,3,4,7,8,9,16,17}`, `unsort`, `nf_eora`.
  - `FLASH_ATTN_EXT` (`q4_0/q8_0`, default `subgroup_shuffle` ON): **773/773 OK** (`0 warn, 0 fail, 0 not_supported`).
- **Oracle & needles (`p1..p7`):** `7/7` coherent, zero NaN, zero repetition collapse; `3/3` needles hit (`AMBER-FALCON-7319` @ `2,219` tok, `COBALT-RIDGE-4826` @ `8,626` tok past the `8,192` log-scale boundary, `VERDIGRIS-PIER-9054` @ `14,742` tok). `DRAFT=3` vs `DRAFT=0` greedy answers matched (`p2_math`: `a=6, b=4, c=10, V=240`; `p3_code`: safe `rotl32`).

---

## 5. Dual-Display Smoothness & Zero-Spillover Gate (`A_d3_ud64_q4_0`)

Measured with `tools/display_smoothness_probe.py` (`CAMetalLayer` + `CVDisplayLink` + `CGWindowListCopyWindowInfo` + `ioreg` plistlib) under sustained `512`-token drafted decode (`17.93 tok/s`) + `2.2K` prefill (`47.14 tok/s`):

| Check | Measured | Threshold | Result |
| --- | ---: | ---: | --- |
| Active displays (`5K` + `1080p` @ 60 Hz) | `2` | `>= 2` | PASS |
| 5K hitch rate | `0.3007 ms/s` | `<= 5.0 ms/s` | PASS |
| 5K frames on-time (6,645 frames) | `99.9398%` (max gap `33.34 ms`) | `>= 99.5%` | PASS |
| 1080p hitch rate | `0.0751 ms/s` | `<= 5.0 ms/s` | PASS |
| 1080p frames on-time (6,649 frames) | `99.9850%` (max gap `33.32 ms`) | `>= 99.5%` | PASS |
| WindowServer RTT p99 | `9.172 ms` | `<= 16.7 ms` | PASS |
| Max GPU command buffer | `0.8364 ms` | `<= 8.0 ms` | PASS |
| New DiagnosticReports | `0` | `0` | PASS |
| `delta_peak_inuse_mib` | `5,272.64 MiB` | `<= 5,450 MiB` | PASS |
| `min_reclaimable_headroom_mib` | `603.21 MiB` | `>= 256 MiB` | PASS |
| Unexplained GART / SysMem (above `210 MiB` staging ring) | `0.0 MiB` | `<= 64 MiB` | PASS |
| `vramEvictionWaitTime` delta | `0` | `0` | PASS |
| `texture/ioSurface/surfaceBufferPageOutBytes` delta | `0 / 0 / 0` | `0` | PASS |
| `recoveryCount` delta | `0` | `0` | PASS |

**GART flatness across context length (`ra_s2_d3`):** `p1–p5` max `370.6 MiB` → `p6` (`8,626` tok) max `370.3 MiB` → `p7` (`14,742` tok) max `370.9 MiB` (**`+0.3 MiB` growth across `14,742` tokens**, returning to `123.2 MiB` at unload).

**Final launcher smoke test (`./run-neutrino2-imac.sh serve --watchdog`):** Returned `'391'` (`17 * 23`) at **`22.93 tok/s`**, `draft_n_accepted = 40/51` (`78.4%`), `peak_inuse = 7,502.87 MiB`, `headroom = 673.05 MiB`, `evict=0`, `pageout=0`, `recovery=0`, `unexplained_gart=0.0`, `max_temp=84°C`, `max_power=80 W`.
