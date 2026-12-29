# Neutrino-2 iMac · Linux software Vulkan comparison

**Retain NV32/BLOCK4 on the tested Linux CPU path.** NV8/BLOCK2 took 9.45% to 38.39% longer across twelve host and workload combinations. NV32 won all 72 paired blocks. These runs exercised the two shader specializations directly through Mesa Lavapipe. The iMac dispatch selector, Radeon hardware, complete model, and generation quality are outside this experiment.

## Results

Each time is the median of six pair means in milliseconds. The change column is the median of six within-block percentage changes in elapsed time. Positive means NV8 took longer.

| CPU | Active experts | Columns | Routing | NV32 | NV8 | Change |
|---|---:|---:|---|---:|---:|---:|
| i9-13900KF | 8 | 1152 | even | 167.52 | 229.58 | +36.84% |
| i9-13900KF | 8 | 2304 | even | 321.50 | 444.27 | +38.39% |
| i9-13900KF | 16 | 1152 | even | 191.51 | 230.54 | +20.48% |
| i9-13900KF | 16 | 1152 | skew | 197.82 | 254.88 | +28.89% |
| i9-13900KF | 16 | 2304 | even | 374.88 | 446.22 | +19.11% |
| i9-13900KF | 16 | 2304 | skew | 393.70 | 500.89 | +27.23% |
| i9-10900 | 8 | 1152 | even | 108.85 | 135.22 | +24.40% |
| i9-10900 | 8 | 2304 | even | 210.95 | 260.93 | +23.69% |
| i9-10900 | 16 | 1152 | even | 122.17 | 134.20 | +9.45% |
| i9-10900 | 16 | 1152 | skew | 128.18 | 149.96 | +17.32% |
| i9-10900 | 16 | 2304 | even | 235.96 | 261.32 | +10.73% |
| i9-10900 | 16 | 2304 | skew | 250.01 | 296.78 | +18.18% |

The v12.5 dataset preserves the five original v12.0 runs and adds the i9-13900KF 16-expert, 2304-column run completed after a shared host reservation. This added run uses the same v12.0 modules and harness. Each measured host and layout had one six-block run. Background work varied. Compare alternatives within each block and avoid ranking hosts from these readings.

## What ran

- Six Linux processes on 28 December 2026 EST used the same executable and Mesa driver hashes. CPU 31 on the 13900KF was an efficiency core. CPU 19 on the 10900 shared a physical core with logical CPU 9. Both siblings were idle at admission and outside the dedicated CPU model affinity. Each test ran on one logical CPU at nice 19 with one Lavapipe worker. The graphics driver was forced to Lavapipe and checked at runtime. No generation servers, weights or device settings changed.
- The test used synthetic packed weights, 2304 output rows, 32 tokens, eight routes per token and 128 possible experts. The narrow input has eight vectors per token and the wide input has one. For even routing each active expert received the same number of assignments. Skew routing gave four experts 32 each, eight experts 11 each and four experts 10 each. Within each 16-expert pair the six immutable input buffers were compared byte for byte. Only route IDs differed.
- A used NV32/BLOCK4 and B used NV8/BLOCK2. The test performed two warmups per arm before alternating ABBA and BAAB three times. Each timing covered command submission, expert counting, the compute barrier, the grouped multiply and the queue wait. Preparation, shader compilation, poisoning and validation were outside the timer. Durations in the raw logs are nanoseconds.
- Every submission, including warmups, rechecked input bytes, route membership, uniqueness, map padding, guard bytes and the complete output against an independent scalar decoder. All **198,180,864** comparisons of 32-bit floating point words passed across 336 submissions. The count includes repeated checks over the same synthetic inputs. The 180 malformed-log controls test the reader separately.

## Replay

From this directory, run `python3 -I -S -B replay.py` to verify the harness, hashes, log structure and computed results without a device. Run `python3 -I -S -B test_replay.py` for malformed input tests. [Raw traces](logs/), [measurements](results.json) and [environment](evidence.json) are included.

To rerun, use a disposable working copy on Linux with Vulkan headers, Mesa Lavapipe at `/usr/share/vulkan/icd.d/lvp_icd.json`, a C++17 compiler, libvulkan.so.1 and libcrypto.so.3. Run `python3 modules.py /path/to/build/ggml/src/ggml-vulkan/vulkan-shaders.spv` using the original GGML Vulkan shader outputs. The helper checks both module hashes before copying. A different compiler may produce different bytes. Keep mismatching modules out of this comparison.

On an available, appropriately monitored CPU, set `CPU` to an idle logical processor outside other jobs. Run one shape at a time, for example `taskset -c "$CPU" nice -n 19 bash run.sh eight`. The other shape names are `down` and `gate`. The local execution wrapper used an 85-second deadline, checked CPU temperature and memory every 200 ms, required 6 GiB available at admission, and stopped below 4 GiB or upon any swap use. CPU stop temperatures were 85 °C for the 13900KF and 80 °C for the 10900. The standalone harness requires external monitoring.
