# Neutrino-2 iMac v12.5

The main change is the sampler checkpoint path. It fixes filtered-candidate ownership, preserves counters and avoids a snapshot when rollback cannot use it. The 16K, Q4/Q4, depth-three, single-slot model profile remains the default. This tag builds on the [Grok integration in v12.0](RELEASE-v12.0.md). The full-model measurements in the main README are historical.

## Runtime architecture

1. **Prepare the runtime.** A pinned llama.cpp base receives the RDNA1 patch and the ordered [release series](../patches/imac/series.json). The preparer checks the resulting Git tree, working files and build directory. Source trees, generated shaders and libraries must all belong to the same build.
2. **Admit one request at a time on this profile.** The launcher checks final arguments before estimating memory. The optional managed-service helpers bind readiness to the selected executable, model alias, listener and complete idle slot list. A single slot must have ID 0. Configured launchd labels can be supplied via `NEUTRINO2_LABEL`. The repository uses `ai.local.neutrino2-imac` as a portable default. Building and testing do not install a LaunchAgent.
3. **Construct the graph.** The default preserves the original schedule. The paired controller, early relative bias and three-layer mix can be evaluated separately. The three-layer mix reuses two previous-pass states while keeping the three query matrices distinct. Each controller receives its own four-plane view. The six-layer proposal regressed at four tokens and used more temporary space in the constructor fixture.
4. **Dispatch the kernels.** The stock grouped path uses NV32. The two guarded Radeon layouts can use the opt-in NV8 count and multiply pair. The separate address experiment changes rotation and direct single-token indexing. A generic stride fallback handles other layouts.
5. **Verify speculative tokens.** The target saves the sampler for full checkpoints or recurrent rollback beyond available history. It skips copies on paths that cannot restore them. A retained checkpoint owns exactly the visible candidate range. Its selected index is relative to that range. Timing and sample counters copy with the chain, including on restoration. Use an independent wall clock for timing discarded work.
6. **Verify the measurements.** The watchdog examines intermediate increases in eviction, page-out and recovery counters. A reset invalidates telemetry even when the final counter matches the first. The [benchmark client](benchmark-client.md) separates scorable answers, stream completion and receipt certification. Generated code is never run by the client. The offline KV verifier requires raw samples, summary and run metadata for CLI certification.

## Evidence and decisions

| Experiment | Result | Decision |
|---|---|---|
| [Checkpoint windows](../tests/sampler/README.md) | 330 incorrect selections in 495 original windows fell to zero. The corrected XTC copy preserved token 22. | Include window ownership and counter fixes. |
| [Conditional copy](../benchmarks/sampler/README.md) | Each Linux host and the iMac skipped 508 of 1,056 copies and retained 456 restores. All 8,448 continuation tokens agreed per run. | Include the branch. The timer measures the avoided checkpoint operation on synthetic vectors. Real workloads have different frequencies and vector sizes. |
| [Three-layer mix](../tests/kernel/README.md) | 24 message nodes became eight. CPU tests matched 15,040,512 floating-point values, with eight fallback schedules. An earlier four-token constructor fixture used 288 KiB more memory. | Opt in with `LLAMA_INKLING2_MIX3=1` before initialization. |
| [Linux grouped experts](../benchmarks/linux-vulkan/README.md) | NV32 won 72 of 72 paired blocks. All 198,180,864 word comparisons passed. | Keep NV32. This extends the five v12.0 runs with the deferred sixth run. |
| [Radeon grouped experts](../benchmarks/radeon-experts/README.md) | NV8 took 31.43–46.20% less time in earlier eight-expert fixtures. The new 16-expert memory diagnostic was untimed. | Keep `GGML_VK_TB_MID8=1` opt-in. Real expert distribution is unknown at selection time. |
| [Linux address comparison](../benchmarks/linux-address/README.md) | 18,980,944 FP32 comparisons passed across 338 chains. The two single-token layouts took 2.489% and 3.194% less time on the i9-10900, and 0.190% and 0.306% more on the i9-13900KF. | Keep both builds available. |
| [Radeon address comparison](../benchmarks/radeon-address/README.md) | 9,490,472 FP32 comparisons passed in 169 chains. Packed single-token took 5.703% less time. Broadcast took 6.137% more. | Retain original addresses by default. The opt-in patch has mixed results. |
| [AGY reconciliation](agy/README.md) | Five sessions generated 225 decisions covering 125 distinct ideas. The remaining 137 have individual findings. | See the [CSV](agy/off-assignment.csv) for evidence and follow-up checks. |

The Linux Vulkan driver was Mesa Lavapipe on isolated CPU cores. The GPU measurements cover individual operations on the Radeon Pro 5500 XT. None of these timings is a server throughput or answer-quality measurement.

## AGY changes

N2-070 and N2-098 are the two address shortcuts. N2-241 adds readiness and run-bound evaluation checks. N2-245 corrects the iMac compute-unit count to 24 and separates two KV scoring populations. The archived ten-case comparison was 5/10 versus 6/10 at 29.668 versus 27.561 tokens/s. Removing one unscorable item from both arms gives 5/9 versus 6/9 at 29.772 versus 27.602 tokens/s. This is a sensitivity check on prior results. N2-262 corrects the explanation of the growing submission threshold. The grouped expert multiply contributes zero to that FLOP estimate.

## Reproduce

Run `./scripts/verify-offline.sh` from a clean checkout with Git and Python 3.9 or later. Three optional client cases use private histories. A fourth uses fixed literal C++ programs and is documented in the client guide. Build on the target with `./scripts/build-imac-vulkan.sh`. The build does not load the model. The [host and shader tests](../tests/kernel/README.md) and [sampler tests](../tests/sampler/README.md) need the built libraries.

The explicit comparison builds use separate paths.

```sh
LLAMA_IMAC_ADDRESS=0 ./scripts/build-imac-vulkan.sh
LLAMA_IMAC_ADDRESS=1 ./scripts/build-imac-vulkan.sh
```

The default manifest selects the baseline. The baseline and address builds use `-baseline` and `-address` suffixes on both source and build directories. Select the desired binaries with `NEUTRINO2_ROUTE_A_BIN`. Keep the experimental environment switches unset when comparing address builds. Do not run simultaneous copies of the model. Use a fresh checkout of v12.0 to return to the previous release.

To certify a completed watchdog capture, run the following command with files from the same run. The metadata must contain a nonempty `run_id`, a start timestamp and an end timestamp in seconds.

```sh
python3 tools/eval_kv_ab.py --verify-watchdog-only --run-meta run.json \
    --watchdog-summary vram.json --watchdog-jsonl vram.jsonl
```
