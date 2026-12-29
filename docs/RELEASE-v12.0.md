# Neutrino-2 iMac v12.0

This is the integration point for the five Grok Build sessions and the earlier iMac experiments. The target is an Intel iMac with a Radeon Pro 5500 XT. The package contains a reproducible source overlay and launcher. The Git tag excludes local binaries, private session folders and weights. The [patch manifest](https://github.com/cannitellinicholas-spec/neutrino-2-imac/blob/v12.0/patches/imac/series.json) pins the upstream revision, patch order, hashes and expected Git tree.

## Runtime decisions

| Source | Integrated work | Limit |
|---|---|---|
| Grok 2 and 8, 50A | N2-113 paired Q8 controller with an exact shape predicate, separate epsilons, seven descriptors and a CPU path | Opt in with `LLAMA_INKLING2_CTRL_PAIR=1`. Dense 2,304-wide inputs, rank 64, no adapters and 1–15 tokens. The two proposals shared a target, so only one operator is registered. |
| Grok 3, 25 | N2-117 moves the relative attention bias before the stateful K/V convolutions through explicit forward graph expansion | Opt in with `LLAMA_INKLING2_EARLY_BIAS=1`. Construction order alone left the schedule unchanged. |
| Grok 7, 50B | N2-242 validates the final launcher arguments, N2-261 checks run identity and N2-225 checks stream boundaries | Reject memory overrides such as cache RAM and context checkpoints. Check duplicate fields, nonfinite data, response termination and mismatched receipts offline. |
| Repository 50B | Applied the corrected attention and KV findings when selecting defaults | Keep Q4/Q4, 16K context, one slot and depth three. Leave unproved reserve skips and changes to sink handling out. |
| Prior T078 and the expert review | N2-055/056 couple the count map, size calculation and multiply specialization | Opt in with `GGML_VK_TB_MID8=1` for the two guarded Radeon layouts. All other machines retain the existing path. |

Keep the switches unset for baseline selection. Set at most one for an isolated comparison in a new process. Combined performance and full-model placement have not been measured. The proposed merged reductions do not have equivalent synchronization and allocation evidence. The centered output experiment changed first choices on constructed near ties. Neither change is enabled here.

## What the measurements support

- In earlier isolated Radeon trials, the two 32-token layouts used eight active experts, 2,304 rows and synthetic weights. The down projection took 46.20% and 31.43% less time, and gate/up took 40.63% and 42.78% less time. All 24 paired blocks favored NV8. These measurements included counting, multiplication, submission and completion. They excluded rotation and the rest of the model. The number of active experts is unknown at host selection time. The 16-expert timing runs exceeded a memory gate and are excluded.
- The [two-host Linux experiment](https://github.com/cannitellinicholas-spec/neutrino-2-imac/tree/v12.0/benchmarks/linux-vulkan) favored NV32 in all 60 paired blocks. NV8 took 9.45–38.39% longer. The test used Mesa software Vulkan on CPU. Its 165,150,720 exact word comparisons include repetitions of the same inputs.
- The [host tests](https://github.com/cannitellinicholas-spec/neutrino-2-imac/tree/v12.0/tests/kernel) cover selection, descriptors, build outputs and graph order. These checks establish no v12.0 tokens per second or full-model quality result. The historical measurements in the main README belong to earlier versions.

## Reproduction

Run `./scripts/verify-offline.sh` from the repository root. The script uses stub executables, synthetic responses and archived Linux traces. For a build, use a fresh source and build directory and run `./scripts/build-imac-vulkan.sh`. The preparer accepts an already verified overlay or a clean pinned baseline. It rejects unknown or partial trees. Follow the [kernel checks](https://github.com/cannitellinicholas-spec/neutrino-2-imac/tree/v12.0/tests/kernel) with the resulting build. Revert by selecting the prior tag in a separate checkout and rebuilding. No setup or verification step changes a managed service.
