# Crash Forensics — 2026-12-26 17:32–17:35 (EST)

Investigated per independent review before declaring V10 production-stable.

## Timeline & Exact Diagnostic Evidence

1. **`2026-12-26 17:32:12` EST — Initial GPU Reset**
   - File: `/Library/Logs/DiagnosticReports/Kernel_2026-12-26-173212_Nicholass-iMac.gpuRestart`
   - Event: `GPU Reset` on `AMDRadeonX6000_AMDNavi14GraphicsAccelerator` (`DID=0x7340`)
   - Restart channel: `Channel 5 ComputeUQ2` (`CompletedTS = 0x00111020`, `SubmittedTS = 0x00111025`, `count = 5`)
   - Triggering client: **`FirstPendingCB: PID = 78952, Name = test-backend-ops; SubmitContext = Metal, PASID = 6, VMID = 10`**
   - `RSMU Timeout Events Recorded: 1 (0x00000001)`
   - Concurrent GPU state: `test-backend-ops test -b Vulkan0 -o TOP_K` was executed concurrently while 3 live Vulkan `llama-server` processes were already holding the 8 GB 5500 XT (`PID 67437` Neutrino-2 ~5.1 GiB, `PID 614` Gemma-4-12B, `PID 1048` Qwen2.5-Coder-7B).

2. **`2026-12-26 17:32:33` EST — 10 Cascading Resets**
   - Files: `/Library/Logs/DiagnosticReports/Kernel_2026-12-26-173233[-1..9]_Nicholass-iMac.gpuRestart`
   - Channels: `SDMA0` (`Antigravity Helper`), `SDMA0_PAGE` (`WindowServer`), and `VMPT` (`32` pending page-table updates) timed out while `ComputeUQ2` remained wedged.

3. **`2026-12-26 17:33:30` EST / `22:33:30` UTC — T2 BridgeOS Panic & Reboot**
   - File: `/Library/Logs/DiagnosticReports/ProxiedDevice-Bridge/panic-full-2026-12-26-223330.0003.ips`
   - `panicString`: **`x86 CPU CATERR detected`** (`x86 Shutdown Cause: 0x5`, `macOSPanicString: "BAD MAGIC! (flag set in iBoot panic header), no macOS panic log available"`)
   - Reboot recorded by `last reboot`: `Sat Dec 26 17:35`.

## Root Cause & Remediation

- **Not caused by standalone `llama-server` inference.** The initial GPU hang originated inside `test-backend-ops` (`ComputeUQ2`, PID `78952`) submitted against an already VRAM-saturated GPU hosting three concurrent inference servers.
- **Operational takeaway:** Enforce VRAM isolation for **both** inference servers and `test-backend-ops` GPU runs — never run GPU test harnesses concurrently with live resident models on an 8 GB dual-display card.
- Zero new `.gpuRestart` files occurred during the subsequent isolated V10 validation runs (verified at completion).
