#!/usr/bin/env python3
"""Live AMD Radeon Pro 5500 XT VRAM & GART spillover watchdog using ioreg plistlib."""
import argparse
import json
import math
import plistlib
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MIB = 1024.0 * 1024.0

# Exact PerformanceStatistics keys required for G0 telemetry integrity
# (superset of Spec 01 Section 4.2 and Spec 06 Section 3.1).
REQUIRED_KEYS: Tuple[str, ...] = (
    "inUseVidMemoryBytes",
    "vramFreeBytes",
    "orphanedReusableVidMemoryBytes",
    "inUseSysMemoryBytes",
    "gartUsedBytes",
    "gartFreeBytes",
    "gartSizeBytes",
    "vramEvictionWaitTime",
    "texturePageOutBytes",
    "ioSurfacePageOutBytes",
    "surfaceBufferPageOutBytes",
    "recoveryCount",
    "hardwareWaitTime",
    "hardwareSubmitWaitTime",
    "Temperature(C)",
    "Total Power(W)",
    "GPU Activity(%)",
    "Device Utilization %",
)

OPTIONAL_KEYS: Tuple[str, ...] = (
    "orphanedNonReusableVidMemoryBytes",
    "textureCount",
)

G7_G8_WARN_MIB = 64.0
G2_CATASTROPHIC_MIB = 128.0
G9_WARN_MIB = 64.0
G9_FAIL_MIB = 256.0


def _is_number(val: Any) -> bool:
    return type(val) is int or (type(val) is float and math.isfinite(val))


def _mib(byte_val: float) -> float:
    return round(byte_val / MIB, 2)


def _parse_amd_plist(raw_plist: bytes, ts: Optional[float] = None) -> Dict[str, Any]:
    """Parse `ioreg -a -r -d 1 -c IOAccelerator` XML plist for the AMD Navi14 node."""
    sample_ts = time.time() if ts is None else ts
    try:
        entries = plistlib.loads(raw_plist)
    except Exception as exc:
        return {"ts": sample_ts, "error": f"plist_parse_error: {exc}"}

    if not isinstance(entries, list):
        return {"ts": sample_ts, "error": "unexpected_ioreg_plist_root"}

    amd_entry: Optional[Dict[str, Any]] = None
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        io_class = str(entry.get("IOClass", ""))
        if "AMDRadeonX6000" in io_class or "AMDNavi14" in io_class:
            amd_entry = entry
            break

    if amd_entry is None:
        return {"ts": sample_ts, "error": "AMD Navi14 IOAccelerator node not found"}

    ps = amd_entry.get("PerformanceStatistics")
    if not isinstance(ps, dict):
        return {
            "ts": sample_ts,
            "error": "missing_required_counters",
            "missing_keys": list(REQUIRED_KEYS),
            "io_class": str(amd_entry.get("IOClass", "")),
        }

    missing = [k for k in REQUIRED_KEYS if k not in ps or not _is_number(ps[k])]
    if missing:
        return {
            "ts": sample_ts,
            "error": "missing_required_counters",
            "missing_keys": missing,
            "io_class": str(amd_entry.get("IOClass", "")),
        }

    stats: Dict[str, Any] = {
        "ts": sample_ts,
        "io_class": str(amd_entry.get("IOClass", "")),
    }
    for k in REQUIRED_KEYS:
        stats[k] = ps[k]
    for k in OPTIONAL_KEYS:
        if k in ps and _is_number(ps[k]):
            stats[k] = ps[k]

    in_use = int(stats["inUseVidMemoryBytes"])
    vram_free = int(stats["vramFreeBytes"])
    orphaned_reusable = int(stats["orphanedReusableVidMemoryBytes"])
    orphaned_non_reusable = int(stats.get("orphanedNonReusableVidMemoryBytes", 0))

    total_vram_bytes = in_use + vram_free + orphaned_reusable + orphaned_non_reusable
    reclaimable_free_bytes = vram_free + orphaned_reusable

    stats["vram_total_bytes"] = total_vram_bytes
    stats["vram_total_mib"] = _mib(total_vram_bytes)
    stats["reclaimable_free_bytes"] = reclaimable_free_bytes
    stats["reclaimable_free_mib"] = _mib(reclaimable_free_bytes)
    return stats


def sample_amd() -> Dict[str, Any]:
    """Query live AMD Navi14 IOAccelerator PerformanceStatistics via ioreg + plistlib."""
    ts = time.time()
    try:
        raw = subprocess.check_output(
            ["ioreg", "-a", "-r", "-d", "1", "-c", "IOAccelerator"],
            stderr=subprocess.DEVNULL,
        )
    except Exception as exc:
        return {"ts": ts, "error": f"ioreg_failed: {exc}"}
    return _parse_amd_plist(raw, ts=ts)


def _has_required_counters(sample: Dict[str, Any]) -> bool:
    if "error" in sample:
        return False
    return all(k in sample and _is_number(sample[k]) for k in REQUIRED_KEYS)


def _pool_total_bytes(sample: Dict[str, Any]) -> int:
    return (
        int(sample["inUseVidMemoryBytes"])
        + int(sample["vramFreeBytes"])
        + int(sample["orphanedReusableVidMemoryBytes"])
        + int(sample.get("orphanedNonReusableVidMemoryBytes", 0))
    )


def summarize(
    samples: List[Dict[str, Any]],
    min_headroom_mib: float = 350.0,
    max_gart_delta_mib: float = 128.0,
    max_vram_delta_mib: float = 5450.0,
    fail_headroom_mib: float = 256.0,
    allow_tight_headroom: bool = False,
    max_sysmem_delta_mib: float = 128.0,
    logged_host_mib: float = 0.0,
    check_unload: bool = False,
    p0_inuse_mib: Optional[float] = None,
) -> Dict[str, Any]:
    """Evaluate G0-G9 VRAM, spillover, and teardown gates across collected samples."""
    reasons: List[str] = []
    warnings: List[str] = []
    gates: Dict[str, str] = {}

    if not samples:
        gates["G0"] = "FAIL"
        return {
            "gate": "FAIL",
            "reasons": ["G0: no AMD ioreg samples collected"],
            "warnings": [],
            "gates": gates,
            "samples": 0,
        }

    bad_samples = [s for s in samples if not _has_required_counters(s)]
    if bad_samples:
        first_bad = bad_samples[0]
        err = first_bad.get("error", "missing_required_counters")
        missing = first_bad.get("missing_keys")
        detail = f"G0: telemetry integrity failure ({err}"
        if missing:
            detail += f": {missing}"
        detail += ")"
        gates["G0"] = "FAIL"
        return {
            "gate": "FAIL",
            "error": err,
            "missing_keys": missing or [],
            "reasons": [detail],
            "warnings": [],
            "gates": gates,
            "samples": len(samples) - len(bad_samples),
        }

    valid = samples
    base = valid[0]
    tail = valid[-1]

    # G0: Telemetry integrity (all required keys present and at least 2 samples)
    if len(valid) < 2:
        gates["G0"] = "FAIL"
        reasons.append(f"G0: insufficient samples ({len(valid)} < 2)")
    else:
        gates["G0"] = "PASS"

    total_bytes = _pool_total_bytes(base)
    base_inuse_bytes = (
        int(round(p0_inuse_mib * MIB))
        if p0_inuse_mib is not None
        else int(base["inUseVidMemoryBytes"])
    )
    peak_inuse = max(int(s["inUseVidMemoryBytes"]) for s in valid)
    min_free = min(int(s["vramFreeBytes"]) for s in valid)
    min_headroom = min(
        int(s["vramFreeBytes"]) + int(s["orphanedReusableVidMemoryBytes"])
        for s in valid
    )
    max_gart = max(int(s["gartUsedBytes"]) for s in valid)
    max_sys = max(int(s["inUseSysMemoryBytes"]) for s in valid)

    def counter_increase(key: str) -> int:
        # Event counters can reset during a run. A later reset must never
        # erase a previously observed page-out, stall or recovery.
        values = [s[key] for s in valid]
        if any(x < 0 or int(x) != x for x in values):
            gates["G0"] = "FAIL"
            reasons.append(f"G0: invalid counter {key}")
            return 0
        total = 0
        reset = False
        for previous, current in zip(values, values[1:]):
            if current < previous:
                reset = True
                continue
            total += int(current) - int(previous)
        if reset:
            gates["G0"] = "FAIL"
            reasons.append(f"G0: counter reset {key}")
        return total

    evict_delta = counter_increase("vramEvictionWaitTime")
    tex_po_delta = counter_increase("texturePageOutBytes")
    iosurf_po_delta = counter_increase("ioSurfacePageOutBytes")
    surfbuf_po_delta = counter_increase("surfaceBufferPageOutBytes")
    rec_delta = counter_increase("recoveryCount")

    delta_peak_inuse_mib = _mib(peak_inuse - base_inuse_bytes)
    min_headroom_mib_obs = _mib(min_headroom)
    delta_peak_gart_mib = _mib(max_gart - int(base["gartUsedBytes"]))
    delta_peak_sysmem_mib = _mib(max_sys - int(base["inUseSysMemoryBytes"]))
    unexplained_gart_mib = round(max(0.0, delta_peak_gart_mib - logged_host_mib), 2)
    unexplained_sysmem_mib = round(max(0.0, delta_peak_sysmem_mib - logged_host_mib), 2)
    unload_leak_mib = _mib(int(tail["inUseVidMemoryBytes"]) - base_inuse_bytes)

    max_hw_wait_delta = max(
        int(s["hardwareWaitTime"]) - int(base["hardwareWaitTime"]) for s in valid
    )
    max_hw_submit_wait_delta = max(
        int(s["hardwareSubmitWaitTime"]) - int(base["hardwareSubmitWaitTime"]) for s in valid
    )
    max_util = max(s["Device Utilization %"] for s in valid)
    max_activity = max(s["GPU Activity(%)"] for s in valid)
    max_temp_c = max(s["Temperature(C)"] for s in valid)
    max_power_w = max(s["Total Power(W)"] for s in valid)

    # G1: Peak Process VRAM above P0
    if delta_peak_inuse_mib > max_vram_delta_mib:
        gates["G1"] = "FAIL"
        reasons.append(
            f"G1: delta_peak_inuse_mib={delta_peak_inuse_mib} > {max_vram_delta_mib}"
        )
    else:
        gates["G1"] = "PASS"

    # G2: Minimum Reclaimable VRAM Headroom
    if allow_tight_headroom:
        effective_fail_headroom = min(fail_headroom_mib, min_headroom_mib)
        if min_headroom_mib_obs < effective_fail_headroom:
            gates["G2"] = "FAIL"
            tag = " [CATASTROPHIC_SPILLOVER]" if min_headroom_mib_obs < G2_CATASTROPHIC_MIB else ""
            reasons.append(
                f"G2: min_reclaimable_headroom_mib={min_headroom_mib_obs} < {effective_fail_headroom}{tag}"
            )
        elif min_headroom_mib_obs < min_headroom_mib:
            gates["G2"] = "WARN"
            warnings.append(
                f"G2: min_reclaimable_headroom_mib={min_headroom_mib_obs} in "
                f"[{effective_fail_headroom}, {min_headroom_mib})"
            )
        else:
            gates["G2"] = "PASS"
    else:
        if min_headroom_mib_obs < min_headroom_mib:
            gates["G2"] = "FAIL"
            tag = " [CATASTROPHIC_SPILLOVER]" if min_headroom_mib_obs < G2_CATASTROPHIC_MIB else ""
            reasons.append(
                f"G2: min_reclaimable_headroom_mib={min_headroom_mib_obs} < {min_headroom_mib}{tag}"
            )
        else:
            gates["G2"] = "PASS"

    # G3: VRAM Eviction Stalls
    if evict_delta > 0:
        gates["G3"] = "FAIL"
        reasons.append(f"G3: vramEvictionWaitTime delta={evict_delta}")
    else:
        gates["G3"] = "PASS"

    # G4: Texture Page-Outs
    if tex_po_delta > 0:
        gates["G4"] = "FAIL"
        reasons.append(f"G4: texturePageOutBytes delta={tex_po_delta}")
    else:
        gates["G4"] = "PASS"

    # G5: IOSurface Page-Outs (+ surfaceBufferPageOutBytes per Spec 06)
    g5_fail = False
    if iosurf_po_delta > 0:
        g5_fail = True
        reasons.append(f"G5: ioSurfacePageOutBytes delta={iosurf_po_delta}")
    if surfbuf_po_delta > 0:
        g5_fail = True
        reasons.append(f"G5: surfaceBufferPageOutBytes delta={surfbuf_po_delta}")
    gates["G5"] = "FAIL" if g5_fail else "PASS"

    # G6: GPU Hang / Recovery Resets
    if rec_delta > 0:
        gates["G6"] = "FAIL"
        reasons.append(f"G6: recoveryCount delta={rec_delta}")
    else:
        gates["G6"] = "PASS"

    # G7: Unexplained GART Growth
    g7_warn_mib = min(G7_G8_WARN_MIB, max_gart_delta_mib)
    if unexplained_gart_mib > max_gart_delta_mib:
        gates["G7"] = "FAIL"
        reasons.append(
            f"G7: unexplained_gart_mib={unexplained_gart_mib} > {max_gart_delta_mib} "
            f"(raw={delta_peak_gart_mib}, logged_host={logged_host_mib})"
        )
    elif unexplained_gart_mib > g7_warn_mib:
        gates["G7"] = "WARN"
        warnings.append(
            f"G7: unexplained_gart_mib={unexplained_gart_mib} in "
            f"({g7_warn_mib}, {max_gart_delta_mib}]"
        )
    else:
        gates["G7"] = "PASS"

    # G8: Unexplained GPU SysMem Growth
    g8_warn_mib = min(G7_G8_WARN_MIB, max_sysmem_delta_mib)
    if unexplained_sysmem_mib > max_sysmem_delta_mib:
        gates["G8"] = "FAIL"
        reasons.append(
            f"G8: unexplained_sysmem_mib={unexplained_sysmem_mib} > {max_sysmem_delta_mib} "
            f"(raw={delta_peak_sysmem_mib}, logged_host={logged_host_mib})"
        )
    elif unexplained_sysmem_mib > g8_warn_mib:
        gates["G8"] = "WARN"
        warnings.append(
            f"G8: unexplained_sysmem_mib={unexplained_sysmem_mib} in "
            f"({g8_warn_mib}, {max_sysmem_delta_mib}]"
        )
    else:
        gates["G8"] = "PASS"

    # G9: P5 Post-Unload Return to P0
    if check_unload:
        abs_leak = abs(unload_leak_mib)
        if abs_leak > G9_FAIL_MIB:
            gates["G9"] = "FAIL"
            reasons.append(
                f"G9: unload_leak_mib={unload_leak_mib} (|{abs_leak}| > {G9_FAIL_MIB})"
            )
        elif abs_leak > G9_WARN_MIB:
            gates["G9"] = "WARN"
            warnings.append(
                f"G9: unload_leak_mib={unload_leak_mib} (|{abs_leak}| in ({G9_WARN_MIB}, {G9_FAIL_MIB}])"
            )
        else:
            gates["G9"] = "PASS"
    else:
        gates["G9"] = "SKIP"

    if reasons:
        verdict = "FAIL"
    elif warnings:
        verdict = "WARN"
    else:
        verdict = "PASS"

    return {
        "gate": verdict,
        "reasons": reasons,
        "warnings": warnings,
        "gates": gates,
        "samples": len(valid),
        "vram_total_bytes": total_bytes,
        "vram_total_mib": _mib(total_bytes),
        "baseline_inuse_mib": _mib(base_inuse_bytes),
        "peak_inuse_mib": _mib(peak_inuse),
        "delta_peak_inuse_mib": delta_peak_inuse_mib,
        "min_vram_free_mib": _mib(min_free),
        "min_reclaimable_headroom_mib": min_headroom_mib_obs,
        "baseline_gart_mib": _mib(int(base["gartUsedBytes"])),
        "peak_gart_mib": _mib(max_gart),
        "delta_peak_gart_mib": delta_peak_gart_mib,
        "unexplained_gart_mib": unexplained_gart_mib,
        "baseline_sysmem_mib": _mib(int(base["inUseSysMemoryBytes"])),
        "peak_sysmem_mib": _mib(max_sys),
        "delta_peak_sysmem_mib": delta_peak_sysmem_mib,
        "unexplained_sysmem_mib": unexplained_sysmem_mib,
        "logged_host_mib": logged_host_mib,
        "eviction_wait_delta": evict_delta,
        "texture_pageout_delta": tex_po_delta,
        "iosurface_pageout_delta": iosurf_po_delta,
        "surface_buffer_pageout_delta": surfbuf_po_delta,
        "recovery_count_delta": rec_delta,
        "unload_leak_mib": unload_leak_mib,
        "p5_return_delta_mib": unload_leak_mib,
        "max_hw_wait_ns_delta": max_hw_wait_delta,
        "max_hw_submit_wait_ns_delta": max_hw_submit_wait_delta,
        "max_gpu_util_pct": max_util,
        "max_gpu_activity_pct": max_activity,
        "max_temp_c": max_temp_c,
        "max_power_w": max_power_w,
    }


def _pick_interval(
    elapsed: float,
    hz: float,
    load_hz: Optional[float],
    steady_hz: Optional[float],
    load_window_sec: float,
) -> float:
    if load_hz is not None:
        if elapsed < load_window_sec:
            rate = load_hz
        else:
            rate = steady_hz if steady_hz is not None else 1.0
    else:
        rate = hz
    return 1.0 / max(rate, 0.25)


def main() -> None:
    p = argparse.ArgumentParser(
        description="AMD Radeon Pro 5500 XT VRAM & GART spillover watchdog (ioreg plistlib)"
    )
    p.add_argument("--out", help="JSONL log path")
    p.add_argument("--summary", help="JSON summary output path")
    p.add_argument("--hz", type=float, default=5.0, help="Uniform sampling rate (Hz)")
    p.add_argument("--load-hz", type=float, default=None, help="Initial load-window rate (Hz)")
    p.add_argument("--steady-hz", type=float, default=None, help="Post-load steady rate (Hz)")
    p.add_argument(
        "--load-window-sec", type=float, default=15.0, help="Duration of --load-hz window (s)"
    )
    p.add_argument("--once", action="store_true", help="Capture one sample as JSON and exit")
    p.add_argument("--duration", type=float, default=0.0, help="Seconds to monitor (0=until SIGTERM)")
    p.add_argument(
        "--post-settle-sec",
        type=float,
        default=0.0,
        help="Extra seconds to keep sampling after duration/SIGTERM (e.g. P5 unload settle)",
    )
    p.add_argument(
        "--p0-inuse-mib",
        type=float,
        default=None,
        help="Explicit P0 baseline inUseVidMemoryBytes in MiB (defaults to first sample)",
    )
    p.add_argument(
        "--max-vram-delta-mib", type=float, default=5450.0, help="G1 ceiling above P0 (MiB)"
    )
    p.add_argument(
        "--min-headroom-mib",
        type=float,
        default=350.0,
        help="G2 PASS reclaimable headroom threshold (MiB)",
    )
    p.add_argument(
        "--fail-headroom-mib",
        type=float,
        default=256.0,
        help="G2 hard FAIL threshold when --allow-tight-headroom is set (MiB)",
    )
    p.add_argument(
        "--allow-tight-headroom",
        action="store_true",
        help="Emit WARN instead of FAIL when headroom is in [fail-headroom-mib, min-headroom-mib)",
    )
    p.add_argument(
        "--max-gart-delta-mib",
        type=float,
        default=128.0,
        help="G7 max unexplained GART growth above --logged-host-mib (MiB)",
    )
    p.add_argument(
        "--max-sysmem-delta-mib",
        type=float,
        default=128.0,
        help="G8 max unexplained GPU sysmem growth above --logged-host-mib (MiB)",
    )
    p.add_argument(
        "--logged-host-mib",
        type=float,
        default=0.0,
        help="Declared GPU-mapped host/staging buffer allowance subtracted before G7/G8 (MiB)",
    )
    p.add_argument(
        "--check-unload",
        action="store_true",
        help="Enable G9 P5 post-unload return-to-P0 leak check",
    )
    p.add_argument(
        "--strict-warn",
        action="store_true",
        help="Exit with code 2 when gate verdict is WARN",
    )
    args = p.parse_args()

    if args.once:
        sample = sample_amd()
        print(json.dumps(sample, indent=2))
        sys.exit(0 if _has_required_counters(sample) else 1)

    stop = False
    force_stop = False

    def _handle(sig: int, frame: Any) -> None:
        nonlocal stop, force_stop
        if stop:
            force_stop = True
        stop = True

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)

    samples: List[Dict[str, Any]] = []
    out_f = open(args.out, "w", encoding="utf-8") if args.out else None
    t_start = time.monotonic()
    settle_deadline: Optional[float] = None
    try:
        while not force_stop:
            now = time.monotonic()
            elapsed = now - t_start
            s = sample_amd()
            samples.append(s)
            if out_f:
                out_f.write(json.dumps(s) + "\n")
                out_f.flush()
            # G0: abort immediately if AMD node or any required counter is absent.
            if not _has_required_counters(s):
                break
            duration_done = args.duration > 0 and elapsed >= args.duration
            if stop or duration_done:
                if args.post_settle_sec > 0.0 and settle_deadline is None:
                    settle_deadline = time.monotonic() + args.post_settle_sec
                if settle_deadline is None or time.monotonic() >= settle_deadline:
                    break
            interval = _pick_interval(
                elapsed, args.hz, args.load_hz, args.steady_hz, args.load_window_sec
            )
            time.sleep(interval)
    finally:
        if out_f:
            out_f.close()

    summ = summarize(
        samples,
        min_headroom_mib=args.min_headroom_mib,
        max_gart_delta_mib=args.max_gart_delta_mib,
        max_vram_delta_mib=args.max_vram_delta_mib,
        fail_headroom_mib=args.fail_headroom_mib,
        allow_tight_headroom=args.allow_tight_headroom,
        max_sysmem_delta_mib=args.max_sysmem_delta_mib,
        logged_host_mib=args.logged_host_mib,
        check_unload=args.check_unload,
        p0_inuse_mib=args.p0_inuse_mib,
    )
    if args.summary:
        Path(args.summary).write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(json.dumps(summ, indent=2))

    verdict = summ["gate"]
    if verdict == "FAIL":
        sys.exit(1)
    if verdict == "WARN" and args.strict_warn:
        sys.exit(2)
    sys.exit(0)


if __name__ == "__main__":
    main()
