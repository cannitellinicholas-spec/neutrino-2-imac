"""Offline scoring from the captured V10.3 vram_watchdog_bench.py.
Original SHA-256 f36342671b4ca37e36c6ef998f439858c0c6211701ecc085eed07687c3b0fe38. Sampling commands and CLI removed. G0–G9 unchanged.
"""
import time
import plistlib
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
    "Core Clock(MHz)",
    "Memory Clock(MHz)",
)

G7_G8_WARN_MIB = 64.0
G2_CATASTROPHIC_MIB = 128.0
G9_WARN_MIB = 64.0
G9_FAIL_MIB = 256.0


def _is_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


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

    evict_delta = int(tail["vramEvictionWaitTime"]) - int(base["vramEvictionWaitTime"])
    tex_po_delta = int(tail["texturePageOutBytes"]) - int(base["texturePageOutBytes"])
    iosurf_po_delta = int(tail["ioSurfacePageOutBytes"]) - int(base["ioSurfacePageOutBytes"])
    surfbuf_po_delta = int(tail["surfaceBufferPageOutBytes"]) - int(base["surfaceBufferPageOutBytes"])
    rec_delta = int(tail["recoveryCount"]) - int(base["recoveryCount"])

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
