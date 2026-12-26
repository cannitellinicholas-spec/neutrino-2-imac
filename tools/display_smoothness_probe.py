#!/usr/bin/env python3
"""Dual-display smoothness & GPU spillover probe for macOS (pure stdlib).

Implements Spec 06 Section 4 for the 2020 27" iMac (AMD Radeon Pro 5500 XT,
Navi 14, dual 5K + 1080p displays):
  - Auto-compiles and drives tools/display_metal_probe.swift -> tools/bin/display_metal_probe
    when present (CAMetalLayer + CVDisplayLink presentedTime & GPU command-buffer timing).
  - Measures real 50 ms (20 Hz) WindowServer RTT via CoreGraphics
    CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], 0)
    (from Swift helper when active, or via built-in stdlib ctypes CoreGraphics thread).
  - Verifies active online displays via CGGetOnlineDisplayList + system_profiler
    SPDisplaysDataType -json (spdisplays_ndrvs).
  - Dual-rate ioreg sampling (default 10 Hz load / 1 Hz steady) using plistlib over
    AMDRadeonX6000_AMDNavi14GraphicsAccelerator PerformanceStatistics.
  - Snapshots /Library/Logs/DiagnosticReports and ~/Library/Logs/DiagnosticReports
    before/after for new WindowServer/GPU/AMDRadeon/gpuRestart/panic reports.
  - Evaluates PASS/WARN/FAIL JSON using Apple Tech Talk 10855 5/10 ms/s hitch bands
    and Spec 06 §3.1 zero-spillover gates.
  - Optional --suite p0-p5 Gate 3 orchestrator against llama-server.

Exit codes (Spec 06 §4.4): 0 = PASS, 2 = WARN, 1 = FAIL (or error).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import plistlib
import re
import shlex
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants (Spec 06 §0.1, §3.1, §4.1-§4.4)
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
SWIFT_HELPER_SRC = SCRIPT_DIR / "display_metal_probe.swift"
SWIFT_HELPER_BIN = SCRIPT_DIR / "bin" / "display_metal_probe"
SWIFTC_PATH = "/usr/bin/swiftc"

IOREG_CLASS = "AMDRadeonX6000_AMDNavi14GraphicsAccelerator"
IOREG_CMD = ["ioreg", "-r", "-d", "1", "-c", IOREG_CLASS, "-a"]

REQUIRED_IOREG_KEYS = (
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

OPTIONAL_IOREG_KEYS = (
    "orphanedNonReusableVidMemoryBytes",
    "gartMapInBytesPerSample",
    "gartMapOutBytesPerSample",
    "Core Clock(MHz)",
    "Memory Clock(MHz)",
    "bufferFlipCount",
    "bufferSwapCount",
)

DIAG_DIRS = (
    Path("/Library/Logs/DiagnosticReports"),
    Path.home() / "Library" / "Logs" / "DiagnosticReports",
)
DIAG_PATTERN = re.compile(r"(windowserver|gpu|amdradeon|gpurestart|panic)", re.IGNORECASE)

# CoreGraphics constants
K_CG_WINDOW_LIST_ON_SCREEN_ONLY = 1 << 0
K_CG_WINDOW_LIST_EXCLUDE_DESKTOP = 1 << 4
K_CG_WINDOW_LIST_OPTIONS = K_CG_WINDOW_LIST_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP
K_CG_NULL_WINDOW_ID = 0

# Smoothness gate thresholds (Spec 06 §4.3 — Apple Tech Talk 10855 5/10 ms/s)
HITCH_MS_PER_S_PASS = 5.0
HITCH_MS_PER_S_FAIL = 10.0
ON_TIME_PCT_PASS = 99.5
ON_TIME_PCT_WARN = 99.0
LONGEST_GAP_MS_PASS = 50.0
LONGEST_GAP_MS_FAIL = 100.0
WS_RTT_P99_MS_PASS = 16.7
WS_RTT_P99_MS_FAIL = 33.0
GPU_CMDBUF_MS_PASS = 8.0
GPU_CMDBUF_MS_FAIL = 16.0

# Zero-spillover ioreg thresholds (Spec 06 §3.1)
DELTA_INUSE_MIB_FAIL = 5450.0
HEADROOM_MIB_PASS = 256.0
HEADROOM_MIB_WARN = 128.0
SYSMEM_UNACC_MIB_PASS = 64.0
SYSMEM_UNACC_MIB_FAIL = 128.0
P5_RETURN_MIB_PASS = 64.0
P5_RETURN_MIB_FAIL = 256.0

MIB = 1024.0 * 1024.0
EXIT_CODES = {"PASS": 0, "WARN": 2, "FAIL": 1}

ROUTE_A_REMEDIATION = (
    "Route A smoothness FAILED. Sweep GGML_VK_MAX_NODES_PER_SUBMIT across "
    "{100, 32, 8}. DO NOT apply opt-9-submissions.patch until smoothness is PASS."
)


# ---------------------------------------------------------------------------
# Small Helpers
# ---------------------------------------------------------------------------

def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_err(msg: str) -> None:
    print(f"[display_smoothness_probe] {msg}", file=sys.stderr, flush=True)


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = max(0, min(len(s) - 1, math.ceil(p / 100.0 * len(s)) - 1))
    return s[idx]


def summarize_nums(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None, "min": None}
    return {
        "count": len(values),
        "mean": round(statistics.mean(values), 4),
        "p50": round(percentile(values, 50.0), 4),
        "p95": round(percentile(values, 95.0), 4),
        "p99": round(percentile(values, 99.0), 4),
        "max": round(max(values), 4),
        "min": round(min(values), 4),
    }


def worst_status(*statuses: str) -> str:
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def bytes_to_mib(val: int | float | None) -> float | None:
    if val is None:
        return None
    return round(float(val) / MIB, 2)


def classify_display_label(name: str, pixel_w: int, pixel_h: int, is_main: bool) -> str:
    low = name.lower()
    if pixel_w >= 4096 or pixel_h >= 2160 or "5k" in low or "imac" in low:
        return "5k"
    if (pixel_w == 1920 and pixel_h == 1080) or "2460g5" in low or "1080" in low:
        return "1080p"
    if is_main:
        return "main"
    return f"{pixel_w}x{pixel_h}" if pixel_w and pixel_h else "display"


# ---------------------------------------------------------------------------
# Thread-safe Event Sink (JSONL + In-Memory Store)
# ---------------------------------------------------------------------------

class EventRecorder:
    def __init__(self, out_path: Path | None, initial_phase: str = "run") -> None:
        self._lock = threading.Lock()
        self._phase = initial_phase
        self._out_f = None
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            self._out_f = out_path.open("w", encoding="utf-8")
        self.frames: list[dict[str, Any]] = []
        self.ws_rtts: list[dict[str, Any]] = []
        self.ioreg_samples: list[dict[str, Any]] = []
        self.helper_events: list[dict[str, Any]] = []
        self.helper_errors: list[str] = []

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase

    def get_phase(self) -> str:
        with self._lock:
            return self._phase

    def record(self, event: dict[str, Any]) -> None:
        with self._lock:
            if "phase" not in event:
                event["phase"] = self._phase
            etype = event.get("type")
            if etype == "frame":
                self.frames.append(event)
            elif etype == "ws_rtt":
                self.ws_rtts.append(event)
            elif etype == "ioreg":
                self.ioreg_samples.append(event)
            else:
                self.helper_events.append(event)
            if self._out_f is not None:
                self._out_f.write(json.dumps(event) + "\n")
                self._out_f.flush()

    def record_helper_error(self, msg: str) -> None:
        with self._lock:
            self.helper_errors.append(msg)

    def close(self) -> None:
        with self._lock:
            if self._out_f is not None:
                self._out_f.close()
                self._out_f = None


# ---------------------------------------------------------------------------
# CoreGraphics (ctypes, pure stdlib)
# ---------------------------------------------------------------------------

class CoreGraphicsClient:
    """Thin stdlib ctypes wrapper for WindowServer RTT and online display listing."""

    def __init__(self) -> None:
        self._cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        self._cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")

        self._cg.CGWindowListCopyWindowInfo.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        self._cg.CGWindowListCopyWindowInfo.restype = ctypes.c_void_p

        self._cf.CFRelease.argtypes = [ctypes.c_void_p]
        self._cf.CFRelease.restype = None

        self._cg.CGGetOnlineDisplayList.argtypes = [
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        self._cg.CGGetOnlineDisplayList.restype = ctypes.c_int32

        self._cg.CGDisplayIsMain.argtypes = [ctypes.c_uint32]
        self._cg.CGDisplayIsMain.restype = ctypes.c_uint32

        self._cg.CGDisplayPixelsWide.argtypes = [ctypes.c_uint32]
        self._cg.CGDisplayPixelsWide.restype = ctypes.c_size_t

        self._cg.CGDisplayPixelsHigh.argtypes = [ctypes.c_uint32]
        self._cg.CGDisplayPixelsHigh.restype = ctypes.c_size_t

        self._cg.CGDisplayCopyDisplayMode.argtypes = [ctypes.c_uint32]
        self._cg.CGDisplayCopyDisplayMode.restype = ctypes.c_void_p

        self._cg.CGDisplayModeGetPixelWidth.argtypes = [ctypes.c_void_p]
        self._cg.CGDisplayModeGetPixelWidth.restype = ctypes.c_size_t

        self._cg.CGDisplayModeGetPixelHeight.argtypes = [ctypes.c_void_p]
        self._cg.CGDisplayModeGetPixelHeight.restype = ctypes.c_size_t

        self._cg.CGDisplayModeGetRefreshRate.argtypes = [ctypes.c_void_p]
        self._cg.CGDisplayModeGetRefreshRate.restype = ctypes.c_double

        self._cg.CGDisplayModeRelease.argtypes = [ctypes.c_void_p]
        self._cg.CGDisplayModeRelease.restype = None

    def measure_ws_rtt_ms(self) -> tuple[float, bool]:
        """Call CGWindowListCopyWindowInfo and return (rtt_ms, ok)."""
        t0 = time.perf_counter()
        ref = self._cg.CGWindowListCopyWindowInfo(K_CG_WINDOW_LIST_OPTIONS, K_CG_NULL_WINDOW_ID)
        t1 = time.perf_counter()
        if ref:
            self._cf.CFRelease(ref)
            return (t1 - t0) * 1000.0, True
        return (t1 - t0) * 1000.0, False

    def list_online_displays(self) -> list[dict[str, Any]]:
        max_displays = 32
        ids = (ctypes.c_uint32 * max_displays)()
        count = ctypes.c_uint32(0)
        err = self._cg.CGGetOnlineDisplayList(max_displays, ids, ctypes.byref(count))
        if err != 0:
            raise RuntimeError(f"CGGetOnlineDisplayList failed with CGError {err}")
        out: list[dict[str, Any]] = []
        for i in range(count.value):
            did = int(ids[i])
            is_main = bool(self._cg.CGDisplayIsMain(did))
            logical_w = int(self._cg.CGDisplayPixelsWide(did))
            logical_h = int(self._cg.CGDisplayPixelsHigh(did))
            pixel_w, pixel_h, refresh_hz = logical_w, logical_h, 0.0
            mode = self._cg.CGDisplayCopyDisplayMode(did)
            if mode:
                try:
                    pixel_w = int(self._cg.CGDisplayModeGetPixelWidth(mode)) or logical_w
                    pixel_h = int(self._cg.CGDisplayModeGetPixelHeight(mode)) or logical_h
                    refresh_hz = float(self._cg.CGDisplayModeGetRefreshRate(mode))
                finally:
                    self._cg.CGDisplayModeRelease(mode)
            if refresh_hz <= 0.0:
                refresh_hz = 60.0  # Built-in Retina iMac panel reports 0.0 Hz via CoreGraphics
            out.append({
                "display_id": did,
                "display_id_hex": f"0x{did:x}",
                "is_main": is_main,
                "logical_w": logical_w,
                "logical_h": logical_h,
                "pixel_w": pixel_w,
                "pixel_h": pixel_h,
                "refresh_hz": round(refresh_hz, 3),
                "target_ms": round(1000.0 / refresh_hz, 4),
            })
        return out


# ---------------------------------------------------------------------------
# Display Enumeration (CoreGraphics + system_profiler SPDisplaysDataType -json)
# ---------------------------------------------------------------------------

def _parse_spdisplays_ndrvs() -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], str | None]:
    """Return (by_hex_id, all_ndrvs, error)."""
    try:
        proc = subprocess.run(
            ["system_profiler", "SPDisplaysDataType", "-json"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {}, [], str(exc)
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}, [], proc.stderr.strip() or f"system_profiler exited {proc.returncode}"
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {}, [], f"system_profiler JSON parse error: {exc}"

    by_id: dict[str, dict[str, Any]] = {}
    all_ndrvs: list[dict[str, Any]] = []
    for gpu in data.get("SPDisplaysDataType", []):
        if not isinstance(gpu, dict):
            continue
        ndrvs = gpu.get("spdisplays_ndrvs", [])
        if not isinstance(ndrvs, list):
            continue
        for drv in ndrvs:
            if not isinstance(drv, dict):
                continue
            online_flag = str(drv.get("spdisplays_online", "spdisplays_yes")).lower()
            if online_flag == "spdisplays_no":
                continue
            pix_match = re.findall(r"\d+", str(drv.get("_spdisplays_pixels", "")))
            res_match = re.search(r"@\s*([0-9]+(?:\.[0-9]+)?)\s*Hz", str(drv.get("_spdisplays_resolution", "")))
            raw_id = str(drv.get("_spdisplays_displayID", "")).strip().lower().removeprefix("0x")
            entry = {
                "name": str(drv.get("_name", "Unknown")),
                "display_id_hex": f"0x{raw_id}" if raw_id else None,
                "pixel_w": int(pix_match[0]) if len(pix_match) >= 2 else 0,
                "pixel_h": int(pix_match[1]) if len(pix_match) >= 2 else 0,
                "resolution_str": drv.get("_spdisplays_resolution"),
                "refresh_hz": float(res_match.group(1)) if res_match else 60.0,
                "is_main": str(drv.get("spdisplays_main", "")).lower() == "spdisplays_yes",
                "gpu_name": str(gpu.get("_name", "")),
                "gpu_device_id": str(gpu.get("spdisplays_device-id", "")),
            }
            all_ndrvs.append(entry)
            if raw_id:
                by_id[raw_id] = entry
    return by_id, all_ndrvs, None


def get_active_displays(cg: CoreGraphicsClient | None) -> dict[str, Any]:
    sp_by_id, sp_list, sp_err = _parse_spdisplays_ndrvs()
    cg_err: str | None = None
    displays: list[dict[str, Any]] = []

    if cg is not None:
        try:
            cg_list = cg.list_online_displays()
            for d in cg_list:
                key = d["display_id_hex"].lower().removeprefix("0x")
                meta = sp_by_id.get(key, {})
                name = meta.get("name", f"Display-{d['display_id_hex']}")
                pw = d["pixel_w"] or meta.get("pixel_w", 0)
                ph = d["pixel_h"] or meta.get("pixel_h", 0)
                hz = d["refresh_hz"]
                if meta.get("refresh_hz") and abs(hz - 60.0) < 0.01:
                    hz = meta["refresh_hz"]
                is_main = d["is_main"] or bool(meta.get("is_main"))
                label = classify_display_label(name, pw, ph, is_main)
                displays.append({
                    "display_id": d["display_id"],
                    "display_id_hex": d["display_id_hex"],
                    "name": name,
                    "label": label,
                    "is_main": is_main,
                    "pixel_w": pw,
                    "pixel_h": ph,
                    "logical_w": d["logical_w"],
                    "logical_h": d["logical_h"],
                    "refresh_hz": round(hz, 3),
                    "target_ms": round(1000.0 / hz, 4),
                    "resolution_str": meta.get("resolution_str"),
                    "gpu_device_id": meta.get("gpu_device_id"),
                })
        except RuntimeError as exc:
            cg_err = str(exc)

    if not displays and sp_list:
        for meta in sp_list:
            hex_id = meta.get("display_id_hex")
            did = int(hex_id, 16) if hex_id else 0
            pw, ph = meta["pixel_w"], meta["pixel_h"]
            hz = meta["refresh_hz"] or 60.0
            label = classify_display_label(meta["name"], pw, ph, meta["is_main"])
            displays.append({
                "display_id": did,
                "display_id_hex": hex_id,
                "name": meta["name"],
                "label": label,
                "is_main": meta["is_main"],
                "pixel_w": pw,
                "pixel_h": ph,
                "logical_w": None,
                "logical_h": None,
                "refresh_hz": round(hz, 3),
                "target_ms": round(1000.0 / hz, 4),
                "resolution_str": meta.get("resolution_str"),
                "gpu_device_id": meta.get("gpu_device_id"),
            })

    return {
        "count": len(displays),
        "names": [d["name"] for d in displays],
        "labels": [d["label"] for d in displays],
        "items": displays,
        "error": None if displays else (cg_err or sp_err or "no online displays detected"),
        "sp_error": sp_err,
        "cg_error": cg_err,
    }


# ---------------------------------------------------------------------------
# ioreg plistlib Sampler (AMDRadeonX6000_AMDNavi14GraphicsAccelerator)
# ---------------------------------------------------------------------------

def sample_ioreg() -> dict[str, Any]:
    ts = time.time()
    mono = time.monotonic()
    try:
        raw = subprocess.check_output(IOREG_CMD, stderr=subprocess.DEVNULL, timeout=5.0)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"type": "ioreg", "ts": ts, "mono": mono, "error": f"ioreg_exec_failed: {exc}"}

    try:
        nodes = plistlib.loads(raw)
    except Exception as exc:  # plistlib.InvalidFileException or ExpatError
        return {"type": "ioreg", "ts": ts, "mono": mono, "error": f"ioreg_plist_invalid: {exc}"}

    if not isinstance(nodes, list):
        return {"type": "ioreg", "ts": ts, "mono": mono, "error": "ioreg_unexpected_root_type"}

    # Note: ioreg -r -c can return duplicate entries with the same IORegistryEntryID.
    # Pick the first matching Navi 14 accelerator node with a PerformanceStatistics dict.
    perf: dict[str, Any] | None = None
    for node in nodes:
        if not isinstance(node, dict):
            continue
        cls = node.get("IOObjectClass")
        if cls and cls != IOREG_CLASS:
            continue
        ps = node.get("PerformanceStatistics")
        if isinstance(ps, dict) and "inUseVidMemoryBytes" in ps:
            perf = ps
            break

    if perf is None:
        return {"type": "ioreg", "ts": ts, "mono": mono, "error": "missing_navi14_node"}

    missing = [k for k in REQUIRED_IOREG_KEYS if k not in perf]
    if missing:
        return {
            "type": "ioreg",
            "ts": ts,
            "mono": mono,
            "error": "missing_required_counters",
            "missing_keys": missing,
        }

    stats: dict[str, Any] = {k: perf[k] for k in REQUIRED_IOREG_KEYS}
    for k in OPTIONAL_IOREG_KEYS:
        if k in perf:
            stats[k] = perf[k]
    non_reusable = int(stats.get("orphanedNonReusableVidMemoryBytes", 0))
    total_vram = (
        int(stats["inUseVidMemoryBytes"])
        + int(stats["vramFreeBytes"])
        + int(stats["orphanedReusableVidMemoryBytes"])
        + non_reusable
    )
    reclaimable = int(stats["vramFreeBytes"]) + int(stats["orphanedReusableVidMemoryBytes"])
    return {
        "type": "ioreg",
        "ts": ts,
        "mono": mono,
        "stats": stats,
        "vram_total_bytes": total_vram,
        "reclaimable_headroom_bytes": reclaimable,
    }


class DualRateIoregSampler(threading.Thread):
    """Background daemon polling ioreg at load_hz initially / during P1, else steady_hz."""

    def __init__(
        self,
        recorder: EventRecorder,
        stop_event: threading.Event,
        load_hz: float,
        steady_hz: float,
        load_window_sec: float,
    ) -> None:
        super().__init__(daemon=True, name="ioreg-sampler")
        self._recorder = recorder
        self._stop = stop_event
        self._load_hz = max(0.2, load_hz)
        self._steady_hz = max(0.1, steady_hz)
        self._load_window_sec = max(0.0, load_window_sec)
        self._force_load_mode = threading.Event()
        self._start_mono = 0.0

    def set_load_mode(self, active: bool) -> None:
        if active:
            self._force_load_mode.set()
        else:
            self._force_load_mode.clear()

    def _current_interval(self) -> float:
        if self._force_load_mode.is_set():
            return 1.0 / self._load_hz
        if self._load_window_sec > 0.0 and (time.monotonic() - self._start_mono) < self._load_window_sec:
            return 1.0 / self._load_hz
        return 1.0 / self._steady_hz

    def run(self) -> None:
        self._start_mono = time.monotonic()
        next_deadline = self._start_mono
        while not self._stop.is_set():
            sample = sample_ioreg()
            sample["sample_hz"] = round(1.0 / self._current_interval(), 2)
            self._recorder.record(sample)
            interval = self._current_interval()
            next_deadline += interval
            now = time.monotonic()
            if next_deadline < now:
                next_deadline = now
            wait_s = max(0.0, next_deadline - now)
            if self._stop.wait(wait_s):
                break


# ---------------------------------------------------------------------------
# Built-in 50 ms WindowServer RTT Thread (pure stdlib ctypes)
# ---------------------------------------------------------------------------

class WindowServerRttThread(threading.Thread):
    """Samples CGWindowListCopyWindowInfo latency every interval_ms (default 50 ms / 20 Hz)."""

    def __init__(
        self,
        cg: CoreGraphicsClient,
        recorder: EventRecorder,
        stop_event: threading.Event,
        interval_ms: float = 50.0,
        yield_event: threading.Event | None = None,
    ) -> None:
        super().__init__(daemon=True, name="ws-rtt-sampler")
        self._cg = cg
        self._recorder = recorder
        self._stop = stop_event
        self._interval_s = max(0.01, interval_ms / 1000.0)
        self._yield_event = yield_event
        self.warmup_rtt_ms: float | None = None

    def run(self) -> None:
        # One untimed call connects this process to WindowServer/SkyLight so the
        # ~65 ms first-connect handshake is not misreported as a compositor stall.
        warm_ms, _ = self._cg.measure_ws_rtt_ms()
        self.warmup_rtt_ms = round(warm_ms, 3)

        next_deadline = time.monotonic()
        while not self._stop.is_set():
            if self._yield_event is not None and self._yield_event.is_set():
                break
            ts = time.time()
            rtt_ms, ok = self._cg.measure_ws_rtt_ms()
            self._recorder.record({
                "type": "ws_rtt",
                "ts": ts,
                "rtt_ms": round(rtt_ms, 4),
                "ok": ok,
                "source": "ctypes",
            })
            next_deadline += self._interval_s
            now = time.monotonic()
            if next_deadline < now:
                next_deadline = now
            if self._stop.wait(max(0.0, next_deadline - now)):
                break


# ---------------------------------------------------------------------------
# DiagnosticReports GPU Reset Scanner
# ---------------------------------------------------------------------------

def snapshot_diagnostic_reports() -> dict[str, Any]:
    matching: set[str] = set()
    total_files = 0
    errors: dict[str, str] = {}
    for d in DIAG_DIRS:
        if not d.exists():
            errors[str(d)] = "directory_missing"
            continue
        try:
            for root, _dirs, files in os.walk(d):
                root_path = Path(root)
                for fname in files:
                    total_files += 1
                    if DIAG_PATTERN.search(fname):
                        matching.add(f"{d.name}:{fname}" if root_path == d else f"{d.name}:{root_path.name}/{fname}")
                        # Also key on basename in diffing so log rotation into Retired/ isn't double-counted.
        except OSError as exc:
            errors[str(d)] = str(exc)
    basenames = {entry.rsplit("/", 1)[-1].split(":", 1)[-1] for entry in matching}
    return {
        "matching_entries": sorted(matching),
        "matching_basenames": sorted(basenames),
        "total_files": total_files,
        "errors": errors,
    }


def diff_diagnostic_reports(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    before_names = set(before.get("matching_basenames", ()))
    after_names = set(after.get("matching_basenames", ()))
    new_names = sorted(after_names - before_names)
    return {
        "before_matching_count": len(before_names),
        "after_matching_count": len(after_names),
        "new_reports": new_names,
        "new_count": len(new_names),
        "before_errors": before.get("errors", {}),
        "after_errors": after.get("errors", {}),
    }


# ---------------------------------------------------------------------------
# Swift CAMetalLayer Helper Auto-Compile & Stream Reader
# ---------------------------------------------------------------------------

def compile_swift_helper(force: bool = False) -> tuple[bool, str]:
    if not SWIFT_HELPER_SRC.exists():
        return False, f"Swift source not found: {SWIFT_HELPER_SRC}"
    if not Path(SWIFTC_PATH).exists():
        return False, f"swiftc not found: {SWIFTC_PATH}"

    SWIFT_HELPER_BIN.parent.mkdir(parents=True, exist_ok=True)
    if (
        not force
        and SWIFT_HELPER_BIN.exists()
        and os.access(SWIFT_HELPER_BIN, os.X_OK)
        and SWIFT_HELPER_BIN.stat().st_mtime >= SWIFT_HELPER_SRC.stat().st_mtime
    ):
        return True, "up_to_date"

    cmd = [
        SWIFTC_PATH,
        "-O",
        "-framework", "AppKit",
        "-framework", "Metal",
        "-framework", "QuartzCore",
        "-framework", "CoreGraphics",
        str(SWIFT_HELPER_SRC),
        "-o", str(SWIFT_HELPER_BIN),
    ]
    log_err(f"Compiling Swift helper: {' '.join(cmd)}")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f"swiftc failed: {exc}"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        return False, f"swiftc exited {proc.returncode}: {detail[:1200]}"
    return True, "compiled"


class SwiftHelperRunner:
    def __init__(
        self,
        recorder: EventRecorder,
        duration_s: float,
        allow_single_display: bool,
    ) -> None:
        self._recorder = recorder
        self._duration_s = duration_s
        self._allow_single = allow_single_display
        self._proc: subprocess.Popen[str] | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self.saw_ws_rtt = threading.Event()
        self.saw_frame = threading.Event()
        self.returncode: int | None = None

    def start(self) -> None:
        cmd = [str(SWIFT_HELPER_BIN)]
        if self._duration_s > 0:
            cmd += ["--duration", f"{self._duration_s:.3f}"]
        if self._allow_single:
            cmd.append("--allow-single-display")
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._stdout_thread = threading.Thread(target=self._read_stdout, daemon=True, name="swift-stdout")
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True, name="swift-stderr")
        self._stdout_thread.start()
        self._stderr_thread.start()

    def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                self._recorder.record_helper_error(f"invalid_json: {line[:200]}")
                continue
            if not isinstance(ev, dict):
                continue
            etype = ev.get("type")
            if etype == "frame":
                self.saw_frame.set()
                ev.setdefault("source", "swift_metal")
            elif etype == "ws_rtt":
                self.saw_ws_rtt.set()
                ev.setdefault("source", "swift_metal")
            self._recorder.record(ev)

    def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        for line in self._proc.stderr:
            msg = line.strip()
            if msg:
                self._recorder.record_helper_error(msg)
                log_err(f"[metal-helper] {msg}")

    def poll(self) -> int | None:
        if self._proc is None:
            return None
        return self._proc.poll()

    def stop(self, timeout: float = 5.0) -> int | None:
        if self._proc is None:
            return None
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=timeout)
        if self._stdout_thread is not None:
            self._stdout_thread.join(timeout=2.0)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=2.0)
        self.returncode = self._proc.returncode
        return self.returncode


# ---------------------------------------------------------------------------
# Analysis & Spec 06 §4.3 / §3.1 Grading
# ---------------------------------------------------------------------------

def _display_key(frame: dict[str, Any]) -> str:
    label = frame.get("label") or frame.get("display_label")
    if label:
        return str(label)
    did = frame.get("display_id")
    if did is not None:
        return f"display_{did}"
    return "unknown"


def _compute_display_metrics(frames: list[dict[str, Any]], elapsed_s: float) -> dict[str, Any]:
    by_disp: dict[str, list[dict[str, Any]]] = {}
    for f in frames:
        by_disp.setdefault(_display_key(f), []).append(f)

    out: dict[str, Any] = {}
    for label, dframes in sorted(by_disp.items()):
        dts = [float(f["dt_ms"]) for f in dframes if isinstance(f.get("dt_ms"), (int, float))]
        targets = [float(f["target_ms"]) for f in dframes if isinstance(f.get("target_ms"), (int, float)) and f["target_ms"] > 0]
        gpu_cmds = [float(f["gpu_cmd_ms"]) for f in dframes if isinstance(f.get("gpu_cmd_ms"), (int, float)) and f["gpu_cmd_ms"] >= 0]
        if not dts:
            continue
        target_ms = statistics.median(targets) if targets else (1000.0 / 60.0)
        hitch_thresh_ms = 1.5 * target_ms
        covered_s = sum(dts) / 1000.0
        duration_s = covered_s if covered_s > 0 else max(elapsed_s, 1e-6)
        hitch_total_ms = sum(max(0.0, dt - hitch_thresh_ms) for dt in dts)
        hitch_ms_per_s = hitch_total_ms / duration_s
        on_time_count = sum(1 for dt in dts if dt <= hitch_thresh_ms)
        on_time_pct = 100.0 * on_time_count / len(dts)
        longest_gap_ms = max(dts)
        max_gpu_cmd_ms = max(gpu_cmds) if gpu_cmds else None

        hitch_status = (
            "PASS" if hitch_ms_per_s <= HITCH_MS_PER_S_PASS
            else "WARN" if hitch_ms_per_s <= HITCH_MS_PER_S_FAIL
            else "FAIL"
        )
        ontime_status = (
            "PASS" if on_time_pct >= ON_TIME_PCT_PASS
            else "WARN" if on_time_pct >= ON_TIME_PCT_WARN
            else "FAIL"
        )
        gap_status = (
            "PASS" if longest_gap_ms <= LONGEST_GAP_MS_PASS
            else "WARN" if longest_gap_ms <= LONGEST_GAP_MS_FAIL
            else "FAIL"
        )
        out[label] = {
            "frames": len(dts),
            "duration_s": round(duration_s, 3),
            "target_ms": round(target_ms, 4),
            "hitch_threshold_ms": round(hitch_thresh_ms, 4),
            "hitch_total_ms": round(hitch_total_ms, 3),
            "hitch_ms_per_s": round(hitch_ms_per_s, 4),
            "hitch_status": hitch_status,
            "frames_on_time_pct": round(on_time_pct, 4),
            "on_time_status": ontime_status,
            "longest_gap_ms": round(longest_gap_ms, 4),
            "longest_gap_status": gap_status,
            "dt_ms": summarize_nums(dts),
            "max_gpu_cmd_ms": round(max_gpu_cmd_ms, 4) if max_gpu_cmd_ms is not None else None,
            "gpu_cmd_ms": summarize_nums(gpu_cmds),
            "status": worst_status(hitch_status, ontime_status, gap_status),
        }
    return out


def _compute_ioreg_summary(
    samples: list[dict[str, Any]],
    logged_host_buf_mib: float,
    p0_inuse_mib: float | None,
    p5_final_inuse_mib: float | None,
) -> dict[str, Any]:
    errors = [s for s in samples if "error" in s]
    valid = [s for s in samples if "stats" in s]
    if not valid:
        return {
            "samples": 0,
            "error_samples": len(errors),
            "error": errors[-1]["error"] if errors else "no_ioreg_samples",
            "missing_keys": errors[-1].get("missing_keys") if errors else None,
        }

    first = valid[0]["stats"]
    last = valid[-1]["stats"]
    base_inuse_mib = p0_inuse_mib if p0_inuse_mib is not None else (first["inUseVidMemoryBytes"] / MIB)
    peak_inuse_bytes = max(int(s["stats"]["inUseVidMemoryBytes"]) for s in valid)
    peak_inuse_mib = peak_inuse_bytes / MIB
    delta_peak_inuse_mib = peak_inuse_mib - base_inuse_mib

    min_headroom_bytes = min(int(s["reclaimable_headroom_bytes"]) for s in valid)
    min_free_bytes = min(int(s["stats"]["vramFreeBytes"]) for s in valid)
    peak_sys_bytes = max(int(s["stats"]["inUseSysMemoryBytes"]) for s in valid)
    base_sys_bytes = int(first["inUseSysMemoryBytes"])
    delta_peak_sys_mib = (peak_sys_bytes - base_sys_bytes) / MIB
    unaccounted_sys_mib = max(0.0, delta_peak_sys_mib - logged_host_buf_mib)

    peak_gart_bytes = max(int(s["stats"]["gartUsedBytes"]) for s in valid)
    delta_peak_gart_mib = (peak_gart_bytes - int(first["gartUsedBytes"])) / MIB

    def monotonic_delta(key: str) -> tuple[int, int]:
        raw_delta = int(last[key]) - int(first[key])
        pos_sum = 0
        prev = int(first[key])
        for s in valid[1:]:
            cur = int(s["stats"][key])
            if cur > prev:
                pos_sum += cur - prev
            prev = cur
        return raw_delta, pos_sum

    evict_raw, evict_pos = monotonic_delta("vramEvictionWaitTime")
    tex_po_raw, tex_po_pos = monotonic_delta("texturePageOutBytes")
    ios_po_raw, ios_po_pos = monotonic_delta("ioSurfacePageOutBytes")
    sbuf_po_raw, sbuf_po_pos = monotonic_delta("surfaceBufferPageOutBytes")
    rec_raw, rec_pos = monotonic_delta("recoveryCount")
    hw_wait_raw, _ = monotonic_delta("hardwareWaitTime")
    hw_sub_raw, _ = monotonic_delta("hardwareSubmitWaitTime")

    hw_wait_deltas_ms: list[float] = []
    for prev_s, cur_s in zip(valid, valid[1:]):
        d_ns = int(cur_s["stats"]["hardwareWaitTime"]) - int(prev_s["stats"]["hardwareWaitTime"])
        if d_ns >= 0:
            hw_wait_deltas_ms.append(d_ns / 1e6)

    temps = [float(s["stats"]["Temperature(C)"]) for s in valid]
    powers = [float(s["stats"]["Total Power(W)"]) for s in valid]
    utils = [float(s["stats"]["Device Utilization %"]) for s in valid]
    acts = [float(s["stats"]["GPU Activity(%)"]) for s in valid]

    p5_return_delta_mib: float | None = None
    if p5_final_inuse_mib is not None and p0_inuse_mib is not None:
        p5_return_delta_mib = round(p5_final_inuse_mib - p0_inuse_mib, 2)
    elif p0_inuse_mib is not None:
        p5_return_delta_mib = round((int(last["inUseVidMemoryBytes"]) / MIB) - p0_inuse_mib, 2)

    return {
        "samples": len(valid),
        "error_samples": len(errors),
        "vram_total_mib": bytes_to_mib(valid[0]["vram_total_bytes"]),
        "baseline_inuse_mib": round(base_inuse_mib, 2),
        "peak_inuse_mib": round(peak_inuse_mib, 2),
        "delta_peak_inuse_mib": round(delta_peak_inuse_mib, 2),
        "final_inuse_mib": bytes_to_mib(last["inUseVidMemoryBytes"]),
        "min_vram_free_mib": bytes_to_mib(min_free_bytes),
        "min_reclaimable_headroom_mib": bytes_to_mib(min_headroom_bytes),
        "baseline_sysmem_mib": bytes_to_mib(base_sys_bytes),
        "peak_sysmem_mib": bytes_to_mib(peak_sys_bytes),
        "delta_peak_sysmem_mib": round(delta_peak_sys_mib, 2),
        "logged_host_buf_mib": round(logged_host_buf_mib, 2),
        "unaccounted_gpu_sysmem_mib": round(unaccounted_sys_mib, 2),
        "baseline_gart_mib": bytes_to_mib(first["gartUsedBytes"]),
        "peak_gart_mib": bytes_to_mib(peak_gart_bytes),
        "delta_peak_gart_mib": round(delta_peak_gart_mib, 2),
        "gart_size_mib": bytes_to_mib(last["gartSizeBytes"]),
        "vram_eviction_wait_delta": evict_pos,
        "vram_eviction_wait_raw_delta": evict_raw,
        "texture_pageout_bytes_delta": tex_po_pos,
        "iosurface_pageout_bytes_delta": ios_po_pos,
        "surface_buffer_pageout_bytes_delta": sbuf_po_pos,
        "pageout_bytes_delta": tex_po_pos + ios_po_pos + sbuf_po_pos,
        "pageout_bytes_raw_delta": tex_po_raw + ios_po_raw + sbuf_po_raw,
        "recovery_count_delta": rec_pos,
        "recovery_count_raw_delta": rec_raw,
        "recovery_count_current": int(last["recoveryCount"]),
        "hardware_wait_time_delta_ns": hw_wait_raw,
        "hardware_submit_wait_time_delta_ns": hw_sub_raw,
        "max_ioreg_hw_wait_delta_ms": round(max(hw_wait_deltas_ms), 4) if hw_wait_deltas_ms else None,
        "hw_wait_delta_ms": summarize_nums(hw_wait_deltas_ms),
        "temperature_c": summarize_nums(temps),
        "power_w": summarize_nums(powers),
        "device_utilization_pct": summarize_nums(utils),
        "gpu_activity_pct": summarize_nums(acts),
        "p5_return_delta_mib": p5_return_delta_mib,
        "first": first,
        "last": last,
    }


def evaluate_checks(
    *,
    displays: dict[str, Any],
    per_display: dict[str, Any],
    ws_rtt_vals: list[float],
    ioreg_summary: dict[str, Any],
    diag_diff: dict[str, Any],
    allow_single_display: bool,
    frame_probe_available: bool,
    require_frame_probe: bool,
    require_dual_display_frames: bool,
    is_once: bool,
    route: str | None,
) -> tuple[list[dict[str, Any]], str, str, list[str]]:
    checks: list[dict[str, Any]] = []
    smoothness_statuses: list[str] = []

    def add(name: str, status: str, value: Any, threshold: str, is_smoothness: bool = False) -> None:
        checks.append({"name": name, "status": status, "value": value, "threshold": threshold})
        if is_smoothness:
            smoothness_statuses.append(status)

    # 1. Active displays check
    min_disp = 1 if allow_single_display else 2
    disp_count = int(displays.get("count", 0))
    add(
        "active_displays",
        "PASS" if disp_count >= min_disp else "FAIL",
        {"count": disp_count, "names": displays.get("names", []), "labels": displays.get("labels", [])},
        f"count>={min_disp}" + (" (single allowed)" if allow_single_display else " (dual 5K+1080p required)"),
        is_smoothness=True,
    )

    # 2. Metal presentedTime frame probe checks (Apple 5/10 ms/s hitch bands)
    if frame_probe_available:
        if not per_display:
            add(
                "metal_frame_probe",
                "FAIL",
                0,
                "presentedTime frames required from display_metal_probe",
                is_smoothness=True,
            )
        else:
            if require_dual_display_frames and not allow_single_display and len(per_display) < 2:
                add(
                    "metal_frame_displays_captured",
                    "FAIL",
                    sorted(per_display.keys()),
                    "frames required from >=2 displays",
                    is_smoothness=True,
                )
            for label, dm in per_display.items():
                add(
                    f"hitch_ms_per_s[{label}]",
                    dm["hitch_status"],
                    dm["hitch_ms_per_s"],
                    f"<={HITCH_MS_PER_S_PASS} PASS; <= {HITCH_MS_PER_S_FAIL} WARN; >{HITCH_MS_PER_S_FAIL} FAIL (Apple 5/10 ms/s)",
                    is_smoothness=True,
                )
                add(
                    f"frames_on_time_pct[{label}]",
                    dm["on_time_status"],
                    dm["frames_on_time_pct"],
                    f">={ON_TIME_PCT_PASS} PASS; >={ON_TIME_PCT_WARN} WARN; <{ON_TIME_PCT_WARN} FAIL",
                    is_smoothness=True,
                )
                add(
                    f"longest_gap_ms[{label}]",
                    dm["longest_gap_status"],
                    dm["longest_gap_ms"],
                    f"<={LONGEST_GAP_MS_PASS} PASS; <={LONGEST_GAP_MS_FAIL} WARN; >{LONGEST_GAP_MS_FAIL} FAIL",
                    is_smoothness=True,
                )
    elif not is_once:
        add(
            "metal_frame_probe",
            "FAIL" if require_frame_probe else "WARN",
            "unavailable",
            "tools/display_metal_probe.swift needed for presentedTime hitch measurement",
            is_smoothness=True,
        )

    # 3. WindowServer RTT p99 (50 ms CGWindowListCopyWindowInfo)
    ws_p99 = percentile(ws_rtt_vals, 99.0)
    if ws_p99 is None:
        add(
            "ws_rtt_p99_ms",
            "FAIL" if not is_once else "WARN",
            None,
            f"<={WS_RTT_P99_MS_PASS} PASS; <={WS_RTT_P99_MS_FAIL} WARN; >{WS_RTT_P99_MS_FAIL} FAIL",
            is_smoothness=True,
        )
    else:
        st = (
            "PASS" if ws_p99 <= WS_RTT_P99_MS_PASS
            else "WARN" if ws_p99 <= WS_RTT_P99_MS_FAIL
            else "FAIL"
        )
        add(
            "ws_rtt_p99_ms",
            st,
            round(ws_p99, 4),
            f"<={WS_RTT_P99_MS_PASS} PASS; <={WS_RTT_P99_MS_FAIL} WARN; >{WS_RTT_P99_MS_FAIL} FAIL",
            is_smoothness=True,
        )

    # 4. Longest GPU command buffer (max of Metal gpu_cmd_ms and ioreg hardwareWaitTime delta ms)
    probe_gpu_cmds = [dm["max_gpu_cmd_ms"] for dm in per_display.values() if dm.get("max_gpu_cmd_ms") is not None]
    max_probe_cmd_ms = max(probe_gpu_cmds) if probe_gpu_cmds else None
    max_ioreg_wait_ms = ioreg_summary.get("max_ioreg_hw_wait_delta_ms")
    cmd_candidates = [v for v in (max_probe_cmd_ms, max_ioreg_wait_ms) if v is not None]
    max_gpu_cmdbuf_ms = max(cmd_candidates) if cmd_candidates else None
    if max_gpu_cmdbuf_ms is None:
        if not is_once:
            add(
                "max_gpu_cmdbuf_ms",
                "WARN",
                None,
                f"<={GPU_CMDBUF_MS_PASS} PASS; <={GPU_CMDBUF_MS_FAIL} WARN; >{GPU_CMDBUF_MS_FAIL} FAIL",
                is_smoothness=True,
            )
    else:
        st = (
            "PASS" if max_gpu_cmdbuf_ms <= GPU_CMDBUF_MS_PASS
            else "WARN" if max_gpu_cmdbuf_ms <= GPU_CMDBUF_MS_FAIL
            else "FAIL"
        )
        add(
            "max_gpu_cmdbuf_ms",
            st,
            round(max_gpu_cmdbuf_ms, 4),
            f"<={GPU_CMDBUF_MS_PASS} PASS; <={GPU_CMDBUF_MS_FAIL} WARN; >{GPU_CMDBUF_MS_FAIL} FAIL",
            is_smoothness=True,
        )

    # 5. DiagnosticReports GPU reset / WindowServer crash scanner
    new_diag = int(diag_diff.get("new_count", 0))
    diag_errs = diag_diff.get("after_errors", {})
    if new_diag > 0:
        add("diagnostic_reports_delta", "FAIL", diag_diff.get("new_reports", []), "0 new matching reports", is_smoothness=True)
    elif diag_errs:
        add("diagnostic_reports_delta", "WARN", {"new_count": 0, "errors": diag_errs}, "0 new matching reports", is_smoothness=True)
    else:
        add("diagnostic_reports_delta", "PASS", 0, "0 new matching reports", is_smoothness=True)

    # 6. ioreg zero-spillover gates (Spec 06 §3.1)
    if ioreg_summary.get("samples", 0) == 0:
        add(
            "ioreg_required_counters",
            "FAIL",
            {"error": ioreg_summary.get("error"), "missing_keys": ioreg_summary.get("missing_keys")},
            f"{IOREG_CLASS} PerformanceStatistics required",
        )
    else:
        d_inuse = float(ioreg_summary["delta_peak_inuse_mib"])
        add(
            "delta_peak_inuse_mib",
            "PASS" if d_inuse <= DELTA_INUSE_MIB_FAIL else "FAIL",
            d_inuse,
            f"<={DELTA_INUSE_MIB_FAIL} MiB",
        )

        min_hr = float(ioreg_summary["min_reclaimable_headroom_mib"])
        add(
            "min_reclaimable_headroom_mib",
            "PASS" if min_hr >= HEADROOM_MIB_PASS else "WARN" if min_hr >= HEADROOM_MIB_WARN else "FAIL",
            min_hr,
            f">={HEADROOM_MIB_PASS} MiB PASS; >={HEADROOM_MIB_WARN} MiB WARN; <{HEADROOM_MIB_WARN} MiB FAIL",
        )

        unacc = float(ioreg_summary["unaccounted_gpu_sysmem_mib"])
        add(
            "unaccounted_gpu_sysmem_mib",
            "PASS" if unacc <= SYSMEM_UNACC_MIB_PASS else "WARN" if unacc <= SYSMEM_UNACC_MIB_FAIL else "FAIL",
            unacc,
            f"<={SYSMEM_UNACC_MIB_PASS} MiB PASS; <={SYSMEM_UNACC_MIB_FAIL} MiB WARN; >{SYSMEM_UNACC_MIB_FAIL} MiB FAIL",
        )

        evict = int(ioreg_summary["vram_eviction_wait_delta"])
        add("vram_eviction_wait_delta", "PASS" if evict == 0 else "FAIL", evict, "0")

        pageout = int(ioreg_summary["pageout_bytes_delta"])
        add(
            "pageout_bytes_delta",
            "PASS" if pageout == 0 else "FAIL",
            {
                "total": pageout,
                "texturePageOutBytes": ioreg_summary["texture_pageout_bytes_delta"],
                "ioSurfacePageOutBytes": ioreg_summary["iosurface_pageout_bytes_delta"],
                "surfaceBufferPageOutBytes": ioreg_summary["surface_buffer_pageout_bytes_delta"],
            },
            "0",
        )

        rec = int(ioreg_summary["recovery_count_delta"])
        add("recovery_count_delta", "PASS" if rec == 0 else "FAIL", rec, "0", is_smoothness=True)

        p5_delta = ioreg_summary.get("p5_return_delta_mib")
        if p5_delta is not None:
            p5_st = (
                "PASS" if p5_delta <= P5_RETURN_MIB_PASS
                else "WARN" if p5_delta <= P5_RETURN_MIB_FAIL
                else "FAIL"
            )
            add(
                "p5_return_delta_mib",
                p5_st,
                p5_delta,
                f"<={P5_RETURN_MIB_PASS} MiB PASS; <={P5_RETURN_MIB_FAIL} MiB WARN; >{P5_RETURN_MIB_FAIL} MiB FAIL",
            )

    verdict = worst_status(*(c["status"] for c in checks))
    smoothness_gate = worst_status(*smoothness_statuses) if smoothness_statuses else verdict

    remediation: list[str] = []
    worst_hitch = max((dm["hitch_ms_per_s"] for dm in per_display.values()), default=0.0)
    route_a_smooth_fail = (
        worst_hitch > HITCH_MS_PER_S_FAIL
        or (ws_p99 is not None and ws_p99 > WS_RTT_P99_MS_FAIL)
        or (max_gpu_cmdbuf_ms is not None and max_gpu_cmdbuf_ms > GPU_CMDBUF_MS_FAIL)
    )
    if route == "a" and route_a_smooth_fail:
        remediation.append(ROUTE_A_REMEDIATION)
        log_err(ROUTE_A_REMEDIATION)
    elif route is None and route_a_smooth_fail:
        remediation.append(
            "Smoothness FAIL detected. If running Route A (Vulkan), sweep "
            "GGML_VK_MAX_NODES_PER_SUBMIT across {100, 32, 8} and DO NOT apply opt-9-submissions.patch."
        )

    return checks, verdict, smoothness_gate, remediation


def build_summary(
    *,
    mode: str,
    recorder: EventRecorder,
    elapsed_s: float,
    displays: dict[str, Any],
    diag_diff: dict[str, Any],
    args: argparse.Namespace,
    frame_probe_available: bool,
    helper_status: str,
    ws_warmup_rtt_ms: float | None,
    p0_inuse_mib: float | None = None,
    p5_final_inuse_mib: float | None = None,
    phases_meta: dict[str, Any] | None = None,
    workload_rc: int | None = None,
) -> dict[str, Any]:
    is_once = mode == "once"
    is_suite = mode == "suite"

    # For --suite p0-p5, smoothness gates evaluate active phases P1..P4 per Spec 06 §4.3.
    if is_suite:
        active_frames = [f for f in recorder.frames if f.get("phase") in {"P1", "P2", "P3", "P4"}]
        active_ws = [
            float(w["rtt_ms"]) for w in recorder.ws_rtts
            if w.get("phase") in {"P1", "P2", "P3", "P4"} and isinstance(w.get("rtt_ms"), (int, float))
        ]
    else:
        active_frames = recorder.frames
        active_ws = [float(w["rtt_ms"]) for w in recorder.ws_rtts if isinstance(w.get("rtt_ms"), (int, float))]

    per_display = _compute_display_metrics(active_frames, elapsed_s)
    ioreg_summary = _compute_ioreg_summary(
        recorder.ioreg_samples,
        logged_host_buf_mib=args.logged_host_buf_mib,
        p0_inuse_mib=p0_inuse_mib,
        p5_final_inuse_mib=p5_final_inuse_mib,
    )

    checks, verdict, smoothness_gate, remediation = evaluate_checks(
        displays=displays,
        per_display=per_display,
        ws_rtt_vals=active_ws,
        ioreg_summary=ioreg_summary,
        diag_diff=diag_diff,
        allow_single_display=args.allow_single_display,
        frame_probe_available=frame_probe_available,
        require_frame_probe=is_suite,
        require_dual_display_frames=is_suite,
        is_once=is_once,
        route=args.route,
    )

    # Per-phase breakdown (always populated for --suite, or single tag otherwise)
    phase_names = sorted({
        *(f.get("phase", "run") for f in recorder.frames),
        *(w.get("phase", "run") for w in recorder.ws_rtts),
        *(s.get("phase", "run") for s in recorder.ioreg_samples),
    })
    per_phase: dict[str, Any] = {}
    for ph in phase_names:
        ph_frames = [f for f in recorder.frames if f.get("phase") == ph]
        ph_ws = [float(w["rtt_ms"]) for w in recorder.ws_rtts if w.get("phase") == ph and isinstance(w.get("rtt_ms"), (int, float))]
        ph_io = [s for s in recorder.ioreg_samples if s.get("phase") == ph]
        ph_elapsed = (phases_meta or {}).get(ph, {}).get("elapsed_s", elapsed_s)
        ph_disp = _compute_display_metrics(ph_frames, ph_elapsed)
        ph_io_sum = _compute_ioreg_summary(ph_io, args.logged_host_buf_mib, p0_inuse_mib, None)
        ph_ws_sum = summarize_nums(ph_ws)
        ph_status = "PASS"
        if ph in {"P1", "P2", "P3", "P4"} or not is_suite:
            ph_st_list = [dm["status"] for dm in ph_disp.values()]
            if ph_ws_sum["p99"] is not None:
                ph_st_list.append(
                    "PASS" if ph_ws_sum["p99"] <= WS_RTT_P99_MS_PASS
                    else "WARN" if ph_ws_sum["p99"] <= WS_RTT_P99_MS_FAIL
                    else "FAIL"
                )
            if ph_io_sum.get("samples", 0) > 0:
                if ph_io_sum["vram_eviction_wait_delta"] > 0 or ph_io_sum["pageout_bytes_delta"] > 0 or ph_io_sum["recovery_count_delta"] > 0:
                    ph_st_list.append("FAIL")
                if ph_io_sum["min_reclaimable_headroom_mib"] < HEADROOM_MIB_WARN:
                    ph_st_list.append("FAIL")
                elif ph_io_sum["min_reclaimable_headroom_mib"] < HEADROOM_MIB_PASS:
                    ph_st_list.append("WARN")
            if ph_st_list:
                ph_status = worst_status(*ph_st_list)
        per_phase[ph] = {
            "status": ph_status,
            "elapsed_s": round(ph_elapsed, 3),
            "per_display": ph_disp,
            "ws_rtt_ms": ph_ws_sum,
            "ioreg_samples": ph_io_sum.get("samples", 0),
            "peak_inuse_mib": ph_io_sum.get("peak_inuse_mib"),
            "min_reclaimable_headroom_mib": ph_io_sum.get("min_reclaimable_headroom_mib"),
            "max_ioreg_hw_wait_delta_ms": ph_io_sum.get("max_ioreg_hw_wait_delta_ms"),
            "vram_eviction_wait_delta": ph_io_sum.get("vram_eviction_wait_delta"),
            "pageout_bytes_delta": ph_io_sum.get("pageout_bytes_delta"),
            "recovery_count_delta": ph_io_sum.get("recovery_count_delta"),
            "meta": (phases_meta or {}).get(ph),
        }

    # Convenience top-level fields consumed directly by bench_matrix.py (Spec 06 §3.3)
    ws_summary = summarize_nums(active_ws)
    probe_gpu_cmds = [dm["max_gpu_cmd_ms"] for dm in per_display.values() if dm.get("max_gpu_cmd_ms") is not None]
    cmd_cands = [v for v in (max(probe_gpu_cmds) if probe_gpu_cmds else None, ioreg_summary.get("max_ioreg_hw_wait_delta_ms")) if v is not None]
    max_gpu_cmdbuf_ms = round(max(cmd_cands), 4) if cmd_cands else None

    return {
        "timestamp": utc_now_iso(),
        "platform": sys.platform,
        "mode": mode,
        "route": args.route,
        "phase_tag": args.phase_tag,
        "elapsed_s": round(elapsed_s, 3),
        "load_hz": args.load_hz,
        "steady_hz": args.steady_hz,
        "load_window_sec": args.load_window_sec,
        "ws_rtt_interval_ms": args.ws_rtt_ms,
        "ws_warmup_rtt_ms": ws_warmup_rtt_ms,
        "frame_probe_available": frame_probe_available,
        "metal_helper_status": helper_status,
        "helper_errors": recorder.helper_errors,
        "workload_returncode": workload_rc,
        "displays": displays,
        "hitch_ms_per_s_5k": per_display.get("5k", {}).get("hitch_ms_per_s"),
        "hitch_ms_per_s_1080p": per_display.get("1080p", {}).get("hitch_ms_per_s"),
        "ws_rtt_p99_ms": ws_summary["p99"],
        "max_gpu_cmdbuf_ms": max_gpu_cmdbuf_ms,
        "smoothness_gate": smoothness_gate,
        "per_display": per_display,
        "ws_rtt": ws_summary,
        "ioreg": ioreg_summary,
        "diagnostic_reports": diag_diff,
        "phases": per_phase,
        "checks": checks,
        "remediation": remediation,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Gate 3 Suite Runner (--suite p0-p5)
# ---------------------------------------------------------------------------

def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 600.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
        return resp.status, json.loads(body) if body.strip() else {}


def _build_exact_prompt(base_url: str, target_tokens: int) -> tuple[str, int]:
    unit = "The AMD Radeon Pro 5500 XT maintains smooth dual-display output across 5K Retina and 1080p monitors. "
    # Approximate (~22 tokens per unit) then trim/pad using /tokenize.
    est_reps = max(1, target_tokens // 18)
    prompt = unit * est_reps
    _, tok_resp = _http_json(f"{base_url}/tokenize", {"content": prompt}, timeout=60.0)
    tokens = tok_resp.get("tokens", [])
    if not tokens:
        return prompt, 0
    if len(tokens) < target_tokens:
        mult = math.ceil(target_tokens / len(tokens)) + 1
        prompt = unit * (est_reps * mult)
        _, tok_resp = _http_json(f"{base_url}/tokenize", {"content": prompt}, timeout=60.0)
        tokens = tok_resp.get("tokens", [])
    if len(tokens) > target_tokens:
        _, detok_resp = _http_json(f"{base_url}/detokenize", {"tokens": tokens[:target_tokens]}, timeout=60.0)
        prompt = detok_resp.get("content", prompt)
        return prompt, target_tokens
    return prompt, len(tokens)


def run_p0_p5_suite(
    args: argparse.Namespace,
    recorder: EventRecorder,
    ioreg_sampler: DualRateIoregSampler,
    stop_event: threading.Event,
) -> tuple[float | None, float | None, dict[str, Any]]:
    if not args.bin_dir or not args.model or not args.route:
        raise ValueError("--suite p0-p5 requires --route, --bin-dir, and --model")
    bin_dir = Path(args.bin_dir).resolve()
    server_bin = bin_dir / "llama-server"
    if not server_bin.is_file() or not os.access(server_bin, os.X_OK):
        raise FileNotFoundError(f"llama-server not executable: {server_bin}")
    model_path = Path(args.model).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"model not found: {model_path}")

    phases_meta: dict[str, Any] = {}
    p0_inuse_mib: float | None = None
    p5_final_inuse_mib: float | None = None

    # P0: Idle baseline
    log_err(f"Phase P0: idle baseline ({args.p0_sec:.1f}s @ {args.steady_hz} Hz ioreg)")
    recorder.set_phase("P0")
    ioreg_sampler.set_load_mode(False)
    t0 = time.monotonic()
    stop_event.wait(max(0.0, args.p0_sec))
    phases_meta["P0"] = {"elapsed_s": round(time.monotonic() - t0, 3)}
    p0_samples = [
        s["stats"]["inUseVidMemoryBytes"] / MIB
        for s in recorder.ioreg_samples
        if s.get("phase") == "P0" and "stats" in s
    ]
    if p0_samples:
        p0_inuse_mib = round(statistics.median(p0_samples), 2)
    elif args.p0_inuse_mib is not None:
        p0_inuse_mib = args.p0_inuse_mib

    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    existing_dyld = env.get("DYLD_LIBRARY_PATH", "")
    env["DYLD_LIBRARY_PATH"] = f"{bin_dir}:{existing_dyld}" if existing_dyld else str(bin_dir)
    if args.route == "a":
        env["GGML_VK_MAX_NODES_PER_SUBMIT"] = str(args.vk_max_nodes)
    elif args.route == "b":
        env["TOSH_FA_AMD"] = "1"

    server_cmd = [
        str(server_bin),
        "-m", str(model_path),
        "-ot", "token_embd.weight=CPU",
        "-ngl", "99",
        "-fa", "on",
        "-c", str(args.ctx),
        "-ctk", args.ctk,
        "-ctv", args.ctv,
        "-b", str(args.batch),
        "-ub", str(args.ub),
        "-t", str(args.threads),
        "--host", "127.0.0.1",
        "--port", str(port),
    ]

    server_proc: subprocess.Popen[str] | None = None
    try:
        # P1: Model load + sched_reserve (10 Hz ioreg)
        log_err(f"Phase P1: launching llama-server ({args.load_hz} Hz ioreg): {' '.join(server_cmd)}")
        recorder.set_phase("P1")
        ioreg_sampler.set_load_mode(True)
        t1 = time.monotonic()
        server_proc = subprocess.Popen(
            server_cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        ready = False
        while not stop_event.is_set():
            if server_proc.poll() is not None:
                err_tail = (server_proc.stderr.read() if server_proc.stderr else "")[-1200:]
                raise RuntimeError(f"llama-server exited early ({server_proc.returncode}): {err_tail}")
            try:
                status, body = _http_json(f"{base_url}/health", timeout=2.0)
                if status == 200 and body.get("status") in (None, "ok"):
                    ready = True
                    break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
                pass
            time.sleep(0.25)
        phases_meta["P1"] = {"elapsed_s": round(time.monotonic() - t1, 3), "ready": ready}
        ioreg_sampler.set_load_mode(False)
        if not ready or stop_event.is_set():
            return p0_inuse_mib, p5_final_inuse_mib, phases_meta

        # P2: 16,384-token prefill
        prompt_16k, n_16k = _build_exact_prompt(base_url, 16384)
        log_err(f"Phase P2: prefill {n_16k} tokens (play 1080p60 on external + drag window on 5K)")
        recorder.set_phase("P2")
        t2 = time.monotonic()
        _http_json(
            f"{base_url}/completion",
            {"prompt": prompt_16k, "n_predict": 1, "cache_prompt": False, "temperature": 0.0},
            timeout=900.0,
        )
        phases_meta["P2"] = {"elapsed_s": round(time.monotonic() - t2, 3), "prompt_tokens": n_16k}

        if stop_event.is_set():
            return p0_inuse_mib, p5_final_inuse_mib, phases_meta

        # P3: 1,024-token decode
        log_err("Phase P3: 1,024-token decode")
        recorder.set_phase("P3")
        t3 = time.monotonic()
        _http_json(
            f"{base_url}/completion",
            {
                "prompt": "Write a detailed technical analysis of GPU command buffer scheduling on macOS.",
                "n_predict": 1024,
                "ignore_eos": True,
                "cache_prompt": False,
                "temperature": 0.0,
            },
            timeout=900.0,
        )
        phases_meta["P3"] = {"elapsed_s": round(time.monotonic() - t3, 3), "n_predict": 1024}

        if stop_event.is_set():
            return p0_inuse_mib, p5_final_inuse_mib, phases_meta

        # P4: 3 rounds of (4,096 prefill + 512 decode)
        prompt_4k, n_4k = _build_exact_prompt(base_url, 4096)
        log_err(
            f"Phase P4: 3 rounds of ({n_4k} prefill + 512 decode). "
            "Trigger Mission Control + drag 5K window + play 1080p60 video on 2460G5."
        )
        recorder.set_phase("P4")
        t4 = time.monotonic()
        for r in range(3):
            if stop_event.is_set():
                break
            _http_json(
                f"{base_url}/completion",
                {"prompt": prompt_4k, "n_predict": 1, "cache_prompt": False, "temperature": 0.0},
                timeout=600.0,
            )
            _http_json(
                f"{base_url}/completion",
                {
                    "prompt": f"Round {r + 1}: Explain virtual memory paging in graphics drivers.",
                    "n_predict": 512,
                    "ignore_eos": True,
                    "cache_prompt": False,
                    "temperature": 0.0,
                },
                timeout=600.0,
            )
        phases_meta["P4"] = {"elapsed_s": round(time.monotonic() - t4, 3), "rounds": 3, "prompt_tokens": n_4k}
    finally:
        ioreg_sampler.set_load_mode(False)
        if server_proc is not None and server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                server_proc.kill()
                server_proc.wait(timeout=5.0)

    # P5: Unload / post-unload VRAM reclamation
    log_err(f"Phase P5: post-unload monitor ({args.p5_sec:.1f}s @ {args.steady_hz} Hz ioreg)")
    recorder.set_phase("P5")
    t5 = time.monotonic()
    stop_event.wait(max(0.0, args.p5_sec))
    phases_meta["P5"] = {"elapsed_s": round(time.monotonic() - t5, 3)}
    p5_samples = [
        s["stats"]["inUseVidMemoryBytes"] / MIB
        for s in recorder.ioreg_samples
        if s.get("phase") == "P5" and "stats" in s
    ]
    if p5_samples:
        p5_final_inuse_mib = round(p5_samples[-1], 2)

    return p0_inuse_mib, p5_final_inuse_mib, phases_meta


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Dual-display smoothness & GPU spillover probe (macOS Navi 14, stdlib only)"
    )
    p.add_argument("--out", type=Path, default=None, help="JSONL event log output path")
    p.add_argument("--summary", type=Path, default=None, help="JSON summary output path")
    p.add_argument("--duration", type=float, default=0.0, help="Seconds to run (0 = until SIGTERM/SIGINT)")
    p.add_argument("--once", action="store_true", help="Single snapshot (displays + ioreg + WS RTT + DiagnosticReports)")
    p.add_argument("--phase-tag", default="run", help="Phase label attached to recorded events")
    p.add_argument("--load-hz", type=float, default=10.0, help="ioreg sample rate during load window / P1 (Hz)")
    p.add_argument("--steady-hz", type=float, default=1.0, help="ioreg sample rate in steady state (Hz)")
    p.add_argument("--load-window-sec", type=float, default=15.0, help="Initial high-rate ioreg window (s)")
    p.add_argument("--ws-rtt-ms", type=float, default=50.0, help="CGWindowListCopyWindowInfo RTT sample period (ms)")
    p.add_argument("--suite", choices=["p0-p5"], default=None, help="Run full 6-phase Gate 3 suite")
    p.add_argument("--route", choices=["a", "b"], default=None, help="Route under test (a=Vulkan, b=Metal)")
    p.add_argument("--bin-dir", type=Path, default=None, help="Directory with llama-server (--suite p0-p5)")
    p.add_argument("--model", type=Path, default=None, help="GGUF model path (--suite p0-p5)")
    p.add_argument("--ctk", default="q8_0", help="Key cache type (--suite p0-p5)")
    p.add_argument("--ctv", default="q4_0", help="Value cache type (--suite p0-p5)")
    p.add_argument("--ub", type=int, default=256, help="Ubatch size (--suite p0-p5)")
    p.add_argument("--ctx", type=int, default=17408, help="Context size (--suite p0-p5)")
    p.add_argument("--batch", type=int, default=2048, help="Batch size (--suite p0-p5)")
    p.add_argument("--threads", type=int, default=8, help="CPU threads (--suite p0-p5)")
    p.add_argument("--vk-max-nodes", type=int, default=100, help="Route A GGML_VK_MAX_NODES_PER_SUBMIT")
    p.add_argument("--p0-sec", type=float, default=60.0, help="P0 idle baseline duration (s)")
    p.add_argument("--p5-sec", type=float, default=60.0, help="P5 post-unload duration (s)")
    p.add_argument("--p0-inuse-mib", type=float, default=None, help="External P0 baseline inUseVidMemoryBytes (MiB)")
    p.add_argument("--logged-host-buf-mib", type=float, default=467.05, help="Logged CPU-pinned host buffer size (MiB)")
    p.add_argument("--allow-single-display", action="store_true", help="Permit fewer than 2 online displays")
    p.add_argument("--compile-only", action="store_true", help="Compile tools/display_metal_probe.swift and exit")
    p.add_argument("--no-metal-helper", action="store_true", help="Skip Swift CAMetalLayer helper; use ctypes WS RTT + ioreg")
    p.add_argument("--workload", default=None, help="Optional workload command to run while probing")
    args = p.parse_args(argv)
    if args.duration < 0:
        p.error("--duration must be >= 0")
    if args.load_hz <= 0 or args.steady_hz <= 0:
        p.error("--load-hz and --steady-hz must be > 0")
    if args.ws_rtt_ms < 10.0:
        p.error("--ws-rtt-ms must be >= 10")
    return args


def _emit_summary(summary: dict[str, Any], summary_path: Path | None) -> int:
    text = json.dumps(summary, indent=2) + "\n"
    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    sys.stdout.flush()
    return EXIT_CODES[summary["verdict"]]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if sys.platform != "darwin":
        summary = {
            "timestamp": utc_now_iso(),
            "platform": sys.platform,
            "verdict": "FAIL",
            "checks": [{"name": "platform", "status": "FAIL", "value": sys.platform, "threshold": "darwin"}],
            "error": "macOS only",
        }
        return _emit_summary(summary, args.summary)

    if args.compile_only:
        ok, status = compile_swift_helper(force=True)
        out = {
            "timestamp": utc_now_iso(),
            "mode": "compile-only",
            "swift_src": str(SWIFT_HELPER_SRC),
            "helper_bin": str(SWIFT_HELPER_BIN),
            "status": status,
            "verdict": "PASS" if ok else "FAIL",
        }
        return _emit_summary(out, args.summary)

    cg: CoreGraphicsClient | None = None
    try:
        cg = CoreGraphicsClient()
    except OSError as exc:
        log_err(f"CoreGraphics ctypes load failed: {exc}")

    displays = get_active_displays(cg)
    diag_before = snapshot_diagnostic_reports()
    recorder = EventRecorder(args.out, initial_phase="once" if args.once else args.phase_tag)

    # --once mode: fast single snapshot
    if args.once:
        t0 = time.monotonic()
        io_sample = sample_ioreg()
        recorder.record(io_sample)
        ws_warmup_ms: float | None = None
        if cg is not None:
            warm_ms, _ = cg.measure_ws_rtt_ms()
            ws_warmup_ms = round(warm_ms, 3)
            rtt_ms, ok = cg.measure_ws_rtt_ms()
            recorder.record({
                "type": "ws_rtt",
                "ts": time.time(),
                "rtt_ms": round(rtt_ms, 4),
                "ok": ok,
                "source": "ctypes",
            })
        elapsed_s = time.monotonic() - t0
        diag_after = snapshot_diagnostic_reports()
        diag_diff = diff_diagnostic_reports(diag_before, diag_after)
        recorder.close()
        summary = build_summary(
            mode="once",
            recorder=recorder,
            elapsed_s=elapsed_s,
            displays=displays,
            diag_diff=diag_diff,
            args=args,
            frame_probe_available=False,
            helper_status="skipped_once",
            ws_warmup_rtt_ms=ws_warmup_ms,
            p0_inuse_mib=args.p0_inuse_mib,
        )
        return _emit_summary(summary, args.summary)

    # Prepare Swift CAMetalLayer helper (if present and enabled)
    use_swift = False
    helper_status = "disabled"
    if not args.no_metal_helper:
        if SWIFT_HELPER_SRC.exists():
            ok, helper_status = compile_swift_helper(force=False)
            if ok:
                use_swift = True
            else:
                log_err(f"Swift helper compile failed ({helper_status}); falling back to ctypes WS RTT + ioreg")
        else:
            helper_status = "source_missing"
            log_err(
                f"Swift helper {SWIFT_HELPER_SRC} not found; running stdlib ctypes "
                "WindowServer RTT + ioreg + DiagnosticReports mode (no CAMetalLayer presentedTime frames)."
            )

    # Fail fast before launching workload/suite if dual displays are required and absent
    if not args.allow_single_display and displays["count"] < 2:
        log_err(f"Dual displays required but only {displays['count']} online: {displays['names']}")
        diag_diff = diff_diagnostic_reports(diag_before, snapshot_diagnostic_reports())
        recorder.close()
        summary = build_summary(
            mode="suite" if args.suite else "probe",
            recorder=recorder,
            elapsed_s=0.0,
            displays=displays,
            diag_diff=diag_diff,
            args=args,
            frame_probe_available=use_swift,
            helper_status=helper_status,
            ws_warmup_rtt_ms=None,
            p0_inuse_mib=args.p0_inuse_mib,
        )
        return _emit_summary(summary, args.summary)

    stop_event = threading.Event()

    def _handle_sig(_sig: int, _frame: Any) -> None:
        stop_event.set()

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    helper: SwiftHelperRunner | None = None
    ws_thread: WindowServerRttThread | None = None
    workload_proc: subprocess.Popen[bytes] | None = None
    ioreg_sampler = DualRateIoregSampler(
        recorder=recorder,
        stop_event=stop_event,
        load_hz=args.load_hz,
        steady_hz=args.steady_hz,
        load_window_sec=0.0 if args.suite else args.load_window_sec,
    )

    p0_inuse_mib = args.p0_inuse_mib
    p5_final_inuse_mib: float | None = None
    phases_meta: dict[str, Any] | None = None
    t_start = time.monotonic()
    suite_error: str | None = None

    try:
        ioreg_sampler.start()

        if use_swift:
            helper = SwiftHelperRunner(
                recorder=recorder,
                duration_s=0.0 if args.suite else args.duration,
                allow_single_display=args.allow_single_display,
            )
            helper.start()
            # If the Swift helper hasn't emitted ws_rtt within 1.0 s (or exits), spin up ctypes fallback.
            if not helper.saw_ws_rtt.wait(1.0):
                if helper.poll() is not None:
                    log_err(f"Swift helper exited early (rc={helper.poll()}); falling back to ctypes WS RTT")
                    use_swift = False
                    helper_status = f"exited_early_rc_{helper.poll()}"
                if cg is not None and not stop_event.is_set():
                    ws_thread = WindowServerRttThread(
                        cg,
                        recorder,
                        stop_event,
                        interval_ms=args.ws_rtt_ms,
                        yield_event=helper.saw_ws_rtt if use_swift else None,
                    )
                    ws_thread.start()
        elif cg is not None:
            ws_thread = WindowServerRttThread(cg, recorder, stop_event, interval_ms=args.ws_rtt_ms)
            ws_thread.start()

        if args.workload:
            argv_w = shlex.split(args.workload)
            if not argv_w:
                raise ValueError("empty --workload command")
            workload_proc = subprocess.Popen(argv_w, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        if args.suite == "p0-p5":
            p0_inuse_mib, p5_final_inuse_mib, phases_meta = run_p0_p5_suite(
                args, recorder, ioreg_sampler, stop_event
            )
        else:
            while not stop_event.is_set():
                if args.duration > 0 and (time.monotonic() - t_start) >= args.duration:
                    break
                if workload_proc is not None and workload_proc.poll() is not None:
                    break
                if helper is not None and args.duration == 0 and workload_proc is None and helper.poll() is not None:
                    break
                stop_event.wait(0.05)
    except Exception as exc:
        suite_error = str(exc)
        log_err(f"Probe error: {suite_error}")
    finally:
        stop_event.set()
        if workload_proc is not None and workload_proc.poll() is None:
            workload_proc.terminate()
            try:
                workload_proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                workload_proc.kill()
                workload_proc.wait(timeout=5.0)
        if helper is not None:
            helper.stop(timeout=5.0)
        ioreg_sampler.join(timeout=3.0)
        if ws_thread is not None:
            ws_thread.join(timeout=2.0)
        elapsed_s = time.monotonic() - t_start
        diag_after = snapshot_diagnostic_reports()
        diag_diff = diff_diagnostic_reports(diag_before, diag_after)
        recorder.close()

    summary = build_summary(
        mode="suite" if args.suite else "probe",
        recorder=recorder,
        elapsed_s=elapsed_s,
        displays=displays,
        diag_diff=diag_diff,
        args=args,
        frame_probe_available=use_swift,
        helper_status=helper_status,
        ws_warmup_rtt_ms=ws_thread.warmup_rtt_ms if ws_thread is not None else None,
        p0_inuse_mib=p0_inuse_mib,
        p5_final_inuse_mib=p5_final_inuse_mib,
        phases_meta=phases_meta,
        workload_rc=workload_proc.returncode if workload_proc is not None else None,
    )
    if suite_error is not None:
        summary["error"] = suite_error
        summary["verdict"] = "FAIL"
        summary["checks"].append({"name": "probe_execution", "status": "FAIL", "value": suite_error, "threshold": "no exception"})
    return _emit_summary(summary, args.summary)


if __name__ == "__main__":
    raise SystemExit(main())
