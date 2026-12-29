#!/usr/bin/env python3
"""Write a synthetic Navi 14 ioreg plist with ample reclaimable VRAM."""
import plistlib
import sys
from pathlib import Path

MIB = 1024 * 1024


def main() -> int:
    dest = Path(sys.argv[1])
    in_use_mib = float(sys.argv[2]) if len(sys.argv) > 2 else 1800.0
    free_mib = float(sys.argv[3]) if len(sys.argv) > 3 else 5900.0
    orphan_reuse_mib = float(sys.argv[4]) if len(sys.argv) > 4 else 300.0
    data = [
        {
            "IOClass": "AMDRadeonX6000_AMDNavi14GraphicsAccelerator",
            "PerformanceStatistics": {
                "inUseVidMemoryBytes": int(in_use_mib * MIB),
                "vramFreeBytes": int(free_mib * MIB),
                "orphanedReusableVidMemoryBytes": int(orphan_reuse_mib * MIB),
                "orphanedNonReusableVidMemoryBytes": 0,
                "vramEvictionWaitTime": 0,
                "texturePageOutBytes": 0,
                "ioSurfacePageOutBytes": 0,
                "surfaceBufferPageOutBytes": 0,
                "recoveryCount": 0,
                "Temperature(C)": 55,
            },
        }
    ]
    dest.write_bytes(plistlib.dumps(data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
