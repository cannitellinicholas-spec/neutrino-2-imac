"""Reject missing rows, swapped labels, impossible durations and failed runs."""
from pathlib import Path
import runpy

root = Path(__file__).resolve().parent
check = runpy.run_path(str(root/"replay.py"))["summarize"]
rejected = 0
for device in ["box", "server"]:
    lines = (root/"logs"/(device+".txt")).read_text().splitlines()
    check(lines)
    faults = [lines+["extra"]]
    for i, line in enumerate(lines):
        faults.append(lines[:i]+lines[i+1:])
        if line.startswith("SAMPLE"):
            f = line.split()
            for j, invalid in [(1, "unknown"), (2, "2"), (4, str(1-int(f[4]))), (6, "0")]:
                faults.append(lines[:i]+[" ".join(f[:j]+[invalid]+f[j+1:])]+lines[i+1:])
        else:
            faults.append(lines[:i]+["FAIL "+line]+lines[i+1:])
    for fault in faults:
        try:
            check(fault)
        except (AssertionError, StopIteration, ValueError):
            rejected += 1
        else:
            raise AssertionError("altered trace accepted")
print("PASS rejected", rejected, "altered Vulkan traces")
