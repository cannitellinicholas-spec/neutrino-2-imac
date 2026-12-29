"""Ensure missing or malformed observations cannot be reported as a pass."""
from pathlib import Path
import copy
import json
import runpy

root = Path(__file__).resolve().parent
check = runpy.run_path(str(root/"replay.py"))["summarize"]
rejected = 0
for device in ["imac", "box", "server"]:
    original = json.loads((root/"logs"/(device+".json")).read_bytes())
    check(original)
    faults = []
    for key in set(original)-{"sizes"}:
        faults.append(dict(original, **{key: original[key]-1}))
    for size in range(2):
        for key, wrong in (("rows", 0), ("batch", 8), ("bytes_per_verification", [0, 0]),
                           ("saves", [1, 1]), ("paired_batch_ns", [])):
            v = copy.deepcopy(original)
            v["sizes"][size][key] = wrong
            faults.append(v)
        for i in range(12):
            v = copy.deepcopy(original)
            v["sizes"][size]["paired_batch_ns"][i][i%2] = 0
            faults.append(v)
    for fault in faults:
        try:
            check(fault)
        except AssertionError:
            rejected += 1
        else:
            raise AssertionError("altered trace accepted")
print("PASS rejected", rejected, "altered sampler traces")
