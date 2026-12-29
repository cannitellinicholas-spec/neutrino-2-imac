#!/usr/bin/env python3
"""Recording stub used in place of llama-server. Never loads a model."""
import json
import os
import sys
from pathlib import Path

out = os.environ.get("NEUTRINO2_STUB_ARGV_OUT", "").strip()
if not out:
    sys.stderr.write("ERROR: NEUTRINO2_STUB_ARGV_OUT is required for the recording stub\n")
    sys.exit(2)

# Refuse to look like a successful model server.
payload = {
    "argv": sys.argv,
    "executable": sys.argv[0] if sys.argv else "",
    "pid": os.getpid(),
}
Path(out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
sys.stderr.write("RECORDING_STUB: captured argv; exiting without model load\n")
sys.exit(0)
