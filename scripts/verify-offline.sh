#!/usr/bin/env bash
# These checks never start a model or require a listening server.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
bash -n run-neutrino2-imac.sh
python3 tests/test_launcher.py
python3 -m unittest discover -s tools/identity
python3 -m unittest discover -s tools/stream
(cd benchmarks/linux-vulkan && python3 replay.py && python3 test_replay.py)
