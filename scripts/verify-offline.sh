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
bash -n scripts/start-neutrino2-imac
python3 tests/test_readiness_guards.py
python3 tests/test_eval_and_receipts.py
python3 -I -S -B -m unittest discover -s tests -p test_bench_client_v104.py
python3 -I -S -B docs/agy/render.py --check
for bench in linux-address sampler; do
    (cd "benchmarks/$bench" && python3 -I -S -B replay.py && python3 -I -S -B test_replay.py)
done
(cd benchmarks/radeon-experts && python3 -I -S -B replay.py && python3 -I -S -B test_replay.py)
python3 -I -S -B tests/test_imac_variants.py
(cd benchmarks/radeon-address && python3 -I -S -B replay.py)
