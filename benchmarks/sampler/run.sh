#!/bin/bash
set -euo pipefail
[[ $# == 1 && "$1" == "sampler" ]]
"${CXX:-g++}" -I. -std=c++17 -O2 -fno-fast-math -ffp-contract=off -UNDEBUG benchmark.cpp -o compare
./compare
