#!/bin/bash
set -euo pipefail
[[ $# == 1 && "$1" =~ ^(eight|down|gate)$ ]]
cpu=$(awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
[[ "$cpu" =~ ^[0-9]+$ ]]
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json
export VK_ICD_FILENAMES="$VK_DRIVER_FILES" LP_NUM_THREADS=1 MESA_SHADER_CACHE_DISABLE=true
export N2_MODULE_DIR="$(pwd -P)" N2_WAVE_COMPARE=linux-t078-v1
test -r "$VK_DRIVER_FILES"
/usr/bin/sha256sum count.spv tb.spv
g++ -I. -std=c++17 -O2 -fno-fast-math -ffp-contract=off compare.cpp -l:libvulkan.so.1 -l:libcrypto.so.3 -o compare
./compare "$1"
