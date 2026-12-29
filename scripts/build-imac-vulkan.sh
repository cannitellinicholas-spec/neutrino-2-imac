#!/usr/bin/env bash
# Build patched llama.cpp v1.1.1 (1579b0254) with Vulkan/MoltenVK + RDNA1 (gfx1012) optimizations.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# Keep the default and both comparison builds independent.
suffix=""
if [[ -n "${LLAMA_IMAC_ADDRESS+x}" ]]; then
  case "$LLAMA_IMAC_ADDRESS" in
    0) suffix="-baseline" ;;
    1) suffix="-address" ;;
    *) echo 'LLAMA_IMAC_ADDRESS must be 0, 1 or unset' >&2; exit 1 ;;
  esac
fi
SRC_DIR="${LLAMA_CPP_SRC_DIR:-$ROOT/build/llama.cpp-src$suffix}"
BUILD_DIR="${LLAMA_CPP_BUILD_DIR:-$ROOT/build/llama.cpp-vulkan$suffix}"
JOBS="${JOBS:-1}"
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo 'JOBS must be a positive integer' >&2; exit 1; }

if ! command -v cmake >/dev/null 2>&1; then
  echo "ERROR: cmake not found. Install via: brew install cmake ninja" >&2
  exit 1
fi
if ! command -v glslc >/dev/null 2>&1; then
  echo "ERROR: glslc not found. Install the LunarG Vulkan SDK (with MoltenVK >= 1.4.2) and source setup-env.sh." >&2
  exit 1
fi
if [[ -z "${VULKAN_SDK:-}" ]]; then
  echo "WARNING: VULKAN_SDK is not set. Ensure MoltenVK >= 1.4.2 headers/libs are discoverable by CMake." >&2
fi
python3 "$SCRIPT_DIR/prepare-imac.py" "$SRC_DIR" --build-dir "$BUILD_DIR"

GEN_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  GEN_ARGS=(-G Ninja)
fi

echo "=== Configuring CMake (Vulkan/MoltenVK ON, Metal OFF, Release) ==="
cmake -S "$SRC_DIR" -B "$BUILD_DIR" ${GEN_ARGS[@]+"${GEN_ARGS[@]}"} \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DGGML_METAL=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON

echo "=== Building targets (-j$JOBS) ==="
cmake --build "$BUILD_DIR" \
  --target llama-server llama-cli llama-completion llama-bench test-backend-ops \
  -j"$JOBS"

echo "=== Done ==="
echo "Binaries: $BUILD_DIR/bin"
printf 'export NEUTRINO2_ROUTE_A_BIN=%q\n' "$BUILD_DIR/bin"
echo "./run-neutrino2-imac.sh check-vram --route a"
