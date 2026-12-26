#!/usr/bin/env bash
# Build patched llama.cpp v1.1.1 (1579b0254) with Vulkan/MoltenVK + RDNA1 (gfx1012) optimizations.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SRC_DIR="${LLAMA_CPP_SRC_DIR:-$ROOT/build/llama.cpp-src}"
BUILD_DIR="${LLAMA_CPP_BUILD_DIR:-$ROOT/build/llama.cpp-vulkan}"
PATCH_FILE="$ROOT/patches/imac-rdna1-moltenvk.patch"
BASE_COMMIT="1579b0254"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 8)}"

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
[[ -f "$PATCH_FILE" ]] || { echo "ERROR: patch not found: $PATCH_FILE" >&2; exit 1; }

if [[ ! -d "$SRC_DIR/.git" ]]; then
  mkdir -p "$(dirname "$SRC_DIR")"
  echo "=== Cloning ggml-org/llama.cpp @ v1.1.1 ($BASE_COMMIT) ==="
  git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git "$SRC_DIR"
  git -C "$SRC_DIR" fetch --depth 1 origin "$BASE_COMMIT"
  git -C "$SRC_DIR" checkout --detach "$BASE_COMMIT"
fi

if [[ ! -f "$SRC_DIR/.neutrino2-imac-patched" ]]; then
  echo "=== Applying patches/imac-rdna1-moltenvk.patch ==="
  git -C "$SRC_DIR" apply --check "$PATCH_FILE"
  git -C "$SRC_DIR" apply "$PATCH_FILE"
  touch "$SRC_DIR/.neutrino2-imac-patched"
else
  echo "=== Patch already applied in $SRC_DIR ==="
fi

GEN_ARGS=()
if command -v ninja >/dev/null 2>&1; then
  GEN_ARGS=(-G Ninja)
fi

echo "=== Configuring CMake (Vulkan/MoltenVK ON, Metal OFF, Release) ==="
cmake -S "$SRC_DIR" -B "$BUILD_DIR" "${GEN_ARGS[@]}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DGGML_METAL=OFF

echo "=== Building targets (-j$JOBS) ==="
cmake --build "$BUILD_DIR" \
  --target llama-server llama-cli llama-completion llama-bench test-backend-ops \
  -j"$JOBS"

echo "=== Done ==="
echo "Binaries: $BUILD_DIR/bin"
echo "Next: ./run-neutrino2-imac.sh check-vram && ./run-neutrino2-imac.sh serve --watchdog"
