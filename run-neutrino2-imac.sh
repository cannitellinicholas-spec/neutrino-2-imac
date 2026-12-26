#!/usr/bin/env bash
# Turnkey production launcher for Neutrino-2 Mini (inkling2_loop) on 2020 27" iMac
# (AMD Radeon Pro 5500 XT 8 GB, Navi 14 0x1002:0x7340, dual displays active).
#
# Bash 3.2 compatible (macOS default /bin/bash).
# Spec: specs/06-test-oracle-and-benchmark-harness.md Section 5.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$SCRIPT_DIR"

# Portable defaults (override with NEUTRINO2_ROUTE_A_BIN, NEUTRINO2_ROUTE_B_BIN, FERMION_MODEL_DIR)
if [[ -d "$ROOT/build/llama.cpp-vulkan/bin" ]]; then
  DEFAULT_ROUTE_A_BIN="$ROOT/build/llama.cpp-vulkan/bin"
else
  DEFAULT_ROUTE_A_BIN="$ROOT/worktrees/route-a-vulkan/build/bin"
fi
ROUTE_A_BIN="${NEUTRINO2_ROUTE_A_BIN:-$DEFAULT_ROUTE_A_BIN}"
ROUTE_B_BIN="${NEUTRINO2_ROUTE_B_BIN:-$ROOT/build/toshllm-metal/bin}"
WINNER_JSON="$ROOT/artifacts/winner.json"
MODEL_DIR="${FERMION_MODEL_DIR:-$HOME/.fermion/models}"
if [[ -f "$MODEL_DIR/neutrino-2-packed.gguf" ]]; then
  DEFAULT_MODEL="$MODEL_DIR/neutrino-2-packed.gguf"
elif [[ -f "$ROOT/artifacts/neutrino-2-packed.gguf" ]]; then
  DEFAULT_MODEL="$ROOT/artifacts/neutrino-2-packed.gguf"
else
  DEFAULT_MODEL="$MODEL_DIR/neutrino-2-packed.gguf"
fi
if [[ -f "$MODEL_DIR/neutrino-2-draft.gguf" ]]; then
  DEFAULT_DRAFT_MODEL="$MODEL_DIR/neutrino-2-draft.gguf"
elif [[ -f "$ROOT/artifacts/neutrino-2-draft.gguf" ]]; then
  DEFAULT_DRAFT_MODEL="$ROOT/artifacts/neutrino-2-draft.gguf"
else
  DEFAULT_DRAFT_MODEL="$MODEL_DIR/neutrino-2-draft.gguf"
fi
WATCHDOG_PY="$ROOT/tools/vram_watchdog.py"

# Defaults
MODE="serve"
MODE_SET=0
ROUTE="auto"
KV="q4_0/q4_0"
CTX="16384"
UB=""
BATCH="512"
THREADS="8"
HOST="127.0.0.1"
PORT="8090"
MODEL="$DEFAULT_MODEL"
DRAFT_N="3"
DRAFT_MODEL="$DEFAULT_DRAFT_MODEL"
DRAFT_UB="64"
SPEC_TYPE="ngram-mod,draft-dspark"
DRAFT_KV="q4_0/q4_0"
DRAFT_KV_EXPLICIT=1
VK_MAX_NODES="100"
WATCHDOG=0
FORCE=0
DRY_RUN=0
EXTRA_ARGS=()

usage() {
  cat <<'EOF'
Usage: ./run-neutrino2-imac.sh [mode] [options] [-- <extra llama args>]

Modes:
  serve       (default) Launch llama-server (OpenAI API + Web UI on http://127.0.0.1:8090)
  cli         Launch interactive llama-cli chat session
  completion  Launch single-shot llama-completion (no speculative drafter flags)
  bench       Run quick sanity llama-bench (pp512, tg128; no -c or drafter flags)
  check-vram  Run pre-flight ioreg VRAM check and print budget table, then exit 0/1

Options:
  --route {a|b|auto}       a = Route A Vulkan (MoltenVK)
                           b = Route B Metal (ToshLLM, exports TOSH_FA_AMD=1)
                           auto = read artifacts/winner.json (fallback: a if built else b)
                           (default: auto)
  --kv <ctk>/<ctv>         KV cache pair (default: q4_0/q4_0; standard: q4_0/q4_0,
                           q8_0/q4_0, q8_0/q8_0, f16/f16@<=4096; single value expands)
  --ctx <int>              Context window size (default: 16384; max safe Q4/Q8 KV: 17408)
  --ub <int>               Ubatch size (default: route-optimal — 256 Route A, 128 Route B)
  --batch <int>            Logical batch size (default: 512)
  --threads <int>          CPU threads for token_embd & host ops (default: 8)
  --host <addr>            Server bind address (default: 127.0.0.1)
  --port <int>             Server bind port (default: 8090)
  --model <path>           Override packed GGUF path
                           (default: $FERMION_MODEL_DIR/neutrino-2-packed.gguf)
  --draft-n <int>          Draft tokens max via --spec-draft-n-max; 0 disables drafter
                           (default: 3, drafter ON for serve/cli)
  --draft-model <path>     Draft GGUF path (default: $FERMION_MODEL_DIR/neutrino-2-draft.gguf)
  --draft-ub <int>         Draft ubatch via --spec-draft-n-ubatch (default: 64)
  --spec-type <types>      Speculative decoding types via --spec-type
                           (default: ngram-mod,draft-dspark)
  --draft-kv <ctkd>/<ctvd> Optional draft KV cache pair via -ctkd/-ctvd (default: q4_0/q4_0)
  --vk-max-nodes <int>     Route A only: export GGML_VK_MAX_NODES_PER_SUBMIT (default: 100)
  --watchdog               Run tools/vram_watchdog.py in background and print summary on exit
  --dry-run                Validate, run pre-flight VRAM check, print command, and exit 0
  --force, --force-unsafe  Bypass pre-flight VRAM / F16>4096 refusals (prints WARNING)
  -h, --help               Show this help and exit

Mandatory runtime invariants:
  - Always passes -ot token_embd.weight=CPU -ngl 99 -fa on (-fa 1 for llama-bench)
  - Exports TOSH_FA_AMD=1 for Route B and GGML_VK_MAX_NODES_PER_SUBMIT for Route A
  - Drafter ON by default (--draft-n 3): -md .../neutrino-2-draft.gguf -ngld 99
    --spec-type ngram-mod,draft-dspark --spec-draft-n-ubatch 64 --spec-draft-n-max <N>
  - Pre-flight plistlib ioreg check on AMDRadeonX6000_AMDNavi14GraphicsAccelerator
    refuses F16 KV at ctx > 4096, est delta > 5450 MiB, or projected headroom < 256 MiB
    unless --force / --force-unsafe is supplied.
EOF
}

die()  { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
info() { printf '%s\n' "$*" >&2; }
is_uint() { [[ "$1" =~ ^[0-9]+$ ]]; }

require_val() {
  local flag="$1" remaining="$2"
  (( remaining >= 2 )) || die "$flag requires a value"
}

find_python3() {
  if [[ -x "/usr/local/bin/python3" ]]; then
    printf '%s\n' "/usr/local/bin/python3"
  else
    command -v python3 || true
  fi
}

normalize_kv_pair() {
  local raw="$1" label="$2" ctk ctv
  if [[ "$raw" == */* ]]; then
    ctk="${raw%%/*}"
    ctv="${raw#*/}"
    [[ "$ctv" != */* ]] || die "$label must be <type> or <ctk>/<ctv>: $raw"
  else
    ctk="$raw"
    ctv="$raw"
  fi
  case "$ctk" in
    q4_0|q8_0|f16) ;;
    *) die "unsupported K cache type in $label: $ctk (allowed: q4_0, q8_0, f16)" ;;
  esac
  case "$ctv" in
    q4_0|q8_0|f16) ;;
    *) die "unsupported V cache type in $label: $ctv (allowed: q4_0, q8_0, f16)" ;;
  esac
  printf '%s/%s\n' "$ctk" "$ctv"
}

resolve_route() {
  local requested="$1" winner=""
  if [[ "$requested" == "a" || "$requested" == "b" ]]; then
    printf '%s\n' "$requested"
    return 0
  fi
  if [[ -f "$WINNER_JSON" ]]; then
    winner="$("$PYTHON" - "$WINNER_JSON" <<'PY'
import json, sys
try:
    data = json.load(open(sys.argv[1], "r", encoding="utf-8"))
except Exception:
    sys.exit(0)
if isinstance(data, dict):
    for key in ("winner", "route", "winning_route"):
        val = data.get(key)
        if isinstance(val, str):
            norm = val.strip().lower()
            if norm in ("a", "route-a", "route_a", "vulkan", "route-a-vulkan"):
                print("a")
                sys.exit(0)
            if norm in ("b", "route-b", "route_b", "metal", "route-b-metal"):
                print("b")
                sys.exit(0)
PY
)"
    if [[ "$winner" == "a" || "$winner" == "b" ]]; then
      printf '%s\n' "$winner"
      return 0
    fi
    warn "could not determine winning route from $WINNER_JSON; using fallback"
  fi
  if [[ -x "$ROUTE_A_BIN/llama-server" ]]; then
    printf 'a\n'
  elif [[ -x "$ROUTE_B_BIN/llama-server" ]]; then
    printf 'b\n'
  else
    printf 'a\n'
  fi
}

# Parse arguments
while [[ $# -gt 0 ]]; do
  case "$1" in
    serve|cli|completion|bench|check-vram)
      if (( MODE_SET == 0 )); then
        MODE="$1"
        MODE_SET=1
        shift
      else
        die "unexpected extra mode argument: $1 (mode already set to $MODE)"
      fi
      ;;
    --route)       require_val "$1" $#; ROUTE="$2"; shift 2 ;;
    --route=*)     ROUTE="${1#*=}"; shift ;;
    --kv)          require_val "$1" $#; KV="$2"; shift 2 ;;
    --kv=*)        KV="${1#*=}"; shift ;;
    --ctx)         require_val "$1" $#; CTX="$2"; shift 2 ;;
    --ctx=*)       CTX="${1#*=}"; shift ;;
    --ub)          require_val "$1" $#; UB="$2"; shift 2 ;;
    --ub=*)        UB="${1#*=}"; shift ;;
    --batch)       require_val "$1" $#; BATCH="$2"; shift 2 ;;
    --batch=*)     BATCH="${1#*=}"; shift ;;
    --threads)     require_val "$1" $#; THREADS="$2"; shift 2 ;;
    --threads=*)   THREADS="${1#*=}"; shift ;;
    --host)        require_val "$1" $#; HOST="$2"; shift 2 ;;
    --host=*)      HOST="${1#*=}"; shift ;;
    --port)        require_val "$1" $#; PORT="$2"; shift 2 ;;
    --port=*)      PORT="${1#*=}"; shift ;;
    --model)       require_val "$1" $#; MODEL="$2"; shift 2 ;;
    --model=*)     MODEL="${1#*=}"; shift ;;
    --draft-n)     require_val "$1" $#; DRAFT_N="$2"; shift 2 ;;
    --draft-n=*)   DRAFT_N="${1#*=}"; shift ;;
    --draft-model)   require_val "$1" $#; DRAFT_MODEL="$2"; shift 2 ;;
    --draft-model=*) DRAFT_MODEL="${1#*=}"; shift ;;
    --draft-ub)    require_val "$1" $#; DRAFT_UB="$2"; shift 2 ;;
    --draft-ub=*)  DRAFT_UB="${1#*=}"; shift ;;
    --spec-type)   require_val "$1" $#; SPEC_TYPE="$2"; shift 2 ;;
    --spec-type=*) SPEC_TYPE="${1#*=}"; shift ;;
    --draft-kv)    require_val "$1" $#; DRAFT_KV="$2"; shift 2 ;;
    --draft-kv=*)  DRAFT_KV="${1#*=}"; shift ;;
    --vk-max-nodes)   require_val "$1" $#; VK_MAX_NODES="$2"; shift 2 ;;
    --vk-max-nodes=*) VK_MAX_NODES="${1#*=}"; shift ;;
    --watchdog)    WATCHDOG=1; shift ;;
    --dry-run)     DRY_RUN=1; shift ;;
    --force|--force-unsafe) FORCE=1; shift ;;
    -h|--help)     usage; exit 0 ;;
    --)            shift; if [[ $# -gt 0 ]]; then EXTRA_ARGS=("$@"); fi; break ;;
    *)             die "unknown argument: $1 (see --help)" ;;
  esac
done

# Validate scalar inputs
case "$ROUTE" in a|b|auto) ;; *) die "--route must be a|b|auto (got: $ROUTE)" ;; esac
is_uint "$CTX"          || die "--ctx must be a positive integer"
is_uint "$BATCH"        || die "--batch must be a positive integer"
is_uint "$THREADS"      || die "--threads must be a positive integer"
is_uint "$PORT"         || die "--port must be a positive integer"
is_uint "$DRAFT_N"      || die "--draft-n must be a non-negative integer"
is_uint "$DRAFT_UB"     || die "--draft-ub must be a positive integer"
is_uint "$VK_MAX_NODES" || die "--vk-max-nodes must be a positive integer"
(( CTX > 0 ))                      || die "--ctx must be > 0"
(( BATCH > 0 ))                    || die "--batch must be > 0"
(( THREADS > 0 ))                  || die "--threads must be > 0"
(( PORT >= 1 && PORT <= 65535 ))   || die "--port must be 1..65535"
(( DRAFT_UB > 0 ))                 || die "--draft-ub must be > 0"
(( VK_MAX_NODES > 0 ))             || die "--vk-max-nodes must be > 0"

KV_NORM="$(normalize_kv_pair "$KV" "--kv")"
CTK="${KV_NORM%%/*}"
CTV="${KV_NORM#*/}"
case "$KV_NORM" in
  q4_0/q4_0|q8_0/q4_0|q8_0/q8_0|f16/f16) ;;
  *) warn "non-standard KV pair '$KV_NORM' (Spec 06 standard pairs: q4_0/q4_0, q8_0/q4_0, q8_0/q8_0, f16/f16)" ;;
esac

CTKD="f16"
CTVD="f16"
DRAFT_KV_EXPLICIT=0
if [[ -n "$DRAFT_KV" ]]; then
  DRAFT_KV_NORM="$(normalize_kv_pair "$DRAFT_KV" "--draft-kv")"
  CTKD="${DRAFT_KV_NORM%%/*}"
  CTVD="${DRAFT_KV_NORM#*/}"
  DRAFT_KV_EXPLICIT=1
fi

[[ "$(uname -s)" == "Darwin" ]] || die "macOS only (requires ioreg AMDRadeonX6000_AMDNavi14GraphicsAccelerator)"

PYTHON="$(find_python3)"
[[ -n "$PYTHON" ]] || die "python3 not found (required for plistlib ioreg VRAM check)"

ROUTE_RESOLVED="$(resolve_route "$ROUTE")"
if [[ -z "$UB" ]]; then
  if [[ "$ROUTE_RESOLVED" == "a" ]]; then
    UB="256"
  else
    UB="128"
  fi
fi
is_uint "$UB" || die "--ub must be a positive integer"
(( UB > 0 && UB <= CTX )) || die "--ub ($UB) must be in 1..--ctx ($CTX)"

if [[ "$ROUTE_RESOLVED" == "a" ]]; then
  BIN_DIR="$ROUTE_A_BIN"
  ROUTE_LABEL="Route A (Vulkan / MoltenVK)"
  ENV_DESC="DYLD_LIBRARY_PATH=$BIN_DIR:... GGML_VK_MAX_NODES_PER_SUBMIT=$VK_MAX_NODES"
else
  BIN_DIR="$ROUTE_B_BIN"
  ROUTE_LABEL="Route B (Metal / ToshLLM)"
  ENV_DESC="DYLD_LIBRARY_PATH=$BIN_DIR:... TOSH_FA_AMD=1"
fi

# Determine whether drafter applies to this mode
USE_DRAFT=0
if (( DRAFT_N > 0 )); then
  case "$MODE" in
    serve|cli|check-vram) USE_DRAFT=1 ;;
    completion|bench)
      info "NOTE: mode '$MODE' does not accept speculative decoding flags; ignoring --draft-n $DRAFT_N."
      USE_DRAFT=0
      ;;
  esac
fi

# Pre-flight model checks (do not block check-vram or --dry-run unnecessarily)
if [[ "$MODE" != "check-vram" && "$DRY_RUN" -eq 0 ]]; then
  [[ -f "$MODEL" ]] || die "model not found: $MODEL"
  if (( USE_DRAFT == 1 )) && [[ ! -f "$DRAFT_MODEL" ]]; then
    die "draft model not found: $DRAFT_MODEL (pass --draft-n 0 to disable drafter, or --draft-model PATH)"
  fi
elif [[ ! -f "$MODEL" ]]; then
  warn "model not found yet: $MODEL"
fi

# Pre-flight binary check (skip for check-vram)
BIN_PATH=""
if [[ "$MODE" != "check-vram" ]]; then
  case "$MODE" in
    serve)      BIN_NAME="llama-server" ;;
    cli)        BIN_NAME="llama-cli" ;;
    completion) BIN_NAME="llama-completion" ;;
    bench)      BIN_NAME="llama-bench" ;;
  esac
  BIN_PATH="$BIN_DIR/$BIN_NAME"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    [[ -x "$BIN_PATH" ]] || die "binary not found or not executable: $BIN_PATH"
  elif [[ ! -x "$BIN_PATH" ]]; then
    warn "binary not built yet: $BIN_PATH"
  fi
fi

# Mandatory pre-flight ioreg VRAM check (pure stdlib plistlib)
if ! "$PYTHON" - "$ROUTE_RESOLVED" "$CTX" "$UB" "$CTK" "$CTV" "$USE_DRAFT" "$DRAFT_N" "$DRAFT_UB" "$DRAFT_MODEL" "$CTKD" "$CTVD" "$FORCE" "$MODE" <<'PY'
import os
import plistlib
import subprocess
import sys

(
    route, ctx_s, ub_s, ctk, ctv,
    use_draft_s, draft_n_s, draft_ub_s, draft_model,
    ctkd, ctvd, force_s, mode,
) = sys.argv[1:]

ctx = int(ctx_s)
ub = int(ub_s)
use_draft = int(use_draft_s) == 1
draft_n = int(draft_n_s)
draft_ub = int(draft_ub_s)
force = int(force_s) == 1

ACCEL_CLASS = "AMDRadeonX6000_AMDNavi14GraphicsAccelerator"
REQUIRED_KEYS = (
    "inUseVidMemoryBytes",
    "vramFreeBytes",
    "orphanedReusableVidMemoryBytes",
    "vramEvictionWaitTime",
    "texturePageOutBytes",
    "ioSurfacePageOutBytes",
    "recoveryCount",
)
BPE = {"f16": 2.0, "q8_0": 34.0 / 32.0, "q4_0": 18.0 / 32.0}
MIB = 1024.0 * 1024.0

try:
    raw = subprocess.check_output(
        ["ioreg", "-r", "-d", "1", "-c", ACCEL_CLASS, "-a"],
        stderr=subprocess.DEVNULL,
    )
except (OSError, subprocess.CalledProcessError) as exc:
    sys.stderr.write(f"ERROR: failed to query ioreg for {ACCEL_CLASS}: {exc}\n")
    sys.exit(1)

if not raw.strip():
    sys.stderr.write(f"ERROR: {ACCEL_CLASS} not found in ioreg output\n")
    sys.exit(1)

try:
    nodes = plistlib.loads(raw)
except Exception as exc:
    sys.stderr.write(f"ERROR: failed to parse ioreg plist for {ACCEL_CLASS}: {exc}\n")
    sys.exit(1)

if not isinstance(nodes, list) or not nodes or not isinstance(nodes[0], dict):
    sys.stderr.write(f"ERROR: unexpected ioreg plist structure for {ACCEL_CLASS}\n")
    sys.exit(1)

ps = nodes[0].get("PerformanceStatistics")
if not isinstance(ps, dict):
    sys.stderr.write(f"ERROR: PerformanceStatistics missing on {ACCEL_CLASS}\n")
    sys.exit(1)

missing = [k for k in REQUIRED_KEYS if k not in ps]
if missing:
    sys.stderr.write(
        f"ERROR: missing required PerformanceStatistics keys on {ACCEL_CLASS}: "
        f"{', '.join(missing)}\n"
    )
    sys.exit(1)

in_use_mib = ps["inUseVidMemoryBytes"] / MIB
vram_free_mib = ps["vramFreeBytes"] / MIB
orphan_reuse_mib = ps["orphanedReusableVidMemoryBytes"] / MIB
orphan_nonreuse_mib = ps.get("orphanedNonReusableVidMemoryBytes", 0) / MIB
total_vram_mib = in_use_mib + vram_free_mib + orphan_reuse_mib + orphan_nonreuse_mib
reclaimable_mib = vram_free_mib + orphan_reuse_mib
recovery_count = int(ps["recoveryCount"])
evict_wait = int(ps["vramEvictionWaitTime"])
tex_po = int(ps["texturePageOutBytes"])
ios_po = int(ps["ioSurfacePageOutBytes"])
surf_po = int(ps.get("surfaceBufferPageOutBytes", 0))
temp_c = ps.get("Temperature(C)")

# Exact Inkling-2-Loop VRAM estimator (Spec 06 Section 0.1 & 5.2)
weights_gpu_mib = 4510.0  # -ot token_embd.weight=CPU offloads 467.05 MiB to host RAM
kv_mib = ((8 * ctx + 40 * (1024 + ub)) * 1024 * (BPE[ctk] + BPE[ctv])) / MIB
if route == "a":
    compute_est_mib = 100.0 + 0.24 * ub
    compute_note = f"Vulkan linear (100 + 0.24*{ub})"
else:
    # Fused ggml_inkling2_dense_bias_mask (1x F16 48*ctx*ub) + extra_kv_f16 gate (measured 197.0 MiB @ 16K/ub=128)
    dense_mask_mib = (48 * ctx * ub) / MIB
    compute_est_mib = 101.0 + dense_mask_mib
    compute_note = f"Metal 101 + fused DBM 48*ctx*ub={dense_mask_mib:.1f}"

base_est_mib = weights_gpu_mib + kv_mib + compute_est_mib

draft_weights_mib = 0.0
draft_kv_mib = 0.0
draft_rs_mib = 0.0
draft_scratch_mib = 0.0
draft_note = "disabled"
if use_draft:
    if os.path.isfile(draft_model):
        draft_weights_mib = os.path.getsize(draft_model) / MIB
        draft_note = "actual file size"
    else:
        draft_weights_mib = 200.0
        draft_note = "est., file missing"
    # 3-layer draft KV (global capped at 8,192+256=8,448 cells per Spec 07) + extra ShortConv RS + scratch
    draft_kv_cells = min(ctx, 8448)
    draft_kv_mib = (3 * draft_kv_cells * 1024 * (BPE[ctkd] + BPE[ctvd])) / MIB
    draft_rs_mib = 3.66 * draft_n
    draft_scratch_mib = 66.0 if draft_ub <= 64 else 124.1 * (draft_ub / 128.0)

draft_total_mib = draft_weights_mib + draft_kv_mib + draft_rs_mib + draft_scratch_mib
est_delta_mib = base_est_mib + draft_total_mib
projected_free_mib = reclaimable_mib - est_delta_mib

# Hard refusal rules (Spec 06 Section 5.2)
CEILING_MIB = 5450.0
MIN_HEADROOM_MIB = 256.0
refusals = []

if (ctk == "f16" or ctv == "f16") and ctx > 4096:
    refusals.append(
        f"F16 KV at ctx={ctx} exceeds safe 5,450 MiB VRAM budget on 8 GB 5500 XT. "
        f"Use --kv q8_0/q4_0 or --kv q4_0/q4_0, or set --ctx 4096."
    )

if est_delta_mib > CEILING_MIB:
    hints = []
    if use_draft and ctkd == "f16":
        hints.append("--draft-kv q8_0/q4_0 (saves ~114 MiB @16K)")
    if use_draft:
        hints.append("--draft-n 0 (disables drafter)")
    if ctk != "q4_0" or ctv != "q4_0":
        hints.append("--kv q4_0/q4_0")
    if ub > 128:
        hints.append(f"--ub {128 if ub <= 256 else 256}")
    if ctx > 8192:
        hints.append("--ctx 8192")
    hint_str = ", ".join(hints) if hints else "reduce --ctx or --ub"
    refusals.append(
        f"Estimated VRAM delta {est_delta_mib:.1f} MiB > {CEILING_MIB:.0f} MiB ceiling "
        f"(weights {weights_gpu_mib:.1f} + kv {kv_mib:.1f} + compute {compute_est_mib:.1f}"
        + (f" + drafter {draft_total_mib:.1f}" if use_draft else "")
        + f" MiB). Remediation: try {hint_str}."
    )

if projected_free_mib < MIN_HEADROOM_MIB:
    refusals.append(
        f"Projected free dual-display VRAM headroom {projected_free_mib:.1f} MiB < "
        f"{MIN_HEADROOM_MIB:.0f} MiB floor (reclaimable {reclaimable_mib:.1f} - est "
        f"{est_delta_mib:.1f}). Close GPU-heavy apps (Chrome/Electron tabs, video editors) "
        f"or lower footprint and retry."
    )

# Print budget table (stderr for launch modes, stdout for check-vram)
out = sys.stdout if mode == "check-vram" else sys.stderr
temp_str = f" | Temp: {temp_c} C" if temp_c is not None else ""
out.write("=== Neutrino-2 iMac Pre-Flight VRAM Check (Navi 14 ioreg plist) ===\n")
out.write(
    f"  GPU VRAM total:        {total_vram_mib:8.1f} MiB "
    f"(inUse {in_use_mib:.1f} | free {vram_free_mib:.1f} | orphanReuse {orphan_reuse_mib:.1f}){temp_str}\n"
)
out.write(
    f"  Reclaimable headroom:  {reclaimable_mib:8.1f} MiB "
    f"(evictWait={evict_wait} texPO={tex_po} ioSurfPO={ios_po} surfBufPO={surf_po} rec={recovery_count})\n"
)
out.write(f"  GPU weights (-ot CPU): {weights_gpu_mib:8.1f} MiB (token_embd.weight=CPU saves 467.1 MiB)\n")
out.write(f"  Target KV ({ctk}/{ctv}): {kv_mib:8.1f} MiB (ctx={ctx}, ub={ub}, 8 global + 40 SWA)\n")
out.write(f"  Compute est (route {route}): {compute_est_mib:8.1f} MiB ({compute_note})\n")
if use_draft:
    out.write(
        f"  Drafter (n={draft_n}, ub={draft_ub}): {draft_total_mib:8.1f} MiB "
        f"(w={draft_weights_mib:.1f} [{draft_note}] + kv({ctkd}/{ctvd})={draft_kv_mib:.1f} "
        f"+ rs={draft_rs_mib:.1f} + scratch={draft_scratch_mib:.1f})\n"
    )
else:
    out.write("  Drafter:                   disabled\n")
out.write(
    f"  Estimated delta total: {est_delta_mib:8.1f} MiB / {CEILING_MIB:.0f} MiB ceiling "
    f"(base={base_est_mib:.1f} MiB)\n"
)
out.write(
    f"  Projected headroom:    {projected_free_mib:8.1f} MiB (floor: {MIN_HEADROOM_MIB:.0f} MiB)\n"
)

if recovery_count > 0:
    sys.stderr.write(
        f"WARNING: Navi 14 reports recoveryCount={recovery_count} (> 0) since boot — prior GPU reset(s) detected!\n"
    )

if refusals:
    if force:
        sys.stderr.write("WARNING: *** --force/--force-unsafe ACTIVE — BYPASSING VRAM SAFETY REFUSAL(S) ***\n")
        for r in refusals:
            sys.stderr.write(f"WARNING:   - {r}\n")
        out.write("  Verdict:               FORCED (unsafe override)\n")
        sys.exit(0)
    else:
        for r in refusals:
            sys.stderr.write(f"ERROR: {r}\n")
        out.write("  Verdict:               REFUSED (use --force / --force-unsafe to override)\n")
        sys.exit(1)

out.write("  Verdict:               PASS\n")
sys.exit(0)
PY
then
  exit 1
fi

if [[ "$MODE" == "check-vram" ]]; then
  exit 0
fi

# Export route-specific environment (and unset opposite-backend env vars!)
export DYLD_LIBRARY_PATH="$BIN_DIR${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
if [[ "$ROUTE_RESOLVED" == "a" ]]; then
  unset TOSH_FA_AMD TOSH_DFLASH_ACC_MIN || true
  export GGML_VK_MAX_NODES_PER_SUBMIT="$VK_MAX_NODES"
else
  unset GGML_VK_MAX_NODES_PER_SUBMIT || true
  export TOSH_FA_AMD=1
  export TOSH_DFLASH_ACC_MIN=0
fi

# Build command
CMD=("$BIN_PATH")
if [[ "$MODE" == "bench" ]]; then
  CMD+=(
    -m "$MODEL"
    -ot "token_embd.weight=CPU"
    -ngl 99
    -fa 1
    -ctk "$CTK"
    -ctv "$CTV"
    -b "$BATCH"
    -ub "$UB"
    -t "$THREADS"
    -p 512
    -n 128
  )
else
  CMD+=(
    -m "$MODEL"
    -ot "token_embd.weight=CPU"
    -ngl 99
    -fa on
    -ctk "$CTK"
    -ctv "$CTV"
    -c "$CTX"
    -b "$BATCH"
    -ub "$UB"
    -t "$THREADS"
  )
  if [[ "$MODE" == "serve" ]]; then
    CMD+=(--host "$HOST" --port "$PORT")
  fi
  if (( USE_DRAFT == 1 )); then
    CMD+=(
      -md "$DRAFT_MODEL"
      -ngld 99
      --spec-type "$SPEC_TYPE"
      --spec-draft-n-ubatch "$DRAFT_UB"
      --spec-draft-n-max "$DRAFT_N"
      --spec-draft-p-min 0
      -ctkd "$CTKD"
      -ctvd "$CTVD"
    )
  fi
fi

if (( ${#EXTRA_ARGS[@]} > 0 )); then
  CMD+=("${EXTRA_ARGS[@]}")
fi

# Pre-flight launch banner (6 lines)
if (( USE_DRAFT == 1 )); then
  DRAFT_BANNER="ON (n=$DRAFT_N, ub=$DRAFT_UB, type=$SPEC_TYPE, model=$DRAFT_MODEL"
  if (( DRAFT_KV_EXPLICIT == 1 )); then
    DRAFT_BANNER="${DRAFT_BANNER}, draft-kv=$CTKD/$CTVD"
  fi
  DRAFT_BANNER="${DRAFT_BANNER})"
else
  DRAFT_BANNER="OFF"
fi
info "------------------------------------------------------------------------"
info "Route:   $ROUTE_LABEL (requested: $ROUTE)"
info "Mode:    $MODE | Binary: $BIN_PATH"
info "Model:   $MODEL"
info "Config:  kv=$KV_NORM ctx=$CTX batch=$BATCH ub=$UB threads=$THREADS"
info "Drafter: $DRAFT_BANNER"
info "Env:     $ENV_DESC"
info "------------------------------------------------------------------------"

if (( DRY_RUN == 1 )); then
  info "DRY RUN — command:"
  printf '  '
  for arg in "${CMD[@]}"; do
    printf '%q ' "$arg"
  done
  printf '\n'
  exit 0
fi

# Without watchdog: exec directly so signals go straight to llama-*
if (( WATCHDOG == 0 )); then
  exec "${CMD[@]}"
fi

# With watchdog: run child + vram_watchdog.py and print summary on exit
[[ -f "$WATCHDOG_PY" ]] || die "watchdog script not found: $WATCHDOG_PY"
LOG_DIR="$ROOT/logs/run_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"
VRAM_JSONL="$LOG_DIR/vram.jsonl"
VRAM_SUMMARY="$LOG_DIR/vram_summary.json"

# Measured fixed MoltenVK/Metal staging ring (flat +0.3/+0.7 MiB across 68 -> 14.7K context)
LOGGED_HOST_MIB="210.0"
if [[ "$ROUTE_RESOLVED" == "b" ]]; then
  LOGGED_HOST_MIB="156.0"
fi
WD_ARGS=(--out "$VRAM_JSONL" --summary "$VRAM_SUMMARY" --logged-host-mib "$LOGGED_HOST_MIB")
if "$PYTHON" "$WATCHDOG_PY" --help 2>&1 | grep -q -- '--load-hz'; then
  WD_ARGS+=(--load-hz 10 --steady-hz 1)
else
  WD_ARGS+=(--hz 2)
fi

CHILD_PID=""
WD_PID=""
CLEANED=0

cleanup() {
  if (( CLEANED == 1 )); then return 0; fi
  CLEANED=1
  trap - INT TERM EXIT
  if [[ -n "$CHILD_PID" ]] && kill -0 "$CHILD_PID" 2>/dev/null; then
    kill -TERM "$CHILD_PID" 2>/dev/null || true
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  if [[ -n "$WD_PID" ]] && kill -0 "$WD_PID" 2>/dev/null; then
    kill -TERM "$WD_PID" 2>/dev/null || true
    wait "$WD_PID" 2>/dev/null || true
  fi
  if [[ -f "$VRAM_SUMMARY" ]]; then
    info "=== Watchdog VRAM Summary ($VRAM_SUMMARY) ==="
    cat "$VRAM_SUMMARY" >&2
  fi
}
trap cleanup INT TERM EXIT

info "Watchdog enabled: logging to $LOG_DIR"
"$PYTHON" "$WATCHDOG_PY" "${WD_ARGS[@]}" >/dev/null &
WD_PID="$!"

"${CMD[@]}" &
CHILD_PID="$!"
RC=0
wait "$CHILD_PID" || RC=$?
CHILD_PID=""
cleanup
exit "$RC"
