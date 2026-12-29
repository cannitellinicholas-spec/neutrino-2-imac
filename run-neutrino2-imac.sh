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
elif [[ -d "$ROOT/worktrees/route-a-vulkan/build/bin" ]]; then
  DEFAULT_ROUTE_A_BIN="$ROOT/worktrees/route-a-vulkan/build/bin"
elif [[ -d "$ROOT/../neutrino2-imac/worktrees/route-a-vulkan/build/bin" ]]; then
  DEFAULT_ROUTE_A_BIN="$ROOT/../neutrino2-imac/worktrees/route-a-vulkan/build/bin"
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
elif [[ -f "$ROOT/../neutrino2-imac/artifacts/verity_store/neutrino-2-packed.gguf" ]]; then
  DEFAULT_MODEL="$ROOT/../neutrino2-imac/artifacts/verity_store/neutrino-2-packed.gguf"
elif [[ -f "$ROOT/../neutrino2-imac/artifacts/neutrino-2-packed.gguf" ]]; then
  DEFAULT_MODEL="$ROOT/../neutrino2-imac/artifacts/neutrino-2-packed.gguf"
else
  DEFAULT_MODEL="$MODEL_DIR/neutrino-2-packed.gguf"
fi
if [[ -f "$MODEL_DIR/neutrino-2-draft.gguf" ]]; then
  DEFAULT_DRAFT_MODEL="$MODEL_DIR/neutrino-2-draft.gguf"
elif [[ -f "$ROOT/artifacts/neutrino-2-draft.gguf" ]]; then
  DEFAULT_DRAFT_MODEL="$ROOT/artifacts/neutrino-2-draft.gguf"
elif [[ -f "$ROOT/../neutrino2-imac/artifacts/neutrino-2-draft.gguf" ]]; then
  DEFAULT_DRAFT_MODEL="$ROOT/../neutrino2-imac/artifacts/neutrino-2-draft.gguf"
else
  DEFAULT_DRAFT_MODEL="$MODEL_DIR/neutrino-2-draft.gguf"
fi
WATCHDOG_PY="$ROOT/tools/vram_watchdog.py"

# Core defaults (explicit *_SET flags let CLI overrides beat profile defaults in any order)
MODE="serve"
MODE_SET=0
PROFILE="default"
ULTRA_SAFE=0
ROUTE="auto"
KV="q4_0/q4_0"
CTX="16384"
CTX_SET=0
UB=""
UB_SET=0
BATCH="512"
BATCH_SET=0
THREADS="8"
THREADS_SET=0
THREADS_BATCH=""
THREADS_BATCH_SET=0
THREADS_HTTP=""
THREADS_HTTP_SET=0
POLL=""
POLL_SET=0
POLL_BATCH=""
POLL_BATCH_SET=0
DRAFT_POLL=""
DRAFT_POLL_SET=0
DRAFT_POLL_BATCH=""
DRAFT_POLL_BATCH_SET=0
CTX_CHECKPOINTS=""
CTX_CHECKPOINTS_SET=0
CACHE_RAM=""
CACHE_RAM_SET=0
MLOCK=0
MLOCK_SET=0
BACKEND_SAMPLING=0
BACKEND_SAMPLING_SET=0
HOST="127.0.0.1"
PORT="8090"
ALIAS="neutrino-2"
MODEL="$DEFAULT_MODEL"
DRAFT_N="3"
DRAFT_MODEL="$DEFAULT_DRAFT_MODEL"
DRAFT_UB="64"
DRAFT_UB_SET=0
SPEC_TYPE="draft-dspark"
SPEC_TYPE_SET=0
DRAFT_KV="q4_0/q4_0"
DRAFT_KV_SET=0
DRAFT_KV_EXPLICIT=1
OTD_DRAFT_EMBD=0
OTD_DRAFT_EMBD_SET=0
SPEC_RS_SEQ="0"
SPEC_RS_SEQ_SET=0
KETTLE_COOP_SHM=""
KETTLE_COOP_SHM_SET=0
KETTLE_COOP_HB_MS=""
KETTLE_COOP_HB_MS_SET=0
KETTLE_COOP_ENFORCE=0
KETTLE_COOP_ENFORCE_SET=0
DRAFT_SWA_GLOBAL="${NEUTRINO2_DRAFT_SWA_GLOBAL:-8192}"
PATCHED_COMPUTE="${NEUTRINO2_PATCHED_COMPUTE:-0}"
VK_MAX_NODES="400"
WATCHDOG=0
FORCE=0
DRY_RUN=0
ISOLATED_TEST=0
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

Profiles (compose cleanly with explicit CLI overrides in any order):
  --profile <name>         default | coexist | coop-boost | ultra-safe
                           coexist:    UsualKettle coexistence mode
                                       (--spec-type draft-dspark -t 1 -tb 2 --poll 0
                                        --poll-batch 0 --spec-draft-poll 0
                                        --spec-draft-poll-batch 0 --threads-http 2
                                        -np 1 --ctx-checkpoints 0 --cache-ram 0
                                        --mlock --backend-sampling -b 128 -ub 128
                                        --spec-draft-n-ubatch 32 -ctkd f16 -ctvd f16;
                                        with --ultra-safe: -ctkd q4_0 -ctvd q4_0
                                        and -otd draft_embd.weight=CPU)
                           coop-boost: coexist + --kettle-coop-shm /kettle_coop_n2
                                       --kettle-coop-hb-ms 50 --kettle-coop-enforce
                                       (optional --spec-rs-seq 7)
                           ultra-safe: <= 5,000 MiB target (16K + DRAFT=3,
                                       -otd draft_embd.weight=CPU, -ctkd q4_0 -ctvd q4_0,
                                       -b 128 -ub 128 --spec-draft-n-ubatch 32,
                                       --spec-type draft-dspark)
  --ultra-safe             Enable ultra-safe overrides on top of the active profile
                           (-otd draft_embd.weight=CPU, -ctkd q4_0 -ctvd q4_0,
                            -b 128 -ub 128 --spec-draft-n-ubatch 32, draft-dspark)

Options:
  --route {a|b|auto}       a = Route A Vulkan (MoltenVK)
                           b = Route B Metal (ToshLLM, exports TOSH_FA_AMD=1)
                           auto = read artifacts/winner.json (fallback: a if built else b)
                           (default: auto)
  --kv <ctk>/<ctv>         KV cache pair (default: q4_0/q4_0; standard: q4_0/q4_0,
                           q8_0/q4_0, q8_0/q8_0, f16/f16@<=4096; single value expands)
  --ctx <int>              Context window size (default: 16384; 32768 supported w/ q4_0/q4_0)
  --ub <int>               Ubatch size (default: route-optimal — 256 Route A, 128 Route B;
                           128 in coexist/coop-boost/ultra-safe)
  --batch <int>            Logical batch size (default: 512; 128 in coexist/coop-boost/ultra-safe)
  --threads <int>          CPU threads for token_embd & host ops (default: 8; 1 in coexist)
  --threads-batch <int>    Prompt/batch CPU threads via -tb (2 in coexist)
  --threads-http <int>     Server HTTP threads via --threads-http (2 in coexist)
  --poll <int>             Decode polling level via --poll (0 in coexist)
  --poll-batch <int>       Batch polling level via --poll-batch (0 in coexist)
  --draft-poll <int>       Draft decode polling via --spec-draft-poll (0 in coexist)
  --draft-poll-batch <int> Draft batch polling via --spec-draft-poll-batch (0 in coexist)
  --ctx-checkpoints <int>  Context checkpoints via --ctx-checkpoints (0 in coexist)
  --cache-ram <int>        Prompt cache RAM MiB via --cache-ram (0 in coexist)
  --mlock / --no-mlock     Wire CPU_Mapped token_embd.weight in RAM (ON in coexist)
  --backend-sampling / --no-backend-sampling
                           GPU-side sampling via --backend-sampling (ON in coexist)
  --host <addr>            Server bind address (default: 127.0.0.1)
  --port <int>             Server bind port (default: 8090)
  --alias <name>           OpenAI API model name alias in serve mode (default: neutrino-2; empty disables)
  --model <path>           Override packed GGUF path
                           (default: $FERMION_MODEL_DIR/neutrino-2-packed.gguf)
  --draft-n <int>          Draft tokens max via --spec-draft-n-max; 0 disables drafter
                           (default: 3, drafter ON for serve/cli)
  --draft-model <path>     Draft GGUF path (default: $FERMION_MODEL_DIR/neutrino-2-draft.gguf)
  --draft-ub <int>         Draft ubatch via --spec-draft-n-ubatch (default: 64; 32 in coexist)
  --spec-type <types>      Speculative decoding types via --spec-type
                           (default: draft-dspark; pass ngram-mod,draft-dspark to re-enable n-gram cache)
  --draft-kv <ctkd>/<ctvd> Draft KV cache pair via -ctkd/-ctvd (default: q4_0/q4_0;
                           f16/f16 in coexist/coop-boost unless --ultra-safe)
  --otd-draft-embd         Pin draft_embd.weight=CPU via -otd (-40.57 MiB VRAM)
  --no-otd-draft-embd      Keep draft_embd.weight on GPU (overrides profile/ultra-safe)
  --spec-rs-seq <int>      ShortConv rollback sequence slots via --spec-rs-seq (e.g. 7)
  --draft-swa-global <int> Draft global attention window for VRAM estimator (default: 8192)
  --patched-compute        Tell VRAM estimator binary has reordered build_layer_inp_dev
                           + dropped 200K draft logits scatter (or NEUTRINO2_PATCHED_COMPUTE=1)
  --kettle-coop-shm <path> Cooperative SHM path via --kettle-coop-shm (coop-boost: /kettle_coop_n2)
  --kettle-coop-hb-ms <n>  Cooperative heartbeat ms via --kettle-coop-hb-ms (coop-boost: 50)
  --kettle-coop-enforce    Enable --kettle-coop-enforce (ON in coop-boost)
  --vk-max-nodes <int>     Route A only: export GGML_VK_MAX_NODES_PER_SUBMIT (default: 400)
  --watchdog               Observe VRAM in the background and print a summary on exit.
                           Exit status follows the child. Check vram_summary.json separately.
  --dry-run                Validate, run pre-flight VRAM check, print command, and exit 0
  --force, --force-unsafe  Bypass pre-flight VRAM / F16>4096 / mmap-disable refusals (prints WARNING)
  --isolated-test          Allow memory-setting passthrough in a disposable copy; estimator
                           then reads the final merged argv (never for production serve)
  -h, --help               Show this help and exit

Mandatory runtime invariants:
  - Always passes -ot token_embd.weight=CPU -ngl 99 -fa on (-fa 1 for llama-bench)
  - Always passes -np 1 for llama-server (prevents +545.9 MiB 4-slot VRAM blowup)
  - NEVER pass --no-mmap / --load-mode none / --mmap=0 / --mmap 0 with
    -ot token_embd.weight=CPU (wires +467.05 MiB into AMD GART; refused unless --force)
  - Final merged argv is assembled BEFORE the VRAM estimator; estimator inputs
    must match last-wins flags that would execute. Changed KV/ubatch/ctx/-np
    passthrough is refused unless --isolated-test is set.
  - Exports TOSH_FA_AMD=1 for Route B and GGML_VK_MAX_NODES_PER_SUBMIT for Route A
  - Prefers PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3}" (avoids wedged /usr/local/bin/python3)
  - Pre-flight plistlib ioreg check on AMDRadeonX6000_AMDNavi14GraphicsAccelerator
    uses the byte-exact Inkling-2-Loop VRAM estimator and refuses F16 KV at ctx > 4096,
    est delta > 5450 MiB, or projected headroom < 256 MiB unless --force is supplied.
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
  local env_py="${PYTHON_BIN:-/usr/bin/python3}"
  if [[ -n "$env_py" && -x "$env_py" ]]; then
    printf '%s\n' "$env_py"
    return 0
  fi
  if [[ -x "/usr/bin/python3" ]]; then
    printf '%s\n' "/usr/bin/python3"
    return 0
  fi
  local fallback
  fallback="$(command -v python3 || true)"
  if [[ "$fallback" == "/usr/local/bin/python3" ]]; then
    fallback=""
  fi
  printf '%s\n' "$fallback"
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
    --profile)            require_val "$1" $#; PROFILE="$2"; shift 2 ;;
    --profile=*)          PROFILE="${1#*=}"; shift ;;
    --ultra-safe)         ULTRA_SAFE=1; shift ;;
    --route)              require_val "$1" $#; ROUTE="$2"; shift 2 ;;
    --route=*)            ROUTE="${1#*=}"; shift ;;
    --kv)                 require_val "$1" $#; KV="$2"; shift 2 ;;
    --kv=*)               KV="${1#*=}"; shift ;;
    --ctx)                require_val "$1" $#; CTX="$2"; CTX_SET=1; shift 2 ;;
    --ctx=*)              CTX="${1#*=}"; CTX_SET=1; shift ;;
    --ub)                 require_val "$1" $#; UB="$2"; UB_SET=1; shift 2 ;;
    --ub=*)               UB="${1#*=}"; UB_SET=1; shift ;;
    --batch)              require_val "$1" $#; BATCH="$2"; BATCH_SET=1; shift 2 ;;
    --batch=*)            BATCH="${1#*=}"; BATCH_SET=1; shift ;;
    --threads)            require_val "$1" $#; THREADS="$2"; THREADS_SET=1; shift 2 ;;
    --threads=*)          THREADS="${1#*=}"; THREADS_SET=1; shift ;;
    --threads-batch)      require_val "$1" $#; THREADS_BATCH="$2"; THREADS_BATCH_SET=1; shift 2 ;;
    --threads-batch=*)    THREADS_BATCH="${1#*=}"; THREADS_BATCH_SET=1; shift ;;
    --threads-http)       require_val "$1" $#; THREADS_HTTP="$2"; THREADS_HTTP_SET=1; shift 2 ;;
    --threads-http=*)     THREADS_HTTP="${1#*=}"; THREADS_HTTP_SET=1; shift ;;
    --poll)               require_val "$1" $#; POLL="$2"; POLL_SET=1; shift 2 ;;
    --poll=*)             POLL="${1#*=}"; POLL_SET=1; shift ;;
    --poll-batch)         require_val "$1" $#; POLL_BATCH="$2"; POLL_BATCH_SET=1; shift 2 ;;
    --poll-batch=*)       POLL_BATCH="${1#*=}"; POLL_BATCH_SET=1; shift ;;
    --draft-poll)         require_val "$1" $#; DRAFT_POLL="$2"; DRAFT_POLL_SET=1; shift 2 ;;
    --draft-poll=*)       DRAFT_POLL="${1#*=}"; DRAFT_POLL_SET=1; shift ;;
    --draft-poll-batch)   require_val "$1" $#; DRAFT_POLL_BATCH="$2"; DRAFT_POLL_BATCH_SET=1; shift 2 ;;
    --draft-poll-batch=*) DRAFT_POLL_BATCH="${1#*=}"; DRAFT_POLL_BATCH_SET=1; shift ;;
    --ctx-checkpoints)    require_val "$1" $#; CTX_CHECKPOINTS="$2"; CTX_CHECKPOINTS_SET=1; shift 2 ;;
    --ctx-checkpoints=*)  CTX_CHECKPOINTS="${1#*=}"; CTX_CHECKPOINTS_SET=1; shift ;;
    --cache-ram)          require_val "$1" $#; CACHE_RAM="$2"; CACHE_RAM_SET=1; shift 2 ;;
    --cache-ram=*)        CACHE_RAM="${1#*=}"; CACHE_RAM_SET=1; shift ;;
    --mlock)              MLOCK=1; MLOCK_SET=1; shift ;;
    --no-mlock)           MLOCK=0; MLOCK_SET=1; shift ;;
    --backend-sampling)   BACKEND_SAMPLING=1; BACKEND_SAMPLING_SET=1; shift ;;
    --no-backend-sampling) BACKEND_SAMPLING=0; BACKEND_SAMPLING_SET=1; shift ;;
    --host)               require_val "$1" $#; HOST="$2"; shift 2 ;;
    --host=*)             HOST="${1#*=}"; shift ;;
    --port)               require_val "$1" $#; PORT="$2"; shift 2 ;;
    --port=*)             PORT="${1#*=}"; shift ;;
    --alias)              require_val "$1" $#; ALIAS="$2"; shift 2 ;;
    --alias=*)            ALIAS="${1#*=}"; shift ;;
    --model)              require_val "$1" $#; MODEL="$2"; shift 2 ;;
    --model=*)            MODEL="${1#*=}"; shift ;;
    --draft-n)            require_val "$1" $#; DRAFT_N="$2"; shift 2 ;;
    --draft-n=*)          DRAFT_N="${1#*=}"; shift ;;
    --draft-model)        require_val "$1" $#; DRAFT_MODEL="$2"; shift 2 ;;
    --draft-model=*)      DRAFT_MODEL="${1#*=}"; shift ;;
    --draft-ub)           require_val "$1" $#; DRAFT_UB="$2"; DRAFT_UB_SET=1; shift 2 ;;
    --draft-ub=*)         DRAFT_UB="${1#*=}"; DRAFT_UB_SET=1; shift ;;
    --spec-type)          require_val "$1" $#; SPEC_TYPE="$2"; SPEC_TYPE_SET=1; shift 2 ;;
    --spec-type=*)        SPEC_TYPE="${1#*=}"; SPEC_TYPE_SET=1; shift ;;
    --draft-kv)           require_val "$1" $#; DRAFT_KV="$2"; DRAFT_KV_SET=1; shift 2 ;;
    --draft-kv=*)         DRAFT_KV="${1#*=}"; DRAFT_KV_SET=1; shift ;;
    --otd-draft-embd)     OTD_DRAFT_EMBD=1; OTD_DRAFT_EMBD_SET=1; shift ;;
    --no-otd-draft-embd)  OTD_DRAFT_EMBD=0; OTD_DRAFT_EMBD_SET=1; shift ;;
    --spec-rs-seq)        require_val "$1" $#; SPEC_RS_SEQ="$2"; SPEC_RS_SEQ_SET=1; shift 2 ;;
    --spec-rs-seq=*)      SPEC_RS_SEQ="${1#*=}"; SPEC_RS_SEQ_SET=1; shift ;;
    --draft-swa-global)   require_val "$1" $#; DRAFT_SWA_GLOBAL="$2"; shift 2 ;;
    --draft-swa-global=*) DRAFT_SWA_GLOBAL="${1#*=}"; shift ;;
    --patched-compute)    PATCHED_COMPUTE=1; shift ;;
    --kettle-coop-shm)    require_val "$1" $#; KETTLE_COOP_SHM="$2"; KETTLE_COOP_SHM_SET=1; shift 2 ;;
    --kettle-coop-shm=*)  KETTLE_COOP_SHM="${1#*=}"; KETTLE_COOP_SHM_SET=1; shift ;;
    --kettle-coop-hb-ms)  require_val "$1" $#; KETTLE_COOP_HB_MS="$2"; KETTLE_COOP_HB_MS_SET=1; shift 2 ;;
    --kettle-coop-hb-ms=*) KETTLE_COOP_HB_MS="${1#*=}"; KETTLE_COOP_HB_MS_SET=1; shift ;;
    --kettle-coop-enforce) KETTLE_COOP_ENFORCE=1; KETTLE_COOP_ENFORCE_SET=1; shift ;;
    --vk-max-nodes)       require_val "$1" $#; VK_MAX_NODES="$2"; shift 2 ;;
    --vk-max-nodes=*)     VK_MAX_NODES="${1#*=}"; shift ;;
    --watchdog)           WATCHDOG=1; shift ;;
    --dry-run)            DRY_RUN=1; shift ;;
    --isolated-test)      ISOLATED_TEST=1; shift ;;
    --force|--force-unsafe) FORCE=1; shift ;;
    -h|--help)            usage; exit 0 ;;
    --)                   shift; if [[ $# -gt 0 ]]; then EXTRA_ARGS=("$@"); fi; break ;;
    *)                    die "unknown argument: $1 (see --help)" ;;
  esac
done

# Apply profile defaults (never overriding explicit CLI flags)
case "$PROFILE" in
  default)
    ;;
  coexist|coop-boost)
    (( SPEC_TYPE_SET == 0 ))       && SPEC_TYPE="draft-dspark"
    (( THREADS_SET == 0 ))         && THREADS="1"
    (( THREADS_BATCH_SET == 0 ))   && THREADS_BATCH="2"
    (( POLL_SET == 0 ))            && POLL="0"
    (( POLL_BATCH_SET == 0 ))      && POLL_BATCH="0"
    (( DRAFT_POLL_SET == 0 ))      && DRAFT_POLL="0"
    (( DRAFT_POLL_BATCH_SET == 0 )) && DRAFT_POLL_BATCH="0"
    (( THREADS_HTTP_SET == 0 ))    && THREADS_HTTP="2"
    (( CTX_CHECKPOINTS_SET == 0 )) && CTX_CHECKPOINTS="0"
    (( CACHE_RAM_SET == 0 ))       && CACHE_RAM="0"
    (( MLOCK_SET == 0 ))           && MLOCK=1
    (( BACKEND_SAMPLING_SET == 0 )) && BACKEND_SAMPLING=1
    (( BATCH_SET == 0 ))           && BATCH="128"
    (( UB_SET == 0 ))              && UB="128"
    (( DRAFT_UB_SET == 0 ))        && DRAFT_UB="32"
    if (( DRAFT_KV_SET == 0 )); then
      if (( ULTRA_SAFE == 1 )); then
        DRAFT_KV="q4_0/q4_0"
      else
        DRAFT_KV="f16/f16"
      fi
    fi
    if [[ "$PROFILE" == "coop-boost" ]]; then
      (( KETTLE_COOP_SHM_SET == 0 ))     && KETTLE_COOP_SHM="/kettle_coop_n2"
      (( KETTLE_COOP_HB_MS_SET == 0 ))   && KETTLE_COOP_HB_MS="50"
      (( KETTLE_COOP_ENFORCE_SET == 0 )) && KETTLE_COOP_ENFORCE=1
    fi
    ;;
  ultra-safe)
    ULTRA_SAFE=1
    (( CTX_SET == 0 ))             && CTX="16384"
    (( SPEC_TYPE_SET == 0 ))       && SPEC_TYPE="draft-dspark"
    (( BATCH_SET == 0 ))           && BATCH="128"
    (( UB_SET == 0 ))              && UB="128"
    (( DRAFT_UB_SET == 0 ))        && DRAFT_UB="32"
    (( DRAFT_KV_SET == 0 ))        && DRAFT_KV="q4_0/q4_0"
    (( OTD_DRAFT_EMBD_SET == 0 ))  && OTD_DRAFT_EMBD=1
    ;;
  *)
    die "--profile must be default|coexist|coop-boost|ultra-safe (got: $PROFILE)"
    ;;
esac

# Compose --ultra-safe modifier cleanly onto any profile
if (( ULTRA_SAFE == 1 )); then
  (( SPEC_TYPE_SET == 0 ))       && SPEC_TYPE="draft-dspark"
  (( BATCH_SET == 0 ))           && BATCH="128"
  (( UB_SET == 0 ))              && UB="128"
  (( DRAFT_UB_SET == 0 ))        && DRAFT_UB="32"
  (( DRAFT_KV_SET == 0 ))        && DRAFT_KV="q4_0/q4_0"
  (( OTD_DRAFT_EMBD_SET == 0 ))  && OTD_DRAFT_EMBD=1
fi

# Validate scalar inputs
case "$ROUTE" in a|b|auto) ;; *) die "--route must be a|b|auto (got: $ROUTE)" ;; esac
is_uint "$CTX"              || die "--ctx must be a positive integer"
is_uint "$BATCH"            || die "--batch must be a positive integer"
is_uint "$THREADS"          || die "--threads must be a positive integer"
is_uint "$PORT"             || die "--port must be a positive integer"
is_uint "$DRAFT_N"          || die "--draft-n must be a non-negative integer"
is_uint "$DRAFT_UB"         || die "--draft-ub must be a positive integer"
is_uint "$DRAFT_SWA_GLOBAL" || die "--draft-swa-global must be a positive integer"
is_uint "$SPEC_RS_SEQ"      || die "--spec-rs-seq must be a non-negative integer"
is_uint "$VK_MAX_NODES"     || die "--vk-max-nodes must be a positive integer"
is_uint "$PATCHED_COMPUTE"  || die "NEUTRINO2_PATCHED_COMPUTE must be 0 or 1"
(( CTX > 0 ))                    || die "--ctx must be > 0"
(( BATCH > 0 ))                  || die "--batch must be > 0"
(( THREADS > 0 ))                || die "--threads must be > 0"
(( PORT >= 1 && PORT <= 65535 )) || die "--port must be 1..65535"
(( DRAFT_UB > 0 ))               || die "--draft-ub must be > 0"
(( DRAFT_SWA_GLOBAL > 0 ))       || die "--draft-swa-global must be > 0"
(( VK_MAX_NODES > 0 ))           || die "--vk-max-nodes must be > 0"
if [[ -n "$THREADS_BATCH" ]]; then is_uint "$THREADS_BATCH" && (( THREADS_BATCH > 0 )) || die "--threads-batch must be > 0"; fi
if [[ -n "$THREADS_HTTP" ]]; then is_uint "$THREADS_HTTP" && (( THREADS_HTTP > 0 )) || die "--threads-http must be > 0"; fi
if [[ -n "$POLL" ]]; then is_uint "$POLL" || die "--poll must be a non-negative integer"; fi
if [[ -n "$POLL_BATCH" ]]; then is_uint "$POLL_BATCH" || die "--poll-batch must be a non-negative integer"; fi
if [[ -n "$DRAFT_POLL" ]]; then is_uint "$DRAFT_POLL" || die "--draft-poll must be a non-negative integer"; fi
if [[ -n "$DRAFT_POLL_BATCH" ]]; then is_uint "$DRAFT_POLL_BATCH" || die "--draft-poll-batch must be a non-negative integer"; fi
if [[ -n "$CTX_CHECKPOINTS" ]]; then is_uint "$CTX_CHECKPOINTS" || die "--ctx-checkpoints must be a non-negative integer"; fi
if [[ -n "$CACHE_RAM" ]]; then is_uint "$CACHE_RAM" || die "--cache-ram must be a non-negative integer"; fi
if [[ -n "$KETTLE_COOP_HB_MS" ]]; then is_uint "$KETTLE_COOP_HB_MS" && (( KETTLE_COOP_HB_MS > 0 )) || die "--kettle-coop-hb-ms must be > 0"; fi
if [[ -n "$KETTLE_COOP_SHM" ]] && (( ${#KETTLE_COOP_SHM} > 31 )); then
  die "--kettle-coop-shm '$KETTLE_COOP_SHM' exceeds macOS XNU PSHMNAMLEN (31 chars)"
fi

# mmap / -np / KV / ubatch / ctx passthrough is validated AFTER final CMD assembly
# so aliases such as --mmap=0 and last-wins reordering cannot bypass the estimator.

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
[[ -n "$PYTHON" ]] || die "python3 not found (set PYTHON_BIN=/usr/bin/python3; /usr/local/bin/python3 is avoided)"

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

# LLAMA_DFLASH_DEV=0 disables GPU layer_inp_dev buffer
DFLASH_DEV=1
if [[ "${LLAMA_DFLASH_DEV:-1}" == "0" ]]; then
  DFLASH_DEV=0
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

# Assemble the argv that would execute BEFORE the estimator (N2-242).
# EXTRA_ARGS are merged here so last-wins aliases are visible to preflight.
CMD_BIN="${BIN_PATH:-$BIN_DIR/llama-server}"
CMD=("$CMD_BIN")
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
  if [[ -n "$THREADS_BATCH" ]]; then CMD+=(-tb "$THREADS_BATCH"); fi
  if [[ -n "$POLL" ]]; then CMD+=(--poll "$POLL"); fi
  if [[ -n "$POLL_BATCH" ]]; then CMD+=(--poll-batch "$POLL_BATCH"); fi
  if (( MLOCK == 1 )); then CMD+=(--mlock); fi
  if (( BACKEND_SAMPLING == 1 )); then CMD+=(--backend-sampling); fi
  if [[ "$MODE" == "serve" || "$MODE" == "check-vram" ]]; then
    # MANDATORY -np 1: prevents llama-server defaulting to 4 slots (+545.9 MiB VRAM blowup).
    CMD+=(-np 1 --host "$HOST" --port "$PORT")
    if [[ -n "$ALIAS" ]]; then CMD+=(--alias "$ALIAS"); fi
    if [[ -n "$THREADS_HTTP" ]]; then CMD+=(--threads-http "$THREADS_HTTP"); fi
    if [[ -n "$CTX_CHECKPOINTS" ]]; then CMD+=(--ctx-checkpoints "$CTX_CHECKPOINTS"); fi
    if [[ -n "$CACHE_RAM" ]]; then CMD+=(--cache-ram "$CACHE_RAM"); fi
    if [[ -n "$KETTLE_COOP_SHM" ]]; then CMD+=(--kettle-coop-shm "$KETTLE_COOP_SHM"); fi
    if [[ -n "$KETTLE_COOP_HB_MS" ]]; then CMD+=(--kettle-coop-hb-ms "$KETTLE_COOP_HB_MS"); fi
    if (( KETTLE_COOP_ENFORCE == 1 )); then CMD+=(--kettle-coop-enforce); fi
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
    if (( OTD_DRAFT_EMBD == 1 )); then CMD+=(-otd "draft_embd.weight=CPU"); fi
    if [[ -n "$DRAFT_POLL" ]]; then CMD+=(--spec-draft-poll "$DRAFT_POLL"); fi
    if [[ -n "$DRAFT_POLL_BATCH" ]]; then CMD+=(--spec-draft-poll-batch "$DRAFT_POLL_BATCH"); fi
    if (( SPEC_RS_SEQ > 0 )); then CMD+=(--spec-rs-seq "$SPEC_RS_SEQ"); fi
  fi
fi

if (( ${#EXTRA_ARGS[@]} > 0 )); then
  # Do not allow passthrough to silently replace the model or the memory
  # plan. Use the launcher options for these values. llama.cpp also accepts
  # --long_names and --flag=value. Do not rely on argv ordering.
  for arg in "${EXTRA_ARGS[@]}"; do
    key="${arg%%=*}"
    case "$key" in --*) key="${key//_/-}" ;; esac
    case "$key" in
      -ctxcp|--ctx-checkpoints|--swa-checkpoints|-cram|--cache-ram|\
      -m|--model|-md|--model-draft|--spec-draft-model|-ngl|--gpu-layers|--n-gpu-layers|\
      -ngld|--spec-draft-ngl|--gpu-layers-draft|--n-gpu-layers-draft|\
      -ot|--override-tensor|-otd|--override-tensor-draft|--spec-draft-override-tensor|\
      --device|-dev|--device-draft|--spec-draft-device|--no-kv-offload|-nkvo|\
      --no-op-offload|--no-host|--fit|-fit|--fit-target|-fitt|--fit-ctx|-fitc)
        die "Use launcher options for model and memory settings. Refused passthrough $key" ;;
    esac
  done
  CMD+=("${EXTRA_ARGS[@]}")
fi

# Byte-exact pre-flight ioreg VRAM check (pure stdlib plistlib).
# Estimator reads last-wins flags from the final merged CMD, not pre-passthrough vars.
if ! "$PYTHON" - \
  "$ROUTE_RESOLVED" "$CTX" "$BATCH" "$UB" "$CTK" "$CTV" \
  "$USE_DRAFT" "$DRAFT_N" "$DRAFT_UB" "$SPEC_TYPE" "$CTKD" "$CTVD" \
  "$OTD_DRAFT_EMBD" "$DFLASH_DEV" "$DRAFT_SWA_GLOBAL" "$SPEC_RS_SEQ" \
  "$PATCHED_COMPUTE" "$FORCE" "$MODE" "$PROFILE" "$ISOLATED_TEST" -- "${CMD[@]}" <<'PY'
import json
import os
import plistlib
import shlex
import subprocess
import sys

sep_idx = sys.argv.index("--")
fixed_args = sys.argv[1:sep_idx]
final_cmd = sys.argv[sep_idx + 1:]

(
    route, ctx_s, batch_s, ub_s, ctk, ctv,
    use_draft_s, draft_n_s, draft_ub_s, spec_type, ctkd, ctvd,
    otd_draft_embd_s, dflash_dev_s, dft_swa_global_s, spec_rs_seq_s,
    patched_compute_s, force_s, mode, profile, isolated_s,
) = fixed_args

intended_ctx = int(ctx_s)
intended_batch = int(batch_s)
intended_ub = int(ub_s)
ctx = intended_ctx
batch = intended_batch
ub = intended_ub
use_draft = int(use_draft_s) == 1
draft_n = int(draft_n_s)
draft_ub = int(draft_ub_s)
intended_draft_n = draft_n
intended_draft_ub = draft_ub
intended_spec_type = spec_type
intended_ctk = ctk
intended_ctv = ctv
intended_ctkd = ctkd
intended_ctvd = ctvd
otd_draft_embd = int(otd_draft_embd_s) == 1
intended_otd = otd_draft_embd
dflash_dev = int(dflash_dev_s) == 1
dft_swa_global = int(dft_swa_global_s)
spec_rs_seq = int(spec_rs_seq_s)
intended_spec_rs_seq = spec_rs_seq
patched_compute = int(patched_compute_s) == 1
force = int(force_s) == 1
isolated_test = int(isolated_s) == 1

# Re-parse final merged CMD with last-wins semantics (closes N2-242 EXTRA_ARGS bypass).
VALUE_FLAGS = {
    "-c", "--ctx-size",
    "-b", "--batch-size",
    "-ub", "--ubatch-size",
    "-ctk", "--cache-type-k",
    "-ctv", "--cache-type-v",
    "-ctkd", "--cache-type-k-draft",
    "-ctvd", "--cache-type-v-draft",
    "-np", "--parallel",
    "-ngl", "--n-gpu-layers", "--gpu-layers",
    "-fa", "--flash-attn",
    "-ot", "--override-tensor",
    "-otd", "--override-tensor-draft",
    "--load-mode",
    "--mmap",
    "-md", "--model-draft",
    "--spec-type",
    "--spec-draft-n-max", "--draft-max", "--draft",
    "--spec-draft-n-ubatch",
    "--spec-rs-seq",
}
ALIAS_GROUPS = {
    "ctx": ("-c", "--ctx-size"),
    "batch": ("-b", "--batch-size"),
    "ub": ("-ub", "--ubatch-size"),
    "ctk": ("-ctk", "--cache-type-k"),
    "ctv": ("-ctv", "--cache-type-v"),
    "ctkd": ("-ctkd", "--cache-type-k-draft"),
    "ctvd": ("-ctvd", "--cache-type-v-draft"),
    "np": ("-np", "--parallel"),
    "mmap": ("--mmap",),
    "load_mode": ("--load-mode",),
    "draft_n": ("--spec-draft-n-max", "--draft-max", "--draft"),
    "draft_ub": ("--spec-draft-n-ubatch",),
    "spec_type": ("--spec-type",),
    "spec_rs_seq": ("--spec-rs-seq",),
}

def _norm_flag(tok):
    if tok.startswith("--"):
        key, sep, value = tok.partition("=")
        tok = key.replace("_", "-") + sep + value
    if "=" in tok and tok.startswith("-"):
        return tok.split("=", 1)[0].lower(), tok.split("=", 1)[1], True
    return tok.lower(), None, False

def _parse_int(flag_name, raw_v, min_v):
    try:
        v = int(str(raw_v).strip())
    except (TypeError, ValueError):
        sys.stderr.write(f"ERROR: Final CMD flag {flag_name}={raw_v!r} is not a valid integer.\n")
        sys.exit(1)
    if v < min_v:
        sys.stderr.write(f"ERROR: Final CMD flag {flag_name}={v} must be >= {min_v}.\n")
        sys.exit(1)
    return v

seen = {k: [] for k in ALIAS_GROUPS}
np_val = 1
no_mmap = False
mmap_token = None
cmd_tokens = final_cmd[1:] if len(final_cmd) > 1 else []
i = 0
while i < len(cmd_tokens):
    tok = cmd_tokens[i]
    flag, eq_val, has_eq = _norm_flag(tok)
    val = eq_val
    takes_value = flag in VALUE_FLAGS
    if takes_value and not has_eq:
        if i + 1 < len(cmd_tokens) and not str(cmd_tokens[i + 1]).startswith("-"):
            val = cmd_tokens[i + 1]
        elif flag not in ("-fa", "--flash-attn"):
            sys.stderr.write(f"ERROR: Final CMD flag {tok} is missing its required value.\n")
            sys.exit(1)

    if flag in ("-fa", "--flash-attn"):
        if val is not None and str(val).strip().lower() not in ("1", "on", "yes", "true"):
            sys.exit(f"ERROR: Final CMD must keep Flash Attention enabled (got {flag}={val!r}).")
        i += 1 if has_eq or val is None else 2
        continue
    if flag in ("--no-mmap", "-no-mmap"):
        no_mmap = True if (not has_eq or str(val).lower() not in ("0", "false", "off")) else False
        mmap_token = tok if no_mmap else mmap_token
        i += 1
        continue
    if flag == "--mmap":
        seen["mmap"].append(val if val is not None else "1")
        if val is None:
            no_mmap = False
            i += 1
            continue
        if str(val).strip().lower() in ("0", "false", "off", "no"):
            no_mmap = True
            mmap_token = tok if has_eq else f"--mmap {val}"
        elif str(val).strip().lower() in ("1", "true", "on", "yes"):
            no_mmap = False
        i += 1 if has_eq else 2
        continue
    if flag == "--load-mode" and val is not None:
        seen["load_mode"].append(str(val).strip().lower())
        if str(val).strip().lower() == "none":
            no_mmap = True
            mmap_token = tok if has_eq else f"--load-mode {val}"
        i += 1 if has_eq else 2
        continue
    if flag in ("-c", "--ctx-size") and val is not None:
        ctx = _parse_int(flag, val, 1)
        seen["ctx"].append(str(ctx))
        i += 1 if has_eq else 2
        continue
    if flag in ("-b", "--batch-size") and val is not None:
        batch = _parse_int(flag, val, 1)
        seen["batch"].append(str(batch))
        i += 1 if has_eq else 2
        continue
    if flag in ("-ub", "--ubatch-size") and val is not None:
        ub = _parse_int(flag, val, 1)
        seen["ub"].append(str(ub))
        i += 1 if has_eq else 2
        continue
    if flag in ("-ctk", "--cache-type-k") and val is not None:
        ctk = str(val).strip().lower()
        seen["ctk"].append(ctk)
        i += 1 if has_eq else 2
        continue
    if flag in ("-ctv", "--cache-type-v") and val is not None:
        ctv = str(val).strip().lower()
        seen["ctv"].append(ctv)
        i += 1 if has_eq else 2
        continue
    if flag in ("-ctkd", "--cache-type-k-draft") and val is not None:
        ctkd = str(val).strip().lower()
        seen["ctkd"].append(ctkd)
        i += 1 if has_eq else 2
        continue
    if flag in ("-ctvd", "--cache-type-v-draft") and val is not None:
        ctvd = str(val).strip().lower()
        seen["ctvd"].append(ctvd)
        i += 1 if has_eq else 2
        continue
    if flag in ("-np", "--parallel") and val is not None:
        np_val = _parse_int(flag, val, 1)
        seen["np"].append(str(np_val))
        i += 1 if has_eq else 2
        continue
    if flag == "--spec-type" and val is not None:
        spec_type = str(val).strip()
        seen["spec_type"].append(spec_type)
        i += 1 if has_eq else 2
        continue
    if flag in ("--spec-draft-n-max", "--draft-max", "--draft") and val is not None:
        draft_n = _parse_int(flag, val, 0)
        seen["draft_n"].append(str(draft_n))
        i += 1 if has_eq else 2
        continue
    if flag == "--spec-draft-n-ubatch" and val is not None:
        draft_ub = _parse_int(flag, val, 1)
        seen["draft_ub"].append(str(draft_ub))
        i += 1 if has_eq else 2
        continue
    if flag == "--spec-rs-seq" and val is not None:
        spec_rs_seq = _parse_int(flag, val, 0)
        seen["spec_rs_seq"].append(str(spec_rs_seq))
        i += 1 if has_eq else 2
        continue
    if flag in ("-otd", "--override-tensor-draft") and val is not None:
        raw_otd = str(val)
        if "draft_embd.weight=CPU" in raw_otd.replace(" ", ""):
            otd_draft_embd = True
        elif "draft_embd.weight=" in raw_otd.replace(" ", ""):
            otd_draft_embd = False
        i += 1 if has_eq else 2
        continue
    if takes_value and val is not None and flag not in ("-fa", "--flash-attn"):
        i += 1 if has_eq else 2
        continue
    i += 1

ambiguous = []
for key, values in seen.items():
    uniq = []
    for v in values:
        if v not in uniq:
            uniq.append(v)
    if len(uniq) > 1:
        ambiguous.append(f"{key} aliases disagree: {uniq}")

changed = []
if ctx != intended_ctx:
    changed.append(f"ctx {intended_ctx}->{ctx}")
if batch != intended_batch:
    changed.append(f"batch {intended_batch}->{batch}")
if ub != intended_ub:
    changed.append(f"ubatch {intended_ub}->{ub}")
if ctk != intended_ctk:
    changed.append(f"ctk {intended_ctk}->{ctk}")
if ctv != intended_ctv:
    changed.append(f"ctv {intended_ctv}->{ctv}")
if use_draft and ctkd != intended_ctkd:
    changed.append(f"ctkd {intended_ctkd}->{ctkd}")
if use_draft and ctvd != intended_ctvd:
    changed.append(f"ctvd {intended_ctvd}->{ctvd}")
if draft_n != intended_draft_n:
    changed.append(f"draft-n {intended_draft_n}->{draft_n}")
if use_draft and draft_ub != intended_draft_ub:
    changed.append(f"draft-ub {intended_draft_ub}->{draft_ub}")
if spec_type != intended_spec_type:
    changed.append(f"spec-type {intended_spec_type}->{spec_type}")
if spec_rs_seq != intended_spec_rs_seq:
    changed.append(f"spec-rs-seq {intended_spec_rs_seq}->{spec_rs_seq}")
if otd_draft_embd != intended_otd:
    changed.append(f"otd-draft-embd {int(intended_otd)}->{int(otd_draft_embd)}")

use_draft = use_draft and (draft_n > 0) and (mode in ("serve", "cli", "check-vram"))

preflight_refusals = []
if ambiguous:
    msg = "ambiguous final argv memory settings: " + "; ".join(ambiguous)
    if isolated_test:
        sys.stderr.write(f"WARNING: ISOLATED-TEST: {msg}; using last-wins values\n")
    else:
        preflight_refusals.append(msg)
if no_mmap:
    msg = (
        f"refusing '{mmap_token or '--no-mmap'}' with -ot token_embd.weight=CPU: "
        "disables mmap demotion and wires +467.05 MiB into AMD GART"
    )
    if force or isolated_test:
        sys.stderr.write(f"WARNING: FORCED/ISOLATED: {msg}\n")
    else:
        preflight_refusals.append(msg + " (use --force to override)")
if mode in ("serve", "check-vram") and np_val != 1:
    msg = (
        f"refusing final -np {np_val}: overrides mandatory -np 1 and may trigger "
        "+545.9 MiB VRAM blowup"
    )
    if isolated_test:
        sys.stderr.write(f"WARNING: ISOLATED-TEST: {msg}\n")
    else:
        preflight_refusals.append(msg + " (use --isolated-test only in a disposable copy)")
if changed:
    msg = "refusing passthrough that changes memory settings after estimation: " + ", ".join(changed)
    if isolated_test:
        sys.stderr.write(f"WARNING: ISOLATED-TEST: {msg}; estimator will re-read final argv\n")
    else:
        preflight_refusals.append(msg + " (use --isolated-test only in a disposable copy)")

if preflight_refusals:
    for r in preflight_refusals:
        sys.stderr.write(f"ERROR: {r}\n")
    sys.exit(1)

# Estimator inputs MUST match the last-wins flags that would execute.
if not isolated_test:
    mismatches = []
    if ctx != intended_ctx or batch != intended_batch or ub != intended_ub:
        mismatches.append("ctx/batch/ub")
    if ctk != intended_ctk or ctv != intended_ctv:
        mismatches.append("kv")
    if mismatches:
        sys.stderr.write(
            "ERROR: estimator inputs do not match final argv (" + ", ".join(mismatches) + ")\n"
        )
        sys.exit(1)

receipt_path = os.environ.get("NEUTRINO2_ESTIMATOR_RECEIPT", "").strip()
if receipt_path:
    receipt = {
        "ctx": ctx,
        "batch": batch,
        "ub": ub,
        "ctk": ctk,
        "ctv": ctv,
        "ctkd": ctkd,
        "ctvd": ctvd,
        "np": np_val,
        "draft_n": draft_n,
        "draft_ub": draft_ub,
        "spec_type": spec_type,
        "no_mmap": no_mmap,
        "use_draft": use_draft,
        "isolated_test": isolated_test,
        "final_cmd": final_cmd,
    }
    with open(receipt_path, "w", encoding="utf-8") as fh:
        json.dump(receipt, fh, indent=2)
        fh.write("\n")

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

ioreg_override = os.environ.get("NEUTRINO2_IOREG_CMD", "").strip()
ioreg_cmd = shlex.split(ioreg_override) if ioreg_override else ["ioreg", "-r", "-d", "1", "-c", ACCEL_CLASS, "-a"]
try:
    raw = subprocess.check_output(
        ioreg_cmd,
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

# Byte-exact Inkling-2-Loop VRAM estimator (carbon-vram-32k.md §1.2 & §4)
tgt_bytes_per_cell = 1024.0 * (BPE[ctk] + BPE[ctv])  # 1152 B for q4_0/q4_0
tgt_weights_mib = 4728951904 / MIB                  # 4509.88 MiB (1050 GPU tensors + iq_grid_buf)
tgt_kv_global_mib = (8 * ctx * tgt_bytes_per_cell + 8 * 81920) / MIB
swa_cells = min(ctx, ((1024 + ub + 255) // 256) * 256)
tgt_kv_swa_mib = (40 * swa_cells * tgt_bytes_per_cell + 40 * 81920) / MIB

rs_extra = max(draft_n, spec_rs_seq) if use_draft else spec_rs_seq
tgt_rs_mib = ((1 + rs_extra) * 48 * 19968 * 4) / MIB  # 3.656 MiB (D=0), 14.625 (D=3), 29.250 (rs=7)
tgt_linp_mib = (4 * 2304 * batch * 4) / MIB if (use_draft and dflash_dev) else 0.0

has_ngram = use_draft and ("ngram-mod" in spec_type)
if route == "a":
    if (not use_draft) or patched_compute:
        tgt_comp_mib = 0.297 * ub
        compute_note = f"Vulkan linear {'patched/D=0' if use_draft else 'D=0'} (0.297*{ub})"
    elif has_ngram:
        tgt_comp_mib = 99.25 + 0.273 * ub
        compute_note = f"Vulkan unpatched n_out=65 (99.25 + 0.273*{ub})"
    else:
        tgt_comp_mib = 0.36328125 * ub  # 46.50 MiB @ ub=128, 93.00 MiB @ ub=256 (CLI draft-dspark)
        compute_note = f"Vulkan CLI n_out=4 (0.363*{ub})"
else:
    dense_mask_mib = (48 * ctx * ub) / MIB
    tgt_comp_mib = 101.0 + dense_mask_mib
    compute_note = f"Metal 101 + fused DBM 48*ctx*ub={dense_mask_mib:.1f}"

dft_weights_mib = 0.0
dft_kv_mib = 0.0
dft_comp_mib = 0.0
dft_note = "disabled"
if use_draft:
    # Actual 57-tensor payload is 222.02 MiB (NOT 233.40 MiB on-disk GGUF with 11.38 MiB tokenizer header).
    if otd_draft_embd:
        dft_weights_mib = 181.45  # 222.02 - 40.57 MiB draft_embd.weight=CPU
        dft_note = "-otd draft_embd.weight=CPU"
    else:
        dft_weights_mib = 222.02
        dft_note = "actual tensor payload"
    dft_bytes_per_cell = 1024.0 * (BPE[ctkd] + BPE[ctvd])
    dft_g_cells = min(ctx, ((dft_swa_global + draft_ub + 255) // 256) * 256)
    dft_s_cells = min(ctx, ((1024 + draft_ub + 255) // 256) * 256)
    # 1x global (blk.1) + 2x SWA (blk.0, blk.2) + 3x 81,920 B Hadamard rotation matrices
    dft_kv_mib = ((dft_g_cells + 2 * dft_s_cells) * dft_bytes_per_cell + 3 * 81920) / MIB
    if patched_compute:
        dft_comp_mib = 3.80 + 0.128 * draft_ub
    else:
        dft_comp_mib = 1.33 + 1.538 * draft_ub

overhead_mib = (6.25 if ub <= 128 else 8.25) if use_draft else (5.00 if ub <= 128 else 7.00)

base_est_mib = tgt_weights_mib + tgt_kv_global_mib + tgt_kv_swa_mib + tgt_rs_mib + tgt_linp_mib + tgt_comp_mib
draft_total_mib = dft_weights_mib + dft_kv_mib + dft_comp_mib
est_delta_mib = base_est_mib + draft_total_mib + overhead_mib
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
    if use_draft and has_ngram:
        hints.append("--spec-type draft-dspark (drops n_outputs_max 65->4)")
    if use_draft and not otd_draft_embd:
        hints.append("--otd-draft-embd (-40.57 MiB)")
    if use_draft and (ctkd == "f16" or ctvd == "f16"):
        hints.append("--draft-kv q4_0/q4_0 (-30.90 MiB)")
    if use_draft and draft_ub > 32:
        hints.append("--draft-ub 32")
    if use_draft:
        hints.append("--draft-n 0 (disables drafter)")
    if ctk != "q4_0" or ctv != "q4_0":
        hints.append("--kv q4_0/q4_0")
    if ub > 128:
        hints.append("--ub 128 --batch 128")
    if ctx > 16384:
        hints.append("--ctx 16384")
    hint_str = ", ".join(hints) if hints else "reduce --ctx or --ub"
    refusals.append(
        f"Estimated VRAM delta {est_delta_mib:.1f} MiB > {CEILING_MIB:.0f} MiB ceiling "
        f"(base {base_est_mib:.1f} + drafter {draft_total_mib:.1f} + ovh {overhead_mib:.1f} MiB). "
        f"Remediation: try {hint_str}."
    )

if projected_free_mib < MIN_HEADROOM_MIB:
    refusals.append(
        f"Projected free dual-display VRAM headroom {projected_free_mib:.1f} MiB < "
        f"{MIN_HEADROOM_MIB:.0f} MiB floor (reclaimable {reclaimable_mib:.1f} - est "
        f"{est_delta_mib:.1f}). Close GPU-heavy apps (Chrome/Electron tabs, video editors) "
        f"or lower footprint (e.g. --profile ultra-safe) and retry."
    )

# Print budget table (stderr for launch modes, stdout for check-vram)
out = sys.stdout if mode == "check-vram" else sys.stderr
temp_str = f" | Temp: {temp_c} C" if temp_c is not None else ""
out.write(f"=== Neutrino-2 iMac Pre-Flight VRAM Check (Navi 14 ioreg plist, profile={profile}) ===\n")
out.write(
    f"  GPU VRAM total:        {total_vram_mib:8.1f} MiB "
    f"(inUse {in_use_mib:.1f} | free {vram_free_mib:.1f} | orphanReuse {orphan_reuse_mib:.1f}){temp_str}\n"
)
out.write(
    f"  Reclaimable headroom:  {reclaimable_mib:8.1f} MiB "
    f"(evictWait={evict_wait} texPO={tex_po} ioSurfPO={ios_po} surfBufPO={surf_po} rec={recovery_count})\n"
)
out.write(f"  Target weights+iqgrid: {tgt_weights_mib:8.2f} MiB (token_embd.weight=CPU saves 467.05 MiB)\n")
out.write(f"  Target KV global+rot:  {tgt_kv_global_mib:8.2f} MiB (8x ctx={ctx}, {ctk}/{ctv}, +0.63 MiB rot)\n")
out.write(f"  Target KV SWA+rot:     {tgt_kv_swa_mib:8.2f} MiB (40x {swa_cells} cells, {ctk}/{ctv}, +3.13 MiB rot)\n")
out.write(f"  Target ShortConv RS:   {tgt_rs_mib:8.2f} MiB ({1 + rs_extra} slots, rs_extra={rs_extra})\n")
out.write(f"  Target layer_inp_dev:  {tgt_linp_mib:8.2f} MiB (batch={batch}, dflash_dev={int(dflash_dev)})\n")
out.write(f"  Target compute est:    {tgt_comp_mib:8.2f} MiB ({compute_note})\n")
if use_draft:
    out.write(
        f"  Drafter (n={draft_n}, ub={draft_ub}): {draft_total_mib:8.2f} MiB "
        f"(w={dft_weights_mib:.2f} [{dft_note}] + kv({ctkd}/{ctvd})={dft_kv_mib:.2f} "
        f"[1x{dft_g_cells}+2x{dft_s_cells}+rot] + comp={dft_comp_mib:.2f})\n"
    )
else:
    out.write("  Drafter:                   disabled\n")
out.write(f"  Prealloc + MVK ovh:    {overhead_mib:8.2f} MiB\n")
out.write(
    f"  Estimated delta total: {est_delta_mib:8.2f} MiB / {CEILING_MIB:.0f} MiB ceiling "
    f"(base={base_est_mib:.2f} MiB)\n"
)
out.write(
    f"  Projected headroom:    {projected_free_mib:8.2f} MiB (floor: {MIN_HEADROOM_MIB:.0f} MiB)\n"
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

# CMD was already assembled and validated (including EXTRA_ARGS) before pre-flight.

# Pre-flight launch banner (6 lines)
if (( USE_DRAFT == 1 )); then
  DRAFT_BANNER="ON (n=$DRAFT_N, ub=$DRAFT_UB, type=$SPEC_TYPE, model=$DRAFT_MODEL"
  if (( DRAFT_KV_EXPLICIT == 1 )); then
    DRAFT_BANNER="${DRAFT_BANNER}, draft-kv=$CTKD/$CTVD"
  fi
  if (( OTD_DRAFT_EMBD == 1 )); then
    DRAFT_BANNER="${DRAFT_BANNER}, otd=draft_embd=CPU"
  fi
  if (( SPEC_RS_SEQ > 0 )); then
    DRAFT_BANNER="${DRAFT_BANNER}, rs-seq=$SPEC_RS_SEQ"
  fi
  DRAFT_BANNER="${DRAFT_BANNER})"
else
  DRAFT_BANNER="OFF"
fi
info "------------------------------------------------------------------------"
info "Route:   $ROUTE_LABEL (requested: $ROUTE) | Profile: $PROFILE"
info "Mode:    $MODE | Binary: $BIN_PATH"
info "Model:   $MODEL"
info "Config:  kv=$KV_NORM ctx=$CTX batch=$BATCH ub=$UB threads=$THREADS$(if [[ "$MODE" == "serve" ]]; then printf ' np=1'; fi)"
if [[ "$MODE" == "serve" ]]; then
  info "API:     http://$HOST:$PORT/v1 (OpenAI-compatible${ALIAS:+; model alias: $ALIAS})"
fi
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
