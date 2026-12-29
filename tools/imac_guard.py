#!/usr/bin/env python3
"""Shared iMac Neutrino-2 mutual-exclusion, :8104 readiness, and MoltenVK guard.

Replaces brittle substring grep over `ps` output so remote SSH clients
mentioning UsualKettle/llama-server do NOT trigger false positives on the iMac,
while still failing closed on process-inspection errors, local UsualKettle /
CPU llama conflicts, competing local GPU llama-server processes, and malformed
or occupied :8104 HTTP JSON responses.
"""
import argparse
import json
import math
import os
import shlex
import subprocess
import sys

REMOTE_TRANSPORTS = frozenset({
    "ssh", "scp", "sftp", "rsync", "mosh", "mosh-client", "autossh",
})

LOCAL_WRAPPERS = frozenset({
    "env", "nice", "nohup", "caffeinate", "sudo", "time", "exec", "command",
})

LLAMA_BINS = frozenset({
    "llama-server", "llama-cli", "llama-bench", "llama-completion",
})

# Wrapper flags that take a separate value argument
WRAPPER_VAL_FLAGS = {
    "env": frozenset({"-u", "-C", "-S"}),
    "nice": frozenset({"-n"}),
    "sudo": frozenset({"-u", "-g", "-h", "-p", "-C", "-D", "-R", "-T", "-U"}),
    "caffeinate": frozenset({"-t", "-w"}),
}

HIJACK_ENV_VARS = ("VULKAN_SDK", "VK_ICD_FILENAMES", "VK_DRIVER_FILES", "VK_LAYER_PATH")


def _tokenize(cmdline):
    try:
        return shlex.split(cmdline, posix=True)
    except ValueError:
        return cmdline.split()


def _unwrap_local_exec(comm, args_str):
    """Return (exe_basename, exe_argv) for the actual local program.

    Unwraps local exec wrappers (env/nice/nohup/caffeinate/sudo/time) but NEVER
    recurses into remote transports (ssh/scp/sftp/rsync/mosh/autossh).
    """
    comm_base = os.path.basename(comm.strip())
    tokens = _tokenize(args_str.strip()) if args_str.strip() else ([comm_base] if comm_base else [])
    if not tokens:
        return comm_base, []

    # macOS ps renders executable paths in args without shell quoting. Trust
    # ucomm for direct launches from checkout paths that include spaces.
    if comm_base in REMOTE_TRANSPORTS or comm_base in LLAMA_BINS or is_local_kettle_exe(comm_base):
        return comm_base, tokens

    idx = 0
    while idx < len(tokens):
        base = os.path.basename(tokens[idx])
        if base in REMOTE_TRANSPORTS:
            return base, tokens[idx:]
        if base not in LOCAL_WRAPPERS:
            return base, tokens[idx:]
        val_flags = WRAPPER_VAL_FLAGS.get(base, frozenset())
        idx += 1
        while idx < len(tokens):
            tok = tokens[idx]
            if tok == "--":
                idx += 1
                break
            if tok in val_flags:
                idx += 2
                continue
            if base == "env" and "=" in tok and not tok.startswith("-"):
                idx += 1
                continue
            if tok.startswith("-"):
                idx += 1
                continue
            break

    return comm_base, tokens


def _flag_value(argv, short_flags, long_flags):
    """Return list of values passed to any matching flag in argv."""
    vals = []
    i = 1
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            break
        if tok in short_flags or tok in long_flags:
            if i + 1 < len(argv):
                vals.append(argv[i + 1])
                i += 2
                continue
        matched = False
        for lf in long_flags:
            prefix = lf + "="
            if tok.startswith(prefix):
                vals.append(tok[len(prefix):])
                matched = True
                break
        if not matched:
            for sf in short_flags:
                if tok.startswith(sf + "="):
                    vals.append(tok[len(sf) + 1:])
                    matched = True
                    break
        i += 1
    return vals


def _is_zero_int_str(val):
    s = val.strip()
    if s.startswith("+"):
        s = s[1:]
    return s.isdigit() and int(s) == 0


def is_local_kettle_exe(base):
    low = base.lower()
    return (
        low.startswith("usualkettle")
        or low == "kettle-coopd"
        or low.startswith("start-kettle")
    )


def inspect_ps_text(ps_text, allowed_llama_port=None):
    """Classify local UsualKettle/CPU-llama conflicts and local llama-server processes.

    If `allowed_llama_port` is set (e.g. "8104"), any local `llama-server` whose
    effective port (last `-p`/`--port`, or llama.cpp default "8080" when omitted)
    differs from `allowed_llama_port` is recorded in `competing_llama_hits`.
    """
    kettle_hits = []
    llama_server_hits = []
    port_8104_hits = []
    competing_llama_hits = []
    parsed_rows = 0
    allowed_port_str = str(allowed_llama_port) if allowed_llama_port is not None else None

    for raw in ps_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        # Expect: <pid> <ucomm> <args...>
        parts = line.split(None, 2)
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        comm = parts[1]
        args_str = parts[2] if len(parts) >= 3 else comm
        parsed_rows += 1

        exe_base, argv = _unwrap_local_exec(comm, args_str)
        if exe_base in REMOTE_TRANSPORTS:
            continue

        if is_local_kettle_exe(exe_base):
            kettle_hits.append({"pid": pid, "exe": exe_base, "reason": "local_kettle_exe"})
            continue

        if exe_base in LLAMA_BINS:
            ngl_vals = _flag_value(argv, {"-ngl"}, {"--n-gpu-layers", "--gpu-layers"})
            is_cpu_llama = any(_is_zero_int_str(v) for v in ngl_vals)
            if is_cpu_llama:
                kettle_hits.append({"pid": pid, "exe": exe_base, "reason": "local_cpu_llama"})
            if exe_base == "llama-server":
                port_vals = _flag_value(argv, {"-p"}, {"--port"})
                alias_vals = _flag_value(argv, {"-a"}, {"--alias"})
                eff_port = port_vals[-1] if port_vals else "8080"
                hit = {
                    "pid": pid,
                    "exe": exe_base,
                    "port": eff_port,
                    "ports": port_vals,
                    "aliases": alias_vals,
                }
                llama_server_hits.append(hit)
                if eff_port == "8104":
                    port_8104_hits.append(hit)
                if allowed_port_str is not None and not is_cpu_llama and eff_port != allowed_port_str:
                    competing_llama_hits.append(hit)

    return {
        "parsed_rows": parsed_rows,
        "kettle_hits": kettle_hits,
        "llama_server_hits": llama_server_hits,
        "port_8104_hits": port_8104_hits,
        "competing_llama_hits": competing_llama_hits,
    }


def run_ps(ps_cmd_override=None):
    if ps_cmd_override:
        cmd = shlex.split(ps_cmd_override)
    else:
        cmd = ["ps", "-axww", "-o", "pid=,ucomm=,args="]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except Exception as exc:
        raise RuntimeError(f"process inspection command failed: {exc}") from exc
    if proc.returncode != 0:
        err = (proc.stderr or "").strip()
        raise RuntimeError(f"process inspection exited {proc.returncode}: {err}")
    if not proc.stdout.strip():
        raise RuntimeError("process inspection returned empty output")
    return proc.stdout


def scrub_moltenvk_env(route_a_bin, current_env=None):
    """Return scrubbed DYLD_LIBRARY_PATH / DYLD_FALLBACK_LIBRARY_PATH and dropped vars.

    Removes VulkanSDK paths and foreign libMoltenVK.dylib directories while
    preserving Homebrew MoltenVK (/opt/molten-vk/ and /Cellar/molten-vk/, case-insensitive).
    """
    env = os.environ if current_env is None else current_env
    dropped = [k for k in HIJACK_ENV_VARS if k in env]

    def _clean_path(val):
        kept = []
        removed = []
        for entry in (val or "").split(":"):
            if not entry:
                continue
            low = entry.lower()
            is_sdk = "vulkansdk" in low
            has_foreign_mvk = (
                os.path.isfile(os.path.join(entry, "libMoltenVK.dylib"))
                and "/opt/molten-vk/" not in low
                and "/cellar/molten-vk/" not in low
            )
            if is_sdk or has_foreign_mvk:
                removed.append(entry)
                continue
            if entry not in kept:
                kept.append(entry)
        return kept, removed

    dyld_kept, dyld_removed = _clean_path(env.get("DYLD_LIBRARY_PATH", ""))
    fb_kept, fb_removed = _clean_path(env.get("DYLD_FALLBACK_LIBRARY_PATH", ""))

    # Always keep route_a_bin first in DYLD_LIBRARY_PATH
    dyld_final = [route_a_bin] + [e for e in dyld_kept if e != route_a_bin]
    return {
        "unset_vars": list(HIJACK_ENV_VARS),
        "dropped_present_vars": dropped,
        "dyld_library_path": ":".join(dyld_final),
        "dyld_fallback_library_path": ":".join(fb_kept),
        "removed_dyld_entries": dyld_removed,
        "removed_fallback_entries": fb_removed,
    }


def _reject_duplicate_keys(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def _reject_constant(token):
    raise ValueError(f"invalid JSON constant: {token!r}")


def _reject_nonfinite_float(token):
    val = float(token)
    if not math.isfinite(val):
        raise ValueError(f"non-finite JSON float: {token!r}")
    return val


def _strict_json_loads(raw_text):
    if isinstance(raw_text, bytes):
        raw_text = raw_text.decode("utf-8", errors="strict")
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("empty JSON body")
    if raw_text.startswith("\ufeff"):
        raise ValueError("unexpected UTF-8 BOM")
    return json.loads(
        raw_text,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_constant,
        parse_float=_reject_nonfinite_float,
    )


def validate_slots(raw_json, require_idle=True, expected_count=None):
    """Strictly validate :8104 /slots JSON across every slot entry.

    Rejects empty/non-JSON/duplicate-key/NaN/BOM responses, empty lists `[]`,
    malformed entries `[{}]`, missing/null/non-bool `is_processing`,
    missing/non-int/bool/negative/duplicate `id`, contradictory extra flags or
    non-idle/bool/float `state`, and unexpected slot count when `expected_count`
    is set.

    Returns `(ok: bool, state: str, reason: str, summary: dict)` where `state`
    is one of: `"idle"`, `"occupied"`, `"malformed"`, `"count_mismatch"`.
    """
    empty_summary = {"count": 0, "busy_ids": [], "slots": []}
    try:
        slots = _strict_json_loads(raw_json)
    except Exception as exc:
        return False, "malformed", f"invalid_slots_json: {exc}", empty_summary

    if not isinstance(slots, list):
        return False, "malformed", f"slots_not_list: got {type(slots).__name__}", empty_summary
    if len(slots) < 1:
        return False, "malformed", "slots_empty", empty_summary

    seen_ids = set()
    busy_ids = []
    compact = []
    for idx, entry in enumerate(slots):
        if not isinstance(entry, dict):
            return False, "malformed", f"slot[{idx}]_not_dict: got {type(entry).__name__}", empty_summary
        if "id" not in entry:
            return False, "malformed", f"slot[{idx}]_missing_id", empty_summary
        sid = entry["id"]
        if type(sid) is not int or sid < 0:
            return False, "malformed", f"slot[{idx}]_invalid_id: got {sid!r}", empty_summary
        if sid in seen_ids:
            return False, "malformed", f"slot[{idx}]_duplicate_id: {sid}", empty_summary
        seen_ids.add(sid)

        if "is_processing" not in entry:
            return False, "malformed", f"slot[{idx}]_missing_is_processing", empty_summary
        proc = entry["is_processing"]
        if type(proc) is not bool:
            return False, "malformed", f"slot[{idx}]_invalid_is_processing_type: got {type(proc).__name__}", empty_summary

        if "n_ctx" in entry:
            n_ctx = entry["n_ctx"]
            if type(n_ctx) is not int or n_ctx <= 0:
                return False, "malformed", f"slot[{idx}]_invalid_n_ctx: got {n_ctx!r}", empty_summary
        if "speculative" in entry and type(entry["speculative"]) is not bool:
            return False, "malformed", f"slot[{idx}]_invalid_speculative: got {entry['speculative']!r}", empty_summary

        for extra_flag in ("busy", "is_active", "processing", "stop_processing"):
            if extra_flag in entry:
                val = entry[extra_flag]
                if type(val) is not bool:
                    return False, "malformed", f"slot[{idx}]_{extra_flag}_not_bool: {val!r}", empty_summary
                if val is True and proc is False:
                    return False, "malformed", f"slot[{idx}]_{extra_flag}_contradicts_is_processing", empty_summary

        if "state" in entry:
            st = entry["state"]
            if type(st) is bool or type(st) is float:
                return False, "malformed", f"slot[{idx}]_invalid_state_type: {st!r}", empty_summary
            if proc is False and st not in (None, 0, "idle"):
                return False, "malformed", f"slot[{idx}]_non_idle_state: {st!r}", empty_summary
            if proc is True and st not in (None, 1, 2, "processing", "started"):
                return False, "malformed", f"slot[{idx}]_invalid_busy_state: {st!r}", empty_summary

        if proc is True:
            busy_ids.append(sid)

        compact.append({
            "id": sid,
            "is_processing": proc,
            "n_ctx": entry.get("n_ctx"),
            "speculative": entry.get("speculative"),
        })

    summary = {"count": len(slots), "busy_ids": busy_ids, "slots": compact}
    if expected_count is not None and len(slots) != expected_count:
        return (
            False,
            "count_mismatch",
            f"slots_count_mismatch: got {len(slots)}, expected {expected_count}",
            summary,
        )

    if expected_count is not None and seen_ids != set(range(len(slots))):
        return False, "malformed", "slot IDs must cover the configured zero-based range", summary

    if busy_ids:
        if require_idle:
            return False, "occupied", f"slot_busy: ids={busy_ids}", summary
        return True, "occupied", f"occupied: busy_ids={busy_ids} count={len(slots)}", summary

    return True, "idle", f"idle: count={len(slots)}", summary


def check_slots_idle(raw_json, expected_count=None):
    """Conservative idle check for :8104 /slots. Returns (is_idle: bool, reason: str)."""
    ok, _state, reason, _summary = validate_slots(
        raw_json, require_idle=True, expected_count=expected_count
    )
    return ok, reason


def check_health_ok(raw_json):
    """Strict health check verifying JSON object with status == 'ok'."""
    try:
        body = _strict_json_loads(raw_json)
    except Exception as exc:
        return False, f"invalid_health_json: {exc}"
    if not isinstance(body, dict):
        return False, f"health_not_object: got {type(body).__name__}"
    if body.get("status") != "ok":
        return False, f"health_status_not_ok: {body.get('status')!r}"
    return True, "ok"


def check_models_has_alias(raw_json, alias):
    """Strict /v1/models check verifying JSON object with data[] containing alias."""
    try:
        body = _strict_json_loads(raw_json)
    except Exception as exc:
        return False, f"invalid_models_json: {exc}", []
    if not isinstance(body, dict):
        return False, f"models_not_object: got {type(body).__name__}", []
    data = body.get("data")
    if not isinstance(data, list) or len(data) < 1:
        return False, "models_data_missing_or_empty", []
    ids = []
    for idx, entry in enumerate(data):
        if not isinstance(entry, dict):
            return False, f"models_data[{idx}]_not_dict", []
        mid = entry.get("id")
        if not isinstance(mid, str) or not mid:
            return False, f"models_data[{idx}]_invalid_id: {mid!r}", []
        ids.append(mid)
    if alias not in ids:
        return False, f"alias_not_found: expected={alias!r} got={ids!r}", ids
    return True, f"ok: ids={ids}", ids


# Deprecated aliases retained solely for import compatibility (no Gemma behavior)
check_gemma_slots_idle = check_slots_idle
check_gemma_health_ok = check_health_ok


def main():
    ap = argparse.ArgumentParser(description="Neutrino-2 iMac mutual-exclusion, readiness, and MoltenVK guard")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan", help="Inspect local processes for UsualKettle/CPU-llama and competing llama-server")
    p_scan.add_argument("--ps-cmd", default=os.environ.get("NEUTRINO2_PS_CMD", ""))
    p_scan.add_argument("--allow-port", default=None, help="Managed llama-server port allowed on GPU (e.g. 8104)")

    p_env = sub.add_parser("scrub-env", help="Emit shell commands to scrub inherited VulkanSDK/MoltenVK env")
    p_env.add_argument("--bin-dir", required=True)
    p_env.add_argument("--json", action="store_true")

    p_slots = sub.add_parser("check-slots", help="Strictly validate :8104 /slots JSON from stdin")
    p_slots.add_argument("--allow-occupied", action="store_true", help="Exit 0 when schema is valid even if slot is busy")
    p_slots.add_argument("--expected-count", type=int, default=None, help="Require exact slot count (e.g. 1 for -np 1)")

    sub.add_parser("check-health", help="Strictly validate :8104 /health JSON from stdin")

    p_models = sub.add_parser("check-models", help="Strictly validate :8104 /v1/models JSON from stdin")
    p_models.add_argument("--alias", required=True, help="Expected model id/alias (e.g. neutrino-2)")

    args = ap.parse_args()
    if args.cmd == "check-slots":
        raw = sys.stdin.buffer.read()
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            print(json.dumps({"idle": False, "valid": False, "state": "malformed", "reason": f"invalid_utf8: {exc}"}))
            sys.exit(2)
        ok, state, reason, summary = validate_slots(
            text,
            require_idle=(not args.allow_occupied),
            expected_count=args.expected_count,
        )
        print(json.dumps({
            "ok": ok,
            "idle": state == "idle",
            "valid": state in ("idle", "occupied"),
            "state": state,
            "reason": reason,
            "count": summary["count"],
            "busy_ids": summary["busy_ids"],
            "slots": summary["slots"],
        }))
        sys.exit(0 if ok else 1)

    if args.cmd == "check-health":
        raw = sys.stdin.buffer.read()
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            print(json.dumps({"ok": False, "reason": f"invalid_utf8: {exc}"}))
            sys.exit(2)
        ok, reason = check_health_ok(text)
        print(json.dumps({"ok": ok, "reason": reason}))
        sys.exit(0 if ok else 1)

    if args.cmd == "check-models":
        raw = sys.stdin.buffer.read()
        try:
            text = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            print(json.dumps({"ok": False, "reason": f"invalid_utf8: {exc}", "ids": []}))
            sys.exit(2)
        ok, reason, ids = check_models_has_alias(text, args.alias)
        print(json.dumps({"ok": ok, "reason": reason, "ids": ids}))
        sys.exit(0 if ok else 1)

    if args.cmd == "scan":
        try:
            ps_text = run_ps(args.ps_cmd or None)
            result = inspect_ps_text(ps_text, allowed_llama_port=args.allow_port)
            if result["parsed_rows"] == 0:
                raise RuntimeError("process inspection produced zero parseable rows")
        except RuntimeError as exc:
            print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
            sys.exit(2)
        result["ok"] = True
        print(json.dumps(result))
        return

    if args.cmd == "scrub-env":
        res = scrub_moltenvk_env(args.bin_dir)
        if args.json:
            print(json.dumps(res))
        else:
            for k in res["unset_vars"]:
                print(f"unset {k}")
            print(f"export DYLD_LIBRARY_PATH={shlex.quote(res['dyld_library_path'])}")
            if res["dyld_fallback_library_path"]:
                print(f"export DYLD_FALLBACK_LIBRARY_PATH={shlex.quote(res['dyld_fallback_library_path'])}")
            else:
                print("unset DYLD_FALLBACK_LIBRARY_PATH")
            if res["dropped_present_vars"] or res["removed_dyld_entries"] or res["removed_fallback_entries"]:
                note = (
                    f"scrubbed vars={res['dropped_present_vars']} "
                    f"dyld={res['removed_dyld_entries']} fb={res['removed_fallback_entries']}"
                )
                print(f"echo {shlex.quote('INFO: ' + note)} >&2")
        return


if __name__ == "__main__":
    main()
