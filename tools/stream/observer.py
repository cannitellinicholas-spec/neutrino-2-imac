"""Offline, read-only assessment of a narrow synthetic SSE dialect.

No generation, token changes, callbacks, tool dispatch or enforcement path.
"""
from dataclasses import dataclass, field
import json


@dataclass(frozen=True)
class Assessment:
    label: str
    issue: str = ""
    events: int = 0
    payloads: int = 0
    reasoning_events: int = 0
    text_events: int = 0
    tool_events: int = 0
    enforcement: bool = field(default=False, init=False)


class Reject(Exception):
    pass


def require(ok, why):
    if not ok:
        raise Reject(why)


def parse_object(payload):
    def unique(items):
        obj = dict(items)
        require(len(obj) == len(items), "duplicate_key")
        return obj

    def reject_constant(_):
        raise Reject("nonfinite_json")

    try:
        obj = json.loads(payload, object_pairs_hook=unique, parse_constant=reject_constant)
        require(isinstance(obj, dict), "expected_object")
        # Reject escaped lone surrogates and floating-point overflow (e.g. 1e999).
        json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, RecursionError, OverflowError):
        raise Reject("malformed_json")
    return obj


def fixture_object(text):
    obj = parse_object(text)
    require(set(obj) == {"seq", "mark"} and type(obj["seq"]) is int
            and obj["seq"] == 7 and obj["mark"] == "✓", "fixture_mismatch")


def packets(chunks):
    # Deliberately bounded offline buffering. Never decide from a partial prefix.
    buf = bytearray()
    for i, block in enumerate(chunks):
        require(i < 16384 and type(block) is bytes and len(buf)+len(block) <= 65536, "input_limit")
        buf.extend(block)
    try:
        wire = buf.decode("utf-8", "strict").replace("\r\n", "\n")
    except UnicodeDecodeError:
        raise Reject("invalid_utf8")
    require("\r" not in wire and wire.endswith("\n\n"), "incomplete_frame")
    for frame in wire.split("\n\n"):
        if not frame:
            continue
        fields = [line for line in frame.split("\n") if not line.startswith(":")]
        if not fields:
            continue
        require(len(fields) == 1 and fields[0].startswith("data:"), "bad_frame")
        yield fields[0][5:].strip(" ")


def assess(chunks, contract="observe"):
    """Recognize only complete, caller-declared synthetic fixtures. Return metadata only."""
    counts = dict(events=0, payloads=0, reasoning_events=0, text_events=0, tool_events=0)
    texts, ids, names, args = [], [], [], []
    identity, finish, done, typed = {}, None, False, False
    try:
        require(contract in ("observe", "fixture_json", "fixture_tool"), "unknown_contract")
        for payload in packets(chunks):
            require(not done, "after_done")
            if payload == "[DONE]":
                require(finish is not None, "missing_finish")
                done = True
                continue
            event = parse_object(payload)
            counts["events"] += 1
            require(counts["events"] <= 512, "event_limit")
            require(set(event) <= {"id","model","choices","usage","timings"}, "unknown_event")
            for key in ("id", "model"):
                if key in event:
                    v = event[key]
                    require(isinstance(v,str) and v and identity.setdefault(key,v) == v, "identity_change")
            for key in ("usage", "timings"):
                require(event.get(key) is None or isinstance(event[key],dict), "bad_metadata")
            choices = event.get("choices")
            if choices == []:
                require(finish and any(isinstance(event.get(k),dict) for k in ("usage","timings")),
                        "unexpected_control")
                continue
            require(not finish, "choice_after_finish")
            require(isinstance(choices,list) and len(choices)==1 and isinstance(choices[0],dict), "bad_choice")
            choice = choices[0]
            require(set(choice) <= {"index","delta","finish_reason"} and
                    type(choice.get("index")) is int and choice["index"]==0, "bad_index")
            delta = choice.get("delta")
            require(isinstance(delta,dict) and set(delta) <= {"role","content","reasoning_content","tool_calls"},
                    "bad_delta")
            if "role" in delta:
                require(delta["role"]=="assistant" and counts["events"]==1, "bad_role")
            reason, text = delta.get("reasoning_content"), delta.get("content")
            require(all(v is None or isinstance(v,str) for v in (reason,text)), "bad_text_type")
            if reason:
                counts["reasoning_events"] += 1
            if text:
                texts.append(text)
                counts["text_events"] += 1
            fragments = delta.get("tool_calls", [])
            require(isinstance(fragments,list) and len(fragments)<=1, "ambiguous_tools")
            if fragments:
                part = fragments[0]
                require(isinstance(part,dict) and set(part) <= {"index","type","id","function"} and
                        type(part.get("index")) is int and part["index"]==0, "bad_tool_index")
                if "type" in part:
                    require(part["type"]=="function" and not typed, "bad_tool_type")
                    typed = True
                fn = part.get("function",{})
                require(isinstance(fn,dict) and set(fn) <= {"name","arguments"}, "bad_tool_function")
                contributes = False
                for obj,key,target in ((part,"id",ids),(fn,"name",names),(fn,"arguments",args)):
                    if key in obj:
                        require(isinstance(obj[key],str), "bad_tool_field")
                        target.append(obj[key])
                        contributes |= bool(obj[key])
                require(contributes, "empty_tool_fragment")
                counts["tool_events"] += 1
            counts["payloads"] += int(bool(text or reason or fragments))
            finish = choice.get("finish_reason")
            require(finish in (None,"stop","tool_calls"), "invalid_finish")
        require(done, "missing_done")
        tool = counts["tool_events"] > 0
        require((finish=="tool_calls")==tool, "finish_mismatch")
        if tool:
            require(typed and "".join(ids)=="synthetic-0" and "".join(names)=="fixture_only", "unknown_tool")
            fixture_object("".join(args))
            if texts:
                label="bypass_mixed"
            else:
                label="fixture_tool" if contract=="fixture_tool" else "bypass_tool"
        elif not texts:
            require(counts["reasoning_events"]>0, "empty_response")
            label="bypass_reasoning"
        elif contract=="fixture_json":
            fixture_object("".join(texts))
            label="fixture_json"
        else:
            label="bypass_text"
        return Assessment(label, **counts)
    except Reject as err:
        return Assessment("invalid", str(err), **counts)


def receipt_issue(row):
    """Supplementary V104 timing check only. Empty result means no contradiction detected."""
    if not isinstance(row,dict) or row.get("schema_version")!="bench_client_v104" or row.get("stream") is not True:
        return "unassessed"
    fields = ("payload_chunks","control_chunks","stream_chunk_count","first_payload_s","last_payload_s",
              "finish_s","elapsed_s","payload_span_s","post_payload_s","ttft_tool_s",
              "ttft_reasoning_s","ttft_content_s","tool_calls","content","reasoning_content")
    if not all(k in row for k in fields):
        return "unassessed"
    if row.get("stream_done_seen") is not True or row.get("stream_errors")!=[]:
        return "unfinished_stream"
    p,c,n = [row[k] for k in fields[:3]]
    if not all(type(v) is int and v>=0 for v in (p,c,n)) or p==0 or p+c!=n:
        return "chunk_counts"
    calls = row["tool_calls"]
    if not isinstance(calls,list) or any(not isinstance(row[k],str) for k in ("content","reasoning_content")):
        return "bad_channels"
    if not calls and row["ttft_tool_s"] is not None:
        return "tool_timing_without_calls"
    if row.get("finish_reason") != ("tool_calls" if calls else "stop"):
        return "finish_mismatch"
    def valid(x):
        return type(x) in (float,int) and 0 <= x < float("inf") and x <= 2**53
    a,b,f,end,span,post = [row[k] for k in fields[3:9]]
    if not all(valid(x) for x in (a,b,f,end,span,post)) or not a<=b<=f<=end:
        return "time_order"
    # The client rounds each timestamp and interval independently to 4 decimals.
    if abs((b-a)-span) > .000151 or abs((end-b)-post) > .000151:
        return "time_span"
    firsts = []
    for value,key in ((calls,"ttft_tool_s"),(row["content"],"ttft_content_s"),
                      (row["reasoning_content"],"ttft_reasoning_s")):
        t = row[key]
        if bool(value) != (t is not None) or (t is not None and (not valid(t) or not a<=t<=b)):
            return "channel_time"
        if t is not None:
            firsts.append(t)
    if not firsts or min(firsts)!=a or len(set(firsts+[b]))>p:
        return "payload_evidence"
    return ""
