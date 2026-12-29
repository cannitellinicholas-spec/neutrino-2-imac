"""Entirely synthetic streams. Function fragments are inert strings."""
import copy
import json
import unittest
from collections import Counter

from observer import assess, receipt_issue

DONE=b'data: [DONE]\n\n'
OBJ='{"seq":7,"mark":"✓"}'
TOTAL=Counter()


def frame(data):
    return b'data: '+json.dumps(data,ensure_ascii=False,separators=(',',':')).encode()+b'\n\n'


def event(delta, finish=None, **metadata):
    return frame({"choices":[{"index":0,"delta":delta,"finish_reason":finish}],**metadata})


def content(text):
    return event({"content":text},"stop")+DONE


def tool_parts():
    return [
        {"index":0,"type":"function","id":"synthetic-","function":{"name":"fixture_","arguments":'{"seq":'}},
        {"index":0,"id":"0","function":{"name":"only","arguments":'7,"mark":"✓"}'}},
    ]


def tool_stream(parts=None,finish="tool_calls"):
    parts=tool_parts() if parts is None else parts
    return b''.join(event({"tool_calls":[p]}) for p in parts)+event({},finish)+DONE


def receipt():
    return dict(schema_version='bench_client_v104',stream=True,stream_done_seen=True,stream_errors=[],
                stream_chunk_count=4,payload_chunks=2,control_chunks=2,finish_reason="stop",
                ttft_reasoning_s=.1,ttft_content_s=.3,ttft_tool_s=None,reasoning_content='r',content='x',tool_calls=[],
                first_payload_s=.1,last_payload_s=.3,payload_span_s=.2,finish_s=.4,elapsed_s=.7,post_payload_s=.4)


class Streams(unittest.TestCase):
    def check(self, raw, label, mode="observe", issue=None):
        witness=bytes(raw)
        result=assess([raw],mode)
        self.assertFalse(result.enforcement)
        self.assertEqual(raw,witness)
        self.assertEqual(result.label,label,result)
        if issue:
            self.assertEqual(result.issue,issue)
        TOTAL["stream/"+label]+=1
        return result

    def test_boundary_modes(self):
        self.check(content(OBJ),"bypass_text")
        self.check(content(OBJ),"fixture_json","fixture_json")
        self.check(content(OBJ),"bypass_text","fixture_tool")
        self.check(tool_stream(),"bypass_tool")
        self.check(tool_stream(),"fixture_tool","fixture_tool")
        self.check(event({"reasoning_content":"{}"},"stop")+DONE,"bypass_reasoning","fixture_json")
        for sample in ("QUARTZ-914","<think>"+OBJ+"</think>","<tool_call>"+OBJ+"</tool_call>",
                       "~~~json\n"+OBJ+"\n~~~","prose "+OBJ,"{}","{broken", " ", "Δ café"):
            self.check(content(sample),"bypass_text")
        self.check(event({"content":"<thi"})+event({"content":"nk>"})+content(OBJ+"</think>"),"bypass_text")
        self.check(content(OBJ),"invalid","unknown","unknown_contract")

    def test_reasoning_and_mixed_channels(self):
        reasoning=event({"reasoning_content":"unfinished { <tool_call>"})
        x=self.check(reasoning+tool_stream(),"fixture_tool","fixture_tool")
        self.assertEqual((x.reasoning_events,x.tool_events,x.text_events,x.payloads),(1,2,0,3))
        self.check(reasoning+content(OBJ),"fixture_json","fixture_json")
        for text in (" ","synthetic-prose",OBJ,"<think>"):
            self.check(reasoning+event({"content":text})+tool_stream(),"bypass_mixed","fixture_tool")
        self.check(event({"reasoning_content":"r","content":"a","tool_calls":[tool_parts()[0]]})
                   +tool_stream(tool_parts()[1:]),"bypass_mixed","fixture_tool")

    def test_chunking_and_metadata(self):
        role=event({"role":"assistant"},id="test-only")
        usage=frame({"choices":[],"usage":{"completion_tokens":3}})
        raw=(b': heartbeat\n\n'+role+event({"content":OBJ[:10]})+event({"content":OBJ[10:]},"stop")+usage+DONE)
        self.assertEqual(self.check(raw,"fixture_json","fixture_json").payloads,2)
        for wire,mode in [(raw,"fixture_json"),(tool_stream().replace(b'\n',b'\r\n'),"fixture_tool")]:
            expected=assess([wire],mode)
            self.assertEqual(expected.label,mode)
            for cut in range(1,len(wire)):
                self.assertEqual(assess([wire[:cut],wire[cut:]],mode),expected)
                TOTAL["chunk_splits"]+=1
            self.assertEqual(assess([bytes([x]) for x in wire],mode),expected)
            TOTAL["bytewise"]+=1

    def test_malformed_wire(self):
        for raw in (b'\xff', b'\xe2\x82', b'\xc0\x80'):
            self.check(content("test").replace(b'test',raw),"invalid",issue="invalid_utf8")
        for payload in (b'{',b'null',b'[]',b'{"choices":[],"choices":[]}',b'{"x":NaN}',
                        b'{"x":1e10000}',b'{"x":"\\ud800"}',b'{} trailing'):
            self.check(b'data: '+payload+b'\n\n'+DONE,"invalid")
        for raw in (b'unknown: x\n\n', b'data: {}\ndata: {}\n\n', b'\rdata: {}\n\n',
                    b'a' * 65537, event({"content":7},"stop")+DONE, frame({"error":"synthetic"})+DONE):
            self.check(raw,"invalid")
        self.check(event({"content":"x"},id="a")+event({},"stop",id="b")+DONE,"invalid",issue="identity_change")
        self.check(event({"function_call":{}},"stop")+DONE,"invalid",issue="bad_delta")
        self.check(frame({"choices":[{},{}]})+DONE,"invalid",issue="bad_choice")

    def test_json_contract(self):
        for text in ('{"seq":7',OBJ+' '+OBJ,OBJ+' trailing', '{"seq":7,"mark":"✓","seq":7}',
                     '{"seq":true,"mark":"✓"}','{"seq":7.0,"mark":"✓"}','{"seq":7,"mark":"✓","x":0}',
                     '{"seq":7,"mark":"\\ud800"}','{"seq":NaN}',"[]","<think>"+OBJ+"</think>"):
            self.check(content(text),"invalid","fixture_json")

    def test_tool_fragment_errors(self):
        for change in ({"index":1},{"index":False},{"index":-1},{"type":"other"},{"id":True},
                       {"function":{}},{"function":{"name":[]}},{"function":{"arguments":"{"}},
                       {"function":{"name":"wrong","arguments":'{"seq":'}},{"other":True}):
            parts=tool_parts()
            parts[0].update(change)
            self.check(tool_stream(parts),"invalid","fixture_tool")
        for args in ('7,"seq":7,"mark":"✓"}','7','7,"mark":"✓"} trailing','7,"mark":"x"}'):
            parts=tool_parts()
            parts[1]['function']['arguments']=args
            self.check(tool_stream(parts),"invalid","fixture_tool")
        self.check(event({"tool_calls":tool_parts()},"tool_calls")+DONE,"invalid","fixture_tool")
        self.check(tool_stream([{"index":0}]),"invalid","fixture_tool")
        self.check(tool_stream([tool_parts()[1]]),"invalid","fixture_tool")

    def test_endings_and_truncations(self):
        valid=tool_stream()
        for cut in range(len(valid)):
            early=assess([valid[:cut]],"fixture_tool")
            self.assertEqual(early.label,"invalid")
            self.assertFalse(early.enforcement)
            TOTAL["premature_eof"]+=1
        for wire in (DONE,valid+DONE,valid+content("extra"),content("x")[:-1],event({"content":"x"})+DONE,
                     event({"content":"x"},"stop"),event({"content":"x"},"length")+DONE,
                     event({"content":"x"},"error")+DONE,event({},"stop")+DONE,
                     event({"content":"x"},"stop")+event({},"stop")+DONE,
                     event({"content":"x"},"stop")+content("y"),tool_stream(finish="stop"),
                     event({"content":OBJ},"tool_calls")+DONE):
            self.check(wire,"invalid","fixture_tool")


class Receipts(unittest.TestCase):
    def test_timing_integrity(self):
        for change,expected in [
            ({},""),({"stream":False},"unassessed"),({"schema_version":"older"},"unassessed"),
            ({"ttft_tool_s":.4},"tool_timing_without_calls"),({"ttft_tool_s":0.},"tool_timing_without_calls"),
            ({"payload_chunks":3},"chunk_counts"),({"control_chunks":True},"chunk_counts"),
            ({"stream_chunk_count":0},"chunk_counts"),({"payload_chunks":-1},"chunk_counts"),
            ({"stream_done_seen":1},"unfinished_stream"),({"stream_errors":["bad"]},"unfinished_stream"),
            ({"finish_s":.2},"time_order"),({"elapsed_s":float("nan")},"time_order"),
            ({"payload_span_s":.5},"time_span"),({"post_payload_s":.4001},""),
            ({"post_payload_s":.4002},"time_span"),({"ttft_content_s":None},"channel_time"),
            ({"ttft_reasoning_s":.2},"payload_evidence"),({"finish_reason":"length"},"finish_mismatch"),
            ({"tool_calls":[{}],"finish_reason":"tool_calls"},"channel_time")]:
            row={**receipt(),**change}
            old=copy.deepcopy(row)
            self.assertEqual(receipt_issue(row),expected)
            self.assertEqual(row,old)
            TOTAL["receipt_cases"]+=1
        legacy=receipt()
        del legacy["ttft_tool_s"]
        self.assertEqual(receipt_issue(legacy),"unassessed")
        TOTAL["receipt_cases"]+=1


if __name__=='__main__':
    result=unittest.main(verbosity=2,exit=False)
    print('Cases',dict(sorted(TOTAL.items())))
    print('Total',sum(TOTAL.values()),'including fragmentation and truncated prefixes')
    raise SystemExit(0 if result.result.wasSuccessful() else 1)
