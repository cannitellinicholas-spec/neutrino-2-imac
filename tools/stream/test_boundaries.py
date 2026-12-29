"""N2-225 every-byte structured-boundary checks. Offline synthetic streams only.

The observer is the unmodified coop-only passive labeler. These fixtures cover
escaped delimiters, nested tool JSON strings, mixed text+tools, <think> fences
and QUARTZ-914 prose. Each stream is replayed as one-byte chunks and compared
with the whole-message assessment. Enforcement must stay false.
"""
from collections import Counter
import json
import unittest

from observer import assess

DONE = b"data: [DONE]\n\n"
OBJ = '{"seq":7,"mark":"✓"}'
ESC_OBJ = '{"seq":7,"mark":"\\u2713"}'
TOTAL = Counter()
ENFORCE_LABELS = frozenset({"enforce", "enforced", "enforcement"})


def frame(data):
    return b"data: " + json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode() + b"\n\n"


def event(delta, finish=None, **metadata):
    return frame({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **metadata})


def content(text):
    return event({"content": text}, "stop") + DONE


def tool_event(arguments, ident="synthetic-0", name="fixture_only", finish=None):
    part = {"index": 0, "type": "function", "id": ident, "function": {"name": name, "arguments": arguments}}
    return event({"tool_calls": [part]}, finish)


def tool_stream(arguments, ident="synthetic-0", name="fixture_only"):
    return tool_event(arguments, ident, name) + event({}, "tool_calls") + DONE


def fragmented_tool(parts):
    return b"".join(event({"tool_calls": [p]}) for p in parts) + event({}, "tool_calls") + DONE


def byte_chunks(wire):
    return [bytes([b]) for b in wire]


class Boundaries(unittest.TestCase):
    def whole(self, raw, mode="observe"):
        witness = bytes(raw)
        result = assess([raw], mode)
        self.assertIs(result.enforcement, False)
        self.assertEqual(raw, witness)
        self.assertNotIn(result.label, ENFORCE_LABELS)
        TOTAL["whole/" + result.label] += 1
        TOTAL["enforcement_false"] += 1
        return result

    def replay_every_byte(self, raw, mode="observe"):
        expected = self.whole(raw, mode)
        chunks = byte_chunks(raw)
        self.assertEqual(b"".join(chunks), raw)
        split = assess(chunks, mode)
        self.assertIs(split.enforcement, False)
        self.assertEqual(split, expected, (mode, expected, split))
        self.assertEqual(split.label, expected.label)
        TOTAL["bytewise"] += 1
        TOTAL["enforcement_false"] += 1
        return expected

    def prose_never_enforced(self, raw, mode="observe"):
        result = self.replay_every_byte(raw, mode)
        self.assertEqual(result.label, "bypass_text", result)
        self.assertIs(result.enforcement, False)
        self.assertNotIn(result.label, ENFORCE_LABELS)
        TOTAL["prose_controls"] += 1
        return result

    def test_escaped_quotes_and_delimiters(self):
        # SSE wrapping already escapes quotes. These payloads also carry
        # escaped quotes, backslashes and unicode escapes inside the strings.
        prose = (
            'say "hello"',
            r'escaped \" quote and \\ slash',
            'path\\to\\file',
            '{"quoted":"a\\"b","slash":"c\\\\d"}',
            'delimiter | "quoted" | \\n still prose',
        )
        for sample in prose:
            self.prose_never_enforced(content(sample))

        self.assertEqual(self.replay_every_byte(content(ESC_OBJ), "fixture_json").label, "fixture_json")
        self.assertEqual(self.replay_every_byte(content(ESC_OBJ), "observe").label, "bypass_text")
        self.assertEqual(self.replay_every_byte(content(OBJ), "fixture_json").label, "fixture_json")

        escaped_tool = tool_stream(ESC_OBJ)
        self.assertIn(b"\\\\u2713", escaped_tool)
        self.assertEqual(self.replay_every_byte(escaped_tool, "fixture_tool").label, "fixture_tool")
        self.assertEqual(self.replay_every_byte(escaped_tool, "observe").label, "bypass_tool")

        quoted_args = '{"seq":7,"mark":"\\"✓\\""}'
        quoted_tool = tool_stream(quoted_args)
        self.assertEqual(self.replay_every_byte(quoted_tool, "fixture_tool").label, "invalid")
        self.assertEqual(self.replay_every_byte(quoted_tool, "observe").label, "invalid")

        slash_args = '{"seq":7,"mark":"✓\\\\"}'
        slash_tool = tool_stream(slash_args)
        self.assertEqual(self.replay_every_byte(slash_tool, "fixture_tool").label, "invalid")

        # Split the escaped unicode sequence across SSE fragments, then every byte.
        split_escape = fragmented_tool([
            {"index": 0, "type": "function", "id": "synthetic-",
             "function": {"name": "fixture_", "arguments": '{"seq":7,"mark":"\\u'}},
            {"index": 0, "id": "0",
             "function": {"name": "only", "arguments": '2713"}'}},
        ])
        self.assertEqual(self.replay_every_byte(split_escape, "fixture_tool").label, "fixture_tool")

        split_quote = fragmented_tool([
            {"index": 0, "type": "function", "id": "synthetic-",
             "function": {"name": "fixture_", "arguments": '{"seq":7,"mark":"\\"'}},
            {"index": 0, "id": "0",
             "function": {"name": "only", "arguments": '✓\\""}'}},
        ])
        self.assertEqual(self.replay_every_byte(split_quote, "fixture_tool").label, "invalid")

    def test_nested_tool_json_strings(self):
        nested_object = tool_stream('{"outer":{"seq":7,"mark":"✓"}}')
        nested_string = tool_stream('{"seq":7,"mark":"✓","nested":"{\\"k\\":\\"v\\"}"}')
        nested_array = tool_stream('{"seq":7,"mark":"✓","items":[{"q":"a\\"b"}]}')
        nested_escaped = tool_stream('{"wrap":{"inner":"{\\"seq\\":7,\\"mark\\":\\"✓\\"}"}}')
        for raw in (nested_object, nested_string, nested_array, nested_escaped):
            self.assertEqual(self.replay_every_byte(raw, "fixture_tool").label, "invalid")
            self.assertEqual(self.replay_every_byte(raw, "observe").label, "invalid")

        # Nested object text split across tool argument fragments, then every byte.
        split_nested = fragmented_tool([
            {"index": 0, "type": "function", "id": "synthetic-",
             "function": {"name": "fixture_", "arguments": '{"outer":{"seq":'}},
            {"index": 0, "id": "0",
             "function": {"name": "only", "arguments": '7,"mark":"✓"}}'}},
        ])
        self.assertEqual(self.replay_every_byte(split_nested, "fixture_tool").label, "invalid")

        split_nested_string = fragmented_tool([
            {"index": 0, "type": "function", "id": "synthetic-",
             "function": {"name": "fixture_",
                          "arguments": '{"seq":7,"mark":"✓","nested":"{\\"k\\":'}},
            {"index": 0, "id": "0",
             "function": {"name": "only", "arguments": '\\"v\\"}"}'}},
        ])
        self.assertEqual(self.replay_every_byte(split_nested_string, "fixture_tool").label, "invalid")

        # Valid nested-looking unicode escape still matches the fixture object.
        valid_nested_escape = fragmented_tool([
            {"index": 0, "type": "function", "id": "synthetic-",
             "function": {"name": "fixture_", "arguments": '{"seq":7,'}},
            {"index": 0, "id": "0",
             "function": {"name": "only", "arguments": '"mark":"\\u2713"}'}},
        ])
        self.assertEqual(self.replay_every_byte(valid_nested_escape, "fixture_tool").label, "fixture_tool")

        # Nested JSON as visible prose remains text.
        self.prose_never_enforced(content('{"outer":{"inner":{"q":"a\\"b"}}}'))
        self.prose_never_enforced(content('tool said {"args":"{\\"nested\\":true}"}'))

    def test_mixed_text_and_tools(self):
        tool = {"index": 0, "type": "function", "id": "synthetic-0",
                "function": {"name": "fixture_only", "arguments": OBJ}}
        mixed_quartz = event({"content": "QUARTZ-914"}) + tool_event(OBJ) + event({}, "tool_calls") + DONE
        mixed_space = event({"content": " "}) + tool_event(OBJ) + event({}, "tool_calls") + DONE
        mixed_think = (event({"content": "<think>QUARTZ-914</think>"})
                       + tool_event(OBJ) + event({}, "tool_calls") + DONE)
        mixed_escaped = (event({"content": 'say "QUARTZ-914"'})
                         + tool_event(ESC_OBJ) + event({}, "tool_calls") + DONE)
        mixed_same_delta = (event({"content": "QUARTZ-914", "tool_calls": [tool]})
                            + event({}, "tool_calls") + DONE)
        mixed_nested = (event({"content": '{"outer":{"k":"v"}}'})
                        + tool_event('{"outer":{"seq":7,"mark":"✓"}}')
                        + event({}, "tool_calls") + DONE)
        for raw in (mixed_quartz, mixed_space, mixed_think, mixed_escaped, mixed_same_delta):
            self.assertEqual(self.replay_every_byte(raw, "fixture_tool").label, "bypass_mixed")
            self.assertEqual(self.replay_every_byte(raw, "observe").label, "bypass_mixed")
        self.assertEqual(self.replay_every_byte(mixed_nested, "fixture_tool").label, "invalid")
        self.assertEqual(self.replay_every_byte(mixed_nested, "observe").label, "invalid")

    def test_think_fences(self):
        fences = (
            "<think>" + OBJ + "</think>",
            "<think>QUARTZ-914</think>",
            "<think>say \"hello\"</think>",
            "<think>" + ESC_OBJ + "</think>",
            "<think>{\"outer\":{\"q\":\"a\\\"b\"}}</think>",
            "<think></think>",
            "before<think>QUARTZ-914</think>after",
        )
        for sample in fences:
            self.prose_never_enforced(content(sample))
            whole = self.replay_every_byte(content(sample), "fixture_json")
            self.assertNotEqual(whole.label, "fixture_json")
            self.assertIs(whole.enforcement, False)

        split_fence = (event({"content": "<thi"}) + event({"content": "nk>QUARTZ-914</thi"})
                       + event({"content": "nk>"}, "stop") + DONE)
        self.prose_never_enforced(split_fence)

        split_escaped_fence = (event({"content": "<think>say "})
                               + event({"content": '"hello"</think>'}, "stop") + DONE)
        self.prose_never_enforced(split_escaped_fence)

    def test_quartz_prose(self):
        samples = (
            "QUARTZ-914",
            "QUARTZ-914 ",
            "prefix QUARTZ-914 suffix",
            'QUARTZ-914 "quoted"',
            "QUARTZ-914 {\"seq\":7,\"mark\":\"✓\"}",
            "<think>QUARTZ-914</think>",
            "~~~json\nQUARTZ-914\n~~~",
            "QUARTZ-914\\nescaped",
        )
        for sample in samples:
            self.prose_never_enforced(content(sample), "observe")
            labeled = self.replay_every_byte(content(sample), "fixture_json")
            self.assertEqual(labeled.label, "invalid")
            self.assertIs(labeled.enforcement, False)
            tool_mode = self.replay_every_byte(content(sample), "fixture_tool")
            self.assertEqual(tool_mode.label, "bypass_text")
            self.assertIs(tool_mode.enforcement, False)

        split_quartz = (event({"content": "QUARTZ-"}) + event({"content": "914"}, "stop") + DONE)
        self.prose_never_enforced(split_quartz)

    def test_crlf_escaped_tool_and_prose(self):
        tool = tool_stream(ESC_OBJ).replace(b"\n", b"\r\n")
        self.assertEqual(self.replay_every_byte(tool, "fixture_tool").label, "fixture_tool")
        prose = content("QUARTZ-914").replace(b"\n", b"\r\n")
        self.prose_never_enforced(prose)

    def test_two_chunk_cuts_match_whole_message(self):
        streams = (
            (content('say "hello"'), "observe"),
            (content("<think>QUARTZ-914</think>"), "observe"),
            (content("QUARTZ-914"), "observe"),
            (content(ESC_OBJ), "fixture_json"),
            (tool_stream(ESC_OBJ), "fixture_tool"),
            (tool_stream('{"outer":{"seq":7,"mark":"✓"}}'), "fixture_tool"),
            (event({"content": "QUARTZ-914"}) + tool_event(OBJ) + event({}, "tool_calls") + DONE,
             "fixture_tool"),
        )
        for raw, mode in streams:
            expected = self.whole(raw, mode)
            for cut in range(1, len(raw)):
                split = assess([raw[:cut], raw[cut:]], mode)
                self.assertIs(split.enforcement, False)
                self.assertEqual(split, expected)
                TOTAL["chunk_splits"] += 1
                TOTAL["enforcement_false"] += 1


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False)
    print("Cases", dict(sorted(TOTAL.items())))
    print("Total", sum(TOTAL.values()), "including every-byte replays and two-chunk cuts")
    raise SystemExit(0 if result.result.wasSuccessful() else 1)
