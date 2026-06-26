"""Tests for OpenAI<->Anthropic translation, focused on the reasoning/DSML strip.

    .venv/bin/python -m unittest adapters.test_openai_translate -v

Cheap reasoning models on Bedrock leak ``<reasoning>`` / DeepSeek ``<｜DSML｜>`` into
content; these tests lock in that the leak is stripped while real text and tool calls
survive, in both the streaming and non-streaming paths.
"""

import json
import unittest

from adapters import openai_translate as ot


class StripTest(unittest.TestCase):
    def test_clean_text_unchanged(self):
        self.assertEqual(ot._strip_native_markup("just the answer"), "just the answer")

    def test_closed_reasoning_removed_answer_kept(self):
        s = "<reasoning>let me think about it</reasoning>The fix is in models.py"
        self.assertEqual(ot._strip_native_markup(s), "The fix is in models.py")

    def test_unclosed_trailing_reasoning_removed(self):
        s = "Answer first. <reasoning>now I ramble with no close tag"
        self.assertEqual(ot._strip_native_markup(s), "Answer first.")

    def test_pure_reasoning_becomes_empty(self):
        s = "<reasoning>I should probably look at the file</reasoning>"
        self.assertEqual(ot._strip_native_markup(s), "")

    def test_deepseek_dsml_tokens_removed(self):
        s = '<｜DSML｜function_calls｜><｜DSML｜invoke name="Read"｜>'
        self.assertEqual(ot._strip_native_markup(s), "")

    def test_think_variant(self):
        self.assertEqual(ot._strip_native_markup("<think>x</think>done"), "done")


class RecoverTextToolCallsTest(unittest.TestCase):
    def test_parses_function_markup(self):
        text = "Let me explore.\n<function=Read>\n<parameter=file_path>/x.py</parameter>\n</function>\n</tool_call>"
        cleaned, calls = ot._extract_text_tool_calls(text)
        self.assertEqual(cleaned, "Let me explore.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "Read")
        self.assertEqual(calls[0]["input"], {"file_path": "/x.py"})
        self.assertEqual(calls[0]["type"], "tool_use")
        self.assertTrue(calls[0]["id"])

    def test_bool_coercion(self):
        _, calls = ot._extract_text_tool_calls(
            "<function=Edit><parameter=replace_all>false</parameter><parameter=old_string>a</parameter></function>"
        )
        self.assertEqual(calls[0]["input"], {"replace_all": False, "old_string": "a"})

    def test_no_markup_returns_unchanged(self):
        cleaned, calls = ot._extract_text_tool_calls("plain answer")
        self.assertEqual((cleaned, calls), ("plain answer", []))

    def test_deepseek_native_format_with_interleaved_reasoning(self):
        # The real deepseek-flash failure: tool call in <｜tool▁call▁begin｜> format, with the
        # args JSON split across <reasoning> boundaries. Must recover the Bash call.
        text = (
            "<reasoning>I will explore.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>Bash<｜tool▁sep｜>"
            '</reasoning><reasoning>{"command": "ls", "description": "list</reasoning>'
            '<reasoning> files"}<｜tool▁call▁end｜><｜tool▁calls▁end｜></reasoning>'
        )
        cleaned, calls = ot._extract_text_tool_calls(text)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "Bash")
        self.assertEqual(
            calls[0]["input"], {"command": "ls", "description": "list files"}
        )
        self.assertNotIn("tool▁call", cleaned)

    def test_deepseek_recovered_then_reasoning_stripped_to_tool_only(self):
        # End-to-end ordering: extract first, then strip — a pure reasoning+toolcall turn
        # yields just the tool_use (no spurious text block).
        text = (
            "<reasoning>thinking<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>Read<｜tool▁sep｜>"
            '{"file_path": "/x"}<｜tool▁call▁end｜><｜tool▁calls▁end｜></reasoning>'
        )
        cleaned, calls = ot._extract_text_tool_calls(text)
        self.assertEqual(
            ot._strip_native_markup(cleaned), ""
        )  # nothing left but the tool
        self.assertEqual(calls[0]["name"], "Read")


class NonStreamTest(unittest.TestCase):
    def test_reasoning_stripped_tool_calls_preserved(self):
        body = json.dumps(
            {
                "id": "cmpl-1",
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "content": "<reasoning>I'll read the file</reasoning>Reading now.",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "Read",
                                        "arguments": '{"file_path":"x.py"}',
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        ).encode()
        out = json.loads(ot.response_to_anthropic(body, "deepseek-v3.2"))
        types = [b["type"] for b in out["content"]]
        self.assertEqual(types, ["text", "tool_use"])
        self.assertEqual(out["content"][0]["text"], "Reading now.")  # reasoning gone
        self.assertEqual(out["content"][1]["name"], "Read")
        self.assertEqual(out["stop_reason"], "tool_use")

    def test_pure_reasoning_yields_no_text_block(self):
        body = json.dumps(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "<reasoning>just thinking</reasoning>"},
                    }
                ],
                "usage": {},
            }
        ).encode()
        out = json.loads(ot.response_to_anthropic(body, "kimi-k2.6"))
        # _openai_message_to_blocks falls back to a single empty text block (never zero blocks).
        self.assertTrue(all(b.get("text", "") == "" for b in out["content"]))


def _collect(events):
    """Parse the SSE byte stream into (event_type, data) tuples."""
    out = []
    for e in events:
        s = e.decode()
        et = s.split("event: ", 1)[1].split("\n", 1)[0]
        data = json.loads(s.split("data: ", 1)[1].strip())
        out.append((et, data))
    return out


def _chunk(content=None, tool=None, finish=None, usage=None):
    delta = {}
    if content is not None:
        delta["content"] = content
    if tool is not None:
        delta["tool_calls"] = [tool]
    return {
        "choices": [{"delta": delta, "finish_reason": finish}],
        "usage": usage or {},
    }


class StreamTest(unittest.TestCase):
    def test_reasoning_stripped_in_stream_text(self):
        chunks = [
            _chunk(content="<reasoning>think "),
            _chunk(content="harder</reasoning>"),
            _chunk(content="Here is the answer."),
            _chunk(finish="stop", usage={"prompt_tokens": 9, "completion_tokens": 4}),
        ]
        evs = _collect(ot.stream_to_anthropic(iter(chunks), "kimi-k2.6"))
        texts = [
            d["delta"]["text"]
            for et, d in evs
            if et == "content_block_delta" and d["delta"]["type"] == "text_delta"
        ]
        self.assertEqual(
            "".join(texts), "Here is the answer."
        )  # reasoning across deltas removed

    def test_reasoning_only_stream_emits_no_text_block(self):
        chunks = [
            _chunk(content="<reasoning>only thoughts</reasoning>"),
            _chunk(finish="stop"),
        ]
        evs = _collect(ot.stream_to_anthropic(iter(chunks), "kimi-k2.6"))
        self.assertFalse(
            any(et == "content_block_start" for et, _ in evs)
        )  # no spurious answer block

    def test_text_embedded_tool_call_recovered_in_stream(self):
        # The qwen-coder failure mode: tool call emitted as <function=...> text, no real
        # OpenAI tool_calls. Must be recovered into a tool_use block (or the agent dead-ends).
        chunks = [
            _chunk(content="I'll explore. <function=Read>"),
            _chunk(content="<parameter=file_path>/x.py</parameter></function>"),
            _chunk(finish="stop", usage={"prompt_tokens": 1, "completion_tokens": 1}),
        ]
        evs = _collect(ot.stream_to_anthropic(iter(chunks), "qwen3-coder-30b"))
        starts = [
            (et, d["content_block"]["type"])
            for et, d in evs
            if et == "content_block_start"
        ]
        self.assertIn(("content_block_start", "tool_use"), starts)
        msg_delta = [d for et, d in evs if et == "message_delta"][0]
        self.assertEqual(
            msg_delta["delta"]["stop_reason"], "tool_use"
        )  # not end_turn -> loop continues

    def test_text_then_tool_call_streams(self):
        chunks = [
            _chunk(content="<reasoning>x</reasoning>Looking."),
            _chunk(
                tool={
                    "index": 0,
                    "id": "c1",
                    "function": {"name": "Read", "arguments": ""},
                }
            ),
            _chunk(
                tool={"index": 0, "function": {"arguments": '{"file_path":"a.py"}'}}
            ),
            _chunk(
                finish="tool_calls", usage={"prompt_tokens": 1, "completion_tokens": 1}
            ),
        ]
        evs = _collect(ot.stream_to_anthropic(iter(chunks), "qwen3-coder-30b"))
        starts = [
            d["content_block"]["type"] for et, d in evs if et == "content_block_start"
        ]
        self.assertEqual(starts, ["text", "tool_use"])  # cleaned text, then the tool
        msg_delta = [d for et, d in evs if et == "message_delta"][0]
        self.assertEqual(msg_delta["delta"]["stop_reason"], "tool_use")


class ToolPairingTest(unittest.TestCase):
    """anthropic_to_openai must satisfy OpenAI's tool_call <-> tool message pairing.

    A real mid-session router escalation hands the OpenAI frontier (gpt-5.5) a long agentic
    body that, after upstream stripping/compression, can contain an unanswered tool_call or
    an orphan tool result — either 400s the whole request (and the gateway silently falls
    back to Opus). These lock in that both shapes are sanitized.
    """

    def _tools(self):
        return [{"name": "f", "description": "d", "input_schema": {"type": "object"}}]

    def test_unanswered_tool_call_dropped(self):
        body = {
            "max_tokens": 64,
            "tools": self._tools(),
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "f", "input": {}}
                    ],
                },
                {"role": "user", "content": "continue"},
            ],
        }
        out = ot.anthropic_to_openai(body, "gpt-5.5", stream=False)
        # No tool message answers t1, so the assistant's tool_calls is stripped (and since
        # it had no text, the message is dropped) — leaving a valid sequence.
        assert all("tool_calls" not in m for m in out["messages"])
        assert not any(m.get("role") == "tool" for m in out["messages"])

    def test_orphan_tool_result_dropped(self):
        body = {
            "max_tokens": 64,
            "tools": self._tools(),
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "zzz", "content": "x"}
                    ],
                },
            ],
        }
        out = ot.anthropic_to_openai(body, "gpt-5.5", stream=False)
        assert not any(
            m.get("role") == "tool" for m in out["messages"]
        )  # orphan removed

    def test_well_formed_pair_preserved(self):
        body = {
            "max_tokens": 64,
            "tools": self._tools(),
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "f", "input": {}}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": "ok"}
                    ],
                },
            ],
        }
        out = ot.anthropic_to_openai(body, "gpt-5.5", stream=False)
        asst = [m for m in out["messages"] if m.get("role") == "assistant"]
        tools = [m for m in out["messages"] if m.get("role") == "tool"]
        assert asst and asst[0]["tool_calls"][0]["id"] == "t1"  # kept
        assert tools and tools[0]["tool_call_id"] == "t1"  # kept


class GeminiToolCallTest(unittest.TestCase):
    """Recover Gemini's Python ``default_api.NAME(kwargs)`` tool calls (OpenRouter Auto).

    Auto routes some turns to Gemini, which emits tool calls as Python code in TEXT instead of
    OpenAI tool_calls. Unrecovered, the tool never runs, the history is malformed, and the next
    request hangs ('operation timed out'). Lock in that these become real tool_use blocks.
    """

    def test_gemini_python_call_recovered(self):
        text = (
            "tool_code\nprint(default_api.Read(file_path='/app/a.csv'))\n"
            "print(default_api.Read(file_path='/app/b.csv'))\n"
        )
        cleaned, calls = ot._extract_text_tool_calls(text)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["name"], "Read")
        self.assertEqual(calls[0]["input"], {"file_path": "/app/a.csv"})
        self.assertNotIn("default_api", cleaned)  # scaffolding stripped

    def test_gemini_kwargs_coerced(self):
        text = "print(default_api.Read(file_path='/x', limit=100, recursive=True))"
        _, calls = ot._extract_text_tool_calls(text)
        self.assertEqual(
            calls[0]["input"], {"file_path": "/x", "limit": 100, "recursive": True}
        )

    def test_gemini_recovered_in_stream(self):
        chunks = [
            _chunk(content="tool_code\nprint(default_api."),
            _chunk(content="Read(file_path='/x.py'))"),
            _chunk(finish="stop", usage={"prompt_tokens": 1, "completion_tokens": 1}),
        ]
        evs = _collect(ot.stream_to_anthropic(iter(chunks), "openrouter/auto"))
        starts = [
            (et, d["content_block"]["type"])
            for et, d in evs
            if et == "content_block_start"
        ]
        self.assertIn(("content_block_start", "tool_use"), starts)
        msg_delta = [d for et, d in evs if et == "message_delta"][0]
        self.assertEqual(msg_delta["delta"]["stop_reason"], "tool_use")


class OptionalEmptyParamTest(unittest.TestCase):
    """Strip optional params a model left empty (the Read pages:"" loop).

    Non-Claude models (gpt-5.x via OpenRouter Auto) fill optional params the host tool didn't
    ask for with "" — Claude Code's Read rejects ``pages:""`` and the model spins re-issuing
    the same bad call until the agent times out. We strip only OPTIONAL empties, so required
    empties (Edit deletions, Write empty files) are preserved.
    """

    def _tools(self):
        return [
            {
                "name": "Read",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string"},
                        "offset": {"type": "integer"},
                        "pages": {"type": "string"},
                    },
                    "required": ["file_path"],
                },
            },
            {
                "name": "Edit",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string"},
                        "old_string": {"type": "string"},
                        "new_string": {"type": "string"},
                    },
                    "required": ["file_path", "old_string", "new_string"],
                },
            },
        ]

    def test_optional_empty_stripped_nonstream(self):
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {
                                        "name": "Read",
                                        "arguments": '{"file_path":"/a.py","pages":""}',
                                    },
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        ).encode()
        out = json.loads(ot.response_to_anthropic(body, "gpt-5.5", tools=self._tools()))
        tu = [b for b in out["content"] if b["type"] == "tool_use"][0]
        self.assertEqual(tu["input"], {"file_path": "/a.py"})  # pages:"" dropped

    def test_required_empty_preserved_nonstream(self):
        # Edit deletion: new_string="" is REQUIRED and intentional — must survive.
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {
                                        "name": "Edit",
                                        "arguments": '{"file_path":"/a.py","old_string":"x","new_string":""}',
                                    },
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        ).encode()
        out = json.loads(ot.response_to_anthropic(body, "gpt-5.5", tools=self._tools()))
        tu = [b for b in out["content"] if b["type"] == "tool_use"][0]
        self.assertEqual(tu["input"]["new_string"], "")  # kept

    def test_optional_empty_stripped_in_stream(self):
        chunks = [
            _chunk(
                tool={
                    "index": 0,
                    "id": "c1",
                    "function": {"name": "Read", "arguments": ""},
                }
            ),
            _chunk(
                tool={
                    "index": 0,
                    "function": {"arguments": '{"file_path":"/a.py","pages":""}'},
                }
            ),
            _chunk(finish="tool_calls"),
        ]
        evs = _collect(
            ot.stream_to_anthropic(iter(chunks), "gpt-5.5", tools=self._tools())
        )
        frags = [
            d["delta"]["partial_json"]
            for et, d in evs
            if et == "content_block_delta"
            and d["delta"]["type"] == "input_json_delta"
        ]
        merged = json.loads("".join(frags))
        self.assertEqual(merged, {"file_path": "/a.py"})  # pages:"" stripped in stream

    def test_no_tools_no_stripping(self):
        # Without the schema we can't tell optional from required: leave args untouched.
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "function": {
                                        "name": "Read",
                                        "arguments": '{"file_path":"/a.py","pages":""}',
                                    },
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }
        ).encode()
        out = json.loads(ot.response_to_anthropic(body, "gpt-5.5"))
        tu = [b for b in out["content"] if b["type"] == "tool_use"][0]
        self.assertEqual(tu["input"], {"file_path": "/a.py", "pages": ""})  # unchanged


class ReasoningEffortTest(unittest.TestCase):
    """reasoning_effort must be omitted when tools are present (gpt-5.x chat/completions).

    gpt-5.x 400 on ``reasoning_effort`` + function tools via /v1/chat/completions ("...use
    /v1/responses instead"). Agentic turns always carry tools, so emitting it 400s every
    frontier turn and the gateway silently falls back to Opus. Lock in: dropped with tools,
    kept without.
    """

    def test_dropped_when_tools_present(self):
        body = {
            "max_tokens": 64,
            "thinking": {"type": "enabled"},
            "tools": [
                {"name": "f", "description": "d", "input_schema": {"type": "object"}}
            ],
            "messages": [{"role": "user", "content": "hi"}],
        }
        out = ot.anthropic_to_openai(body, "gpt-5.5", stream=False)
        assert "reasoning_effort" not in out
        assert "tools" in out

    def test_kept_when_no_tools(self):
        body = {
            "max_tokens": 64,
            "thinking": {"type": "enabled"},
            "messages": [{"role": "user", "content": "hi"}],
        }
        out = ot.anthropic_to_openai(body, "gpt-5.5", stream=False)
        assert out.get("reasoning_effort") == "high"

    def test_explicit_effort_dropped_with_tools(self):
        body = {
            "max_tokens": 64,
            "output_config": {"effort": "max"},
            "tools": [
                {"name": "f", "description": "d", "input_schema": {"type": "object"}}
            ],
            "messages": [{"role": "user", "content": "hi"}],
        }
        out = ot.anthropic_to_openai(body, "gpt-5.5", stream=False)
        assert "reasoning_effort" not in out


class CacheTokenSplitTest(unittest.TestCase):
    """Auto-cached prefix must be split out of input so cost is billed at the cache rate.

    OpenAI-format ``prompt_tokens`` is the TOTAL input (it already includes any cached
    prefix, reported under ``prompt_tokens_details.cached_tokens``). Anthropic splits it:
    ``input_tokens`` is the FRESH (uncached) portion, ``cache_read_input_tokens`` is the
    cached portion billed cheap. Without the split the proxy charges the whole re-sent
    context at full price every turn.
    """

    def test_nonstream_splits_cached_from_input(self):
        body = json.dumps(
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "hi"}}],
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 5,
                    "prompt_tokens_details": {"cached_tokens": 800},
                },
            }
        ).encode()
        out = json.loads(ot.response_to_anthropic(body, "kimi-k2.6"))
        self.assertEqual(out["usage"]["input_tokens"], 200)  # fresh only
        self.assertEqual(out["usage"]["cache_read_input_tokens"], 800)
        self.assertEqual(out["usage"]["output_tokens"], 5)

    def test_nonstream_no_cache_field_defaults_zero(self):
        body = json.dumps(
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "hi"}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 4},
            }
        ).encode()
        out = json.loads(ot.response_to_anthropic(body, "kimi-k2.6"))
        self.assertEqual(out["usage"]["input_tokens"], 30)  # all fresh
        self.assertEqual(out["usage"]["cache_read_input_tokens"], 0)

    def test_stream_final_delta_splits_cached_from_input(self):
        chunks = [
            _chunk(content="answer"),
            _chunk(
                finish="stop",
                usage={
                    "prompt_tokens": 1000,
                    "completion_tokens": 7,
                    "prompt_tokens_details": {"cached_tokens": 600},
                },
            ),
        ]
        evs = _collect(ot.stream_to_anthropic(iter(chunks), "kimi-k2.6"))
        usage = [d for et, d in evs if et == "message_delta"][0]["usage"]
        self.assertEqual(usage["input_tokens"], 400)  # 1000 - 600 cached
        self.assertEqual(usage["cache_read_input_tokens"], 600)
        self.assertEqual(usage["output_tokens"], 7)


if __name__ == "__main__":
    unittest.main()
