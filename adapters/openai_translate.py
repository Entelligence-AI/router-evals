"""Translate OpenAI chat-completion responses into Anthropic Messages format.

Bedrock serves non-Claude models (gpt-oss, Kimi, Qwen, Llama, and OpenAI frontier
when enabled) in OpenAI's chat-completion shape, but Claude Code speaks the
Anthropic Messages API. This module converts responses both ways:

* non-streaming: OpenAI ``{choices:[{message}], usage}`` -> Anthropic
  ``{content:[blocks], usage, stop_reason}``.
* streaming: OpenAI SSE deltas -> the Anthropic SSE event sequence
  (message_start / content_block_start / *_delta / content_block_stop /
  message_delta / message_stop), including tool-call fragments.

Requests pass through largely unchanged: these Bedrock models accept the Messages
body (verified), so we only translate the response side. Tool calls are mapped
OpenAI ``tool_calls`` <-> Anthropic ``tool_use`` blocks.
"""

import json
import re
import uuid
from collections.abc import Iterator
from typing import Any


# Reasoning models served via Bedrock's OpenAI endpoint leak their chain-of-thought and,
# for DeepSeek, their native tool-call markup INTO ``message.content`` as plain text
# (DeepSeek's tool calls come back as ``<｜DSML｜invoke name="...">`` text, Kimi/Qwen wrap
# thoughts in ``<reasoning>...</reasoning>``). Passed through untouched, this pollutes the
# Anthropic history and — when a turn is reasoning-text-only — makes Claude Code treat it
# as a final answer and END the agent loop early (observed: cheap legs quitting before
# editing). We strip these native markers so only the real answer text + the structured
# ``tool_calls`` survive. ``｜`` is U+FF5C (fullwidth vertical bar), DeepSeek's token delimiter.
_REASON_TAGS = "reasoning|think|thinking|thought"
_REASON_CLOSED_RE = re.compile(
    rf"<({_REASON_TAGS})\b[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE
)
_REASON_OPEN_RE = re.compile(rf"<({_REASON_TAGS})\b[^>]*>.*", re.DOTALL | re.IGNORECASE)
_DSML_TOKEN_RE = re.compile(
    r"<｜[^>]*?｜?>"
)  # <｜DSML｜...｜> and other <｜...｜> control tokens
_DSML_TAIL_RE = re.compile(r"<｜.*", re.DOTALL)  # trailing unclosed DSML region


def _strip_native_markup(text: str) -> str:
    """Remove leaked reasoning tags / DeepSeek DSML control tokens from model text.

    Strips closed ``<reasoning>...</reasoning>`` blocks, any unclosed trailing reasoning
    (everything after an unclosed open tag is thought, not answer), and DeepSeek ``<｜...｜>``
    control tokens. Returns the cleaned answer text (stripped); empty string when the turn
    was pure reasoning/markup. A no-op for clean models (no ``<`` -> returned unchanged).
    """
    if not text or "<" not in text:
        return text
    t = _REASON_CLOSED_RE.sub("", text)
    t = _REASON_OPEN_RE.sub("", t)
    t = _DSML_TOKEN_RE.sub("", t)
    t = _DSML_TAIL_RE.sub("", t)
    return t.strip()


# Some Bedrock models (Qwen-coder, DeepSeek) intermittently emit their tool calls as
# Anthropic-style XML markup IN THE TEXT — ``<function=Name><parameter=p>v</parameter></function>``
# — instead of OpenAI ``tool_calls``. The OpenAI endpoint forwards that as plain content, so
# without recovery the turn has no actionable tool call and Claude Code ends the loop. We
# parse those text tool calls back into real ``tool_use`` blocks. Tolerant of the slop these
# models produce (stray ``</tool_call>`` wrappers, whitespace inside tags).
_TEXT_FUNC_RE = re.compile(r"<function=([^>\s]+)\s*>(.*?)</function>", re.DOTALL)
_TEXT_PARAM_RE = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL)

# Reasoning OPEN/CLOSE tags only (not their content) — for unwrapping markup interleaved
# inside a tool call's args (DeepSeek splits the JSON across <reasoning> boundaries).
_REASON_TAG_ONLY_RE = re.compile(rf"</?({_REASON_TAGS})\b[^>]*>")

# DeepSeek's NATIVE tool-call format (｜ = U+FF5C, ▁ = U+2581):
#   <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>NAME<｜tool▁sep｜>{json args}<｜tool▁call▁end｜>...
_DS_CALL_RE = re.compile(
    r"<｜tool▁call▁begin｜>(.*?)<｜tool▁sep｜>(.*?)<｜tool▁call▁end｜>", re.DOTALL
)
_DS_WRAP_RE = re.compile(
    r"<｜tool▁calls▁begin｜>.*?(?:<｜tool▁calls▁end｜>|$)", re.DOTALL
)

# Gemini (which OpenRouter Auto routes to) emits tool calls as Python code instead of OpenAI
# ``tool_calls`` — ``tool_code\nprint(default_api.Read(file_path='/x'))`` — often wrapped in a
# ```tool_code fence. Forwarded as plain content, so without recovery the tool never runs, the
# history is left malformed, and the NEXT request hangs ("operation timed out"). Recover the
# ``default_api.NAME(kwargs)`` calls into real tool_use blocks.
# Arg list tolerates ``)`` inside quoted string values (e.g. content='print("x")') by
# matching quoted strings as units; a bare ``[^)]*`` would truncate at the first inner ``)``.
_GEMINI_CALL_RE = re.compile(
    r"default_api\.(\w+)\s*\(((?:[^()'\"]|'[^']*'|\"[^\"]*\")*)\)", re.DOTALL
)
_GEMINI_KWARG_RE = re.compile(r"(\w+)\s*=\s*('[^']*'|\"[^\"]*\"|True|False|[-\d.]+)")


def _parse_gemini_kwargs(raw: str) -> dict[str, Any]:
    """Parse a Gemini ``default_api`` call's Python kwargs into a tool-input dict.

    Handles ``name='str'`` / ``name="str"`` / ``name=True|False`` / ``name=<number>``. Quotes
    are stripped; bools/ints/floats are coerced; anything else stays a string.

    Args:
        raw: The text between the call parentheses, e.g. ``file_path='/a', limit=10``.

    Returns:
        ``{param_name: value}`` for every recognized kwarg.
    """
    out: dict[str, Any] = {}
    for m in _GEMINI_KWARG_RE.finditer(raw):
        key, val = m.group(1), m.group(2).strip()
        if val[:1] in "'\"" and val[-1:] in "'\"":
            out[key] = val[1:-1]
        elif val in ("True", "False"):
            out[key] = val == "True"
        else:
            try:
                out[key] = int(val) if val.lstrip("-").isdigit() else float(val)
            except ValueError:
                out[key] = val
    return out


def _coerce_param(value: str):
    """Light type coercion for an XML-extracted param (tool schemas want bools, not 'true')."""
    s = value.strip()
    low = s.lower()
    if low in ("true", "false"):
        return low == "true"
    return s


def _parse_tool_args(raw: str) -> dict:
    """Parse a JSON args blob a model embedded in text, tolerant of its slop.

    Removes interleaved reasoning tags and markdown ```json fences, then json.loads; falls
    back to the first ``{...}`` span. Returns {} when nothing parses (the tool still fires —
    a wrong-args error in the loop beats a dead-ended turn).
    """
    s = _REASON_TAG_ONLY_RE.sub("", raw).strip()
    s = re.sub(r"^```(?:json)?|```$", "", s.strip()).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return {}


def _extract_text_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Recover tool calls a model emitted as TEXT markup into real tool_use blocks.

    Handles two native formats Bedrock cheap models fall back to instead of OpenAI
    ``tool_calls``: DeepSeek's ``<｜tool▁call▁begin｜>NAME<｜tool▁sep｜>{json}<｜tool▁call▁end｜>``
    and Qwen's ``<function=Name><parameter=p>v</parameter></function>``. MUST run BEFORE
    reasoning-stripping (these models wrap the tool tokens inside ``<reasoning>``, so stripping
    first would delete the call).

    Returns:
        ``(cleaned_text, tool_use_blocks)`` — text with the tool markup removed, and the
        recovered tool_use blocks (empty when there were none).
    """
    if (
        "<function=" not in text
        and "<｜tool▁call" not in text
        and "default_api." not in text
    ):
        return text, []
    calls: list[dict[str, Any]] = []
    # DeepSeek native format.
    for m in _DS_CALL_RE.finditer(text):
        name = _REASON_TAG_ONLY_RE.sub("", m.group(1)).strip()
        if name:
            calls.append(
                {
                    "type": "tool_use",
                    "id": f"recovered_{uuid.uuid4().hex[:12]}",
                    "name": name,
                    "input": _parse_tool_args(m.group(2)),
                }
            )
    text = _DS_WRAP_RE.sub("", text)
    # Qwen <function=...> format.
    for m in _TEXT_FUNC_RE.finditer(text):
        name = m.group(1).strip()
        params = {
            p.group(1).strip(): _coerce_param(p.group(2))
            for p in _TEXT_PARAM_RE.finditer(m.group(2))
        }
        calls.append(
            {
                "type": "tool_use",
                "id": f"recovered_{uuid.uuid4().hex[:12]}",
                "name": name,
                "input": params,
            }
        )
    text = _TEXT_FUNC_RE.sub("", text)
    # Gemini default_api.NAME(kwargs) Python calls.
    for m in _GEMINI_CALL_RE.finditer(text):
        name = m.group(1).strip()
        if name:
            calls.append(
                {
                    "type": "tool_use",
                    "id": f"recovered_{uuid.uuid4().hex[:12]}",
                    "name": name,
                    "input": _parse_gemini_kwargs(m.group(2)),
                }
            )
    if calls and "default_api." in text:
        # Strip the recovered Python call scaffolding (print(...) wrappers + tool_code fences).
        text = _GEMINI_CALL_RE.sub("", text)
        text = re.sub(r"```(?:tool_code|python)?|print\(\s*\)|^\s*\(?tool_code\)?\s*$",
                      "", text, flags=re.MULTILINE)
    text = re.sub(r"</?tool_call>", "", text).strip()
    return text, calls


_FINISH_TO_STOP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "end_turn",
}


def _optional_tool_params(tools: list[dict] | None) -> dict[str, set[str]]:
    """Map each tool name to the set of its OPTIONAL (non-required) parameter names.

    Non-Claude models (e.g. gpt-5.x via OpenRouter) often fill optional params the host
    tool didn't ask for with empty values — Claude Code's ``Read`` gets ``pages: ""`` and
    rejects it (``Invalid pages parameter``), and the model spins re-issuing the same bad
    call until the agent times out. Knowing which params are optional lets us strip only the
    empties that are safe to drop, while preserving required empties that ARE meaningful
    (e.g. ``Edit(new_string="")`` for a deletion, ``Write(content="")`` for an empty file).

    Args:
        tools: Anthropic-format tool defs (``{name, input_schema:{properties, required}}``),
            i.e. the request's ``tools`` block. ``None``/empty → no map (no stripping).

    Returns:
        ``{tool_name: {optional_param_name, ...}}``. Tools with no schema are omitted.
    """
    out: dict[str, set[str]] = {}
    for t in tools or []:
        name = t.get("name")
        schema = t.get("input_schema") or t.get("parameters") or {}
        props = schema.get("properties")
        if not name or not isinstance(props, dict):
            continue
        required = set(schema.get("required") or [])
        out[name] = set(props) - required
    return out


def _strip_optional_empties(
    name: str, inp: dict, optional_map: dict[str, set[str]] | None
) -> dict:
    """Drop optional params whose value the model left empty (``""`` or ``None``).

    Targets the root cause of the malformed-tool-call loop without whack-a-mole: only params
    the schema marks OPTIONAL for *this* tool are eligible, so required empties (which can be
    intentional) are never touched. A no-op when ``optional_map`` is ``None`` (caller didn't
    pass the tools schema) or the input isn't a dict.

    Args:
        name: Tool name the input belongs to.
        inp: The decoded tool-call input dict.
        optional_map: Output of :func:`_optional_tool_params`, or ``None`` to skip.

    Returns:
        The input dict with droppable empty optionals removed (a new dict if anything was
        dropped, else the original object).
    """
    if not optional_map or not isinstance(inp, dict):
        return inp
    optional = optional_map.get(name)
    if not optional:
        return inp
    dropped = {
        k: v for k, v in inp.items() if not (k in optional and v in ("", None))
    }
    return dropped if len(dropped) != len(inp) else inp


def _msg_id() -> str:
    """Generate a unique Anthropic-style message id (clients dedupe by id)."""
    return f"msg_translated_{uuid.uuid4().hex}"


def _enforce_tool_pairing(messages: list[dict]) -> list[dict]:
    """Drop tool-call/tool-message pairs OpenAI would 400 on (Anthropic tolerates them).

    OpenAI's chat-completions API rejects (400) two shapes the Anthropic Messages format
    allows, and which a real mid-session router escalation routinely produces — the body
    handed to a freshly-escalated OpenAI frontier (gpt-5.5) is a long agentic history that,
    after upstream stripping/compression, can contain:

      * an assistant ``tool_calls`` whose result message is missing ("...must be followed
        by tool messages responding to each tool_call_id"), and
      * a ``tool`` message whose ``tool_calls`` is gone ("...must be a response to a
        preceeding message with 'tool_calls'").

    Either one fails the WHOLE request, so the gateway's gpt-5.5 leg 400s and silently falls
    back to Opus — the OpenAI key never actually serves. This pass makes the translation
    robust: keep only ``tool`` messages whose id was emitted by some assistant ``tool_calls``,
    and keep only ``tool_calls`` that are answered by some ``tool`` message; an assistant
    message left with neither content nor tool_calls is dropped. Well-formed bodies (every
    call answered) are returned unchanged.

    Args:
        messages: The translated OpenAI message list (built by ``anthropic_to_openai``).

    Returns:
        The same list with unpaired tool calls / tool messages removed.
    """
    answered = {m["tool_call_id"] for m in messages if m.get("role") == "tool"}
    emitted = {c["id"] for m in messages for c in (m.get("tool_calls") or [])}
    out: list[dict] = []
    for m in messages:
        if m.get("role") == "tool":
            if m.get("tool_call_id") in emitted:  # drop orphan tool results
                out.append(m)
            continue
        if m.get("tool_calls"):
            kept = [c for c in m["tool_calls"] if c["id"] in answered]
            if kept:
                m = {**m, "tool_calls": kept}
            else:  # no answered calls — strip the key; drop the msg if nothing remains
                m = {k: v for k, v in m.items() if k != "tool_calls"}
                if not (m.get("content") or "").strip():
                    continue
        out.append(m)
    return out


def anthropic_to_openai(payload: dict, model: str, stream: bool = True) -> dict:
    """Translate an Anthropic Messages request into an OpenAI chat-completions body.

    Mirror of the CLI proxy's request translator, vendored here so the gateway can
    relay OpenAI-format frontier models (gpt-5.5). Maps system -> system message,
    content blocks -> text/tool_calls/tool messages, tools -> function tools, and
    max_tokens -> max_completion_tokens. ``stream`` toggles SSE vs a buffered body.

    Args:
        payload: The parsed Anthropic Messages request body.
        model: The upstream (provider) model id to send.
        stream: Whether to request a streamed response (adds usage in the stream).

    Returns:
        An OpenAI chat-completions request dict.
    """
    messages: list[dict] = []
    system = payload.get("system")
    if system:
        sys_text = (
            system
            if isinstance(system, str)
            else " ".join(b.get("text", "") for b in system if isinstance(b, dict))
        )
        messages.append({"role": "system", "content": sys_text})
    for m in payload.get("messages") or []:
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": m["role"], "content": content})
            continue
        text_parts, tool_calls, tool_msgs = [], [], []
        for b in content or []:
            if b.get("type") == "text":
                text_parts.append(b.get("text", ""))
            elif b.get("type") == "tool_use":
                tool_calls.append(
                    {
                        "id": b.get("id", ""),
                        "type": "function",
                        "function": {
                            "name": b.get("name", ""),
                            "arguments": json.dumps(b.get("input", {})),
                        },
                    }
                )
            elif b.get("type") == "tool_result":
                inner = b.get("content")
                txt = (
                    inner
                    if isinstance(inner, str)
                    else " ".join(
                        p.get("text", "") for p in (inner or []) if isinstance(p, dict)
                    )
                )
                tool_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": b.get("tool_use_id", ""),
                        "content": txt,
                    }
                )
        if text_parts or tool_calls:
            msg = {"role": m["role"], "content": "\n".join(text_parts)}
            if tool_calls:
                msg["tool_calls"] = tool_calls
            messages.append(msg)
        messages.extend(tool_msgs)
    messages = _enforce_tool_pairing(messages)
    out: dict = {"model": model, "messages": messages, "stream": stream}
    if stream:
        out["stream_options"] = {"include_usage": True}
    if "max_tokens" in payload:
        out["max_completion_tokens"] = payload["max_tokens"]
    if payload.get("tools"):
        out["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema", {"type": "object"}),
                },
            }
            for t in payload["tools"]
        ]
    # Carry the thinking LEVEL across to OpenAI's reasoning_effort so a high-effort /
    # ultrathink turn keeps its reasoning depth instead of dropping to the model's default.
    # Only EXPLICIT signals map (matching the routing guardrail) — Claude Code's default
    # adaptive thinking is not a signal and stays unset.
    #
    # CRITICAL: gpt-5.x reject reasoning_effort ALONGSIDE function tools on
    # /v1/chat/completions ("Function tools with reasoning_effort are not supported ...
    # use /v1/responses instead") — a hard 400. Agentic turns ALWAYS carry tools, so
    # sending reasoning_effort 400s every frontier turn and the gateway silently falls
    # back to Opus (the OpenAI frontier never serves). So only set reasoning_effort when
    # there are NO tools; with tools, omit it — the model still reasons by default, we
    # just can't set the explicit knob on this endpoint. (Lifting this needs the Responses
    # API, a separate relay.)
    _effort = (payload.get("output_config") or {}).get("effort")
    _re = {
        "low": "low",
        "medium": "medium",
        "high": "high",
        "xhigh": "high",
        "max": "high",
    }
    _effort_val = None
    if _effort in _re:
        _effort_val = _re[_effort]
    elif (
        isinstance(payload.get("thinking"), dict)
        and payload["thinking"].get("type") == "enabled"
    ):
        _effort_val = "high"
    if _effort_val is not None and not out.get("tools"):
        out["reasoning_effort"] = _effort_val
    return out


def _openai_message_to_blocks(
    message: dict[str, Any], optional_map: dict[str, set[str]] | None = None
) -> list[dict[str, Any]]:
    """Map an OpenAI assistant message to Anthropic content blocks."""
    blocks: list[dict[str, Any]] = []
    recovered: list[dict[str, Any]] = []
    text = message.get("content")
    if isinstance(text, str) and text:
        cleaned, recovered = _extract_text_tool_calls(
            text
        )  # recover tool calls BEFORE stripping reasoning
        cleaned = _strip_native_markup(cleaned)
        if cleaned:
            blocks.append({"type": "text", "text": cleaned})
    for call in message.get("tool_calls") or []:
        fn = call.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        name = fn.get("name", "")
        args = _strip_optional_empties(name, args, optional_map)
        # A missing id leaves Claude Code unable to match the tool_result back to
        # this block; synthesize a stable non-empty fallback (mirrors the stream path).
        blocks.append(
            {
                "type": "tool_use",
                "id": call.get("id") or f"tool_{len(blocks)}",
                "name": name,
                "input": args,
            }
        )
    blocks.extend(recovered)  # text-embedded tool calls, recovered as tool_use blocks
    return blocks or [{"type": "text", "text": ""}]


def response_to_anthropic(
    openai_body: bytes, model: str, tools: list[dict] | None = None
) -> bytes:
    """Convert a non-streaming OpenAI chat-completion body to Anthropic JSON.

    When ``tools`` (the request's tool defs) is provided, optional params the model left
    empty are stripped from each tool call — see :func:`_strip_optional_empties`.

    Raises:
        ValueError: if the body is empty or not a JSON object — e.g. a Bedrock/
            provider error (429/5xx/auth) returns a non-JSON or non-object body.
            We surface a descriptive error (the body is NOT logged: it may carry
            prompt content) so the caller can tell an upstream failure apart from
            a translation bug, instead of a bare JSONDecodeError.
    """
    try:
        d = json.loads(openai_body)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(
            f"upstream OpenAI-format response was not valid JSON ({len(openai_body or b'')} bytes)"
        ) from exc
    if not isinstance(d, dict):
        raise ValueError("upstream OpenAI-format response was not a JSON object")
    choice = (d.get("choices") or [{}])[0]
    usage = d.get("usage") or {}
    # OpenAI-format ``prompt_tokens`` is the TOTAL input and already includes any
    # auto-cached prefix (providers like Z.ai/Moonshot report it under
    # prompt_tokens_details.cached_tokens). Anthropic splits the two: input_tokens is
    # the FRESH (uncached) input, cache_read_input_tokens is billed at the cheap cache
    # rate. Surface the split so cost accounting applies the cache discount instead of
    # charging the whole re-sent context at full price every turn.
    _cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    _prompt = usage.get("prompt_tokens", 0) or 0
    blocks = _openai_message_to_blocks(
        choice.get("message", {}), _optional_tool_params(tools)
    )
    # Force "tool_use" when content carries tool_use blocks, even if the model
    # reported finish_reason="stop" — clients gate tool execution on stop_reason.
    has_tool_use = any(b.get("type") == "tool_use" for b in blocks)
    stop_reason = (
        "tool_use"
        if has_tool_use
        else _FINISH_TO_STOP.get(choice.get("finish_reason"), "end_turn")
    )
    out = {
        "id": d.get("id")
        or _msg_id(),  # upstream id is source of truth; unique fallback when absent
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": max(0, _prompt - _cached),
            "cache_read_input_tokens": _cached,
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }
    return json.dumps(out).encode()


def _sse(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


def stream_to_anthropic(
    openai_chunks: Iterator[dict], model: str, tools: list[dict] | None = None
) -> Iterator[bytes]:
    """Convert OpenAI streaming chunks to the Anthropic SSE event sequence.

    Emits message_start, then one text content block and one tool_use block per
    tool call, with input_json_delta fragments, then closes cleanly. Content-block
    indices are zero-based and contiguous (assigned from one running counter as
    blocks first appear), so a tool-call-only response starts at index 0.
    Handles the common case Claude Code drives: streamed text + streamed tool args.

    When ``tools`` is provided, each tool call's streamed args are buffered and re-emitted
    as a single cleaned ``input_json_delta`` with optional empty params stripped (see
    :func:`_strip_optional_empties`) — otherwise args stream through fragment-by-fragment.
    """
    optional_map = _optional_tool_params(tools)
    yield _sse(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": _msg_id(),
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        },
    )

    text_buf: list[str] = []
    text_done = False  # the cleaned text block has been emitted
    tool_blocks: dict[int, int] = {}  # openai tool index -> anthropic block index
    open_idx = None  # anthropic index of the currently-OPEN tool block (one at a time)
    open_oai_idx = None  # openai index of the currently-OPEN tool block
    arg_buf: dict[int, list[str]] = {}  # openai tool index -> streamed arg fragments
    tool_names: dict[int, str] = {}  # openai tool index -> tool name (for empty-param strip)
    next_index = 0
    in_tokens = 0
    out_tokens = 0
    cached_tokens = 0  # auto-cached prefix tokens (prompt_tokens_details.cached_tokens)
    finish = "stop"
    recovered_tool = False  # a text-embedded <function=...> tool call was recovered

    def _close_open_tool():
        """Flush the open tool block's buffered args (cleaned) + emit its content_block_stop.

        Args were buffered (not streamed) so the full JSON can be parsed and optional empty
        params stripped before the client sees them. On a parse failure (e.g. a truncated
        stream) the raw buffered text is emitted unchanged rather than corrupting the call.
        """
        nonlocal open_idx, open_oai_idx
        if open_idx is None:
            return
        raw = "".join(arg_buf.get(open_oai_idx, []))
        partial = raw
        if raw.strip():
            try:
                parsed = json.loads(raw)
                parsed = _strip_optional_empties(
                    tool_names.get(open_oai_idx, ""), parsed, optional_map
                )
                partial = json.dumps(parsed)
            except json.JSONDecodeError:
                partial = raw
        if partial:
            yield _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": open_idx,
                    "delta": {"type": "input_json_delta", "partial_json": partial},
                },
            )
        yield _sse("content_block_stop", {"type": "content_block_stop", "index": open_idx})
        open_idx = None
        open_oai_idx = None

    def _flush_text():
        """Emit the buffered content as a cleaned text block + any recovered tool calls.

        Buffered rather than streamed per-delta so reasoning tags spanning multiple deltas
        strip cleanly and text-embedded ``<function=...>`` tool calls can be recovered into
        real tool_use blocks — fine for agent use. Emits no text block when the turn was pure
        reasoning/markup (which stops a reasoning-only turn from looking like a final answer).
        """
        nonlocal next_index, recovered_tool
        cleaned, recovered = _extract_text_tool_calls(
            "".join(text_buf)
        )  # BEFORE stripping reasoning
        cleaned = _strip_native_markup(cleaned)
        if cleaned:
            idx = next_index
            next_index += 1
            yield _sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {"type": "text", "text": ""},
                },
            )
            yield _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {"type": "text_delta", "text": cleaned},
                },
            )
            yield _sse(
                "content_block_stop", {"type": "content_block_stop", "index": idx}
            )
        for tc in (
            recovered
        ):  # text tool calls -> real tool_use blocks (whole args in one delta)
            recovered_tool = True
            idx = next_index
            next_index += 1
            yield _sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["name"],
                        "input": {},
                    },
                },
            )
            yield _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": json.dumps(
                            _strip_optional_empties(
                                tc["name"], tc["input"], optional_map
                            )
                        ),
                    },
                },
            )
            yield _sse(
                "content_block_stop", {"type": "content_block_stop", "index": idx}
            )

    for chunk in openai_chunks:
        usage = chunk.get("usage") or {}
        in_tokens = usage.get("prompt_tokens", in_tokens)
        out_tokens = usage.get("completion_tokens", out_tokens)
        _cd = usage.get("prompt_tokens_details") or {}
        cached_tokens = _cd.get("cached_tokens", cached_tokens) or cached_tokens
        choice = (chunk.get("choices") or [{}])[0]
        finish = choice.get("finish_reason") or finish
        delta = choice.get("delta") or {}

        piece = delta.get("content")
        if piece:
            text_buf.append(piece)

        for tc in delta.get("tool_calls") or []:
            oai_idx = tc.get("index", 0)
            if oai_idx not in tool_blocks:
                # Flush the (cleaned) text block before the FIRST tool block — text precedes
                # tool_use in Anthropic order, and only one block may be open at a time.
                if not text_done:
                    yield from _flush_text()
                    text_done = True
                yield from _close_open_tool()  # flush prev tool's cleaned args + stop
                idx = next_index
                next_index += 1
                tool_blocks[oai_idx] = idx
                open_idx = idx
                open_oai_idx = oai_idx
                fn = (
                    tc.get("function") or {}
                )  # null-safe: "function": null returns None with .get(k, {})
                tool_names[oai_idx] = fn.get("name", "")
                yield _sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": tc.get("id", f"tool_{idx}"),
                            "name": fn.get("name", ""),
                            "input": {},
                        },
                    },
                )
            frag = (tc.get("function") or {}).get("arguments")
            if frag:
                # Buffer args (don't stream): the full JSON is parsed and cleaned at
                # block close so optional empty params (e.g. Read pages:"") are stripped.
                arg_buf.setdefault(oai_idx, []).append(frag)

    if not text_done:  # text-only turn (no tool calls): flush the cleaned text now
        yield from _flush_text()
    yield from _close_open_tool()  # flush the last open tool block's cleaned args + stop
    # Force "tool_use" when we emitted any tool_use block, even if the model reported
    # finish_reason="stop" — clients gate tool execution on stop_reason.
    stop_reason = (
        "tool_use"
        if (tool_blocks or recovered_tool)
        else _FINISH_TO_STOP.get(finish, "end_turn")
    )
    # The terminal message_delta carries the COMPLETE final usage (input + output),
    # mirroring Anthropic's real streaming API: message_start opens with input_tokens=0
    # (OpenAI reports prompt_tokens only in the final usage chunk, after we've already
    # emitted message_start), and this final delta reports the authoritative totals.
    # Clients read message_delta.usage as the final accounting (they don't sum it with
    # message_start), so input must appear here or the proxy logs 0 input tokens for
    # every turn on these providers and cost tracking breaks.
    # Split auto-cached prefix out of input so cost accounting bills it at the cache rate
    # (input_tokens here is FRESH only; cache_read_input_tokens is the cached portion).
    yield _sse(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {
                "input_tokens": max(0, in_tokens - cached_tokens),
                "cache_read_input_tokens": cached_tokens,
                "output_tokens": out_tokens,
            },
        },
    )
    yield _sse("message_stop", {"type": "message_stop"})
