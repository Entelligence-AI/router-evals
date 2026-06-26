"""A concurrent Anthropic-compatible proxy in front of OpenRouter's Auto router.

Lets Claude Code (which speaks the Anthropic Messages API) drive **openrouter/auto** — the
baseline we're benchmarking our router against. OpenRouter's API is OpenAI-format, so this
reuses the same ``openai_translate`` layer the hosted gateway uses: Anthropic request ->
OpenAI -> openrouter.ai -> OpenAI response -> Anthropic (streamed back as SSE).

Concurrency: serves on ``ThreadingHTTPServer`` so N parallel eval agents (run_smoke
--parallel N) hit it at once without blocking each other — each request is its own thread
and its own outbound OpenRouter call.

Per request it appends ``{model, cost_usd, prompt_tokens, completion_tokens}`` to a JSONL
log (``OPENROUTER_LOG``) — ``model`` is which model Auto actually picked, ``cost_usd`` is
OpenRouter's own reported cost (we send ``usage:{include:true}``). The eval report reads
this for the leg's true cost + the Auto model distribution.

Env:
    OPENROUTER_API_KEY   required — your OpenRouter key (sk-or-...).
    OPENROUTER_LOG       per-request cost/model log path (default runs/openrouter_log.jsonl).
    OPENROUTER_PORT      listen port (default 8011).
    OPENROUTER_MODEL     routed model (default "openrouter/auto"); set e.g. to pin a pool.

Run (from the terminal-bench/ dir, with the repo root on PYTHONPATH so adapters resolves):
    PYTHONPATH=.. python openrouter_proxy.py
"""

import hashlib
import json
import logging
import os
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests

from adapters import openai_translate

logger = logging.getLogger(__name__)

# Anthropic streaming sends periodic ``ping`` events; clients reset their read timeout on
# any received bytes. OpenRouter Auto routes to reasoning models (gpt-5.x) that can think for
# 60-120s with NO output before the first token — long enough to trip Claude Code's request
# timeout ("API Error: The operation timed out"), which then loops and burns the agent window.
# Emitting a ping while the upstream is silent keeps the connection alive.
_PING_SSE = b'event: ping\ndata: {"type": "ping"}\n\n'
_HEARTBEAT_SEC = 10.0


def _with_heartbeat(byte_iter, interval: float = _HEARTBEAT_SEC):
    """Relay an SSE byte iterator, injecting a ``ping`` event whenever it idles.

    The source iterator is drained on a daemon thread into a queue so the main loop can wake
    every ``interval`` seconds and emit a keepalive when the upstream model is mid-reasoning
    (no bytes yet). Exceptions from the source are re-raised in order after buffered bytes.

    Args:
        byte_iter: Iterator of SSE byte chunks (the Anthropic stream from stream_to_anthropic).
        interval: Seconds of idle before a ping is emitted.

    Yields:
        Source byte chunks, with ``ping`` events interleaved during idle gaps.
    """
    q: queue.Queue = queue.Queue()

    def _drain():
        err = None
        try:
            for chunk in byte_iter:
                q.put(("data", chunk))
        except Exception as exc:  # noqa: BLE001 — surfaced to the consumer below
            err = exc
        q.put(("end", err))

    threading.Thread(target=_drain, daemon=True).start()
    while True:
        try:
            kind, val = q.get(timeout=interval)
        except queue.Empty:
            yield _PING_SSE
            continue
        if kind == "end":
            if val is not None:
                raise val
            return
        yield val

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL = os.environ.get("OPENROUTER_MODEL", "openrouter/auto")
LOG_PATH = os.environ.get("OPENROUTER_LOG", "runs/openrouter_log.jsonl")
# Bind host: 127.0.0.1 for host-side agents (terminus); 0.0.0.0 when an in-container
# agent (terminal-bench claude-code) must reach the proxy via host.docker.internal.
_HOST = os.environ.get("OPENROUTER_HOST", "127.0.0.1")
_PORT = int(os.environ.get("OPENROUTER_PORT", "8011"))
_TIMEOUT = 600

# Rate-limit / transient-error handling: retry these statuses with exponential backoff so no
# LLM call is dropped under high concurrency (429 = OpenRouter throttle; 5xx = transient).
_RETRY_STATUS = {429, 500, 502, 503, 504, 529}
_MAX_RETRIES = int(os.environ.get("OPENROUTER_MAX_RETRIES", "6"))


def _backoff(attempt: int) -> float:
    """Exponential backoff with jitter for retry ``attempt`` (0-indexed), capped at 30s.

    Jitter is derived from the attempt index (no RNG) so concurrent retriers desynchronize
    without a shared random source: 1s, 2s, 4s, 8s, 16s, 30s (+ up to ~0.5s spread).
    """
    base = min(2.0**attempt, 30.0)
    return base + (attempt % 5) * 0.1


_log_lock = threading.Lock()


def _task_tag(payload: dict) -> tuple[str, str]:
    """Derive a stable per-task key + human hint from a request.

    Every turn of a given Terminal-Bench task carries the SAME original task instruction as
    its first user message (the conversation grows, but message[0] is constant). Hashing that
    text yields a key that groups all of a task's calls together — even with many tasks running
    concurrently through this one proxy — so per-task cost can be summed post-hoc. The hint is a
    readable snippet so the task is identifiable without re-deriving the hash.

    Args:
        payload: The Anthropic request body.

    Returns:
        ``(task_key, task_hint)`` — a 12-char hash and a ~140-char text snippet.
    """
    text = ""
    for m in payload.get("messages") or []:
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                text = c
            elif isinstance(c, list):
                text = " ".join(
                    b.get("text", "") for b in c if isinstance(b, dict)
                )
            break
    if not text:
        sysc = payload.get("system")
        text = sysc if isinstance(sysc, str) else json.dumps(sysc)[:500]
    key = hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:12]
    hint = " ".join(text.split())[:140]
    return key, hint


def _log_usage(
    model: str,
    cost: float,
    ptoks: int,
    ctoks: int,
    task_key: str = "",
    task_hint: str = "",
) -> None:
    """Append one request's model, OpenRouter-reported cost, timestamp, and task tag.

    ``ts`` (wall-clock) + ``task_key`` enable exact per-task cost/latency attribution even
    under concurrency (calls grouped by ``task_key``).
    """
    with _log_lock:
        with open(LOG_PATH, "a") as fh:
            fh.write(
                json.dumps(
                    {
                        "ts": time.time(),
                        "task_key": task_key,
                        "task_hint": task_hint,
                        "model": model,
                        "cost_usd": cost,
                        "prompt_tokens": ptoks,
                        "completion_tokens": ctoks,
                    }
                )
                + "\n"
            )


class _Handler(BaseHTTPRequestHandler):
    """Handles POST /v1/messages (the only endpoint Claude Code needs to drive a turn)."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:  # noqa: D401 — silence default stderr spam
        """Suppress BaseHTTPRequestHandler's per-request stderr logging."""

    def _send_json(self, status: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802 — BaseHTTPRequestHandler API
        if self.path.rstrip("/").endswith("count_tokens"):
            # Claude Code may probe token counts; OpenRouter has no such endpoint. Return a
            # cheap chars/4 estimate so the agent never stalls waiting on it.
            length = int(self.headers.get("content-length", 0))
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                body = {}
            chars = len(json.dumps(body.get("messages", []))) + len(
                json.dumps(body.get("system", ""))
            )
            self._send_json(200, {"input_tokens": chars // 4})
            return
        if not self.path.startswith("/v1/messages"):
            self._send_json(404, {"type": "error", "error": {"message": "not found"}})
            return
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            self._send_json(
                502, {"type": "error", "error": {"message": "OPENROUTER_API_KEY unset"}}
            )
            return
        length = int(self.headers.get("content-length", 0))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send_json(400, {"type": "error", "error": {"message": "bad json"}})
            return

        task_key, task_hint = _task_tag(payload)
        streaming = bool(payload.get("stream"))
        oai = openai_translate.anthropic_to_openai(payload, MODEL, stream=streaming)
        # Ask OpenRouter to return its own cost accounting in the usage block.
        oai["usage"] = {"include": True}
        headers = {
            "content-type": "application/json",
            "authorization": f"Bearer {key}",
            # OpenRouter asks callers to identify themselves; harmless if unset.
            "http-referer": "https://app.entelligence.ai",
            "x-title": "entelligence-router-eval",
        }

        body = json.dumps(oai).encode()
        upstream = None
        # Retry on rate-limit (429) and transient upstream (5xx) with exponential backoff +
        # jitter, so no LLM call is ever dropped due to throttling under high concurrency.
        for attempt in range(_MAX_RETRIES + 1):
            try:
                upstream = requests.post(
                    OPENROUTER_URL,
                    headers=headers,
                    data=body,
                    stream=streaming,
                    timeout=_TIMEOUT,
                )
            except requests.RequestException as exc:
                if attempt < _MAX_RETRIES:
                    time.sleep(_backoff(attempt))
                    continue
                logger.error("[OpenRouter] upstream failed after retries: %s", exc)
                self._send_json(
                    502, {"type": "error", "error": {"message": "upstream unreachable"}}
                )
                return
            if upstream.status_code in _RETRY_STATUS and attempt < _MAX_RETRIES:
                ra = upstream.headers.get("retry-after")
                upstream.close()
                delay = float(ra) if (ra and ra.replace(".", "", 1).isdigit()) else _backoff(attempt)
                logger.warning(
                    "[OpenRouter] %s (rate/transient), retry %d/%d in %.1fs",
                    upstream.status_code, attempt + 1, _MAX_RETRIES, delay,
                )
                time.sleep(delay)
                continue
            break

        if upstream is None or upstream.status_code >= 400:
            code = upstream.status_code if upstream is not None else "n/a"
            if upstream is not None:
                logger.error("[OpenRouter] %s: %s", code, upstream.text[:300])
                upstream.close()
            self._send_json(
                502,
                {"type": "error", "error": {"message": f"openrouter {code}"}},
            )
            return

        if not streaming:
            raw = upstream.content
            upstream.close()
            self._record(json.loads(raw or b"{}"), task_key, task_hint)
            try:
                anth = openai_translate.response_to_anthropic(
                    raw, MODEL, tools=payload.get("tools")
                )
            except ValueError:
                self._send_json(
                    502, {"type": "error", "error": {"message": "bad body"}}
                )
                return
            body = anth if isinstance(anth, (bytes, bytearray)) else anth.encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        # Streaming: relay OpenRouter's OpenAI SSE as Anthropic SSE, teeing chunks so we can
        # record the selected model + usage (cost) once the stream completes.
        seen = {"model": MODEL, "usage": None}

        def oai_chunks():
            for line in upstream.iter_lines():
                if line and line.startswith(b"data: "):
                    data = line[6:]
                    if data.strip() == b"[DONE]":
                        continue
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("model"):
                        seen["model"] = chunk["model"]
                    if chunk.get("usage"):
                        seen["usage"] = chunk["usage"]
                    yield chunk

        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.end_headers()
        try:
            anth_sse = openai_translate.stream_to_anthropic(
                oai_chunks(), MODEL, tools=payload.get("tools")
            )
            for sse in _with_heartbeat(anth_sse):
                self.wfile.write(sse)
                self.wfile.flush()
        except Exception as exc:  # noqa: BLE001 — client/upstream drop mid-stream
            logger.error("[OpenRouter] stream relay failed: %s", exc)
        finally:
            upstream.close()
            u = seen["usage"] or {}
            _log_usage(
                seen["model"],
                float(u.get("cost", 0.0) or 0.0),
                int(u.get("prompt_tokens", 0) or 0),
                int(u.get("completion_tokens", 0) or 0),
                task_key,
                task_hint,
            )

    def _record(self, resp: dict, task_key: str = "", task_hint: str = "") -> None:
        """Record model + cost from a non-streamed OpenRouter response."""
        u = resp.get("usage") or {}
        _log_usage(
            resp.get("model", MODEL),
            float(u.get("cost", 0.0) or 0.0),
            int(u.get("prompt_tokens", 0) or 0),
            int(u.get("completion_tokens", 0) or 0),
            task_key,
            task_hint,
        )


def main() -> None:
    """Start the threaded proxy (one thread per request -> safe for parallel agents)."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    os.makedirs(os.path.dirname(LOG_PATH) or ".", exist_ok=True)
    server = ThreadingHTTPServer((_HOST, _PORT), _Handler)
    logger.info(
        "[OpenRouter] proxy on http://%s:%d -> %s (model=%s, log=%s)",
        _HOST,
        _PORT,
        OPENROUTER_URL,
        MODEL,
        LOG_PATH,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
