#!/usr/bin/env python3
"""Chat-model backends shared by bridge.py and acceptance.py.

Only the *OpenAI-compatible chat completions* endpoint is used
(``POST <url>`` with ``stream: true``).  The real client streams Server-Sent
Events so it can measure:

  ttft_s      time from request start until the first generated token
  decode_s    time from the first generated token to the last generated token
  decode_tps  (completion_tokens - 1) / decode_s

``completion_tokens`` comes from the server's ``usage`` object when available
(``stream_options.include_usage``) and is otherwise estimated conservatively.
The mock backend exercises the exact same interface without opening a socket.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

try:  # aiohttp is present on the fleet's system Python; keep import errors clear.
    import aiohttp
except Exception as exc:  # pragma: no cover - environment dependent
    raise SystemExit(
        "model_api.py needs the system aiohttp package (python3 -c 'import aiohttp'). "
        f"Import error: {exc}"
    ) from exc


# ---------------------------------------------------------------------------
# Token estimation (shared by the bridge prompt builder and acceptance mock)
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    """Conservative token estimate without loading a tokenizer.

    English is ~4 chars/token, CJK is often ~1.5-2 chars/token.  3 chars/token
    plus per-message overhead therefore over-estimates a mixed prompt, which is
    what we want for a hard context budget.  It is *not* used for reported
    completion throughput when the server provides ``usage``.
    """
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 3.0))


def estimate_prompt_tokens(messages: Iterable[dict[str, Any]]) -> int:
    total = 8  # generator/chat-template overhead
    for msg in messages:
        total += 6 + estimate_tokens(str(msg.get("content", "")))
    return total


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class ModelError(Exception):
    """A chat-completions failure with just enough information to react."""

    def __init__(
        self,
        message: str,
        *,
        status: Optional[int] = None,
        body: str = "",
        retryable: bool = False,
        context_overflow: bool = False,
        timed_out: bool = False,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.body = body
        self.retryable = retryable
        self.context_overflow = context_overflow
        self.timed_out = timed_out


_CONTEXT_MARKERS = (
    "context",
    "n_ctx",
    "too long",
    "exceed",
    "context length",
    "maximum context",
    "token limit",
    "prompt is too long",
    "kv cache",
)


def classify_http_error(status: int, body: str) -> ModelError:
    """Map an HTTP error response to retry/context-overflow flags."""
    low = body.lower()
    context_overflow = status in (400, 413, 422, 500) and any(
        marker in low for marker in _CONTEXT_MARKERS
    )
    retryable = status in (408, 425, 429, 502, 503, 504)
    excerpt = body.strip().replace("\n", " ")[:400]
    return ModelError(
        f"chat completion HTTP {status}: {excerpt or '(empty body)'}",
        status=status,
        body=excerpt,
        retryable=retryable,
        context_overflow=context_overflow,
    )


class ModelTimeout(ModelError):
    pass


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class ModelResult:
    content: str
    prompt_tokens: int
    completion_tokens: int
    ttft_s: float
    decode_s: float
    decode_tps: float
    total_s: float
    finish_reason: str = ""
    reasoning_tokens: int = 0
    usage_source: str = "usage"  # "usage" | "estimated" | "mock"
    model: str = ""
    reasoning: str = ""
    raw_error: str = ""

    def to_dict(self, include_text: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "ttft_s": round(self.ttft_s, 6),
            "decode_s": round(self.decode_s, 6),
            "decode_tps": round(self.decode_tps, 3),
            "total_s": round(self.total_s, 6),
            "finish_reason": self.finish_reason,
            "usage_source": self.usage_source,
            "model": self.model,
        }
        if self.reasoning_tokens:
            data["reasoning_tokens"] = self.reasoning_tokens
        if include_text:
            data["content"] = self.content
            if self.reasoning:
                data["reasoning"] = self.reasoning
        return data


# ---------------------------------------------------------------------------
# Real backend
# ---------------------------------------------------------------------------

class OpenAICompatibleChatClient:
    """Single-request-at-a-time streaming client for an OpenAI-compatible API."""

    is_mock = False

    def __init__(
        self,
        url: str,
        model: str,
        *,
        api_key: str = "",
        timeout: float = 120.0,
        enable_thinking: Optional[bool] = False,
        extra_body: Optional[dict[str, Any]] = None,
        user_agent: str = "qwen-xmpp-bridge/1.0",
    ) -> None:
        self.url = url
        self.model = model
        self.api_key = api_key
        self.timeout = float(timeout)
        self.enable_thinking = enable_thinking
        self.extra_body = dict(extra_body or {})
        self.user_agent = user_agent

    def _payload(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.enable_thinking is not None:
            # TuringServe forwards chat_template_kwargs to the Jinja template.
            # Thinking off keeps chat replies short and TTFT/decode comparable.
            payload["chat_template_kwargs"] = {"enable_thinking": bool(self.enable_thinking)}
        if self.extra_body:
            payload.update(self.extra_body)
        return payload

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.5,
        top_p: float = 0.9,
    ) -> ModelResult:
        payload = self._payload(
            messages, max_tokens=max_tokens, temperature=temperature, top_p=top_p
        )
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "User-Agent": self.user_agent,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        timeout = aiohttp.ClientTimeout(
            total=self.timeout, connect=min(10.0, self.timeout), sock_read=self.timeout
        )
        start = time.perf_counter()
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.post(self.url, json=payload, headers=headers) as resp:
                    if resp.status != 200:
                        body = await resp.text(errors="replace")
                        raise classify_http_error(resp.status, body)
                    return await _read_sse_response(resp, messages, start, self.model)
        except ModelError:
            raise
        except asyncio.TimeoutError as exc:
            raise ModelTimeout(
                f"chat completion timed out after {self.timeout:g}s",
                timed_out=True,
            ) from exc
        except aiohttp.ClientConnectionError as exc:
            raise ModelError(
                f"cannot connect to {self.url}: {exc}", retryable=True
            ) from exc
        except aiohttp.ClientError as exc:
            raise ModelError(f"chat completion client error: {exc}", retryable=True) from exc

    async def close(self) -> None:
        return None


async def _read_sse_response(
    resp: Any,
    request_messages: list[dict[str, Any]],
    start: float,
    model: str,
) -> ModelResult:
    """Parse an OpenAI-style SSE stream and compute timing metrics."""
    buf = b""
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    first_token_at: Optional[float] = None
    last_token_at: Optional[float] = None
    finish_reason = ""
    usage: Optional[dict[str, Any]] = None
    done = False
    malformed_lines = 0

    def handle_data_line(raw: bytes) -> None:
        nonlocal first_token_at, last_token_at, finish_reason, usage, done, malformed_lines
        payload = raw.strip()
        if not payload:
            return
        if payload == b"[DONE]":
            done = True
            return
        try:
            obj = json.loads(payload.decode("utf-8", errors="replace"))
        except (ValueError, UnicodeDecodeError):
            malformed_lines += 1
            return
        if not isinstance(obj, dict):
            return
        if isinstance(obj.get("usage"), dict):
            usage = obj["usage"]
        choices = obj.get("choices") or []
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            if choice.get("finish_reason"):
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta") or {}
            if not isinstance(delta, dict):
                continue
            now = time.perf_counter()
            produced = False
            content_delta = delta.get("content")
            if isinstance(content_delta, str) and content_delta:
                content_parts.append(content_delta)
                produced = True
            reasoning_delta = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(reasoning_delta, str) and reasoning_delta:
                reasoning_parts.append(reasoning_delta)
                produced = True
            if produced:
                if first_token_at is None:
                    first_token_at = now
                last_token_at = now

    async for chunk in resp.content.iter_any():
        if not chunk:
            continue
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.rstrip(b"\r")
            if line.startswith(b"data:"):
                handle_data_line(line[5:])
        if done:
            break
    # A final line may lack its trailing newline.
    if buf.strip():
        line = buf.rstrip(b"\r")
        if line.startswith(b"data:"):
            handle_data_line(line[5:])

    end = time.perf_counter()
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)

    if usage:
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        usage_source = "usage"
        if not prompt_tokens:
            prompt_tokens = estimate_prompt_tokens(request_messages)
        if not completion_tokens:
            completion_tokens = estimate_tokens(content) + estimate_tokens(reasoning)
            usage_source = "estimated"
    else:
        prompt_tokens = estimate_prompt_tokens(request_messages)
        completion_tokens = estimate_tokens(content) + estimate_tokens(reasoning)
        usage_source = "estimated"

    if first_token_at is not None:
        ttft_s = max(0.0, first_token_at - start)
        last_at = last_token_at if last_token_at is not None else first_token_at
        decode_s = max(0.0, last_at - first_token_at)
        decode_tokens = max(completion_tokens - 1, 0)
        decode_tps = decode_tokens / decode_s if decode_s > 0 and decode_tokens > 0 else 0.0
        total_s = max(0.0, last_at - start)
    else:
        # No token deltas were seen (e.g. an empty completion or an error body
        # served with HTTP 200).  Do not invent a decode rate.
        ttft_s = max(0.0, end - start)
        decode_s = 0.0
        decode_tps = 0.0
        total_s = max(0.0, end - start)

    return ModelResult(
        content=content,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        ttft_s=ttft_s,
        decode_s=decode_s,
        decode_tps=decode_tps,
        total_s=total_s,
        finish_reason=finish_reason,
        reasoning_tokens=estimate_tokens(reasoning) if reasoning else 0,
        usage_source=usage_source,
        model=model,
        reasoning=reasoning,
    )


# ---------------------------------------------------------------------------
# Mock backend
# ---------------------------------------------------------------------------

_ACK_REPLY_EXACT = {"acceptance-ok"}


def _truncate_to_tokens(text: str, max_tokens: int) -> str:
    """Best-effort word/char truncation for the mock backend."""
    if max_tokens <= 0:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text
    budget_chars = max(1, max_tokens * 3 - 3)
    cut = text[:budget_chars]
    if " " in cut and cut[-1] not in " ,.;:!?":
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip() + " ..."


def mock_reply_for(
    prompt_text: str,
    max_tokens: int = 256,
    model_description: str = "Qwen4-35B-A3B",
) -> str:
    """Deterministic canned replies used by --mock (no model/GPU calls)."""
    text = prompt_text.lower()
    model_description = model_description or "local model"

    if "acceptance-ok" in text:
        reply = "ACCEPTANCE-OK"
    elif "words" in text and "at least" in text:
        # Long-turn acceptance profile: return enough text to exercise a
        # sustained decode sample (the caller truncates it to max_tokens).
        reply = (
            "This is a long mock reply used only to exercise the acceptance "
            "harness, so the measured stream is long enough to be meaningful. "
        ) * 40
    elif "introduce yourself" in text or "who are you" in text or "what model" in text:
        reply = (
            f"Hello, I am qwen, a local {model_description} participant owned by the fleet. "
            "I am chatting over XMPP through a single-slot bridge that queues turns and "
            "reports TTFT and decode speed."
        )
    elif "single-slot" in text or ("queue" in text and "benefit" in text):
        reply = (
            "A single-slot model can serve only one request at a time, so the bridge queues "
            "chat turns instead of sending them concurrently. The queue keeps latency "
            "predictable, avoids out-of-memory errors, and lets the bridge drop stale "
            "messages while a benchmark lock is present."
        )
    elif "should avoid" in text or "three things" in text:
        reply = (
            "A chat bridge should avoid replying to every room message, should avoid "
            "replying twice to the same message id, and should avoid sending model "
            "requests while the GPU benchmark lock file exists."
        )
    elif "mam" in text:
        reply = (
            "XMPP Message Archive Management lets a client request stored conversation "
            "history from the server, including messages sent while it was offline. A "
            "bridge can use MAM at startup to rebuild bounded context and then mark those "
            "older messages as already seen, so it does not answer them."
        )
    elif "17 * 23" in text or "17*23" in text or "17 times 23" in text:
        reply = (
            "17 times 23 is 391. You can check it by multiplying 17 by 20 to get 340, "
            "then adding 17 times 3, which is 51, for a total of 391."
        )
    elif re.search(r"[\u4e00-\u9fff]", prompt_text):
        reply = (
            f"我是 qwen，一个由舰队拥有的本地 {model_description} 模型参与者。"
            "我通过 XMPP 聊天，并会保持回复简短。"
        )
    elif "ping" in text:
        reply = "pong from qwen (mock model, no GPU call)."
    elif re.search(r"\b(hello|hi|hey)\b", text):
        reply = (
            "Hello from qwen. This is a mock-model reply in the bridge self-test; no GPU "
            "was used."
        )
    else:
        snippet = " ".join(prompt_text.split())[:90]
        reply = (
            "Mock reply from qwen (mock mode, no GPU call): I received your message "
            f"about \"{snippet}\" and generated this short response to exercise streaming "
            "and metrics."
        )
    return _truncate_to_tokens(reply, max_tokens)


class MockChatClient:
    """Deterministic streaming simulation; never opens a network socket."""

    is_mock = True

    def __init__(
        self,
        *,
        ttft_s: float = 0.01,
        decode_tps: float = 200.0,
        model: str = "mock-model",
        persona_model: str = "Qwen4-35B-A3B",
    ) -> None:
        self.ttft_s = max(0.0, float(ttft_s))
        self.decode_tps = max(1.0, float(decode_tps))
        self.model = model
        self.persona_model = persona_model or "local model"

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 256,
        temperature: float = 0.5,
        top_p: float = 0.9,
    ) -> ModelResult:
        last = str(messages[-1].get("content", "")) if messages else ""
        reply = mock_reply_for(
            last, max_tokens=max_tokens, model_description=self.persona_model
        )
        prompt_tokens = estimate_prompt_tokens(messages)
        completion_tokens = max(1, estimate_tokens(reply))

        start = time.perf_counter()
        if self.ttft_s:
            await asyncio.sleep(self.ttft_s)
        first_at = time.perf_counter()
        decode_duration_target = max(completion_tokens - 1, 0) / self.decode_tps
        if decode_duration_target > 0:
            await asyncio.sleep(decode_duration_target)
        end = time.perf_counter()
        decode_s = max(0.0, end - first_at)
        decode_tokens = max(completion_tokens - 1, 0)
        measured_tps = decode_tokens / decode_s if decode_s > 0 and decode_tokens > 0 else 0.0
        return ModelResult(
            content=reply,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_s=first_at - start,
            decode_s=decode_s,
            decode_tps=measured_tps,
            total_s=end - start,
            finish_reason="stop",
            usage_source="mock",
            model=self.model,
        )

    async def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def chat_messages_hash(messages: Iterable[dict[str, Any]]) -> str:
    """Stable short hash of a prompt (useful for logs/dedupe)."""
    payload = json.dumps(
        [{"role": m.get("role"), "content": m.get("content")} for m in messages],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def gpu_lock_present(path: str | Path) -> bool:
    """True if the GPU benchmark lock marker exists.

    Any stat failure other than "missing" is treated as present so the bridge
    never sends a model request when it cannot prove the GPU is free.
    """
    p = Path(path)
    try:
        return p.exists() or p.is_symlink()
    except OSError:
        return True
