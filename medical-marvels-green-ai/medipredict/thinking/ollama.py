"""Streaming client for Ollama's /api/chat that never keeps reasoning text.

Thinking can reach us two ways:
  * message.thinking chunks (Ollama >= 0.9 with the `think` field), or
  * inline <think>...</think> in message.content (older Ollama, or a model that
    reasons despite think=false).
Both are counted (characters only) and discarded on arrival. Only the visible
answer is returned. Standard library only.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass

OPEN, CLOSE = "<think>", "</think>"


class ThinkStripper:
    """Removes <think>...</think> spans from a stream, even when tags split across chunks."""

    def __init__(self):
        self.in_think = False
        self.carry = ""
        self.thinking_chars = 0  # all characters inside <think> spans
        self.nonblank_chars = 0  # excluding whitespace: an empty <think></think> is not "thinking"
        self.saw_tag = False

    def _count(self, segment: str) -> None:
        self.thinking_chars += len(segment)
        self.nonblank_chars += sum(not c.isspace() for c in segment)

    @staticmethod
    def _partial_suffix(s: str, tag: str) -> int:
        """Length of the longest suffix of s that is a proper prefix of tag."""
        for n in range(min(len(tag) - 1, len(s)), 0, -1):
            if s.endswith(tag[:n]):
                return n
        return 0

    def feed(self, text: str) -> str:
        s, out = self.carry + text, []
        self.carry = ""
        while s:
            if self.in_think:
                i = s.find(CLOSE)
                if i < 0:
                    keep = self._partial_suffix(s, CLOSE)
                    self._count(s[: len(s) - keep])
                    self.carry = s[len(s) - keep:]
                    return "".join(out)
                self._count(s[:i])
                s, self.in_think = s[i + len(CLOSE):], False
            else:
                i = s.find(OPEN)
                if i < 0:
                    keep = self._partial_suffix(s, OPEN)
                    out.append(s[: len(s) - keep])
                    self.carry = s[len(s) - keep:]
                    return "".join(out)
                out.append(s[:i])
                s, self.in_think, self.saw_tag = s[i + len(OPEN):], True, True
        return "".join(out)

    def flush(self) -> str:
        rest, self.carry = self.carry, ""
        if self.in_think:
            self._count(rest)
            return ""
        return rest


@dataclass
class ChatResult:
    answer: str = ""  # visible answer only; reasoning text is never stored
    thinking_observed: bool = False
    thinking_chars: int = 0
    thinking_via: str = ""  # "field" | "inline_tags" | ""
    empty_think_block: bool = False  # an empty <think></think> appeared (not counted as thinking)
    output_tokens: int | None = None  # Ollama eval_count: ALL generated tokens incl. thinking
    prompt_tokens: int | None = None
    ttfa_s: float | None = None  # request sent -> first non-empty visible answer text
    total_s: float | None = None  # request sent -> final chunk received
    done_reason: str = ""  # "stop" | "length" | ...
    load_s: float | None = None
    ollama_total_s: float | None = None
    eval_s: float | None = None
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class OllamaClient:
    def __init__(self, base_url: str = "http://127.0.0.1:11434", timeout: float = 900.0):
        self.base = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path: str, body: dict):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        return urllib.request.urlopen(req, timeout=self.timeout)

    def _get_json(self, path: str) -> dict:
        with urllib.request.urlopen(self.base + path, timeout=30) as r:
            return json.loads(r.read())

    def version(self) -> str:
        return self._get_json("/api/version").get("version", "")

    def show(self, model: str) -> dict:
        with self._post("/api/show", {"model": model}) as r:
            return json.loads(r.read())

    def digest(self, model: str) -> str:
        for m in self._get_json("/api/tags").get("models", []):
            if m.get("name") == model or m.get("model") == model:
                return m.get("digest", "")
        return ""

    def chat(self, model: str, messages: list[dict], think: bool | None, options: dict,
             keep_alive: str = "30m") -> ChatResult:
        body = {"model": model, "messages": messages, "stream": True, "options": options, "keep_alive": keep_alive}
        if think is not None:
            body["think"] = bool(think)
        res, strip, parts = ChatResult(), ThinkStripper(), []
        field_chars = field_nonblank = 0
        t0 = time.perf_counter()
        try:
            with self._post("/api/chat", body) as resp:
                for raw in resp:
                    if not raw.strip():
                        continue
                    chunk = json.loads(raw)
                    if chunk.get("error"):
                        res.error = str(chunk["error"])
                        break
                    msg = chunk.get("message") or {}
                    th = msg.get("thinking") or ""  # counted, then dropped
                    field_chars += len(th)
                    field_nonblank += sum(not c.isspace() for c in th)
                    visible = strip.feed(msg.get("content") or "")
                    if visible:
                        parts.append(visible)
                        if res.ttfa_s is None and visible.strip():
                            res.ttfa_s = time.perf_counter() - t0
                    if chunk.get("done"):
                        res.done_reason = chunk.get("done_reason", "")
                        res.output_tokens = chunk.get("eval_count")
                        res.prompt_tokens = chunk.get("prompt_eval_count")
                        ns = 1e-9
                        res.load_s = chunk["load_duration"] * ns if "load_duration" in chunk else None
                        res.ollama_total_s = chunk["total_duration"] * ns if "total_duration" in chunk else None
                        res.eval_s = chunk["eval_duration"] * ns if "eval_duration" in chunk else None
        except urllib.error.HTTPError as e:
            try:
                res.error = json.loads(e.read()).get("error", str(e))
            except Exception:
                res.error = str(e)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
            res.error = f"{type(e).__name__}: {e}"
        tail = strip.flush()
        if tail:
            parts.append(tail)
            if res.ttfa_s is None and tail.strip():
                res.ttfa_s = time.perf_counter() - t0
        res.total_s = time.perf_counter() - t0
        res.answer = "".join(parts).strip()
        res.thinking_chars = field_chars + strip.thinking_chars
        res.thinking_observed = (field_nonblank + strip.nonblank_chars) > 0
        res.thinking_via = ("field" if field_nonblank else "inline_tags" if strip.nonblank_chars else "")
        res.empty_think_block = strip.saw_tag and not strip.nonblank_chars
        return res
