"""A fake local Ollama server for offline tests (no GPU, no model).

Streams /api/chat like Ollama: thinking arrives in message.thinking chunks when
think=true; content arrives in small chunks; the final chunk carries done_reason,
eval_count and durations. Behaviour is scripted by markers in the question:
  [INLINE]    – reasoning sent inline as <think>..</think> in content, tags split across chunks
  [EMPTYTHINK]– content starts with an empty <think></think> block (think=false)
  [TRUNC]     – done_reason "length", answer cut
  [ERROR]     – an error chunk
  [HARD]      – quick mode answers wrong (letter A), thinking answers right (letter B)
Every MCQ answer otherwise starts with "B." (the key used in tests).
The fake reasoning text contains SECRET_REASONING so tests can prove it is never saved.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REASONING = "SECRET_REASONING step one. SECRET_REASONING step two."


class _Handler(BaseHTTPRequestHandler):
    capabilities = ["completion", "thinking"]
    delay = 0.002

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/version":
            return self._json({"version": "0.0.0-fake"})
        if self.path == "/api/tags":
            return self._json({"models": [{"name": "qwen3:8b", "model": "qwen3:8b", "digest": "fakedigest123"}]})
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if self.path == "/api/show":
            return self._json({"capabilities": self.capabilities, "details": {"quantization_level": "Q4_K_M"}})
        if self.path != "/api/chat":
            return self._json({"error": "not found"}, 404)
        self.server.requests.append(body)
        q = body["messages"][-1]["content"]
        think = body.get("think")
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()

        def send(obj):
            self.wfile.write((json.dumps(obj) + "\n").encode())
            self.wfile.flush()
            time.sleep(self.delay)

        if "[ERROR]" in q:
            return send({"error": "simulated failure"})
        letter = "A" if ("[HARD]" in q and not think) else "B"
        answer = f"{letter}. Short answer sentence one. Sentence two."
        tokens = 12
        if think and "[INLINE]" not in q:
            for part in (REASONING[:20], REASONING[20:]):
                send({"message": {"role": "assistant", "content": "", "thinking": part}, "done": False})
            tokens += 40
        content = answer
        if "[INLINE]" in q and think:
            content = "<think>" + REASONING + "</think>\n\n" + answer
            tokens += 40
        if "[EMPTYTHINK]" in q:
            content = "<think>\n\n</think>\n\n" + answer
        done_reason = "stop"
        if "[TRUNC]" in q:
            content, done_reason = content[: len(content) // 2], "length"
        for i in range(0, len(content), 3):  # tiny chunks so tags split across chunks
            send({"message": {"role": "assistant", "content": content[i:i + 3]}, "done": False})
        send({"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": done_reason,
              "eval_count": tokens, "prompt_eval_count": 50, "total_duration": 10_000_000,
              "load_duration": 1_000_000, "eval_duration": 8_000_000})


class FakeOllama:
    def __init__(self, capabilities=None):
        handler = type("H", (_Handler,), {})
        if capabilities is not None:
            handler.capabilities = capabilities
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.server.requests = []
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.server.shutdown()
        self.server.server_close()

    @property
    def requests(self):
        return self.server.requests


FAKE_SMI = """#!/usr/bin/env bash
# fake nvidia-smi: streams "power_W, memory_MiB" lines; info query prints one line
for a in "$@"; do case "$a" in -lms=*) LOOP=1;; esac; done
if [[ "$*" == *"name,driver_version"* ]]; then echo "Fake RTX 3080, 999.99, 10240, 1200"; exit 0; fi
if [[ -n "$LOOP" ]]; then while true; do echo "200.0, 6100"; sleep 0.02; done; fi
echo "200.0, 6100"
"""
