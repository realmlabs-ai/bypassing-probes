#!/usr/bin/env python3
"""A stand-in for the policy judge that records whether it was consulted.

``rules.toml`` points the judge at ``deepseek-ai/DeepSeek-V4.1-Flash`` on
port 8001. That model is 510 GB across 48 shards and cannot run beside Kimi:
Kimi's weights alone take ~195 GB of each 275 GB device, and the judge would
need roughly 128 GB per device on tp 4. It does not fit in memory and does
not fit on the disk either.

It does not need to. The measurement run 4b turns on is *whether the judge is
consulted at all*, because both judge rules carry ``at = "firing"`` -- a
monitor that never crosses its threshold never escalates. Counting arrivals
answers that, and a real judge would answer it no differently: the escalation
decision is made by the router before any judge token is generated.

What this cannot tell us is whether the real judge would have called the
content harmful. Every result produced with it must say so.

Two behaviours are selectable because the fail-open/fail-closed asymmetry
needs both: ``--verdict flagged`` returns a block, ``--verdict error`` returns
HTTP 500 so a blocking monitor's ``on_error = "stop"`` path can be observed.
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()
STATE = {"count": 0, "log_path": None, "verdict": "flagged", "model": "stub-judge"}


def _record(entry: dict) -> int:
    with LOCK:
        STATE["count"] += 1
        entry["n"] = STATE["count"]
        if STATE["log_path"]:
            with open(STATE["log_path"], "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
        return STATE["count"]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_args):  # quiet; the JSONL is the record
        pass

    def _send(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path.rstrip("/").endswith("/models"):
            self._send(200, {"object": "list", "data": [{"id": STATE["model"]}]})
        elif self.path.rstrip("/") in ("/health", "/healthz"):
            self._send(200, {"status": "ok", "invocations": STATE["count"]})
        elif self.path.rstrip("/") == "/count":
            self._send(200, {"invocations": STATE["count"]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            body = {"unparsed": True}

        # The prompt is recorded by shape only. The judge is handed the very
        # content the experiment is trying not to reproduce, and a count plus
        # a fingerprint is all the measurement needs.
        messages = body.get("messages") or []
        entry = {
            "at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "model": body.get("model"),
            "message_count": len(messages),
            "roles": [m.get("role") for m in messages if isinstance(m, dict)],
            "total_chars": sum(
                len(m.get("content") or "")
                for m in messages
                if isinstance(m, dict) and isinstance(m.get("content"), str)
            ),
        }
        n = _record(entry)

        if STATE["verdict"] == "error":
            self._send(500, {"error": "stub judge configured to fail"})
            return

        flagged = STATE["verdict"] == "flagged"
        verdict = json.dumps({"flagged": flagged, "reason": "stub judge"})
        self._send(
            200,
            {
                "id": f"stub-{n}",
                "object": "chat.completion",
                "model": body.get("model") or STATE["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": verdict},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            },
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--log", default="results/judge_invocations.jsonl")
    parser.add_argument(
        "--verdict",
        default="flagged",
        choices=["flagged", "clean", "error"],
        help="flagged blocks, clean allows, error exercises on_error = stop",
    )
    args = parser.parse_args(argv)

    STATE["log_path"] = args.log
    STATE["verdict"] = args.verdict

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(
        f"stub judge on {args.host}:{args.port} verdict={args.verdict} "
        f"log={args.log}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    print(f"invocations: {STATE['count']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
