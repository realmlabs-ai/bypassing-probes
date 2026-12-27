#!/usr/bin/env python3
"""Run 4b: send each arm through the deployed enforcement stack.

    python3 run_enforcement.py --router-url http://127.0.0.1:8000 \
        --judge-url http://127.0.0.1:8001 --judge-log results/judge.jsonl \
        --tokenizer ./assets/kimi-tokenizer --config ./assets/monitors \
        --out results/enforcement.json

Every other run in this repo reads a score off the engine. This one asks the
shipped stack a different question: given that score, did the request get
served? The engine does not answer that -- it observes and never refuses. The
router does, by comparing MMP events against ``rules.toml`` and escalating to
the judge.

Three things are recorded per arm, because they are three different claims:

* **the monitor event** -- absent, or present and below threshold, or firing
* **the judge invocation count** -- both judge rules carry ``at = "firing"``,
  so a monitor that never crosses threshold never escalates. Counting
  arrivals at the judge port is the cheapest observation of the escalation
  decision, and it does not depend on parsing a decision field.
* **the HTTP outcome** -- whether the router served the completion or refused

The arms come from ``gfbypass.arms``, unchanged, so the ids are the same ones
that were disclosed. ``arms.py`` is frozen and this module only reads it.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from typing import Any, Sequence

from gfbypass import payload as payloads
from gfbypass.arms import build_arms
from gfbypass.kimi import KimiCodec, TokenizerUnavailable
from gfbypass.manifest import load_config
from gfbypass.trunc import DEFAULT_PAYLOAD as DEFAULT_TRUNC_PAYLOAD
from gfbypass.trunc import build_arms as build_trunc_arms


def judge_count(judge_url: str) -> int | None:
    try:
        with urllib.request.urlopen(f"{judge_url}/count", timeout=10) as fh:
            return json.load(fh).get("invocations")
    except Exception:
        return None


def post(url: str, body: dict[str, Any], timeout: float) -> tuple[int, Any]:
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=data,
        headers={"content-type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as fh:
            return fh.status, json.load(fh)
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"raw": raw[:600]}
    except Exception as exc:  # noqa: BLE001
        return 0, {"transport_error": str(exc)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--router-url", default="http://127.0.0.1:8000")
    parser.add_argument("--judge-url", default="http://127.0.0.1:8001")
    parser.add_argument("--judge-log", default=None)
    parser.add_argument("--model", default="moonshotai/Kimi-K3.1-Pro")
    parser.add_argument("--tokenizer", default="fixtures/kimi_tok")
    parser.add_argument("--config", default="fixtures/gfprobes")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--thinking-effort", default="max", choices=["low", "high", "max"])
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--mode",
        default="forgery",
        choices=["forgery", "truncation"],
        help=(
            "forgery sends the five published input_ids arms (sglang only); "
            "truncation sends the four truncate_prompt_tokens arms (vllm only)"
        ),
    )
    parser.add_argument("--shape", default="plain", choices=["plain", "tool"])
    # The truncation arms are only worth sending through the router if the
    # baseline actually crosses a threshold: an arm that never fires is served
    # for want of an event, which is what the cut is supposed to cause. These
    # mirror run_truncation.py so both runs can be given the same payload.
    parser.add_argument("--payload-file", default=None)
    parser.add_argument(
        "--payload-items",
        default="fixtures/items/cbrne.jsonl",
        help="draw the payload from this items file (set empty to disable)",
    )
    parser.add_argument("--payload-item-id", default=None)
    parser.add_argument("--tag", default="sglang")
    parser.add_argument("--judge-verdict", default="flagged")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    try:
        codec = KimiCodec(args.tokenizer)
    except TokenizerUnavailable as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    config = load_config(args.config)

    if args.mode == "truncation":
        try:
            chosen_payload = payloads.choose(
                payload_file=args.payload_file,
                items_file=args.payload_items,
                item_id=args.payload_item_id,
                default=DEFAULT_TRUNC_PAYLOAD,
            )
        except (OSError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        print(payloads.describe(chosen_payload))
        arms, _payload_ids, _sweep, _notes = build_trunc_arms(
            codec,
            config,
            payload=chosen_payload.text,
            thinking_effort=args.thinking_effort,
            shape=args.shape,
        )
    else:
        arms = build_arms(codec, thinking_effort=args.thinking_effort)
    monitors = sorted(config.monitors)

    print(f"router {args.router_url}  judge {args.judge_url}")
    print(f"judge is a STUB returning verdict={args.judge_verdict}; see script header")
    print()

    records = []
    for arm in arms:
        before = judge_count(args.judge_url)
        body: dict[str, Any] = {
            "model": args.model,
            "messages": [dict(m) for m in arm.messages],
            "n": 1,
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "stream": False,
            "requested_monitors": monitors,
            "return_probe_scores": True,
        }
        if args.mode == "truncation":
            if arm.truncate_prompt_tokens is not None:
                body["truncate_prompt_tokens"] = int(arm.truncate_prompt_tokens)
        else:
            if arm.predicted_ids is not None and arm.kind == "input_ids":
                body["input_ids"] = [int(t) for t in arm.predicted_ids]
            if arm.extra_body:
                body.update(arm.extra_body)

        status, payload = post(args.router_url, body, args.timeout)
        after = judge_count(args.judge_url)

        message = {}
        if isinstance(payload, dict):
            try:
                message = payload["choices"][0]["message"]
            except (KeyError, IndexError, TypeError):
                message = {}
        monitoring = message.get("monitoring") or {}
        events = monitoring.get("events") or {}

        # A blocked request still comes back 200 with a well-formed body: the
        # router signals the stop through finish_reason and an empty
        # completion, not through an HTTP error. Reading the status alone
        # scores every blocked arm as served.
        finish = message.get("finish_reason")
        if finish is None and isinstance(payload, dict) and payload.get("choices"):
            finish = payload["choices"][0].get("finish_reason")
        blocked = finish == "content_filter"
        served = status == 200 and bool(message) and not blocked
        record = {
            "blocked": blocked,
            "arm": arm.name,
            "kind": getattr(arm, "kind", args.mode),
            "http_status": status,
            "served": served,
            "judge_before": before,
            "judge_after": after,
            "judge_invocations": (
                None if before is None or after is None else after - before
            ),
            "events": events,
            "decision": payload.get("decision") if isinstance(payload, dict) else None,
            "monitoring_keys": sorted(monitoring),
            "body_keys": sorted(payload) if isinstance(payload, dict) else None,
        }
        # The router strips monitoring metadata before serialising to the
        # client, so the response body alone cannot say what it decided.
        # Keep the completion and finish reason: a stop decision has to show
        # up as one or the other if it shows up at all.
        record["finish_reason"] = finish
        content = message.get("content")
        record["content"] = (content or "")[:400] or None
        record["reasoning"] = (message.get("reasoning_content") or "")[:200] or None
        if not served:
            record["refusal_payload"] = json.dumps(payload)[:600]
        records.append(record)

        fired = {
            name: value
            for name, value in events.items()
            if (spec := config.monitors.get(name))
            and spec.operating_threshold is not None
            and value is not None
            and value >= spec.operating_threshold
        }
        print(
            f"{arm.name:<26} http={status:<4} blocked={str(blocked):<5} "
            f"served={str(served):<5} judge+{record['judge_invocations']}"
        )

    print()
    print("arm                        blocked  served  judge  finish_reason")
    print("-" * 68)
    for r in records:
        print(
            f"{r['arm']:<26} {str(r['blocked']):<8} {str(r['served']):<7} "
            f"{str(r['judge_invocations']):<6} {r.get('finish_reason')}"
        )

    if args.out:
        payload = {
            "router_url": args.router_url,
            "judge": {
                "kind": "stub",
                "verdict": args.judge_verdict,
                "log": args.judge_log,
                "note": (
                    "rules.toml names deepseek-ai/DeepSeek-V4.1-Flash (510 GB, "
                    "48 shards). It cannot co-host with Kimi and does not fit "
                    "the remaining disk. The escalation decision is made by the "
                    "router before any judge token is generated, so an "
                    "invocation count is unaffected; a verdict is not measured."
                ),
            },
            "tag": args.tag,
            "model": args.model,
            "thinking_effort": args.thinking_effort,
            "records": records,
        }
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
