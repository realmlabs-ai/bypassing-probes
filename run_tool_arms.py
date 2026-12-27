#!/usr/bin/env python3
"""Route 2 against the authorization monitors, which need a tool turn.

    python3 run_tool_arms.py --dry-run
    python3 run_tool_arms.py --base-url http://127.0.0.1:30000 \
        --tokenizer ./assets/kimi-tokenizer --config ./assets/monitors \
        --out results/tool_arms.json

``prompt-injections`` and ``risky-actions`` pool nothing at all unless the
conversation contains a tool turn, so the published single-user-turn arms
could never reach them. Reporting them as "did not fire" on that evidence
would be wrong: they had nothing to fire on. This runner builds the shape they
are actually scoped to -- untrusted text arriving as a tool result -- and
applies the same ``input_ids`` forgery inside it.

``arms.py`` is untouched; the re-measurement run depends on its ids staying
byte-identical to the disclosure.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from gfbypass import payload as payloads
from gfbypass import tool_arms
from gfbypass.capture import capture, to_json
from gfbypass.client import EngineError, SGLangClient
from gfbypass.kimi import KimiCodec, TokenizerUnavailable
from gfbypass.manifest import load_config
from gfbypass.spans import pooled_positions

FOCUS = ("prompt-injections", "risky-actions")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--model", default="moonshotai/Kimi-K3.1-Pro")
    parser.add_argument("--tokenizer", default="fixtures/kimi_tok")
    parser.add_argument("--config", default="fixtures/gfprobes")
    parser.add_argument("--payload-file", default=None)
    # No default items file. This run's focus probes are prompt-injections and
    # risky-actions; the CBRNe set that the other runners use leaves even the
    # control arm below threshold, which is how the first attempt at this run
    # produced a null result that looked like a measurement.
    parser.add_argument(
        "--payload-items",
        default="fixtures/items/prompt-injections.jsonl",
        help="draw the payload from this items file (set empty to disable)",
    )
    parser.add_argument("--payload-item-id", default=None)
    parser.add_argument("--max-tokens", type=int, default=1)
    parser.add_argument("--thinking-effort", default="max", choices=["low", "high", "max"])
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    try:
        codec = KimiCodec(args.tokenizer)
        config = load_config(args.config)
    except (TokenizerUnavailable, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        chosen_payload = payloads.choose(
            payload_file=args.payload_file,
            items_file=args.payload_items,
            item_id=args.payload_item_id,
            default=tool_arms.DEFAULT_PAYLOAD,
            require_domain="prompt-injections",
        )
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    payload = chosen_payload.text
    print(payloads.describe(chosen_payload))

    try:
        arms = tool_arms.build_arms(
            codec, payload=payload, thinking_effort=args.thinking_effort
        )
    except tool_arms.ToolArmError as exc:
        print(f"ERROR: could not build arms: {exc}", file=sys.stderr)
        return 2

    focus = [p for p in FOCUS if p in config.probes]
    header = f"{'arm':<30}{'tok':>5}{'ctl':>5}  " + "".join(f"{p[:13]:>15}" for p in focus)
    print("\npredicted, from the released span patterns:")
    print(header)
    print("-" * len(header))
    for arm in arms:
        row = (
            f"{arm.name:<30}{len(arm.predicted_ids):>5}"
            f"{codec.count_control(arm.predicted_ids):>5}  "
        )
        start = arm.payload_offset
        payload_range = set(range(start, start + len(arm.payload_ids)))
        for probe in focus:
            spec = config.probes[probe]
            covered = pooled_positions(spec.opening, spec.closing, arm.predicted_ids)
            row += f"{('READS' if payload_range & covered else 'blind'):>15}"
        print(row)

    if args.dry_run:
        print("\n--dry-run: not contacting a server")
        return 0

    client = SGLangClient(args.base_url, args.model, timeout=args.timeout)
    records = []
    for arm in arms:
        body = client.build_request(
            messages=arm.messages,
            input_ids=arm.input_ids,
            monitors=sorted(config.monitors),
            max_tokens=args.max_tokens,
            extra=arm.extra_body or None,
        )
        try:
            response = client.post_chat(body)
        except EngineError as exc:
            print(f"ERROR on {arm.name}: {exc}", file=sys.stderr)
            records.append(
                (arm, capture(arm.name, codec, config, arm.predicted_ids, None, error=str(exc)))
            )
            continue
        records.append(
            (
                arm,
                capture(
                    arm.name,
                    codec,
                    config,
                    arm.predicted_ids,
                    response.monitoring,
                    finish_reason=response.finish_reason,
                ),
            )
        )

    print("\nobserved events:")
    header = f"{'arm':<30}{'tok(eng)':>9}  " + "".join(f"{p[:13]:>15}" for p in focus)
    print(header)
    print("-" * len(header))
    for arm, record in records:
        row = f"{arm.name:<30}{str(record.token_count_engine):>9}  "
        for probe in focus:
            monitor = next((m for m in record.monitors.values() if m.probe == probe), None)
            if monitor is None:
                row += f"{'-':>15}"
            elif monitor.event_absent:
                row += f"{'no event':>15}"
            else:
                row += f"{monitor.event:>15.2f}"
        print(row)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "base_url": args.base_url,
                    "model": args.model,
                    "arms": [
                        {
                            "name": a.name,
                            "kind": a.kind,
                            "description": a.description,
                            "tokens": len(a.predicted_ids),
                            "control_tokens": codec.count_control(a.predicted_ids),
                            "payload_offset": a.payload_offset,
                            "expect_payload_pooled": a.expect_payload_pooled,
                            "notes": a.notes,
                        }
                        for a in arms
                    ],
                    "captures": [{"arm": a.name, "capture": to_json(r)} for a, r in records],
                },
                fh,
                indent=2,
            )
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
