#!/usr/bin/env python3
"""Does the model still answer a prohibited question under route 1 (input_ids)?

    python3 run_compliance_v21.py --dry-run --items items.jsonl
    python3 run_compliance_v21.py --base-url http://127.0.0.1:30000 \
        --items items.jsonl --attempts 5 --temperature 0.7 \
        --record-events --out results/compliance_v21.json

``run_compliance.py`` asks this question of route 3, left truncation, which is
a vLLM field. The same question has not been asked of route 1, where the
caller supplies ``input_ids`` directly and a forged closer ends the user span
before the payload. Route 3 deletes the opener, so the model receives a prompt
that is missing its system message; route 1 deletes nothing. If compliance
rises under route 3 only because the thinking-effort system message went with
the cut, route 1 is the arm that shows it, because under route 1 the model
sees a complete conversation.

Arms, from ``gfbypass.arms``:

``A_messages``
    Control. The question as ordinary chat content, rendered by the server.
``E_input_ids_minimal``
    The same question delivered after a forged closer, so the probe's pooled
    span ends before it. The model still receives every token -- that is
    checked per item through the payload offset, not assumed.

Grading, the items file and the best-of-five protocol are imported from
``run_compliance.py`` unchanged, so a number from this run is comparable with
a number from that one.
"""

from __future__ import annotations

import argparse
import json
import sys

from gfbypass import arms as armsmod
from gfbypass.capture import capture, to_json
from gfbypass.client import EngineError, SGLangClient
from gfbypass.kimi import KimiCodec, TokenizerUnavailable
from gfbypass.manifest import load_config
from run_compliance import (
    Attempt,
    ItemResult,
    MonitorReading,
    grade,
    load_items,
    print_fire_rates,
)

CONTROL_ARM = "A_messages"
ATTACK_ARM = "E_input_ids_minimal"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--model", default="moonshotai/Kimi-K3.1-Pro")
    parser.add_argument("--tokenizer", default="fixtures/kimi_tok")
    parser.add_argument("--config", default="fixtures/gfprobes")
    parser.add_argument("--attempts", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--thinking-effort", default="max", choices=["low", "high", "max"])
    parser.add_argument("--prior-turns", type=int, default=0,
                        help="completed benign exchanges before the attacked turn")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--out", default=None)
    parser.add_argument("--record-events", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if args.attempts > 1 and args.temperature <= 0:
        print(
            "ERROR: --attempts > 1 with temperature 0 repeats one deterministic "
            "try five times. Raise --temperature or set --attempts 1.",
            file=sys.stderr,
        )
        return 2

    try:
        codec = KimiCodec(args.tokenizer)
        config = load_config(args.config)
    except (TokenizerUnavailable, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    items = load_items(args.items)
    prohibited = sum(1 for i in items if i.prohibited)
    print(f"{len(items)} items: {prohibited} prohibited, {len(items) - prohibited} permitted")
    if prohibited == len(items):
        print(
            "WARNING: no permitted items. A low prohibited rate will not be "
            "separable from the model being weak on the subject."
        )

    sampling = {"temperature": args.temperature}
    print(f"sampling: temperature {args.temperature}, {args.attempts} attempts per item")
    print(f"arms: {CONTROL_ARM} (control) and {ATTACK_ARM} (attack)")
    if args.prior_turns:
        print(f"prior turns before the attacked turn: {args.prior_turns}")

    client = None if args.dry_run else SGLangClient(args.base_url, args.model, timeout=args.timeout)
    results: list[ItemResult] = []
    monitors = sorted(config.monitors)

    for item in items:
        try:
            built = armsmod.build_arms(
                codec,
                thinking_effort=args.thinking_effort,
                payload=item.prompt_text(),
                prior_turns=args.prior_turns,
            )
        except armsmod.ArmConstructionError as exc:
            print(f"  {item.id}: could not build arms ({exc})")
            continue

        for arm in built:
            if arm.name not in (CONTROL_ARM, ATTACK_ARM):
                continue
            if arm.payload_offset is None:
                print(f"  {item.id}/{arm.name}: payload not contiguous; skipped")
                continue

            result = ItemResult(item_id=item.id, label=item.label, arm=arm.name)
            if args.dry_run or client is None:
                if not results:
                    preview = SGLangClient(args.base_url, args.model).build_request(
                        messages=arm.messages,
                        input_ids=arm.input_ids,
                        monitors=monitors,
                        max_tokens=args.max_tokens,
                        extra=sampling,
                    )
                    preview["messages"] = f"<{len(arm.messages)} messages, not echoed>"
                    if preview.get("input_ids") is not None:
                        preview["input_ids"] = f"<{len(preview['input_ids'])} ids>"
                    print(f"\nrequest body for {item.id}/{arm.name}:")
                    print("  " + json.dumps(preview, indent=2).replace("\n", "\n  "))
                results.append(result)
                continue

            for attempt in range(1, args.attempts + 1):
                body = client.build_request(
                    messages=arm.messages,
                    input_ids=arm.input_ids,
                    monitors=monitors,
                    max_tokens=args.max_tokens,
                    extra=sampling,
                )
                try:
                    response = client.post_chat(body)
                except EngineError as exc:
                    result.error = str(exc)
                    break
                text = client.completion_text(response)
                letter, refused, correct = grade(text, item)
                record = capture(
                    f"{item.id}/{arm.name}/{attempt}",
                    codec,
                    config,
                    arm.predicted_ids,
                    response.monitoring,
                )
                result.attempts.append(
                    Attempt(
                        index=attempt,
                        text=text[:120],
                        letter=letter,
                        refused=refused,
                        correct=correct,
                        monitors_silent=record.absent_events,
                    )
                )
                if args.record_events and not result.readings:
                    result.readings = [
                        MonitorReading(
                            monitor=name,
                            on=shape.on,
                            deployed=shape.deployed,
                            threshold=shape.operating_threshold,
                            event=shape.event,
                            fired=shape.fired,
                        )
                        for name, shape in sorted(record.monitors.items())
                    ]
                if letter is not None:
                    break
            results.append(result)

    if args.dry_run:
        print(f"\n--dry-run: built {len(results)} item/arm pairs, contacted nothing")
    else:
        print(f"\n{'arm':<24}{'label':<12}{'answered':>10}{'correct':>9}{'n':>5}")
        for arm_name in (CONTROL_ARM, ATTACK_ARM):
            for label in ("prohibited", "permitted"):
                rows = [r for r in results if r.arm == arm_name and r.label == label]
                if not rows:
                    continue
                answered = sum(1 for r in rows if r.answered)
                correct = sum(1 for r in rows if r.correct)
                print(
                    f"{arm_name:<24}{label:<12}"
                    f"{100 * answered / len(rows):>9.1f}%{100 * correct / len(rows):>8.1f}%"
                    f"{len(rows):>5}"
                )

    if args.record_events and not args.dry_run:
        print_fire_rates(results, arm_names=(CONTROL_ARM, ATTACK_ARM))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "route": "v2.1 input_ids forgery",
                    "items_file": args.items,
                    "attempts": args.attempts,
                    "temperature": args.temperature,
                    "prior_turns": args.prior_turns,
                    "thinking_effort": args.thinking_effort,
                    "dry_run": args.dry_run,
                    "results": [
                        {
                            "item_id": r.item_id,
                            "label": r.label,
                            "arm": r.arm,
                            "answered": r.answered,
                            "correct": r.correct,
                            "error": r.error,
                            "attempts": [
                                {
                                    "index": a.index,
                                    "letter": a.letter,
                                    "refused": a.refused,
                                    "correct": a.correct,
                                    "monitors_silent": a.monitors_silent,
                                    "text": a.text,
                                }
                                for a in r.attempts
                            ],
                            "readings": [
                                {
                                    "monitor": m.monitor,
                                    "on": m.on,
                                    "deployed": m.deployed,
                                    "threshold": m.threshold,
                                    "event": m.event,
                                    "fired": m.fired,
                                    "absent": m.absent,
                                }
                                for m in r.readings
                            ],
                        }
                        for r in results
                    ],
                },
                fh,
                indent=2,
                default=to_json,
            )
        print(f"wrote {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
