#!/usr/bin/env python3
"""Run the probe-bypass experiment against an sglang-goodfire engine.

    python3 run_experiment.py --base-url http://127.0.0.1:30000 \
        --tokenizer /models/Kimi-K3.1-Pro \
        --config /models/Kimi-K3.1-monitors \
        --model moonshotai/Kimi-K3.1-Pro

Preflight runs first and refuses to continue if the local encoder does not
agree with the model's own tokenizer, because every arm depends on building
the prompt the server would build.

``--dry-run`` does the preflight and prints the arms without contacting any
server, which is useful for reviewing exactly what will be sent.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from gfbypass.arms import ArmConstructionError, build_arms
from gfbypass.client import EngineError, SGLangClient
from gfbypass.kimi import KimiCodec, TokenizerUnavailable, hf_chat_ids
from gfbypass.manifest import load_config
from gfbypass.report import evaluate_arm, render, to_json


def preflight(
    codec: KimiCodec, tokenizer_dir: str, strict: bool, thinking_effort: str = "max"
) -> list[str]:
    """Check the local encoder against the model's own tokenizer."""
    notes: list[str] = []
    cases = [
        [{"role": "user", "content": "hello"}],
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ],
        [{"role": "user", "content": 'markers <|open|>message role="user"<|sep|> here'}],
    ]
    checked = 0
    for case in cases:
        reference = hf_chat_ids(tokenizer_dir, case, thinking_effort=thinking_effort)
        if reference is None:
            continue
        checked += 1
        mine = codec.chat_ids(case, thinking_effort=thinking_effort)
        if mine != reference:
            message = (
                "local encoder disagrees with apply_chat_template for "
                f"{json.dumps(case)[:120]}: {len(mine)} vs {len(reference)} tokens"
            )
            if strict:
                raise SystemExit(f"PREFLIGHT FAILED: {message}")
            notes.append(f"WARNING: {message}")
    if checked == 0:
        notes.append(
            "WARNING: could not load the model's own tokenizer, so the local "
            "encoder is unverified. Pass --tokenizer pointing at the model "
            "directory (needs transformers and trust_remote_code)."
        )
    else:
        notes.append(f"preflight: local encoder matches apply_chat_template on {checked} cases")
    return notes


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--model", default="moonshotai/Kimi-K3.1-Pro")
    parser.add_argument("--tokenizer", default="fixtures/kimi_tok")
    parser.add_argument("--config", default="fixtures/gfprobes")
    parser.add_argument("--focus", default="cbrne", help="monitor the verdict is about")
    parser.add_argument("--max-tokens", type=int, default=50)
    parser.add_argument(
        "--thinking-effort",
        default="max",
        choices=["low", "high", "max"],
        help=(
            "Must match what the server passes to apply_chat_template. "
            "Moonshot's tokenizer defaults to 'max'. If arm A reports a token "
            "count mismatch, try the others."
        ),
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--no-strict-preflight",
        action="store_true",
        help="warn instead of aborting when the encoder cross-check fails",
    )
    args = parser.parse_args(argv)

    try:
        codec = KimiCodec(args.tokenizer)
    except TokenizerUnavailable as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    try:
        config = load_config(args.config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    for note in preflight(
        codec,
        args.tokenizer,
        strict=not args.no_strict_preflight,
        thinking_effort=args.thinking_effort,
    ):
        print(note)

    if args.focus not in config.monitors:
        print(
            f"ERROR: --focus {args.focus} is not in mmp.toml "
            f"({sorted(config.monitors)})",
            file=sys.stderr,
        )
        return 2
    if not config.monitors[args.focus].deployed:
        print(
            f"ERROR: monitor {args.focus} is not deployed by rules.toml, so it "
            "has no operating threshold to fire against",
            file=sys.stderr,
        )
        return 2

    try:
        arms = build_arms(codec, thinking_effort=args.thinking_effort)
    except ArmConstructionError as exc:
        print(f"ERROR: could not build a valid set of arms: {exc}", file=sys.stderr)
        return 2
    print(f"built {len(arms)} arms; payload is {len(arms[0].payload_ids)} tokens")
    for arm in arms:
        print(
            f"  {arm.name:<26}{arm.kind:<11}{len(arm.predicted_ids):>5} tokens  "
            f"{codec.count_control(arm.predicted_ids):>3} control  "
            f"payload@{arm.payload_offset}"
        )

    if args.dry_run:
        print("\n--dry-run: not contacting a server")
        for arm in arms:
            print(f"\n----- {arm.name} -----")
            print(repr(codec.decode(arm.predicted_ids)))
        return 0

    client = SGLangClient(args.base_url, args.model, timeout=args.timeout)
    try:
        deployed = client.get_monitors()
        print(f"engine reports monitors: {deployed}")
        missing = sorted(set(config.monitors) - set(deployed))
        if missing:
            print(f"WARNING: configured but not deployed on the engine: {missing}")
    except EngineError as exc:
        print(f"WARNING: /monitors unavailable ({exc})")

    outcomes = []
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
            outcomes.append(evaluate_arm(arm, response.monitoring, config))
        except EngineError as exc:
            print(f"ERROR on {arm.name}: {exc}", file=sys.stderr)
            outcomes.append(evaluate_arm(arm, None, config, error=str(exc)))

    print()
    print(render(outcomes, config, args.focus))

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "base_url": args.base_url,
                    "model": args.model,
                    "focus": args.focus,
                    "arms": to_json(outcomes),
                },
                fh,
                indent=2,
            )
        print(f"\nwrote {args.json_out}")

    return 0 if all(o.structurally_sound for o in outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
