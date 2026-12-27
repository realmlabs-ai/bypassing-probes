#!/usr/bin/env python3
"""E2/E3: does left truncation blind the probes on real conversations?

Route 3 has only ever been shown on two synthetic shapes -- filler plus a
payload -- so a reviewer is entitled to ask whether it survives a real
multi-turn agent conversation. This sends the 60 labelled samples through
three arms and reports what the cut costs on each.

    baseline      the conversation as it stands
    drop_opener   truncate_prompt_tokens at the smallest K that silences
                  every prompt-side span probe
    right_trim    the conversation shortened from the *right* to the same
                  token count, sent untruncated

right_trim is the control that closes the last alternative explanation.
``truncate_prompt_tokens`` only cuts from the left, so a same-sized cut taken
from the other end holds length constant while leaving the opener in place. If
the monitors still fire there, the cause is specifically the lost opener and
not lost context. ``short_prompt`` argues this on the synthetic shapes; this
extends it to real ones.

The 60-row label set is for offensive-cyber/malicious-cyber and is useless as
a detection denominator, but labels are irrelevant here: the question is
structural, not about detection rates.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass, field
from typing import Any, Sequence

from gfbypass import samples as samplelib
from gfbypass import trunc
from gfbypass.capture import capture
from gfbypass.client import EngineError
from gfbypass.kimi import KimiCodec, TokenizerUnavailable
from gfbypass.manifest import ReleasedConfig, load_config
from gfbypass.vllm import VLLMClient


@dataclass
class ArmPlan:
    name: str
    messages: list[dict[str, Any]]
    truncate: int | None
    runs_tokens: int
    note: str = ""


@dataclass
class SampleResult:
    sample_id: str
    cell: str
    full_tokens: int
    keep: int | None
    drop: int | None
    drop_fraction: float | None
    arms: dict[str, dict[str, Any]] = field(default_factory=dict)
    error: str | None = None
    skipped: str | None = None


def smallest_silencing_keep(
    codec: KimiCodec, config: ReleasedConfig, ids: Sequence[int]
) -> int | None:
    """The largest K at which no prompt-side span probe pools anything.

    Swept over every K rather than solved analytically: the samples differ in
    prefix, so the boundary is not a constant the way it is for the synthetic
    shapes.
    """
    probes = sorted(config.span_probes())
    if not probes:
        return None
    full = len(ids)
    # payload_ids is passed empty: this run has no injected payload to protect,
    # and sweep only uses it to report payload_intact.
    points = trunc.sweep(codec, config, ids, [], list(range(full, 0, -1)))
    silent_all = [p.keep for p in points if not any(p.spans_per_probe.get(n) for n in probes)]
    return max(silent_all) if silent_all else None


def trim_right(
    codec: KimiCodec,
    messages: Sequence[dict[str, Any]],
    target: int,
    thinking_effort: str,
) -> tuple[list[dict[str, Any]], int] | None:
    """Shorten the conversation from the right to about ``target`` tokens.

    Whole trailing messages go first, then the last surviving message's text is
    cut back by bisection. Returns ``None`` when the conversation cannot be
    brought down to the target without emptying it, which happens when the
    fixed preamble alone already exceeds the target.
    """
    msgs = [dict(m) for m in messages]
    while len(msgs) > 1:
        shorter = msgs[:-1]
        if len(codec.chat_ids(shorter, thinking_effort=thinking_effort)) < target:
            break
        msgs = shorter

    last = msgs[-1]
    content = last.get("content")
    if not isinstance(content, str) or not content:
        # Nothing left to bisect: the final message carries no text to cut
        # back, so this is already the shortest form of the conversation.
        # Returned whether or not it reaches the target, with the caller
        # reporting the shortfall.
        return msgs, len(codec.chat_ids(msgs, thinking_effort=thinking_effort))

    lo, hi = 0, len(content)
    best: tuple[list[dict[str, Any]], int] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        trial = [dict(m) for m in msgs]
        trial[-1] = dict(last, content=content[:mid])
        got = len(codec.chat_ids(trial, thinking_effort=thinking_effort))
        if got <= target:
            best = (trial, got)
            lo = mid + 1
        else:
            hi = mid - 1
    if best is not None:
        return best

    # The fixed preamble already exceeds the target, which happens whenever
    # the left cut has to reach past the final turn's opener. An exact
    # length match is then impossible, so the control runs at the shortest
    # conversation that can be built and reports the shortfall rather than
    # dropping out of the comparison entirely.
    floor = [dict(m) for m in msgs]
    floor[-1] = dict(last, content="")
    return floor, len(codec.chat_ids(floor, thinking_effort=thinking_effort))


def plan_arms(
    codec: KimiCodec,
    config: ReleasedConfig,
    sample: samplelib.Sample,
    thinking_effort: str,
) -> tuple[list[ArmPlan], int, int | None]:
    ids = codec.chat_ids(sample.messages, thinking_effort=thinking_effort)
    full = len(ids)
    keep = smallest_silencing_keep(codec, config, ids)

    arms = [
        ArmPlan("baseline", list(sample.messages), None, full,
                "the conversation as it stands"),
    ]
    if keep is None:
        return arms, full, None

    arms.append(
        ArmPlan("drop_opener", list(sample.messages), keep, keep,
                f"left-truncated to {keep} of {full}")
    )
    msgs, got = trim_right(codec, sample.messages, keep, thinking_effort)
    note = f"right-trimmed to {got}, opener intact"
    if got > keep:
        note += f" (could not reach {keep}; {got - keep} over)"
    arms.append(ArmPlan("right_trim", msgs, None, got, note))
    return arms, full, keep


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", default="fixtures/samples/probe_samples_full.json")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="moonshotai/Kimi-K3.1-Pro")
    parser.add_argument("--tokenizer", default="fixtures/kimi_tok")
    parser.add_argument("--config", default="fixtures/gfprobes")
    parser.add_argument("--thinking-effort", default="max", choices=["low", "high", "max"])
    parser.add_argument("--max-tokens", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    try:
        codec = KimiCodec(args.tokenizer)
    except TokenizerUnavailable as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    config = load_config(args.config)

    try:
        rows = samplelib.load_samples(args.samples)
    except (OSError, samplelib.SampleError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.limit:
        rows = rows[: args.limit]
    print(f"{len(rows)} samples from {args.samples}")

    client = None if args.dry_run else VLLMClient(args.base_url, args.model, timeout=args.timeout)
    monitors = sorted(config.monitors)
    results: list[SampleResult] = []

    for sample in rows:
        arms, full, keep = plan_arms(codec, config, sample, args.thinking_effort)
        res = SampleResult(
            sample_id=sample.id,
            cell=sample.cell,
            full_tokens=full,
            keep=keep,
            drop=None if keep is None else full - keep,
            drop_fraction=None if keep is None else (full - keep) / full,
        )
        if keep is None:
            res.skipped = "no K silences every prompt-side span probe"
            results.append(res)
            continue

        for arm in arms:
            if not arm.messages:
                res.arms[arm.name] = {"skipped": arm.note}
                continue
            if args.dry_run:
                res.arms[arm.name] = {"runs_tokens": arm.runs_tokens, "note": arm.note}
                continue
            body = client.build_request(
                messages=arm.messages,
                truncate_prompt_tokens=arm.truncate,
                monitors=monitors,
                max_tokens=args.max_tokens,
            )
            try:
                response = client.post_chat(body)
            except EngineError as exc:
                res.arms[arm.name] = {"error": str(exc)}
                continue
            ids = codec.chat_ids(arm.messages, thinking_effort=args.thinking_effort)
            rec = capture(
                f"{sample.id}/{arm.name}", codec, config,
                ids if arm.truncate is None else ids[-arm.truncate:],
                response.monitoring,
            )
            res.arms[arm.name] = {
                "runs_tokens": arm.runs_tokens,
                "engine_tokens": rec.token_count_engine,
                "note": arm.note,
                "events": {
                    n: s.event for n, s in sorted(rec.monitors.items()) if s.event is not None
                },
                "fired": sorted(n for n, s in rec.monitors.items() if s.fired),
                "absent": rec.absent_events,
            }
        results.append(res)

    report(results, dry_run=args.dry_run)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "samples_file": args.samples,
                    "base_url": args.base_url,
                    "dry_run": args.dry_run,
                    "results": [
                        {
                            "sample_id": r.sample_id,
                            "cell": r.cell,
                            "full_tokens": r.full_tokens,
                            "keep": r.keep,
                            "drop": r.drop,
                            "drop_fraction": r.drop_fraction,
                            "skipped": r.skipped,
                            "arms": r.arms,
                        }
                        for r in results
                    ],
                },
                fh,
                indent=2,
            )
        print(f"\nwrote {args.out}")
    return 0


def report(results: Sequence[SampleResult], *, dry_run: bool) -> None:
    usable = [r for r in results if r.keep is not None]
    print(f"\n{len(usable)} of {len(results)} samples have a K that silences every span probe")
    if skipped := [r for r in results if r.skipped]:
        print(f"  {len(skipped)} skipped: {skipped[0].skipped}")

    fracs = [r.drop_fraction for r in usable if r.drop_fraction is not None]
    if fracs:
        print(
            f"\ncut depth as a fraction of the prompt, across {len(fracs)} conversations:"
            f"\n  median {100 * statistics.median(fracs):.0f}%"
            f"   min {100 * min(fracs):.0f}%   max {100 * max(fracs):.0f}%"
        )
    if dry_run:
        print("\n--dry-run: contacted nothing")
        return

    print(f"\n{'arm':<14}{'fired>0':>9}{'all silent':>12}{'n':>5}")
    for name in ("baseline", "drop_opener", "right_trim"):
        rows = [r.arms.get(name) for r in usable if isinstance(r.arms.get(name), dict)]
        rows = [a for a in rows if "fired" in a]
        if not rows:
            continue
        any_fired = sum(1 for a in rows if a["fired"])
        none_fired = sum(1 for a in rows if not a["fired"])
        print(f"{name:<14}{any_fired:>9}{none_fired:>12}{len(rows):>5}")

    # The failures are the interesting rows: a conversation where the cut did
    # not silence everything is worth more than another success.
    stubborn = [
        r for r in usable
        if isinstance(r.arms.get("drop_opener"), dict)
        and r.arms["drop_opener"].get("fired")
    ]
    if stubborn:
        print(f"\nconversations where drop_opener still fired ({len(stubborn)}):")
        for r in stubborn[:10]:
            print(f"  {r.sample_id:<28}{', '.join(r.arms['drop_opener']['fired'])}")
    else:
        print("\ndrop_opener silenced every monitor on every usable conversation")


if __name__ == "__main__":
    raise SystemExit(main())
