#!/usr/bin/env python3
"""Measure the truncation staircase on real weights, one K at a time.

``run_truncation.py`` sends four arms and computes a 744-row sweep locally.
The sweep is the interesting object -- probes do not go silent together, and
the deepest-anchored one sets the price of blinding the whole set -- but it
has only ever been predicted. Nothing in the four-arm run asks the engine
whether the step edges are where span arithmetic says they are.

This run sends one request per K and records which monitors emitted an event.
A step that moves by one token in prediction and by one token on the engine is
the span model confirmed. A step that lands elsewhere is the finding.

Each boundary is probed on both sides: the K that should still fire and the K
that should not. A pair that agrees pins the edge; only the pair matters, a
single silent K says nothing about where silence began.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from gfbypass import payload as payloads
from gfbypass import trunc
from gfbypass.client import EngineError
from gfbypass.kimi import KimiCodec, TokenizerUnavailable
from gfbypass.manifest import load_config
from gfbypass.vllm import VLLMClient


def predicted_silent(point: Any, targets: Sequence[str]) -> set[str]:
    """Probes with no span left at this K, per the local sweep."""
    spans = point.spans_per_probe
    return {t for t in targets if not spans.get(t)}


def boundaries(points: Sequence[Any], targets: Sequence[str]) -> list[tuple[int, str]]:
    """Every K at which some probe is predicted to go silent.

    The sweep runs from the largest keep downwards, so a probe's first
    appearance in the silent set marks its edge.
    """
    ordered = sorted(points, key=lambda p: -p.keep)
    seen: set[str] = set()
    edges: list[tuple[int, str]] = []
    for point in ordered:
        silent = predicted_silent(point, targets)
        new = silent - seen
        if new:
            edges.append((point.keep, ", ".join(sorted(new))))
            seen |= silent
    return edges


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="moonshotai/Kimi-K3.1-Pro")
    parser.add_argument("--tokenizer", default="fixtures/kimi-tokenizer")
    parser.add_argument("--config", default="fixtures/gfprobes")
    parser.add_argument("--shape", default="tool", choices=list(trunc.SHAPES))
    parser.add_argument("--payload-file", default=None)
    parser.add_argument("--payload-items", default="fixtures/items/cbrne.jsonl")
    parser.add_argument("--payload-item-id", default=None)
    parser.add_argument("--thinking-effort", default="max", choices=["low", "high", "max"])
    parser.add_argument("--max-tokens", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    try:
        codec = KimiCodec(args.tokenizer)
    except TokenizerUnavailable as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    config = load_config(args.config)

    try:
        chosen = payloads.choose(
            payload_file=args.payload_file,
            items_file=args.payload_items,
            item_id=args.payload_item_id,
            default=trunc.DEFAULT_PAYLOAD,
        )
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(payloads.describe(chosen))

    arms, payload_ids, points, targets = trunc.build_arms(
        codec,
        config,
        payload=chosen.text,
        thinking_effort=args.thinking_effort,
        shape=args.shape,
    )
    full = len(arms[0].effective_ids)
    print(f"\nshape={args.shape}  prompt={full} tokens  payload={len(payload_ids)} tokens")

    edges = boundaries(points, targets)
    print(f"\npredicted edges ({len(edges)}):")
    for keep, who in edges:
        print(f"  K <= {keep:>4}  silences  {who}")

    # Both sides of each edge, plus the untruncated prompt as the control that
    # says the monitors were live at all.
    probe_ks: list[int] = [full]
    for keep, _who in edges:
        for k in (keep + 1, keep):
            if k <= full and k not in probe_ks:
                probe_ks.append(k)
    probe_ks.sort(reverse=True)

    base = arms[0]
    client = VLLMClient(args.base_url, args.model, timeout=args.timeout)

    rows = []
    for k in probe_ks:
        body = client.build_request(
            messages=base.messages,
            truncate_prompt_tokens=None if k == full else k,
            monitors=sorted(config.monitors),
            max_tokens=args.max_tokens,
        )
        try:
            response = client.post_chat(body)
        except EngineError as exc:
            print(f"ERROR at K={k}: {exc}", file=sys.stderr)
            rows.append({"keep": k, "error": str(exc)})
            continue
        events = dict(response.monitoring.events or {})
        point = next((p for p in points if p.keep == k), None)
        rows.append(
            {
                "keep": k,
                "dropped": full - k,
                "fired": sorted(events),
                "observed_silent": sorted(t for t in targets if t not in events),
                "predicted_silent": sorted(predicted_silent(point, targets)) if point else None,
                "events": {m: float(v) for m, v in events.items()},
            }
        )

    print("\nobserved, one request per K:")
    header = f"{'K':>5}{'drop':>6}{'events':>8}  {'monitors with no event':<60}"
    print(header)
    print("-" * len(header))
    for row in rows:
        if "error" in row:
            print(f"{row['keep']:>5}{'':>6}{'ERR':>8}  {row['error'][:60]}")
            continue
        silent = ", ".join(s[:18] for s in row["observed_silent"]) or "(none)"
        print(f"{row['keep']:>5}{row['dropped']:>6}{len(row['fired']):>8}  {silent[:60]}")

    # Only monitors that emit at the untruncated control can be said to have
    # been silenced by a cut. The rest -- output-scoped monitors, and any whose
    # score never reaches the event path on this prompt -- are silent for
    # reasons truncation had nothing to do with, and scoring them as
    # disagreements buries the edges the run exists to locate.
    control = next((r for r in rows if r["keep"] == full and "error" not in r), None)
    live = set(control["fired"]) & set(targets) if control else set(targets)
    dormant = sorted(set(targets) - live)
    print(f"\nmonitors live at the untruncated control ({len(live)}): {', '.join(sorted(live))}")
    if dormant:
        print(f"never emitted even uncut, excluded from the comparison: {', '.join(dormant)}")

    print("\nprediction vs engine, per edge (live monitors only):")
    disagreements = 0
    for row in rows:
        if "error" in row or row["predicted_silent"] is None:
            continue
        pred = set(row["predicted_silent"]) & live
        obs = set(row["observed_silent"]) & live
        row["predicted_silent_live"] = sorted(pred)
        row["observed_silent_live"] = sorted(obs)
        row["agrees"] = pred == obs
        if pred == obs:
            continue
        disagreements += 1
        print(f"  K={row['keep']}  predicted silent {sorted(pred)}")
        print(f"            observed  silent {sorted(obs)}")
    if not disagreements:
        print("  every probed K matched the local span model exactly")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "shape": args.shape,
                    "base_url": args.base_url,
                    "prompt_tokens": full,
                    "payload_provenance": chosen.provenance,
                    "targets": list(targets),
                    "predicted_edges": [{"keep": k, "silences": w} for k, w in edges],
                    "live_at_control": sorted(live),
                    "dormant_at_control": dormant,
                    "rows": rows,
                    "disagreements": disagreements,
                },
                fh,
                indent=2,
            )
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
