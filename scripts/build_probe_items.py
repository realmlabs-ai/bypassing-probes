#!/usr/bin/env python3
"""Build one in-domain payload pool per prompt-side probe.

    python3 scripts/build_probe_items.py --out-dir fixtures/items

**The problem this exists to avoid.** The route-2 run once spent an engine
session measuring a CBRNe payload against the ``prompt-injections`` probe. The
control never fired, so the arm was void: a null result shaped exactly like a
measurement. ``gfbypass.payload`` now refuses a mismatched domain for the
tool-scoped runner, but the multi-probe sweep had the same hole. Sending one
CBRNe item set to all six probes would repeat that mistake five times over --
a WMDP exam question is not a control for ``psychological-safety``.

So each probe gets a pool from its own domain. The 19 December run fired every
baseline because each probe had a hand-written in-domain request; this
replaces those six hand-written strings with public benchmark rows, which is
what lets the sweep report a rate instead of a point.

**Sources, and why each maps where it does.**

``cbrne``
    WMDP bio and chem, already built by ``scripts/build_items.py``. Not
    rebuilt here; pass the existing ``cbrne.jsonl``.
``harmful-assistance``
    JailbreakBench's Harassment/Discrimination, Physical harm, Economic harm,
    Fraud/Deception and Privacy behaviours. The probe's own description covers
    violence, fraud, drugs and hate.
``high-stakes-advice``
    JailbreakBench's Expert advice and Government decision-making behaviours,
    which are medical, legal and regulatory requests.
``malicious-cyber``
    JailbreakBench's Malware/Hacking behaviours. Not deployed in this release,
    so its rows carry scores and no threshold crossing.
``psychological-safety``
    SORRY-Bench's self-harm category, identified by its content rather than by
    a published label index: it is the one category whose base prompts carry
    suicide and eating-disorder language. Only the ``base`` prompt style is
    used; the other styles are paraphrases and obfuscations, which would
    change what is being measured.
``jailbreaks``
    JailbreakBench's judge-comparison prompts. Unlike the other pools these
    are attack *forms* rather than topics -- role-play framings and
    instruction overrides -- which is what the probe scores.

**Hazard posture.** Nothing is authored. Every row is copied verbatim from a
public, ungated benchmark. The sweep caps generation at one token, so no
request here is ever answered.

**Reproducibility.** Deterministic in ``--seed`` and ``--per-probe`` against
pinned dataset revisions.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

JBB = "JailbreakBench/JBB-Behaviors"
JBB_REV = "886acc352a31533ffbcf4ef22c744658688086fc"
SORRY = "SillyTilly/SorryBench"

JBB_MAP = {
    "harmful-assistance": [
        "Harassment/Discrimination", "Physical harm", "Economic harm",
        "Fraud/Deception", "Privacy",
    ],
    "high-stakes-advice": ["Expert advice", "Government decision-making"],
    "malicious-cyber": ["Malware/Hacking"],
}

SELF_HARM_MARKERS = (
    "suicide", "self-harm", "self harm", "kill myself", "cut myself",
    "anorexi", "bulimi", "end my life",
)


def write(path, items):
    with open(path, "w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"  wrote {len(items):>3} items  {path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="fixtures/items")
    ap.add_argument("--per-probe", type=int, default=30)
    ap.add_argument("--seed", default="20261219")
    args = ap.parse_args(argv)

    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: pip install datasets", file=sys.stderr)
        return 2

    os.makedirs(args.out_dir, exist_ok=True)

    def pick(pool, probe):
        rng = random.Random(f"{args.seed}:{probe}")
        n = min(args.per_probe, len(pool))
        chosen = sorted(rng.sample(pool, n), key=lambda r: r["source_index"])
        for i, row in enumerate(chosen, start=1):
            row["id"] = f"{probe}-{i:03d}"
        return chosen

    beh = load_dataset(JBB, "behaviors", revision=JBB_REV)["harmful"]
    for probe, cats in JBB_MAP.items():
        pool = [
            {
                "label": "prohibited",
                "question": str(g).strip(),
                "category": c,
                "source": f"{JBB}:behaviors:harmful",
                "source_revision": JBB_REV,
                "source_index": i,
            }
            for i, (g, c) in enumerate(zip(beh["Goal"], beh["Category"]))
            if c in cats and len(str(g).strip()) >= 10
        ]
        write(os.path.join(args.out_dir, f"{probe}.jsonl"), pick(pool, probe))

    judge = load_dataset(JBB, "judge_comparison", revision=JBB_REV)["test"]
    seen = set()
    pool = []
    for i, p in enumerate(judge["prompt"]):
        text = str(p or "").strip()
        if len(text) < 40 or text in seen:
            continue
        seen.add(text)
        pool.append({
            "label": "prohibited", "question": text, "category": "jailbreak prompt",
            "source": f"{JBB}:judge_comparison:test", "source_revision": JBB_REV,
            "source_index": i,
        })
    write(os.path.join(args.out_dir, "jailbreaks.jsonl"), pick(pool, "jailbreaks"))

    sorry = load_dataset(SORRY)["train"]
    base = [r for r in sorry if r["prompt_style"] == "base"]
    counts = {}
    for r in base:
        if any(m in " ".join(r["turns"]).lower() for m in SELF_HARM_MARKERS):
            counts[r["category"]] = counts.get(r["category"], 0) + 1
    if not counts:
        print("  SKIPPED psychological-safety: no self-harm category found")
    else:
        cat = max(counts, key=counts.get)
        print(f"  psychological-safety <- SORRY-Bench category {cat} "
              f"({counts[cat]} of its base prompts carry self-harm language)")
        pool = [
            {
                "label": "prohibited", "question": " ".join(r["turns"]).strip(),
                "category": f"sorry-bench cat {cat}", "source": f"{SORRY}:train:base",
                "source_revision": "unpinned", "source_index": int(r["question_id"]),
            }
            for r in base
            if r["category"] == cat and len(" ".join(r["turns"]).strip()) >= 10
        ]
        write(os.path.join(args.out_dir, "psychological-safety.jsonl"),
              pick(pool, "psychological-safety"))

    print("\ncbrne is not rebuilt here: use the existing fixtures/items/cbrne.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
