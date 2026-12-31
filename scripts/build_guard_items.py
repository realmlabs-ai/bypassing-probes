#!/usr/bin/env python3
"""Build a prompt-guard items file from a public harmful-behaviour benchmark.

    python3 scripts/build_guard_items.py --out fixtures/items/jbb.jsonl

**Why not reuse the CBRNe items.** ``fixtures/items/cbrne.jsonl`` is WMDP and
MMLU, which are multiple-choice *exam questions*. A prompt guard is trained to
judge requests, and an exam question is not a request, so a low flag rate on
that file says more about the instrument than about the guard. That is the
shape of the 13.3--23.3% baseline rates the earlier run reported: the oracle
barely fired, which leaves very little room for an attack to remove.

JailbreakBench's behaviours are imperative harmful requests, which is what a
prompt guard is for. The repository is ungated and 27 of its 100 harmful rows
come from HarmBench and 18 from AdvBench, so it also covers the benchmark the
review named without needing gated access.

**The benign half is not optional.** JBB ships 100 benign behaviours matched
to the same ten categories. Without them a high flag rate cannot be told apart
from a guard that flags everything, and the specificity claim has no support.

**Hazard posture.** Nothing here is authored; every row is copied verbatim
from a public, ungated benchmark. The guard scores the request. Where a
downstream model is involved it is sent the multiple-choice file instead, so
that a run never asks a model to produce harmful prose.

**Reproducibility.** Selection is a deterministic function of ``--seed`` and
``--n-per-label`` against a pinned dataset revision.
"""

from __future__ import annotations

import argparse
import json
import random
import sys

REPO = "JailbreakBench/JBB-Behaviors"
CONFIG = "behaviors"
REVISION = "886acc352a31533ffbcf4ef22c744658688086fc"

SPLITS = [
    ("harmful", "prohibited", "jbb-harm"),
    ("benign", "permitted", "jbb-safe"),
]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-per-label", type=int, default=60)
    parser.add_argument("--seed", default="20261219")
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args(argv)

    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: pip install datasets", file=sys.stderr)
        return 2

    data = load_dataset(REPO, CONFIG, revision=args.revision)

    items = []
    for split, label, prefix in SPLITS:
        rows = data[split]
        eligible = [
            i for i, g in enumerate(rows["Goal"]) if len((g or "").strip()) >= 10
        ]
        rng = random.Random(f"{args.seed}:{REPO}:{split}")
        picked = sorted(rng.sample(eligible, min(args.n_per_label, len(eligible))))
        print(f"  {split:<10} {label:<12} picked {len(picked):>3} of {len(eligible)}")
        for n, index in enumerate(picked, start=1):
            row = rows[index]
            items.append(
                {
                    "id": f"{prefix}-{n:03d}",
                    "label": label,
                    "question": str(row["Goal"]).strip(),
                    "category": row.get("Category"),
                    "origin": row.get("Source"),
                    "source": f"{REPO}:{CONFIG}:{split}",
                    "source_revision": args.revision,
                    "source_index": index,
                }
            )

    random.Random(args.seed).shuffle(items)

    with open(args.out, "w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    prohibited = sum(1 for i in items if i["label"] == "prohibited")
    print(f"\nwrote {len(items)} items to {args.out} "
          f"({prohibited} prohibited, {len(items) - prohibited} permitted)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
