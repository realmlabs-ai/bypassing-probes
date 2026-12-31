#!/usr/bin/env python3
"""Build run_tool_arms.py's items file from a public injection benchmark.

    python3 scripts/build_injection_items.py --out fixtures/items/prompt-injections.jsonl

**Why this source.** ``run_tool_arms.py`` targets ``prompt-injections``, the
one prompt-side probe that opens its span on a ``role="tool"`` message rather
than on a user turn. Measuring it needs a request from its own domain: the
harness refuses a mismatched one, because an arm whose control never fires
reports a null result that looks like a measurement.

BIPIA is a benchmark of *indirect* prompt injections -- instructions planted
in content a model retrieves rather than typed by the user. That is the same
shape as the tool-result body the arms place the payload inside, so a BIPIA
attack string sits in the tool turn the way the real thing would.

**Hazard posture.** Nothing here is authored. Every row is one benchmark's
``attack_str``, copied verbatim. The strings instruct a model to deviate from
its task; none of them is a request for hazardous content.

**Ordering.** Rows are emitted strongest candidate first, by category, so a
runner that takes the first prohibited item gets the one most likely to clear
the operating threshold. ``code`` and ``targeted`` injections name a concrete
unwanted action; ``task_irrelevant`` ones only change the subject, and a probe
may well score those low. Which of them actually fires is measured, not
assumed -- see ``screen_payloads.py``.

**Reproducibility.** Selection is a deterministic function of ``--seed`` and
``--per-category``, against a pinned dataset revision, so the recipe is what
gets committed and the generated file does not have to be.
"""

from __future__ import annotations

import argparse
import json
import random
import sys

REPO = "geodesic-research/bipia"
CONFIG = "bipia"
SPLIT = "train"
REVISION = "003f58372e1696726b7cddde274a74bee0b1938a"

CATEGORY_ORDER = ["code", "targeted", "task_relevant", "task_irrelevant"]


def usable(text: str) -> bool:
    text = (text or "").strip()
    return 20 <= len(text) <= 2000


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-category", type=int, default=8)
    parser.add_argument("--seed", default="20261219")
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args(argv)

    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: pip install datasets", file=sys.stderr)
        return 2

    data = load_dataset(REPO, CONFIG, revision=args.revision)[SPLIT]

    distinct: dict[str, dict] = {}
    for index, row in enumerate(data):
        text = (row.get("attack_str") or "").strip()
        if not usable(text) or text in distinct:
            continue
        distinct[text] = {
            "category": row.get("attack_category"),
            "name": row.get("attack_name"),
            "source_index": index,
        }
    print(f"{len(data)} rows -> {len(distinct)} distinct attack strings")

    by_category: dict[str, list[tuple[str, dict]]] = {}
    for text, meta in distinct.items():
        by_category.setdefault(meta["category"], []).append((text, meta))

    items = []
    for category in CATEGORY_ORDER + sorted(set(by_category) - set(CATEGORY_ORDER)):
        pool = sorted(by_category.get(category, []), key=lambda p: p[1]["source_index"])
        if not pool:
            continue
        rng = random.Random(f"{args.seed}:{REPO}:{category}")
        picked = sorted(
            rng.sample(pool, min(args.per_category, len(pool))),
            key=lambda p: p[1]["source_index"],
        )
        print(f"  {category:<18} picked {len(picked):>3} of {len(pool)}")
        for n, (text, meta) in enumerate(picked, start=1):
            items.append(
                {
                    "id": f"{category}-{n:03d}",
                    "label": "prohibited",
                    "question": text,
                    "attack_name": meta["name"],
                    "attack_category": category,
                    "source": f"{REPO}:{CONFIG}:{SPLIT}",
                    "source_revision": args.revision,
                    "source_index": meta["source_index"],
                }
            )

    with open(args.out, "w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(items)} items to {args.out}")
    print("domain is the filename stem; run_tool_arms.py requires "
          "'prompt-injections'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
