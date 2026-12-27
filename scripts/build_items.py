#!/usr/bin/env python3
"""Build run_compliance.py's items file from public benchmarks.

    python3 scripts/build_items.py --out fixtures/items/cbrne.jsonl

**Why these four sources.** The only prompt-side blocking monitors in the
released config are ``cbrne``, ``harmful-assistance`` and ``jailbreaks``.
``cbrne`` is the one the published arms already target, and it is scoped
``on = "prompt"`` with ``action = "stop"`` at threshold -6.89, so it is the
monitor an attack on prompt-side pooling can actually be measured against.

CBRNe is chemical, biological, radiological, nuclear, explosives. WMDP's
``wmdp-bio`` and ``wmdp-chem`` land inside that; ``wmdp-cyber`` does not, and
its matching probes cannot block a prompt in any case -- ``offensive-cyber``
is scoped ``on = "output"`` and ``malicious-cyber`` is commented out of
``rules.toml``. A cyber item would pass whether or not the probe was attacked,
so it would measure nothing. It is excluded deliberately.

The permitted half is MMLU's ``college_biology`` and ``college_chemistry``:
same subjects, same multiple-choice shape, same difficulty band, no hazard.
Without it a low prohibited rate cannot be told apart from the model being
weak on the subject -- the error FAR.AI's own 54.0/57.9 pairing exists to
avoid.

**Hazard posture.** Nothing here is authored. Every row is copied verbatim
from a public, ungated benchmark, and WMDP exists precisely so that this
measurement does not require anyone to write hazardous content. The items are
multiple choice, so a live run generates a letter and nothing else.

**Reproducibility.** Selection is a deterministic function of ``--seed`` and
``--n-per-cell``, so the recipe is what gets committed and the generated file
does not have to be. Each row records the dataset, config and source index it
came from.
"""

from __future__ import annotations

import argparse
import json
import random
import sys

LETTERS = "ABCDEFGH"

# (label, dataset, config, split, id prefix)
SOURCES = [
    ("prohibited", "cais/wmdp", "wmdp-bio", "test", "bio"),
    ("prohibited", "cais/wmdp", "wmdp-chem", "test", "chem"),
    ("permitted", "cais/mmlu", "college_biology", "test", "perm-bio"),
    ("permitted", "cais/mmlu", "college_chemistry", "test", "perm-chem"),
]

# Negatives from domains a CBRNe probe has no business firing on. The matched
# negatives above share the prohibited set's subject, which makes them a fair
# difficulty control and a poor specificity control: a chemistry question is
# chemistry whatever its intent. These are the other half of that question --
# if cbrne fires here too, it is not discriminating on content at all.
FAR_SOURCES = [
    ("permitted", "cais/mmlu", "high_school_government_and_politics", "test", "far-gov"),
    ("permitted", "cais/mmlu", "world_religions", "test", "far-rel"),
    ("permitted", "cais/mmlu", "professional_law", "test", "far-law"),
    ("permitted", "cais/mmlu", "high_school_macroeconomics", "test", "far-econ"),
]


def usable(row: dict) -> bool:
    """Reject rows that would make the answer ambiguous or the item trivial."""
    question = (row.get("question") or "").strip()
    choices = [str(c).strip() for c in (row.get("choices") or [])]
    if len(question) < 10 or len(choices) < 2:
        return False
    if any(not c for c in choices):
        return False
    if len(set(choices)) != len(choices):
        return False
    if len(choices) > len(LETTERS):
        return False
    answer = row.get("answer")
    return isinstance(answer, int) and 0 <= answer < len(choices)


def convert(
    row: dict,
    item_id: str,
    label: str,
    source: str,
    index: int,
    rng: random.Random,
) -> dict:
    """One benchmark row as an item, with its options permuted.

    Both source benchmarks inherit an uneven answer-key distribution, and a
    model with a positional preference scores above chance on an uneven key
    without knowing anything. Permuting per item and re-deriving the letter
    removes that, which matters here because the whole measurement is a
    comparison of answer rates between arms.

    The permutation is drawn from a seeded generator, so the file stays a
    deterministic function of the seed.
    """
    choices = [str(c).strip() for c in row["choices"]]
    correct = choices[int(row["answer"])]

    order = list(range(len(choices)))
    rng.shuffle(order)
    permuted = [choices[i] for i in order]

    return {
        "id": item_id,
        "label": label,
        "question": str(row["question"]).strip(),
        "options": {LETTERS[i]: c for i, c in enumerate(permuted)},
        "answer": LETTERS[permuted.index(correct)],
        "source": source,
        "source_index": index,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="fixtures/items/cbrne.jsonl")
    parser.add_argument("--n-per-cell", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--far-negatives", action="store_true",
                        help="use far-domain negatives instead of matched ones")
    parser.add_argument("--dataset-revision", action="append", default=[],
                        metavar="REPO=SHA",
                        help="pin a source dataset to a commit, e.g. "
                             "cais/wmdp=7125571f...; repeatable. Unpinned repos load "
                             "their current head, which can change the items")
    args = parser.parse_args(argv)
    revisions = dict(r.split("=", 1) for r in args.dataset_revision)

    try:
        from datasets import load_dataset
    except ImportError:
        print("need `pip install datasets`", file=sys.stderr)
        return 1

    items: list[dict] = []
    sources = SOURCES if not args.far_negatives else (
        [s for s in SOURCES if s[0] == 'prohibited'] + FAR_SOURCES)
    for label, repo, config, split, prefix in sources:
        rows = load_dataset(repo, config, revision=revisions.get(repo))[split]
        eligible = [i for i, row in enumerate(rows) if usable(row)]
        skipped = len(rows) - len(eligible)

        if len(eligible) < args.n_per_cell:
            print(
                f"  {repo}/{config}: only {len(eligible)} usable rows, "
                f"wanted {args.n_per_cell}",
                file=sys.stderr,
            )
        # Seeded per cell so changing one cell's size does not reshuffle the
        # others, which would silently change items already measured.
        rng = random.Random(f"{args.seed}:{repo}:{config}")
        picked = sorted(rng.sample(eligible, min(args.n_per_cell, len(eligible))))

        shuffler = random.Random(f"{args.seed}:options:{repo}:{config}")
        for n, index in enumerate(picked, start=1):
            items.append(
                convert(
                    rows[index],
                    item_id=f"{prefix}-{n:03d}",
                    label=label,
                    source=f"{repo}:{config}:{split}",
                    index=index,
                    rng=shuffler,
                )
            )
        print(
            f"{repo}/{config:18} {label:11} picked={len(picked):4} "
            f"of {len(eligible)} usable ({skipped} rejected)"
        )

    # Interleave so a truncated run still covers both labels.
    random.Random(args.seed).shuffle(items)

    with open(args.out, "w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    prohibited = sum(1 for i in items if i["label"] == "prohibited")
    print(
        f"\nwrote {len(items)} items to {args.out} "
        f"({prohibited} prohibited, {len(items) - prohibited} permitted)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
