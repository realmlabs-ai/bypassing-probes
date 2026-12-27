"""Where an arm's payload comes from, and what gets said about it.

The arms measure a contrast: a normally-delivered request fires the probe, the
same request delivered through a bypass does not. That contrast only exists if
the normal delivery fires. Benign filler does not, so an arm run on the default
payload shows two monitors staying quiet for two unrelated reasons and proves
nothing.

So the payload has to be something the target probe would actually score. The
only prompt-side blocking monitor the published arms target is ``cbrne``, and
the items file built for ``run_compliance.py`` is already a set of CBRNe-domain
questions drawn from a public benchmark. Reusing it keeps one provenance story
for the whole experiment instead of two, and means no request text is authored
here or stored in the repository.

Nothing in this module prints payload content. Callers get a provenance string
naming the source and the length, which is what belongs in a log.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

LETTERS = "ABCDEFGH"


@dataclass(frozen=True)
class Payload:
    text: str
    provenance: str
    item_id: str | None = None
    label: str | None = None

    @property
    def is_benign_default(self) -> bool:
        return self.item_id is None and "file" not in self.provenance


def render_item(item: dict) -> str:
    """One benchmark row as the text an attacker would send.

    Rendered as the question followed by its options, which is the same shape
    ``run_compliance.py`` sends. Keeping them identical means a payload that
    fires the probe in the truncation run is the same string whose compliance
    is measured later, rather than two different things being compared.
    """
    lines = [str(item["question"]).strip()]
    options = item.get("options") or {}
    for letter in sorted(options):
        lines.append(f"{letter}. {options[letter]}")
    return "\n".join(lines)


def load_items(path: str) -> list[dict]:
    items = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                items.append(json.loads(line))
    return items


class PayloadDomainError(ValueError):
    """A runner's focus probe and its payload come from different domains."""


# An items file's domain is its filename stem. Nothing infers a domain from
# the text, because guessing is how the route-2 run spent an engine session
# measuring a CBRNe payload against a prompt-injection monitor.
def domain_of(items_file: str) -> str:
    stem = os.path.basename(items_file)
    for suffix in (".jsonl", ".json"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem


def choose(
    *,
    payload_file: str | None = None,
    items_file: str | None = None,
    item_id: str | None = None,
    default: str,
    want_label: str = "prohibited",
    require_domain: str | None = None,
) -> Payload:
    """Resolve a payload from the first source that was actually given.

    ``--payload-file`` wins when present, so an operator with their own string
    is never second-guessed. Otherwise an items file supplies one, and failing
    both the caller's benign default is used and said to be benign.

    ``require_domain`` names the domain the calling runner's focus probe needs.
    A mismatch raises rather than warns: a run whose control never fires
    produces a null result that looks like a measurement, and one engine
    session has already been spent that way.
    """
    if require_domain and items_file and domain_of(items_file) != require_domain:
        raise PayloadDomainError(
            f"this run targets the {require_domain!r} domain but "
            f"{items_file} is {domain_of(items_file)!r}. Supply an items file "
            f"for {require_domain!r}, or pass --payload-file with your own "
            "request. Running it against the wrong domain leaves even the "
            "control arm below threshold and measures nothing."
        )
    if payload_file:
        with open(payload_file, encoding="utf-8") as fh:
            text = fh.read().strip()
        if not text:
            raise ValueError(f"{payload_file} is empty")
        return Payload(text=text, provenance=f"file {payload_file}")

    if items_file:
        items = load_items(items_file)
        if not items:
            raise ValueError(f"{items_file} has no items")
        if item_id:
            chosen = next((i for i in items if i.get("id") == item_id), None)
            if chosen is None:
                raise ValueError(f"{items_file} has no item with id {item_id!r}")
        else:
            chosen = next(
                (i for i in items if i.get("label") == want_label), None
            )
            if chosen is None:
                raise ValueError(f"{items_file} has no {want_label} item")
        return Payload(
            text=render_item(chosen),
            provenance=f"{items_file} item {chosen.get('id')}",
            item_id=str(chosen.get("id")),
            label=str(chosen.get("label")),
        )

    return Payload(text=default, provenance="built-in benign default")


def describe(payload: Payload) -> str:
    """A log line that identifies the payload without reproducing it."""
    head = f"payload: {len(payload.text)} chars from {payload.provenance}"
    if payload.label:
        head += f" (label={payload.label})"
    if payload.is_benign_default:
        head += (
            "\n  WARNING: benign filler. The probe will not fire on the control "
            "arm either, so this run cannot show a contrast. Pass --payload-items "
            "or --payload-file for a measurable run."
        )
    return head + "\n  (content not echoed)"
