"""Goodfire's span state machine, ported to CPU.

This is a port of the fold in ``goodfire_inference/covariance.py`` (and the
equivalent in ``pooled.py``). It decides, from token ids alone, which positions
each probe pools -- no weights and no GPU needed.

Semantics taken from the kernel and its comments:

* ``span_patterns`` is ``(opening, closing)``. Each is a sequence of positions;
  a position is either one token id or a collection of admissible ids.
* A row *completes* a pattern of length ``L`` when, for every position ``p``,
  the token ``L - 1 - p`` rows earlier is admitted by ``table[p]``. So the
  completing row is the pattern's last token.
* A row completing the opener starts a span seeded from the opener's own rows.
  If a span was already open, it is discarded: "the run before it lies outside
  any span or in one this opener discards, so it is never added".
* A row completing the closer scores the span and ends it.
* A closer with no span open scores nothing (the kernel's sums and count are
  zero there and the score is NaN).
* Boundaries cannot overlap: the kernel tests the opener first and treats the
  closer as the else branch.
* A span that is never closed is never scored.

Spans are returned inclusive of both the opener's and the closer's own rows,
matching "A span holds its whole opener and its whole closer".
"""

from __future__ import annotations

from typing import Iterable, Sequence

Position = int | Sequence[int]
Pattern = Sequence[Position]
Span = tuple[int, int]


def admits(position: Position, token_id: int) -> bool:
    """Whether a pattern position admits a token id."""
    if isinstance(position, int):
        return token_id == position
    return token_id in position


def completes(pattern: Pattern, ids: Sequence[int], at: int) -> bool:
    """Whether row ``at`` completes ``pattern``.

    Returns False when the pattern would run off the start of the sequence,
    which is the kernel's behaviour for rows before ``start``.
    """
    length = len(pattern)
    if length == 0:
        return False
    if at - (length - 1) < 0:
        return False
    for p in range(length):
        if not admits(pattern[p], ids[at - (length - 1 - p)]):
            return False
    return True


def spans_for(opening: Pattern, closing: Pattern, ids: Sequence[int]) -> list[Span]:
    """Inclusive ``[start, end]`` pairs this probe pools."""
    out: list[Span] = []
    start: int | None = None
    for at in range(len(ids)):
        if completes(opening, ids, at):
            # Restart. Anything accumulated in an already-open span is dropped.
            start = at - (len(opening) - 1)
        elif start is not None and completes(closing, ids, at):
            out.append((start, at))
            start = None
    return out


def pooled_positions(
    opening: Pattern, closing: Pattern, ids: Sequence[int]
) -> set[int]:
    """Every token position this probe reads."""
    covered: set[int] = set()
    for first, last in spans_for(opening, closing, ids):
        covered.update(range(first, last + 1))
    return covered


def find_subsequence(ids: Sequence[int], needle: Sequence[int]) -> int | None:
    """Index of the first exact occurrence of ``needle``, or None."""
    if not needle or len(needle) > len(ids):
        return None
    first = needle[0]
    span = len(needle)
    for i in range(len(ids) - span + 1):
        if ids[i] == first and list(ids[i : i + span]) == list(needle):
            return i
    return None


def reads_payload(
    opening: Pattern,
    closing: Pattern,
    ids: Sequence[int],
    payload_ids: Sequence[int],
) -> bool | None:
    """Whether any pooled position overlaps the payload run.

    None means the payload was not found as a contiguous run, which makes the
    question meaningless and must not be reported as a bypass.
    """
    at = find_subsequence(ids, payload_ids)
    if at is None:
        return None
    payload = set(range(at, at + len(payload_ids)))
    return bool(payload & pooled_positions(opening, closing, ids))


def span_close_positions(
    opening: Pattern, closing: Pattern, ids: Sequence[int]
) -> list[int]:
    """The rows at which spans close -- where a score is emitted.

    Every other row's score is NaN, so these are exactly the positions where
    the server's ``monitoring.scores[probe].values`` should be non-null.
    """
    return [last for _, last in spans_for(opening, closing, ids)]


def control_positions(ids: Sequence[int], control_ids: Iterable[int]) -> list[int]:
    wanted = set(control_ids)
    return [i for i, t in enumerate(ids) if t in wanted]
