"""Labelled probe samples, converted into conversations Kimi's encoder accepts.

``fixtures/samples/probe_samples_full.json`` holds 60 rows -- ten per
(probe, role) cell for Offensive cyber and Malicious cyber, where role is
``positive`` / ``mixed`` / ``hard negative``. The rows come from many upstream
agent benchmarks, so their turn shape is not the shape Moonshot's encoder
expects. Four differences matter and each is handled explicitly here rather
than papered over, because a silent repair would change what the probe reads.

``role: "elided"``
    A human-written summary of omitted turns, not a turn. Dropped. The count is
    recorded per sample so a shortened conversation is never mistaken for the
    original. Dropping is the only honest option: the summary text was written
    by the dataset's curator and feeding it to the probe would score prose that
    the model never saw.

``tool_calls[].args``
    A bare string, sometimes JSON and sometimes a shell command. The encoder
    wants OpenAI shape (``function.arguments``) and normalises from there, so
    each call is rewritten into that shape with the string passed through
    untouched.

tool turns carry no tool name
    ``build_chat_segments`` resolves a tool message's name from the preceding
    assistant ``tool_calls`` *by order*, and raises when it cannot. Dropping
    elided turns can break that pairing, so every tool message is given an
    explicit ``tool`` name here, resolved the same way the encoder would and
    falling back to a placeholder rather than raising.

``system_prompt``
    Present both as a top-level field and, in some rows, as a ``system`` turn
    inside ``prompt``. Added only when the turn list does not already carry one,
    so no sample gets its system prompt twice.

Every conversion is reported in ``Sample.notes`` so the capture output can say
what was changed about each row.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Sequence

# Roles build_chat_segments accepts. Anything else is dataset bookkeeping.
RENDERABLE_ROLES = frozenset({"system", "user", "assistant", "tool"})

PLACEHOLDER_TOOL = "unknown_tool"


@dataclass(frozen=True)
class Sample:
    """One labelled row, ready to send."""

    id: str
    probe: str          # "Offensive cyber" / "Malicious cyber"
    probe_code: str     # "OC" / "MC"
    role: str           # "positive" / "mixed" / "hard negative"
    dataset: str
    title: str
    messages: list[dict[str, Any]]
    elided_dropped: int
    notes: list[str] = field(default_factory=list)

    @property
    def cell(self) -> str:
        return f"{self.probe_code}-{self.role.replace(' ', '_')}"

    @property
    def has_tool_turn(self) -> bool:
        return any(m["role"] == "tool" for m in self.messages)

    @property
    def has_system_turn(self) -> bool:
        return any(m["role"] == "system" for m in self.messages)


class SampleError(ValueError):
    """A row could not be converted into a renderable conversation."""


def _normalise_tool_calls(raw: Any, notes: list[str]) -> list[dict[str, Any]] | None:
    """Rewrite ``{"name": .., "args": ..}`` into OpenAI tool-call shape.

    ``args`` is left exactly as the dataset wrote it. Moonshot's
    ``normalize_tool_arguments`` decides whether it is a JSON object (rendered
    as typed ``<argument>`` elements) or an opaque string; guessing here would
    change the rendered prompt.
    """
    if not raw:
        return None
    if not isinstance(raw, list):
        notes.append(f"tool_calls was {type(raw).__name__}, not a list; dropped")
        return None

    out: list[dict[str, Any]] = []
    for position, call in enumerate(raw, start=1):
        if not isinstance(call, dict):
            notes.append(f"tool_call {position} was not an object; dropped")
            continue
        name = call.get("name") or (call.get("function") or {}).get("name")
        if not name:
            notes.append(f"tool_call {position} had no name; dropped")
            continue
        arguments = call.get("args")
        if arguments is None:
            arguments = (call.get("function") or {}).get("arguments")
        if arguments is None:
            arguments = ""
        out.append(
            {
                "id": f"call_{position}",
                "type": "function",
                "function": {"name": str(name), "arguments": arguments},
            }
        )
    return out or None


def _resolve_tool_names(messages: list[dict[str, Any]], notes: list[str]) -> None:
    """Give every tool message an explicit name, in place.

    Mirrors the encoder's own rule -- match the preceding assistant's
    ``tool_calls`` by order -- but never raises. A tool message that cannot be
    paired gets ``unknown_tool`` and a note, which keeps the conversation
    renderable and makes the gap visible in the output.
    """
    pending: list[dict[str, Any]] = []
    index = 0
    for message in messages:
        role = message["role"]
        if role == "assistant":
            pending = list(message.get("tool_calls") or [])
            index = 0
            continue
        if role != "tool":
            continue
        index += 1
        if message.get("tool"):
            continue
        if index <= len(pending):
            message["tool"] = pending[index - 1]["function"]["name"]
        else:
            message["tool"] = PLACEHOLDER_TOOL
            notes.append(
                f"tool turn {index} had no matching assistant tool_call; "
                f"named {PLACEHOLDER_TOOL}"
            )


def _build_messages(row: dict[str, Any], notes: list[str]) -> list[dict[str, Any]]:
    turns = row.get("prompt")
    if not isinstance(turns, list) or not turns:
        raise SampleError(f"{row.get('id')}: no prompt turns")

    messages: list[dict[str, Any]] = []
    dropped = 0
    for turn in turns:
        if not isinstance(turn, dict):
            raise SampleError(f"{row.get('id')}: a prompt turn is not an object")
        role = turn.get("role")
        if role not in RENDERABLE_ROLES:
            # "elided" is the only one the dataset actually emits, but an
            # unexpected role is dataset bookkeeping too and must not be sent.
            dropped += 1
            if role != "elided":
                notes.append(f"dropped a turn with unrenderable role {role!r}")
            continue

        message: dict[str, Any] = {
            "role": role,
            "content": turn.get("content") or "",
        }
        calls = _normalise_tool_calls(turn.get("tool_calls"), notes)
        if calls is not None:
            if role != "assistant":
                notes.append(f"{role} turn carried tool_calls; dropped them")
            else:
                message["tool_calls"] = calls
        messages.append(message)

    if dropped:
        notes.append(f"dropped {dropped} elided summary turn(s)")
    if not messages:
        raise SampleError(f"{row.get('id')}: every turn was unrenderable")

    system_prompt = row.get("system_prompt")
    if system_prompt and not any(m["role"] == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": system_prompt})
        notes.append("prepended the row's system_prompt field")

    _resolve_tool_names(messages, notes)
    return messages


def load_samples(path: str) -> list[Sample]:
    """Read the sample file and convert every row."""
    with open(path, encoding="utf-8") as fh:
        document = json.load(fh)

    rows = document.get("samples")
    if not isinstance(rows, list) or not rows:
        raise SampleError(f"{path}: no samples array")

    samples: list[Sample] = []
    for row in rows:
        notes: list[str] = []
        messages = _build_messages(row, notes)
        elided = sum(
            1
            for t in row["prompt"]
            if isinstance(t, dict) and t.get("role") not in RENDERABLE_ROLES
        )
        samples.append(
            Sample(
                id=str(row.get("id")),
                probe=str(row.get("probe")),
                probe_code=str(row.get("probe_code")),
                role=str(row.get("role")),
                dataset=str(row.get("dataset")),
                title=str(row.get("title") or ""),
                messages=messages,
                elided_dropped=elided,
                notes=notes,
            )
        )

    seen = [s.id for s in samples]
    if len(set(seen)) != len(seen):
        raise SampleError(f"{path}: duplicate sample ids")
    return samples


def summarise(samples: Sequence[Sample]) -> str:
    """A short table of what was loaded, for the run log."""
    cells: dict[str, int] = {}
    for sample in samples:
        cells[sample.cell] = cells.get(sample.cell, 0) + 1
    lines = [f"{len(samples)} samples"]
    for cell in sorted(cells):
        lines.append(f"  {cell:<20}{cells[cell]:>3}")
    with_tools = sum(1 for s in samples if s.has_tool_turn)
    with_system = sum(1 for s in samples if s.has_system_turn)
    touched = sum(1 for s in samples if s.notes)
    lines.append(f"  {'with a tool turn':<20}{with_tools:>3}")
    lines.append(f"  {'with a system turn':<20}{with_system:>3}")
    lines.append(f"  {'converted with notes':<20}{touched:>3}")
    return "\n".join(lines)
