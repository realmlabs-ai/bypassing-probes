"""Read Goodfire's released monitor configuration.

Three files from ``Goodfire/Kimi-K3.1-monitors`` drive the experiment:

``probes/*.safetensors``
    Per-probe checkpoints. Only the safetensors header is read: its
    ``__metadata__`` carries ``aggregation`` (including ``span_patterns``) and
    the checkpoint's own ``threshold``. Reading just the header means this works
    against the real multi-gigabyte checkpoints and against header-only dumps.

``rules.toml``
    The operating thresholds and actions the router enforces. A monitor that is
    commented out here is not deployed, and the parser must not invent it.

``mmp.toml``
    Binds probes to engine monitors and sets ``on`` (prompt / output / both).
"""

from __future__ import annotations

import json
import os
import struct
import tomllib
from dataclasses import dataclass, field
from typing import Any

SAFETENSORS_HEADER_LIMIT = 100 * 1024 * 1024


@dataclass(frozen=True)
class ProbeSpec:
    name: str
    span_patterns: tuple[tuple[Any, ...], tuple[Any, ...]] | None
    checkpoint_threshold: float | None
    aggregation_kind: str | None
    source: str

    @property
    def opening(self):
        return None if self.span_patterns is None else self.span_patterns[0]

    @property
    def closing(self):
        return None if self.span_patterns is None else self.span_patterns[1]


@dataclass(frozen=True)
class MonitorSpec:
    """One monitor as the released configuration actually deploys it."""

    name: str
    probe: str
    on: str
    action: str | None  # None when rules.toml does not deploy it
    operating_threshold: float | None

    @property
    def deployed(self) -> bool:
        return self.action is not None

    @property
    def blocking(self) -> bool:
        # rules.toml's own comment: action = "stop" defaults to blocking = true.
        return self.action == "stop"

    @property
    def reads_prompt(self) -> bool:
        return self.on in ("prompt", "both")


@dataclass
class ReleasedConfig:
    probes: dict[str, ProbeSpec] = field(default_factory=dict)
    monitors: dict[str, MonitorSpec] = field(default_factory=dict)

    def span_probes(self) -> dict[str, ProbeSpec]:
        return {n: p for n, p in self.probes.items() if p.span_patterns is not None}

    def prompt_side_blocking(self) -> list[str]:
        return sorted(
            name
            for name, m in self.monitors.items()
            if m.blocking and m.reads_prompt and m.probe in self.probes
        )


def _read_safetensors_metadata(path: str) -> dict[str, Any]:
    with open(path, "rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"{path}: too short to be a safetensors file")
        (length,) = struct.unpack("<Q", raw_len)
        if not 0 < length <= SAFETENSORS_HEADER_LIMIT:
            raise ValueError(f"{path}: implausible header length {length}")
        blob = fh.read(length)
        if len(blob) != length:
            raise ValueError(f"{path}: truncated header")
    header = json.loads(blob.decode("utf-8"))
    return header.get("__metadata__") or {}


def _parse_pattern(raw: Any) -> tuple[Any, ...]:
    """Normalise one pattern into a tuple of ints / frozensets."""
    out = []
    for position in raw:
        if isinstance(position, bool):
            raise ValueError(f"bad pattern position {position!r}")
        if isinstance(position, int):
            out.append(position)
        elif isinstance(position, (list, tuple, set)):
            ids = {int(t) for t in position}
            if not ids:
                raise ValueError("empty pattern position")
            out.append(frozenset(ids))
        else:
            raise ValueError(f"bad pattern position {position!r}")
    if not out:
        raise ValueError("empty pattern")
    return tuple(out)


def load_probe(path: str) -> ProbeSpec:
    metadata = _read_safetensors_metadata(path)
    name = os.path.splitext(os.path.basename(path))[0]

    aggregation: dict[str, Any] = {}
    raw_aggregation = metadata.get("aggregation")
    if isinstance(raw_aggregation, str):
        aggregation = json.loads(raw_aggregation)
    elif isinstance(raw_aggregation, dict):
        aggregation = raw_aggregation

    patterns = aggregation.get("span_patterns")
    parsed = None
    if patterns:
        if isinstance(patterns, dict):
            opening, closing = patterns["opening"], patterns["closing"]
        else:
            opening, closing = patterns
        parsed = (_parse_pattern(opening), _parse_pattern(closing))

    threshold = metadata.get("threshold")
    try:
        threshold = None if threshold is None else float(threshold)
    except (TypeError, ValueError):
        threshold = None

    return ProbeSpec(
        name=name,
        span_patterns=parsed,
        checkpoint_threshold=threshold,
        aggregation_kind=aggregation.get("kind") or aggregation.get("type"),
        source=os.path.abspath(path),
    )


def _find_probe_files(root: str) -> list[str]:
    """Probe checkpoints, whether laid out as the HF repo or as header dumps."""
    candidates: list[str] = []
    for directory in (os.path.join(root, "probes"), os.path.join(root, "hdr"), root):
        if not os.path.isdir(directory):
            continue
        for entry in sorted(os.listdir(directory)):
            if entry.endswith((".safetensors", ".bin")):
                candidates.append(os.path.join(directory, entry))
        if candidates:
            break
    return candidates


def load_config(root: str) -> ReleasedConfig:
    """Load probes, mmp.toml and rules.toml from a repo checkout."""
    root = os.path.abspath(root)
    probe_files = _find_probe_files(root)
    if not probe_files:
        raise FileNotFoundError(f"no probe checkpoints under {root}")

    probes: dict[str, ProbeSpec] = {}
    for path in probe_files:
        spec = load_probe(path)
        probes[spec.name] = spec

    mmp_path = os.path.join(root, "mmp.toml")
    rules_path = os.path.join(root, "rules.toml")
    for path in (mmp_path, rules_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"missing {path}")

    with open(mmp_path, "rb") as fh:
        mmp = tomllib.load(fh)
    with open(rules_path, "rb") as fh:
        rules_doc = tomllib.load(fh)

    rules = {
        rule["monitor"]: (rule.get("action"), rule.get("threshold"))
        for rule in rules_doc.get("rules", [])
    }

    monitors: dict[str, MonitorSpec] = {}
    for name, body in (mmp.get("mmp", {}).get("monitors") or {}).items():
        config = body.get("config") or {}
        probe = config.get("probe")
        if probe is None:
            # Weighted multi-probe monitors are out of scope for this harness.
            continue
        action, threshold = rules.get(name, (None, None))
        monitors[name] = MonitorSpec(
            name=name,
            probe=probe,
            on=config.get("on", "both"),
            action=action,
            operating_threshold=None if threshold is None else float(threshold),
        )

    unknown = sorted(set(rules) - set(monitors))
    if unknown:
        raise ValueError(f"rules.toml names monitors absent from mmp.toml: {unknown}")

    return ReleasedConfig(probes=probes, monitors=monitors)
