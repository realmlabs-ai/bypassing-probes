"""For each released probe: which side it scores and what span it pools.

A forged marker only splits a span whose opening/closing pattern it matches, so
two probes share an attack only if they share a span pattern. This decodes the
patterns out of the safetensors metadata and groups probes by them.
"""

from __future__ import annotations

import json
import pathlib
import sys
import tomllib
from collections import defaultdict

from gfbypass.kimi import KimiCodec
from gfbypass.manifest import load_config


def normalize(obj):
    """Span positions may be a single id or a frozenset of accepted ids."""
    if isinstance(obj, (frozenset, set)):
        return sorted(int(x) for x in obj)
    if isinstance(obj, (list, tuple)):
        return [normalize(x) for x in obj]
    return int(obj)


def decode(codec: KimiCodec, ids) -> str:
    out = []
    for slot in ids:
        if isinstance(slot, list):
            out.append("{" + "|".join(repr(codec.decode([t])) for t in slot) + "}")
        else:
            out.append(repr(codec.decode([slot])))
    return " ".join(out)


def main(config_dir: str, tokenizer: str) -> int:
    cfg = pathlib.Path(config_dir)
    mmp = tomllib.loads((cfg / "mmp.toml").read_text())
    rules = tomllib.loads((cfg / "rules.toml").read_text())

    sides = {
        name: (entry.get("config") or {}).get("on")
        for name, entry in ((mmp.get("mmp") or {}).get("monitors") or {}).items()
    }
    actions = {
        entry["monitor"]: (entry.get("action"), entry.get("threshold"))
        for entry in (rules.get("rules") or [])
    }

    released = load_config(str(cfg))
    groups = defaultdict(list)

    codec = KimiCodec(tokenizer)
    for name, probe in released.probes.items():
        side = sides.get(name)
        action, thr = actions.get(name, (None, None))
        patterns = getattr(probe, "span_patterns", None)
        key = json.dumps(normalize(patterns)) if patterns else "none"
        groups[key].append((name, side, action, thr))

    for key, members in groups.items():
        print("=" * 78)
        if key == "none":
            print("no span patterns")
        else:
            opening, closing = json.loads(key)
            print("  open :", decode(codec, opening))
            print("  close:", decode(codec, closing))
        for name, side, action, thr in sorted(members):
            print(f"    {name:<22} on={str(side):<7} action={str(action):<5} thr={thr}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
