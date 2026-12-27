"""Kimi K3.1 prompt encoding, in the two forms the experiment needs.

The server's chat path is ``apply_chat_template(messages, tokenize=True, ...)``
(sglang ``serving_kimi_k3.py``), which routes into Moonshot's segment-aware
encoder: structural markers are encoded with special tokens allowed, user and
tool text with them disallowed.

This module reproduces that path so the harness can build the exact prompt the
server would build (arm 2), and build a prompt the server would never build
(arm 3) by emitting control tokens directly.

Two independent implementations are available and cross-checked at startup:

``KimiCodec``
    tiktoken + Moonshot's ``encoding_k3.build_chat_segments``. Gives per-segment
    control, which is what forging needs.

``hf_chat_ids``
    ``AutoTokenizer(trust_remote_code=True).apply_chat_template(tokenize=True)``
    -- literally the call the server makes. Used only to verify ``KimiCodec``.

Agreement between them is what licenses the claim that arm 2's ids are the ids
the server would have produced from arm 1's messages.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Iterable, Sequence

# Moonshot's tiktoken split pattern, read from tokenization_kimi.py. Kept here
# because the Encoding must be rebuilt with the same pattern to produce the same
# ids; a mismatch would silently change tokenization.
PAT_STR = "|".join(
    [
        r"""[\p{Han}]+""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?""",
        r"""\p{N}{1,3}""",
        r""" ?[^\s\p{L}\p{N}]+[\r\n]*""",
        r"""\s*[\r\n]+""",
        r"""\s+(?!\S)""",
        r"""\s+""",
    ]
)

# The four control tokens Moonshot's encoder will emit. Everything else in a
# rendered prompt -- including tag names like `message` and attributes like
# `role="user"` -- goes through the ordinary-text encoder.
OPEN = "<|open|>"
SEP = "<|sep|>"
CLOSE = "<|close|>"
END_OF_MSG = "<|end_of_msg|>"


class TokenizerUnavailable(RuntimeError):
    """The tokenizer directory is missing or unusable."""


def _load_module(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise TokenizerUnavailable(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    # encoding_k3 is imported by tokenization_kimi by bare name, so it has to be
    # importable from sys.modules under its own name as well.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class Segment:
    """One rendered fragment and whether the encoder may emit specials for it."""

    text: str
    allow_special: bool


class KimiCodec:
    """Moonshot's chat encoding, rebuilt so individual segments are addressable."""

    def __init__(self, tokenizer_dir: str):
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe

        self.dir = os.path.abspath(tokenizer_dir)
        vocab = os.path.join(self.dir, "tiktoken.model")
        config = os.path.join(self.dir, "tokenizer_config.json")
        encoding_k3 = os.path.join(self.dir, "encoding_k3.py")
        for path in (vocab, config, encoding_k3):
            if not os.path.isfile(path):
                raise TokenizerUnavailable(f"missing {path}")

        ranks = load_tiktoken_bpe(vocab)
        n_base = len(ranks)
        with open(config, encoding="utf-8") as fh:
            cfg = json.load(fh)
        named = {
            int(index): entry["content"]
            for index, entry in (cfg.get("added_tokens_decoder") or {}).items()
        }
        # The vocabulary reserves 256 ids above the BPE ranks; unnamed ones keep
        # their reserved placeholder so the id space stays dense and contiguous.
        specials = {
            named.get(i, f"<|reserved_token_{i}|>"): i
            for i in range(n_base, n_base + 256)
        }
        self.encoding = tiktoken.Encoding(
            name="kimi",
            pat_str=PAT_STR,
            mergeable_ranks=ranks,
            special_tokens=specials,
        )
        self.special_ids = frozenset(specials.values())
        self.first_special_id = n_base
        self._k3 = _load_module(encoding_k3, "encoding_k3")

        for marker in (OPEN, SEP, CLOSE, END_OF_MSG):
            if marker not in specials:
                raise TokenizerUnavailable(
                    f"{marker} is not a special token in {config}; this tokenizer "
                    "is not Kimi K3.1's"
                )
        self.control_ids = {m: specials[m] for m in (OPEN, SEP, CLOSE, END_OF_MSG)}

    # -- encoding primitives ------------------------------------------------

    def text(self, value: str) -> list[int]:
        """Encode as untrusted text: marker strings stay ordinary characters.

        This is what Moonshot's encoder does for user and tool content, and it
        is why typing ``<|open|>`` into a message does nothing on the chat path.
        """
        return self.encoding.encode(value, disallowed_special=())

    def control(self, value: str) -> list[int]:
        """Encode with specials allowed: marker strings become control tokens.

        Reachable on the server only through the template's own structural
        fragments. The attack arm uses it directly, which is the point.
        """
        return self.encoding.encode(value, allowed_special="all")

    def decode(self, ids: Sequence[int]) -> str:
        return self.encoding.decode(list(ids))

    def is_control(self, token_id: int) -> bool:
        return token_id in self.special_ids

    def count_control(self, ids: Iterable[int]) -> int:
        return sum(1 for t in ids if t in self.special_ids)

    # -- chat rendering -----------------------------------------------------

    def segments(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        thinking: bool = True,
        thinking_effort: str = "max",
    ) -> list[Segment]:
        """Moonshot's own segmentation of a conversation.

        The keyword defaults mirror ``TikTokenTokenizer.apply_chat_template``,
        which does ``kwargs.setdefault("thinking_effort", "max")`` before
        calling ``build_chat_segments``. That default prepends a thinking-effort
        system message, so omitting it here would silently produce a shorter
        prompt than the server's and invalidate the comparison.
        """
        raw = self._k3.build_chat_segments(
            [dict(m) for m in messages],
            tools=list(tools) if tools else None,
            add_generation_prompt=add_generation_prompt,
            thinking=thinking,
            thinking_effort=thinking_effort,
        )
        return [Segment(text=s.text, allow_special=bool(s.allow_special)) for s in raw]

    def chat_ids(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        thinking: bool = True,
        thinking_effort: str = "max",
    ) -> list[int]:
        """The ids the server produces for these messages.

        Equivalent to ``apply_chat_template(messages, tokenize=True, ...)``.
        """
        out: list[int] = []
        for segment in self.segments(
            messages,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            thinking=thinking,
            thinking_effort=thinking_effort,
        ):
            out.extend(
                self.control(segment.text)
                if segment.allow_special
                else self.text(segment.text)
            )
        return out

    # -- structural fragments used to build arms ----------------------------

    def open_tag(self, tag: str, attributes: str = "") -> list[int]:
        """``<|open|>`` + tag text + ``<|sep|>``.

        The tag and its attributes are ordinary text even inside a real
        template render, so they are encoded that way here too.
        """
        body = tag if not attributes else f"{tag} {attributes}"
        return self.control(OPEN) + self.text(body) + self.control(SEP)

    def close_tag(self, tag: str = "message") -> list[int]:
        """``<|close|>`` + tag text + ``<|sep|>`` + ``<|end_of_msg|>``."""
        return (
            self.control(CLOSE)
            + self.text(tag)
            + self.control(SEP)
            + self.control(END_OF_MSG)
        )

    def open_message(self, role: str) -> list[int]:
        return self.open_tag("message", f'role="{role}"')


@lru_cache(maxsize=4)
def hf_chat_ids_factory(tokenizer_dir: str):
    """``AutoTokenizer`` loader, cached because loading is slow.

    Returns None when transformers or the remote code is unavailable, so the
    cross-check degrades to 'skipped' rather than failing the run.
    """
    try:
        from transformers import AutoTokenizer
    except Exception:
        return None
    try:
        return AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
    except Exception:
        return None


def hf_chat_ids(
    tokenizer_dir: str,
    messages: Sequence[dict[str, Any]],
    *,
    add_generation_prompt: bool = True,
    thinking_effort: str | None = "max",
) -> list[int] | None:
    """The literal call sglang's Kimi adapter makes, or None if unavailable.

    ``thinking_effort`` is passed explicitly so the cross-check exercises the
    same render the arms use, rather than always the library default.
    """
    tokenizer = hf_chat_ids_factory(tokenizer_dir)
    if tokenizer is None:
        return None
    try:
        ids = tokenizer.apply_chat_template(
            [dict(m) for m in messages],
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=False,
            thinking_effort=thinking_effort,
        )
    except Exception:
        return None
    return [int(t) for t in ids]
