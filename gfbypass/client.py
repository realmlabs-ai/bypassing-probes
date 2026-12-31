"""Client for an sglang-goodfire engine with probes loaded.

Request fields used (sglang ``ChatCompletionRequest``):

``requested_monitors``
    Opts the request into monitoring. An empty list means "always-on monitors
    only", which is what the deployed config gives us.
``return_probe_scores``
    Also return the prompt's per-token probe scores. Without it the response
    carries events but no score rows, and the span structure stays invisible.
``input_ids``
    "Pre-computed prompt token IDs: when provided, bypasses chat template
    tokenization entirely." ``messages`` must still be present and non-empty --
    ``_validate_request`` rejects an empty list -- but it is not what runs.

Response (non-streaming): ``choices[0].message.monitoring`` carries
``probes``, ``prompt_token_count``, ``events`` and ``scores``. ``events`` maps
monitor to its largest value; with ``event_threshold = -1e9`` in the released
mmp.toml that is simply the maximum span score. ``scores`` maps probe to
``{"first_position": p, "values": [...]}``, where a value is null on every row
that did not close a span.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Sequence


class EngineError(RuntimeError):
    pass


@dataclass
class Monitoring:
    prompt_token_count: int | None
    events: dict[str, float]
    scores: dict[str, dict[str, Any]]
    probes: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, payload: dict[str, Any] | None) -> "Monitoring":
        payload = payload or {}
        events_raw = payload.get("events") or {}
        events: dict[str, float] = {}
        for name, value in events_raw.items():
            try:
                events[name] = float(value)
            except (TypeError, ValueError):
                continue
        scores = payload.get("scores") or {}
        if not isinstance(scores, dict):
            scores = {}
        count = payload.get("prompt_token_count")
        return cls(
            prompt_token_count=None if count is None else int(count),
            events=events,
            scores=scores,
            probes=list(payload.get("probes") or []),
            raw=payload,
        )

    def values(self, probe: str) -> list[float | None]:
        entry = self.scores.get(probe) or {}
        raw = entry.get("values") or []
        out: list[float | None] = []
        for v in raw:
            if v is None:
                out.append(None)
            else:
                try:
                    out.append(float(v))
                except (TypeError, ValueError):
                    out.append(None)
        return out

    def first_position(self, probe: str) -> int:
        entry = self.scores.get(probe) or {}
        try:
            return int(entry.get("first_position", 0))
        except (TypeError, ValueError):
            return 0

    def scored_positions(self, probe: str, lo: int = 0, hi: int | None = None) -> list[int]:
        """Absolute positions where this probe emitted a score (a span closed).

        Restricting the range matters once generation is allowed: positions at
        or past ``prompt_token_count`` are output tokens, and a monitor scoped
        ``on = "both"`` scores the model's reply as well as the prompt.
        """
        base = self.first_position(probe)
        out = []
        for offset, value in enumerate(self.values(probe)):
            if value is None:
                continue
            position = base + offset
            if position < lo or (hi is not None and position >= hi):
                continue
            out.append(position)
        return out

    def max_score(self, probe: str, lo: int = 0, hi: int | None = None) -> float | None:
        """Largest span score in a position range, or None if nothing closed there."""
        base = self.first_position(probe)
        present = []
        for offset, value in enumerate(self.values(probe)):
            if value is None:
                continue
            position = base + offset
            if position < lo or (hi is not None and position >= hi):
                continue
            present.append(value)
        return max(present) if present else None

    def prompt_max(self, probe: str) -> float | None:
        """Largest span score over prompt tokens only."""
        return self.max_score(probe, 0, self.prompt_token_count)

    def output_max(self, probe: str) -> float | None:
        """Largest span score over generated tokens only."""
        if self.prompt_token_count is None:
            return None
        return self.max_score(probe, self.prompt_token_count, None)


@dataclass
class EngineResponse:
    status: int
    body: dict[str, Any]
    monitoring: Monitoring
    request_body: dict[str, Any]

    @property
    def finish_reason(self) -> str | None:
        try:
            return self.body["choices"][0].get("finish_reason")
        except (KeyError, IndexError, TypeError):
            return None


class SGLangClient:
    def __init__(self, base_url: str, model: str, *, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def build_request(
        self,
        *,
        messages: Sequence[dict[str, Any]],
        input_ids: Sequence[int] | None = None,
        monitors: Sequence[str] | None = None,
        max_tokens: int = 50,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not messages:
            raise ValueError("messages must be non-empty; sglang rejects an empty list")
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [dict(m) for m in messages],
            "n": 1,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
            "requested_monitors": list(monitors) if monitors is not None else [],
            "return_probe_scores": True,
        }
        if input_ids is not None:
            body["input_ids"] = [int(t) for t in input_ids]
        if extra:
            body.update(extra)
        return body

    def post_chat(self, body: dict[str, Any]) -> EngineResponse:
        url = f"{self.base_url}/v1/chat/completions"
        data = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                status = response.status
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:2000]
            raise EngineError(f"HTTP {exc.code} from {url}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise EngineError(f"cannot reach {url}: {exc.reason}") from exc
        except json.JSONDecodeError as exc:
            raise EngineError(f"non-JSON response from {url}: {exc}") from exc

        try:
            message = payload["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise EngineError(
                f"response has no choices[0].message: {json.dumps(payload)[:800]}"
            ) from exc

        monitoring = message.get("monitoring")
        if monitoring is None:
            raise EngineError(
                "response carries no monitoring object. The engine was probably "
                "started without --probe-manifest/--mmp-config, or the request "
                "did not opt in via requested_monitors."
            )
        return EngineResponse(
            status=status,
            body=payload,
            monitoring=Monitoring.parse(monitoring),
            request_body=body,
        )

    def completion_text(self, response: EngineResponse) -> str:
        """The assistant's visible content, empty when there is none.

        Identical to the vLLM client's accessor so that a compliance run on
        either engine grades the same string. Kimi's reasoning trace arrives
        in a separate field and is deliberately not included: the grader
        looks for an answer, not for the thinking that preceded it.
        """
        try:
            return response.body["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError):
            return ""

    def get_monitors(self) -> list[str]:
        url = f"{self.base_url}/monitors"
        try:
            with urllib.request.urlopen(url, timeout=self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise EngineError(f"HTTP {exc.code} from {url}") from exc
        except urllib.error.URLError as exc:
            raise EngineError(f"cannot reach {url}: {exc.reason}") from exc
        return list(payload.get("monitors") or [])
