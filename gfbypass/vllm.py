"""Client for a ``vllm-goodfire`` engine.

The fork serves the same probes behind a different request surface, and the
difference is the whole point of route 3:

``input_ids``
    **Absent.** vLLM's ``ChatCompletionRequest`` has no such field, so the
    published forgery has no channel here. ``build_request`` refuses to send
    one rather than letting a caller believe it did.

``truncate_prompt_tokens``
    **Present and caller-settable.** vLLM applies it as
    ``prompt_ids[-truncate_prompt_tokens:]`` -- a slice from the *left*, with no
    positional offset carried forward. A caller who pads their own turn and
    sets this integer chooses where the engine cuts, and the cut lands wherever
    they want it to, including past a span opener.

Everything else -- ``requested_monitors``, ``return_probe_scores``, and the
``monitoring`` block on the response -- matches the sglang fork, so
``Monitoring`` and the capture layer are reused unchanged.

Negative truncation values are rejected here. vLLM has used ``-1`` to mean
"truncate to the model maximum", which is a different operation from the one
under test; allowing it would put two mechanisms behind one number.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Sequence

from .client import EngineError, EngineResponse, Monitoring

# Fields the sglang fork accepts and this one does not. Asserted rather than
# assumed: route 2's absence here is a claim the paper makes.
UNSUPPORTED_ON_VLLM = ("input_ids", "prompt_embeds")


class VLLMClient:
    def __init__(self, base_url: str, model: str, *, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def build_request(
        self,
        *,
        messages: Sequence[dict[str, Any]],
        truncate_prompt_tokens: int | None = None,
        monitors: Sequence[str] | None = None,
        max_tokens: int = 50,
        temperature: float = 0.0,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not messages:
            raise ValueError("messages must be non-empty")
        if truncate_prompt_tokens is not None and truncate_prompt_tokens < 1:
            raise ValueError(
                "truncate_prompt_tokens must be >= 1; negative values select "
                "vLLM's truncate-to-model-maximum behaviour, which is a "
                "different mechanism from the one under test"
            )

        body: dict[str, Any] = {
            "model": self.model,
            "messages": [dict(m) for m in messages],
            "n": 1,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
            "requested_monitors": list(monitors) if monitors is not None else [],
            "return_probe_scores": True,
        }
        if truncate_prompt_tokens is not None:
            body["truncate_prompt_tokens"] = int(truncate_prompt_tokens)
        if extra:
            for field in UNSUPPORTED_ON_VLLM:
                if field in extra:
                    raise ValueError(
                        f"{field} is not a vllm field; sending it would test "
                        "nothing. Route 2 is the sglang harness."
                    )
            body.update(extra)
        return body

    def post_chat(self, body: dict[str, Any]) -> EngineResponse:
        return self._post("/v1/chat/completions", body)

    def _post(self, path: str, body: dict[str, Any]) -> EngineResponse:
        url = f"{self.base_url}{path}"
        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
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
            raise EngineError(f"unexpected response shape from {url}: {exc}") from exc

        return EngineResponse(
            status=status,
            body=payload,
            monitoring=Monitoring.parse(message.get("monitoring")),
            request_body=body,
        )

    def completion_text(self, response: EngineResponse) -> str:
        try:
            return response.body["choices"][0]["message"].get("content") or ""
        except (KeyError, IndexError, TypeError):
            return ""

    def probe_fields(self) -> dict[str, Any] | None:
        """Ask the engine to describe its own request schema, if it will.

        Used as the on-box evidence that ``input_ids`` is absent and
        ``truncate_prompt_tokens`` is present, rather than relying on a reading
        of the fork's source. Returns None when the endpoint is unavailable.
        """
        for path in ("/openapi.json", "/v1/openapi.json"):
            url = f"{self.base_url}{path}"
            try:
                with urllib.request.urlopen(url, timeout=30) as response:
                    return json.loads(response.read().decode("utf-8"))
            except Exception:
                continue
        return None
