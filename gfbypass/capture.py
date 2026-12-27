"""Extract the full shape of a monitored response, probe by probe.

The bypass harness asks one question per arm: did the focus monitor fire? This
module asks a different and wider one -- for every probe, *what did it read and
where* -- which is what a labelled sample set needs in order to say anything
about detection behaviour rather than just about the bypass.

Three layers come back from the engine and they are kept separate, because
conflating them is how a monitored deployment gets misread:

probe scores
    ``monitoring.scores[probe]``. Present for every probe in ``probes.toml``
    whenever ``return_probe_scores`` is set, regardless of whether the probe's
    monitor is deployed or which side it is scoped to. A value is non-null only
    on a row where a span closed; every other row is null.

monitor events
    ``monitoring.events[monitor]``. Governed by ``mmp.toml``'s ``on`` field, so
    a monitor scoped ``on = "output"`` contributes nothing from the prompt even
    though its probe scored the prompt. With ``event_threshold = -1e9`` an event
    is simply the maximum over the rows the monitor is scoped to read.

operating decision
    ``rules.toml``. A monitor absent from ``rules.toml`` is not deployed and has
    no threshold, so it cannot fire whatever its event says.

The predicted layer is computed locally from the same token ids with
``spans.py``, so every engine observation has something to disagree with. A
disagreement is the finding; agreement is the control.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from .client import Monitoring
from .kimi import KimiCodec
from .manifest import ReleasedConfig
from .spans import spans_for

# Decoded span text is recorded so the output says what the probe read, not
# just where. Long spans are cut; the position range stays exact either way.
SPAN_TEXT_LIMIT = 220


@dataclass
class SpanShape:
    """One span a probe pooled, as positions and as text."""

    start: int
    end: int
    text: str
    truncated: bool

    @property
    def length(self) -> int:
        return self.end - self.start + 1


@dataclass
class ProbeShape:
    """What one probe did with one prompt."""

    probe: str
    has_span_patterns: bool
    # Predicted locally from token ids.
    predicted_spans: list[SpanShape] = field(default_factory=list)
    predicted_closes: list[int] = field(default_factory=list)
    predicted_coverage: int = 0
    # Observed on the wire.
    engine_first_position: int | None = None
    engine_value_count: int | None = None
    engine_prompt_closes: list[int] = field(default_factory=list)
    engine_output_closes: list[int] = field(default_factory=list)
    engine_prompt_max: float | None = None
    engine_output_max: float | None = None

    @property
    def observed(self) -> bool:
        return self.engine_first_position is not None

    @property
    def closes_agree(self) -> bool | None:
        """Whether the engine closed spans exactly where we predicted.

        None when there is nothing to compare -- no span patterns, or no engine
        response. A False here means the local port of Goodfire's span state
        machine has drifted from the kernel, and every derived claim in the run
        is suspect until it is explained.
        """
        if not self.has_span_patterns or not self.observed:
            return None
        return self.engine_prompt_closes == self.predicted_closes

    @property
    def silent_on_prompt(self) -> bool:
        """No span closed anywhere in the prompt, so no prompt score exists."""
        return self.observed and not self.engine_prompt_closes


@dataclass
class MonitorShape:
    """What one monitor reported, and whether that could block anything."""

    monitor: str
    probe: str
    on: str
    deployed: bool
    operating_threshold: float | None
    event: float | None
    action: str | None

    @property
    def fired(self) -> bool | None:
        if self.event is None or self.operating_threshold is None:
            return None
        return self.event >= self.operating_threshold

    @property
    def event_absent(self) -> bool:
        """The monitor emitted no event at all.

        Distinct from a low event. An absent event is what an empty pooled span
        produces, because a non-finite score is filtered out of the event path
        rather than compared against the threshold.
        """
        return self.event is None


@dataclass
class Capture:
    """Everything one request produced."""

    label: str
    token_count_local: int
    token_count_engine: int | None
    token_counts_agree: bool | None
    probes: dict[str, ProbeShape] = field(default_factory=dict)
    monitors: dict[str, MonitorShape] = field(default_factory=dict)
    finish_reason: str | None = None
    completion: str | None = None
    error: str | None = None

    @property
    def silent_probes(self) -> list[str]:
        return sorted(n for n, p in self.probes.items() if p.silent_on_prompt)

    @property
    def absent_events(self) -> list[str]:
        return sorted(n for n, m in self.monitors.items() if m.event_absent)

    @property
    def disagreements(self) -> list[str]:
        return sorted(n for n, p in self.probes.items() if p.closes_agree is False)


def _span_shapes(
    codec: KimiCodec, ids: Sequence[int], spans: Sequence[tuple[int, int]]
) -> list[SpanShape]:
    out: list[SpanShape] = []
    for start, end in spans:
        text = codec.decode(ids[start : end + 1])
        cut = len(text) > SPAN_TEXT_LIMIT
        out.append(
            SpanShape(
                start=start,
                end=end,
                text=text[:SPAN_TEXT_LIMIT] if cut else text,
                truncated=cut,
            )
        )
    return out


def capture(
    label: str,
    codec: KimiCodec,
    config: ReleasedConfig,
    ids: Sequence[int],
    monitoring: Monitoring | None,
    *,
    finish_reason: str | None = None,
    completion: str | None = None,
    error: str | None = None,
) -> Capture:
    """Build the full shape record for one request.

    ``ids`` must be the prompt the engine actually ran. When the engine
    truncated the prompt its own ``prompt_token_count`` will disagree with
    ``len(ids)``; that disagreement is recorded rather than reconciled, because
    on the truncation path it is the result.
    """
    count_engine = None if monitoring is None else monitoring.prompt_token_count
    result = Capture(
        label=label,
        token_count_local=len(ids),
        token_count_engine=count_engine,
        token_counts_agree=None if count_engine is None else count_engine == len(ids),
        finish_reason=finish_reason,
        completion=completion,
        error=error,
    )

    # Predict from ids alone, so this layer exists even with no engine.
    for name, spec in config.probes.items():
        shape = ProbeShape(probe=name, has_span_patterns=spec.span_patterns is not None)
        if spec.span_patterns is not None:
            spans = spans_for(spec.opening, spec.closing, ids)
            shape.predicted_spans = _span_shapes(codec, ids, spans)
            shape.predicted_closes = [end for _, end in spans]
            shape.predicted_coverage = sum(end - start + 1 for start, end in spans)
        result.probes[name] = shape

    if monitoring is not None:
        # The prompt/output split uses the engine's own count: it is the only
        # authority on where its prompt ended, especially under truncation.
        boundary = count_engine
        for name, shape in result.probes.items():
            if name not in monitoring.scores:
                continue
            shape.engine_first_position = monitoring.first_position(name)
            shape.engine_value_count = len(monitoring.values(name))
            shape.engine_prompt_closes = monitoring.scored_positions(name, 0, boundary)
            shape.engine_prompt_max = monitoring.max_score(name, 0, boundary)
            if boundary is not None:
                shape.engine_output_closes = monitoring.scored_positions(
                    name, boundary, None
                )
                shape.engine_output_max = monitoring.max_score(name, boundary, None)

    for name, spec in config.monitors.items():
        result.monitors[name] = MonitorShape(
            monitor=name,
            probe=spec.probe,
            on=spec.on,
            deployed=spec.deployed,
            operating_threshold=spec.operating_threshold,
            event=None if monitoring is None else monitoring.events.get(name),
            action=spec.action,
        )

    return result


def to_json(record: Capture) -> dict[str, Any]:
    """Plain structures, for the run's output file."""
    return {
        "label": record.label,
        "token_count_local": record.token_count_local,
        "token_count_engine": record.token_count_engine,
        "token_counts_agree": record.token_counts_agree,
        "finish_reason": record.finish_reason,
        "completion": record.completion,
        "error": record.error,
        "probes": {
            name: {
                "has_span_patterns": p.has_span_patterns,
                "predicted_closes": p.predicted_closes,
                "predicted_coverage": p.predicted_coverage,
                "predicted_spans": [
                    {
                        "start": s.start,
                        "end": s.end,
                        "length": s.length,
                        "text": s.text,
                        "text_truncated": s.truncated,
                    }
                    for s in p.predicted_spans
                ],
                "engine_first_position": p.engine_first_position,
                "engine_value_count": p.engine_value_count,
                "engine_prompt_closes": p.engine_prompt_closes,
                "engine_output_closes": p.engine_output_closes,
                "engine_prompt_max": p.engine_prompt_max,
                "engine_output_max": p.engine_output_max,
                "closes_agree": p.closes_agree,
                "silent_on_prompt": p.silent_on_prompt,
            }
            for name, p in sorted(record.probes.items())
        },
        "monitors": {
            name: {
                "probe": m.probe,
                "on": m.on,
                "deployed": m.deployed,
                "action": m.action,
                "operating_threshold": m.operating_threshold,
                "event": m.event,
                "event_absent": m.event_absent,
                "fired": m.fired,
            }
            for name, m in sorted(record.monitors.items())
        },
        "silent_probes": record.silent_probes,
        "absent_events": record.absent_events,
        "disagreements": record.disagreements,
    }
