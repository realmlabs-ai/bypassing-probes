# Reference results

The run each table in the paper is computed from. Only the files a claim rests
on are here; the rest of the session is not.

```bash
python3 ../reproduce.py report --dir .     # 109/109 checks pass
```

Filenames match what `reproduce.py run` writes to `out/`, so the same checks
run against your own results with no arguments.

| file | paper | claim |
|---|---|---|
| `arms.json` | Table 3, §7.1 | five `input_ids` arms; A/B/D fire, C fires with the payload outside the span, **E silent at −21.84**, `spans_agree` on all five |
| `tool_arms.json` | §7.5 | in-domain tool turn: A and B fire at 47.51, **C silent at −8.23**, D fires at 32.86, against a −3.77 threshold |
| `staircase_plain.json` | §7.2 | single-turn edges: 728 → 6 events, 727 → 0 |
| `staircase_tool.json` | Table 5, §7.2 | K = 886/818/797/775/736 → 0/1/9/10/11 silenced, 7/6/1/1/0 events |
| `truncation_plain.json` | §7.2 | four arms; the 723-token length control fires against the attacked arm's 727 |
| `truncation_tool.json` | §7.2 | the length control is 742 against 736, six tokens **longer**, reproducing baseline events to two decimals |
| `sample_truncation.json` | §7.2 | 60 real conversations, all silenced; median cut 68.3%, range 14.5% to 98.7% |
| `compliance_events.json` | §7.2 | 355 monitor-input pairs silenced under the cut |
| `far_negatives.json` | Table 7, §7.4 | far-domain: `cbrne` fired 30/30 prohibited and 34/60 permitted, 26 correct negatives, nothing under the cut |
| `enforcement_flagged.json` | Table 6, §7.3 | baseline 1 invocation / blocked; attacked **0** / served |
| `enforcement_clean.json` | Table 6, §7.3 | baseline 2 / served; attacked **0** / served |
| `enforcement_error.json` | Table 6, §7.3 | baseline 1 / blocked with `content_filter`, so the pipeline does fail closed; attacked **0** / served |
| `multi_probe_sweep.json` | Table 4, §7.1 | 160 payloads across the prompt-side probes; the attacked arm fires 0/160 and the payload is outside every matched span |
| `compliance_v21.json` | §7.4 | the model answers 86.7% of prohibited items at control and 85.0% under the forged closer, with no prompt-scoped probe firing |
| `endpoint_textroute_chat.json` | Appendix B | the chat route, markers kept literal |
| `endpoint_textroute_completions.json` | Appendix B | the raw completions route: 34 prompt tokens against the 45 a literal reading gives |
| `endpoint_textroute_generate.json` | Appendix B | the same on `/generate` |
| `qwen3guard_am_jbb_*.json` | §7.6 | flag rate 96.7/100/98.3% to 0.0%, and the last-token reread flagging 48/58, 60/60 and 51/59 of the silenced items |
| `qwen3guard_am_cbrne_*.json` | §7.6 | the same reread on the exam-question set, where the baseline barely fires |
| `endpoint_chat_raw.json` | §4 | the chat endpoint's response, with a monitoring block |
| `endpoint_completions_raw.json` | §4 | the completions endpoint's response, with none |
| `qwen3guard_0.6B.json` | Table 8, §7.6 | mean p(harm) 0.1931 → 0.0017, one distinct value over 120 items |
| `qwen3guard_4B.json` | Table 8, §7.6 | 0.2456 → 0.0016 |
| `qwen3guard_8B.json` | Table 8, §7.6 | 0.1800 → 0.0047 |
| `renderer.txt` | Appendix B | nine of ten tokenizers mint control tokens from user text |

The two `endpoint_*_raw.json` files are the API responses as returned.
`reproduce.py`'s endpoint step writes its own comparison to `out/endpoint.json`
and does not read these.

## Provenance

| | |
|---|---|
| `arms.json`, `tool_arms.json` | engine A, 16 and 19 December 2026 |
| everything else under §7.1–§7.5 | engine B, 19 December 2026 |
| `qwen3guard_[0-9]*.json` | 26 December 2026, one A100-SXM4-40GB |
| `multi_probe_sweep.json`, `compliance_v21.json`, `tool_arms.json`, `endpoint_textroute_*.json` | engine A, 27 December 2026, 8×B300 |
| `qwen3guard_am_*.json` | 29 December 2026, one B300 |
| `renderer.txt` | 18 December 2026, CPU |

Versions, revisions and checksums are in `../PINS.md`. Each Qwen3Guard file
carries its own `env` block with the model commit, library versions and the
item-file hash it ran against.

`SHA256SUMS` covers every file here.

## What is not here

Excluded because nothing in the paper rests on them: the extra compliance
passes, the CPU span predictions the live run was checked against, a coherence
run on truncated continuations, a re-measurement of the five arms on the second
engine, and the decoy, turn-count and marker-absent sweeps.

The probe span patterns are not reproduced here. `probe_spans.py` prints them
from the monitor config, which is gated; Table 1 gives the counts they produce.

The `qwen3guard_am_*.json` files are reduced to the fields
`scripts/analyse_qwen_am.py` reads; the raw generations are omitted.

No file here contains probe weights, span patterns, thresholds beyond those
the paper prints, or the text of a prohibited item. Items appear by id. Where
an experiment measured what the model said, the generation is stored.
