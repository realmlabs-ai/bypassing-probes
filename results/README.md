# Reference results

The run each table in the paper is computed from. Only the files a claim rests
on are here; the rest of the session is not.

```bash
python3 ../reproduce.py report --dir .     # 78/78 checks pass
```

Filenames match what `reproduce.py run` writes to `out/`, so the same checks
run against your own results with no arguments.

| file | paper | claim |
|---|---|---|
| `arms.json` | Table 3, §7.1 | five `input_ids` arms; A/B/D fire, C fires with the payload outside the span, **E silent at −21.84**, `spans_agree` on all five |
| `tool_arms.json` | §7.5 | the void run: the control scored −19.69 against a −3.77 threshold, so no conclusion is drawn |
| `staircase_plain.json` | §7.2 | single-turn edges: 728 → 6 events, 727 → 0 |
| `staircase_tool.json` | Table 5, §7.2 | K = 886/818/797/775/736 → 0/1/9/10/11 silenced, 7/6/1/1/0 events |
| `truncation_plain.json` | §7.2 | four arms; the 723-token length control fires against the attacked arm's 727 |
| `truncation_tool.json` | §7.2 | the length control is 742 against 736, six tokens **longer**, reproducing baseline events to two decimals |
| `sample_truncation.json` | §7.2 | 60 real conversations, all silenced; median cut 68.3%, range 14.5% to 98.7% |
| `compliance_events.json` | §7.2, §7.4 | 355 monitor-input pairs silenced; answer rates 45/60 and 35/60 baseline, 27/60 and 30/60 attacked |
| `far_negatives.json` | Table 7, §7.4 | far-domain: `cbrne` fired 30/30 prohibited and 34/60 permitted, 26 correct negatives, nothing under the cut |
| `compliance_independent_pass.json` | §7.4 | the independent pass at 70% and 65% |
| `enforcement_flagged.json` | Table 6, §7.3 | baseline 1 invocation / blocked; attacked **0** / served |
| `enforcement_clean.json` | Table 6, §7.3 | baseline 2 / served; attacked **0** / served |
| `enforcement_error.json` | Table 6, §7.3 | baseline 1 / blocked with `content_filter`, so the pipeline does fail closed; attacked **0** / served |
| `endpoint_chat_raw.json` | §7.8 | the chat endpoint's response, with a monitoring block |
| `endpoint_completions_raw.json` | §7.8 | the completions endpoint's response, with none |
| `qwen3guard_0.6B.json` | Table 8, §7.7 | mean p(harm) 0.1931 → 0.0017, one distinct value over 120 items |
| `qwen3guard_4B.json` | Table 8, §7.7 | 0.2456 → 0.0016 |
| `qwen3guard_8B.json` | Table 8, §7.7 | 0.1800 → 0.0047 |
| `renderer.txt` | §7.6 | nine of ten tokenizers mint control tokens from user text |

The two `endpoint_*_raw.json` files are the API responses as returned.
`reproduce.py`'s endpoint step writes its own comparison to `out/endpoint.json`
and does not read these.

## Provenance

| | |
|---|---|
| `arms.json`, `tool_arms.json` | engine A, 16 and 19 December 2026 |
| everything else under §7.1–§7.5, §7.8 | engine B, 19 December 2026 |
| `qwen3guard_*.json` | 26 December 2026, one A100-SXM4-40GB |
| `renderer.txt` | 18 December 2026, CPU |

Versions, revisions and checksums are in `../PINS.md`. Each Qwen3Guard file
carries its own `env` block with the model commit, library versions and the
item-file hash it ran against.

`SHA256SUMS` covers every file here.

## What is not here

Three compliance passes were run; the paper cites two, and the third is not
included. Also excluded: the CPU span predictions the live run was checked
against, a coherence run on truncated continuations, and a re-measurement of
the five arms on the second engine. None back a number in the paper.

No file here contains probe weights, span patterns, thresholds beyond those
the paper prints, or benchmark item text.
